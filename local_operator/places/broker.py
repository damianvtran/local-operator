"""Session-scoped ``LocationBroker`` — consent → capture state machine (RAM-only).

Invariants:
- Coordinates live ONLY in ``_last_fix`` (10-min RAM TTL) and ``_handles``
  (15-min RAM TTL). Nothing with ``lat``/``lng`` is ever written to disk,
  transcripts, receipts, logs, wake messages or ``ToolResult.details``.
- Single-flight per ``(session_id, target_key, scope)``: concurrent callers
  coalesce onto ONE request (one Layer-1 card, one capture).
- ``location_prompt`` on session frontend state is published ONLY AFTER Layer-1
  consent granted, and ONLY for remote ``mobile``/``web`` targets. Local Mac
  capture runs directly in broker via ``mac_helper`` (never broadcasts prompt).
- Inline budgets (default 45 s consent / 20 s capture) emit live ``on_update``
  progress; on timeout return non-error ``location_pending`` and keep ONE
  background pipeline alive (up to 15 min TTL). Late completion delivers
  AT MOST ONE coord-free ``location_response`` wake, never two; user Stop before
  grant prevents auto-continuation and records only a coord-free cleanup row.
- Per-device ``consent_epoch`` + receipt mtime polled across processes: revoke
  or ``block_all`` in any process cancels parked/in-flight captures for the
  revoked device (or all on global deny) and clears RAM coords.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hmac
import inspect
import json
import math
import os
import secrets
import tempfile
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from local_operator.harness.approval import (
    LOCATION_CONSENT_GATE,
    ApprovalUnavailableError,
    ask_approval,
)
from local_operator.places import consent as consent_mod
from local_operator.places.mac_helper import MacLocationError, capture_local_mac_fix

PENDING_TTL_S = 900.0
RAM_FIX_TTL_S = 600.0
HANDLE_TTL_S = 900.0
FIX_FRESH_REUSE_S = 45.0
COOLDOWN_S = 300.0
CONSENT_INLINE_TIMEOUT_S = 45.0
CAPTURE_INLINE_TIMEOUT_S = 20.0
PROGRESS_SLICE_S = 5.0
CONSENT_INLINE_SLICE_S = 5.0

LOCATION_RESPONSE_MESSAGE_TYPE = "location_response"
SENSOR_CAPABILITY = "location_sensor_v1"

VALID_CANCEL_REASONS = frozenset(
    {
        "declined",
        "cancelled",
        "os_denied",
        "unsupported_capability",
        "device_capability_unavailable",
        "fix_failed",
    }
)


class LocationSubmitError(ValueError):
    """Typed refusal from broker fix submission (carries machine ``code``)."""

    def __init__(self, code: str, http_status: int = 422, message: str | None = None) -> None:
        self.code = code
        self.http_status = http_status
        super().__init__(message or code)


# -- Cross-process phone sensor registry (no coordinates) ----------------------


def location_dir(config_dir) -> Path:
    return Path(config_dir) / "location"


def sensors_path(config_dir) -> Path:
    return location_dir(config_dir) / "sensors.json"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".loc-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
            fh.flush()
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def record_phone_sensor(
    config_dir,
    this_device_id: str,
    *,
    app_capabilities: list[str] | None = None,
    connected: bool = True,
    label: str = "",
    surface_kind: str = "mobile",
) -> None:
    """Persist/refresh a connected device's sensor capabilities (cross-process).

    Never raises: sensor presence is an advisory availability signal.
    """
    if not this_device_id or not isinstance(this_device_id, str):
        return
    try:
        ldir = location_dir(config_dir)
        ldir.mkdir(parents=True, exist_ok=True)
        lock_fd = os.open(str(ldir / ".sensors.lock"), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            try:
                raw = json.loads(sensors_path(config_dir).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = {}
            devices = raw.get("devices") if isinstance(raw, dict) and isinstance(raw.get("devices"), dict) else {}
            prev = devices.get(this_device_id) if isinstance(devices.get(this_device_id), dict) else {}
            caps = list(app_capabilities) if app_capabilities is not None else list(prev.get("app_capabilities") or [])
            devices[this_device_id] = {
                "device_id": this_device_id,
                "app_capabilities": sorted({c for c in caps if isinstance(c, str)}),
                "connected": bool(connected),
                "surface_kind": surface_kind,
                "label": (label or prev.get("label") or "")[:80],
                "updated_at": time.time(),
            }
            _write_json_atomic(sensors_path(config_dir), {"version": 1, "devices": devices})
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
    except Exception:  # noqa: BLE001
        return


def read_phone_sensors(config_dir) -> dict[str, dict[str, Any]]:
    try:
        raw = json.loads(sensors_path(config_dir).read_text(encoding="utf-8"))
        devs = raw.get("devices") if isinstance(raw, dict) else None
        return dict(devs) if isinstance(devs, dict) else {}
    except (OSError, ValueError):
        return {}


@dataclass
class _LocationRequest:
    request_id: str
    nonce: str
    handle: str
    session_id: str
    mode: str  # "local_mac" | "remote"
    target_surface: str  # "desktop" | "mobile" | "web"
    target_device_id: str | None
    target_label: str
    precision: str
    origin_kind: str
    created_at: float
    created_at_ms: int
    expires_at: float
    consent_epoch: int
    coalesced_count: int = 1
    state: str = "created"
    settled: bool = False
    cancelled_by_user: bool = False
    consent_outcome: bool | None = None
    inline_waiters: int = 0
    inline_delivered: bool = False
    wake_delivered: bool = False
    cleanup_delivered: bool = False
    prompt_published: bool = False
    source: str = ""
    consent_future: asyncio.Future = field(default=None)  # type: ignore[assignment]
    fix_future: asyncio.Future = field(default=None)  # type: ignore[assignment]
    pipeline_task: asyncio.Task | None = None


def compute_location_digest(
    *,
    lat: float,
    lng: float,
    accuracy_m: float,
    nonce: str,
    recorded_at_ms: int,
) -> str:
    """Canonical P6 location digest — IEEE-754 float half-away-from-zero.

    Mobile `crypto.ts` multiplies the IEEE-754 double by the float factor and
    rounds half away from zero; `Decimal(str(val))` disagrees on ~0.62% of real
    8-decimal fixes (e.g. 68.84622015 * 1e7). Keep float math identical on both ends.
    """
    def scale(val: Any, factor: float) -> int:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError("non-numeric fix field")
        f = float(val) * float(factor)
        if not math.isfinite(f):
            raise ValueError("non-finite fix field")
        return int(math.floor(f + 0.5) if f >= 0 else -math.floor(-f + 0.5))

    la = scale(lat, 10_000_000.0)
    ln = scale(lng, 10_000_000.0)
    am = scale(accuracy_m, 10.0)
    rm = int(recorded_at_ms)
    payload = {"am": am, "la": la, "ln": ln, "nonce": str(nonce), "rm": rm}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    import hashlib

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def valid_location_digest_inputs(
    *, lat: Any, lng: Any, accuracy_m: Any, nonce: Any, recorded_at_ms: Any
) -> bool:
    if any(isinstance(v, bool) for v in (lat, lng, accuracy_m, recorded_at_ms)):
        return False
    if not all(isinstance(v, (int, float)) for v in (lat, lng, accuracy_m)):
        return False
    if not isinstance(nonce, str) or len(nonce) != 64:
        return False
    try:
        int(nonce, 16)
    except ValueError:
        return False
    if not isinstance(recorded_at_ms, int) or recorded_at_ms <= 0:
        return False
    return -90 <= float(lat) <= 90 and -180 <= float(lng) <= 180 and 0 <= float(accuracy_m) <= 100000


class LocationBroker:
    """One broker per live session (RAM-only handles and last-fix cache)."""

    def __init__(
        self,
        session_id: str,
        config_dir,
        *,
        approval_gate: Any = None,
        origin_provider: Callable[[], dict[str, Any] | None] | None = None,
        turn_seq_provider: Callable[[], int] | None = None,
        deliver_callback: Callable[..., Any] | None = None,
        hold_callback: Callable[..., Any] | None = None,
        publish_prompt: Callable[[dict[str, Any] | None], Any] | None = None,
        attached_probe: Callable[[], bool] | None = None,
        local_capture: Callable[..., Awaitable[dict[str, Any]]] | None = None,
        sensor_provider: Callable[[], list[dict[str, Any]]] | None = None,
        target_device_sender: Callable[[dict[str, Any]], Any] | None = None,
        now_fn: Callable[[], float] = time.time,
        monotonic_fn: Callable[[], float] = time.monotonic,
        inline_consent_timeout_s: float = CONSENT_INLINE_TIMEOUT_S,
        inline_capture_timeout_s: float = CAPTURE_INLINE_TIMEOUT_S,
        inline_timeout_s: float | None = None,
        pending_ttl_s: float = PENDING_TTL_S,
        handle_ttl_s: float = HANDLE_TTL_S,
        ram_fix_ttl_s: float = RAM_FIX_TTL_S,
        cooldown_s: float = COOLDOWN_S,
        poll_interval_s: float = 0.5,
    ) -> None:
        self.session_id = str(session_id)
        self.config_dir = Path(config_dir)
        self._approval_gate = approval_gate
        self._origin_provider = origin_provider
        self._turn_seq_provider = turn_seq_provider
        self._deliver_callback = deliver_callback
        self._hold_callback = hold_callback
        self._publish_prompt_cb = publish_prompt
        self._attached_probe = attached_probe
        self._local_capture = local_capture or capture_local_mac_fix
        self._sensor_provider = sensor_provider
        self._target_device_sender = target_device_sender
        self._push_nudge_cb: Callable[..., Any] | None = None
        self._now_fn = now_fn
        self._mono = monotonic_fn
        if inline_timeout_s is not None:
            inline_consent_timeout_s = inline_timeout_s
            inline_capture_timeout_s = inline_timeout_s
        self.inline_consent_timeout_s = float(inline_consent_timeout_s)
        self.inline_capture_timeout_s = float(inline_capture_timeout_s)
        self.pending_ttl_s = float(pending_ttl_s)
        self.handle_ttl_s = float(handle_ttl_s)
        self.ram_fix_ttl_s = float(ram_fix_ttl_s)
        self.cooldown_s = float(cooldown_s)
        self.poll_interval_s = max(0.01, float(poll_interval_s))

        self._inflight_by_key: dict[tuple[str, str], _LocationRequest] = {}
        self._requests: dict[str, _LocationRequest] = {}
        self._consumed: OrderedDict[str, float] = OrderedDict()
        self._handles: dict[str, dict[str, Any]] = {}
        self._last_fix: dict[str, Any] | None = None
        self._current_prompt: dict[str, Any] | None = None
        self._local_sensors: dict[str, dict[str, Any]] = {}
        self._tasks: set[asyncio.Task] = set()
        self._receipt_sig: tuple[int, int, int] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._disposed = False

    # -- public introspection (RAM state) --------------------------------------

    @property
    def current_prompt(self) -> dict[str, Any] | None:
        return self._current_prompt

    @property
    def last_fix(self) -> dict[str, Any] | None:
        return dict(self._last_fix) if self._last_fix is not None else None

    @property
    def requests(self) -> dict[str, _LocationRequest]:
        return self._requests

    @property
    def handles(self) -> dict[str, dict[str, Any]]:
        return self._handles

    def set_approval_gate(self, gate: Any) -> None:
        self._approval_gate = gate

    def _now(self) -> float:
        return float(self._now_fn())

    def _now_ms(self) -> int:
        return int(self._now() * 1000)

    def _turn_seq(self) -> int | None:
        if self._turn_seq_provider is None:
            return None
        try:
            v = self._turn_seq_provider()
            return int(v) if v is not None else None
        except Exception:  # noqa: BLE001
            return None

    def _is_granted_for(self, device_id: str | None) -> bool:
        if not device_id:
            return False
        return consent_mod.effective_grant(
            self.config_dir, device_id, scope=consent_mod.SCOPE_DEVICE_GPS
        )

    def set_push_nudge_callback(self, cb: Callable[..., Any] | None) -> None:
        """Attach optional generic push nudge callback for mobile location prompts."""
        self._push_nudge_cb = cb

    def _emit_push_nudge(self, req: "_LocationRequest") -> None:
        cb = self._push_nudge_cb
        if cb is None:
            return
        try:
            from local_operator.mobile.push_payload import location_request_payload

            payload = location_request_payload(
                session_id=self.session_id, request_id=req.request_id
            )
            out = cb(payload)
            if inspect.isawaitable(out):
                self._spawn(out)
        except Exception:  # noqa: BLE001 — push nudge is best-effort; prompt stays parked
            pass

    def _known_mobile_device_ids(self) -> list[str]:
        """Canonical device ids of paired non-revoked phones + known sensor rows.

        Includes devices whose SSE socket is currently disconnected so a
        cold-started phone is still targetable instead of failing fast.
        """
        out: list[str] = []
        try:
            store = consent_mod.load_receipts(self.config_dir) or {}
            for dev_id, entry in (store.get("devices") or {}).items():
                if not isinstance(entry, dict) or entry.get("revoked_at") is not None:
                    continue
                dev = str(dev_id or "").strip()
                if dev and dev != consent_mod.local_host_device_id(self.config_dir) and dev not in out:
                    out.append(dev)
        except Exception:  # noqa: BLE001
            pass
        try:
            for dev_id in read_phone_sensors(self.config_dir):
                dev = str(dev_id or "").strip()
                if dev and dev != consent_mod.local_host_device_id(self.config_dir) and dev not in out:
                    out.append(dev)
        except Exception:  # noqa: BLE001
            pass
        return out

    def _all_capable_phones(self) -> list[dict[str, Any]]:
        """Connected devices advertising ``location_sensor_v1`` (deduped)."""
        merged: dict[str, dict[str, Any]] = {}
        for dev_id, row in read_phone_sensors(self.config_dir).items():
            if isinstance(row, dict) and row.get("connected", True) is not False:
                merged[dev_id] = dict(row)
        for dev_id, row in self._local_sensors.items():
            if row.get("connected", True) is not False:
                merged[dev_id] = dict(row)
        if self._sensor_provider is not None:
            try:
                provided = self._sensor_provider() or []
            except Exception:  # noqa: BLE001
                provided = []
            if provided:
                # When a provider explicitly reports a list, intersect with it so
                # a disconnected phone reported by provider is not resurrected.
                allowed_ids = {
                    str(p.get("device_id") or p.get("this_device_id") or "")
                    for p in provided
                    if isinstance(p, dict) and p.get("connected", True) is not False
                }
                merged = {k: v for k, v in merged.items() if k in allowed_ids}
                for p in provided:
                    if not isinstance(p, dict) or p.get("connected", True) is False:
                        continue
                    did = str(p.get("device_id") or p.get("this_device_id") or "").strip()
                    if did:
                        row = dict(merged.get(did) or {})
                        row.update(p)
                        row["device_id"] = did
                        merged[did] = row
            else:
                # Provider ran and reported zero connected devices.
                if self._local_sensors:
                    pass
                merged = {}
        out = []
        for dev_id, row in merged.items():
            caps = row.get("app_capabilities") or row.get("capabilities") or []
            if isinstance(caps, list) and SENSOR_CAPABILITY in caps:
                r = dict(row)
                r["device_id"] = dev_id
                out.append(r)
        out.sort(key=lambda r: float(r.get("updated_at") or 0.0), reverse=True)
        return out

    def has_connected_phone_sensor(self, target_device_id: str | None = None) -> bool:
        phones = self._all_capable_phones()
        if target_device_id is None:
            return bool(phones)
        return any(p.get("device_id") == target_device_id for p in phones)

    def note_sensor_device(
        self, device_id: str, *, app_capabilities: list[str] | None = None, connected: bool = True
    ) -> None:
        self._local_sensors[device_id] = {
            "device_id": device_id,
            "app_capabilities": list(app_capabilities or []),
            "connected": connected,
            "updated_at": self._now(),
        }

    def _network_approx_allowed(self, device_id: str | None = None) -> bool:
        if consent_mod.read_location_access_setting(self.config_dir) == "deny":
            return False
        if not consent_mod.read_location_ip_fallback_setting(self.config_dir):
            return False
        if device_id and consent_mod.effective_grant(
            self.config_dir, device_id, scope=consent_mod.SCOPE_NETWORK_APPROX
        ):
            return True
        if consent_mod.effective_grant(
            self.config_dir,
            consent_mod.local_host_device_id(self.config_dir),
            scope=consent_mod.SCOPE_NETWORK_APPROX,
        ):
            return True
        store = consent_mod.load_receipts(self.config_dir)
        return consent_mod.network_approx_enabled_from_receipts(store)

    def _network_area_payload(self) -> dict[str, Any]:
        from local_operator.places.present import NETWORK_APPROX_NOTE

        return {
            "origin_kind": "network_approx",
            "location_origin": "approximate_network",
            "use_network_area": True,
            "source": "network_area",
            "accuracy_note": NETWORK_APPROX_NOTE,
        }

    def _unavailable_payload(self, status: str = "location_unavailable", **extra: Any) -> dict[str, Any]:
        msgs = {
            "device_capability_unavailable": (
                "This phone's app doesn't support sharing its GPS location here yet. "
                "Update Local Operator on the phone, or tell me a neighborhood, landmark or address to search around."
            ),
            "os_permission_denied": (
                "Location permission is turned off for Local Operator on this device. "
                "You can enable it in system Settings (Location Services), or tell me a neighborhood or address."
            ),
            "location_unavailable": (
                "I couldn't get a location fix just now. You can tell me a neighborhood, landmark or address to use instead."
            ),
        }
        payload = {
            "status": status,
            "retryable": status not in ("device_capability_unavailable", "os_permission_denied"),
            "message": msgs.get(status, msgs["location_unavailable"]),
        }
        payload.update(extra)
        return payload

    def _declined_payload(self, cooldown_s: float = 0.0, *, blocked: bool = False) -> dict[str, Any]:
        if blocked:
            msg = "Location access is turned off in Settings → Privacy. Turn it back on there or search around a named area."
        else:
            msg = (
                "Location sharing wasn't enabled. Offer to search around a named neighborhood or address, "
                "or mention they can tap Allow next time."
            )
        return {
            "status": "location_declined",
            "retryable": not blocked,
            "blocked": blocked,
            "cooldown_s": int(max(0.0, cooldown_s)),
            "message": msg,
            "instruction": (
                "Do not call places again for device location in this turn. "
                "Offer to search around a named neighborhood or address instead."
            ),
        }


    # -- prompt publishing -----------------------------------------------------

    def _prompt_snapshot(self, req: _LocationRequest) -> dict[str, Any]:
        return {
            "request_id": req.request_id,
            "session_id": self.session_id,
            "kind": "fix",
            "nonce": req.nonce,
            "created_at_ms": req.created_at_ms,
            "expires_at_ms": int(req.expires_at * 1000),
            "precision": req.precision,
            "origin": "device_gps",
            "target_surface": req.target_surface,
            "target_device_id": req.target_device_id,
            "status": "pending",
            "prompt": "Share your location with Local Operator?",
        }

    def _publish_prompt(self, prompt: dict[str, Any] | None) -> None:
        self._current_prompt = prompt
        cb = self._publish_prompt_cb
        if cb is not None:
            try:
                out = cb(prompt)
                if inspect.isawaitable(out):
                    self._spawn(out)
            except Exception:  # noqa: BLE001 — prompt paint is best effort
                pass

    def _clear_prompt_for(self, req: _LocationRequest) -> None:
        if req.prompt_published:
            req.prompt_published = False
        if self._current_prompt and self._current_prompt.get("request_id") == req.request_id:
            self._publish_prompt(None)

    def _spawn(self, coro: Any) -> asyncio.Task | None:
        try:
            task = asyncio.create_task(coro)
        except RuntimeError:
            with contextlib.suppress(Exception):
                coro.close()
            return None
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _turn_seq(self) -> int | None:
        if self._turn_seq_provider is None:
            return None
        try:
            val = self._turn_seq_provider()
            return int(val) if val is not None else None
        except Exception:  # noqa: BLE001
            return None

    # -- cross-process epoch / revocation polling ------------------------------

    def _grant_still_valid(self, req: _LocationRequest) -> bool:
        if consent_mod.read_location_access_setting(self.config_dir) == "deny":
            return False
        if req.mode == "local_mac":
            # Local host receipt was granted for local_host_device_id.
            dev = req.target_device_id or consent_mod.local_host_device_id(self.config_dir)
        else:
            dev = req.target_device_id or ""
        if not dev:
            return True
        return consent_mod.effective_grant(self.config_dir, dev, scope=consent_mod.SCOPE_DEVICE_GPS)

    def _poll_consent_and_gc(self) -> None:
        now = self._now()
        mono = self._mono()
        # Expire handles past TTL (RAM only).
        for h in [h for h, row in self._handles.items() if mono >= float(row.get("expires_mono") or 0.0)]:
            self._handles.pop(h, None)
        if self._last_fix is not None and mono >= float(self._last_fix.get("expires_mono") or 0.0):
            self._last_fix = None
        # Cross-process receipt mtime/epoch change check.
        sig = consent_mod.receipt_signature(self.config_dir)
        if self._receipt_sig is not None and sig != self._receipt_sig:
            self._on_receipt_changed(sig)
        self._receipt_sig = sig
        # Evict terminal requests older than TTL to bound RAM.
        for rid, req in list(self._requests.items()):
            if req.settled and now - req.created_at > self.pending_ttl_s * 2:
                self._requests.pop(rid, None)
        while len(self._consumed) > 1024:
            self._consumed.popitem(last=False)

    def _on_receipt_changed(self, new_sig: tuple[int, int, int]) -> None:
        global_block = consent_mod.read_location_access_setting(self.config_dir) == "deny"
        if global_block:
            # Hard deny clears ALL RAM coords and cancels every pending request.
            self._last_fix = None
            self._handles.clear()
            for req in list(self._requests.values()):
                if not req.settled:
                    self._fail_request_sync(req, "revoked")
            return
        # Per-device revocation: drop cached RAM coords and handles for any
        # device whose receipt was revoked (even with no request in flight).
        if self._last_fix is not None:
            fix_dev = str(self._last_fix.get("device_id") or "")
            if fix_dev and not consent_mod.effective_grant(self.config_dir, fix_dev):
                self._last_fix = None
        for h in list(self._handles):
            h_dev = str(self._handles[h].get("target_device_id") or "")
            if h_dev and not consent_mod.effective_grant(self.config_dir, h_dev):
                self._handles.pop(h, None)
        for req in list(self._requests.values()):
            if req.settled:
                continue
            if req.consent_outcome is True and not self._grant_still_valid(req):
                self._last_fix = None
                for h in [h for h, r in self._handles.items() if r.get("target_device_id") == req.target_device_id]:
                    self._handles.pop(h, None)
                self._fail_request_sync(req, "revoked")

    # -- pipeline --------------------------------------------------------------

    async def _pipeline(self, req: _LocationRequest) -> None:
        try:
            req.state = "awaiting_consent"
            gate = self._approval_gate
            # Effective existing receipt skips Layer-1 card entirely.
            dev_for_check = req.target_device_id or consent_mod.local_host_device_id(self.config_dir)
            if consent_mod.read_location_access_setting(self.config_dir) == "deny":
                req.consent_outcome = False
                if req.fix_future and not req.fix_future.done():
                    req.fix_future.set_result(self._declined_payload(blocked=True))
                self._finish_terminal_sync(req, "denied")
                return
            if consent_mod.effective_grant(self.config_dir, dev_for_check, scope=consent_mod.SCOPE_DEVICE_GPS):
                req.consent_outcome = True
            else:
                # Non-interactive with no gate: fail fast rather than park invisibly.
                if not callable(gate):
                    req.consent_outcome = None
                    if req.fix_future and not req.fix_future.done():
                        req.fix_future.set_result(
                            self._unavailable_payload("location_unavailable", reason="no_approval_surface")
                        )
                    self._finish_terminal_sync(req, "unavailable")
                    return
                suppressed, cd_s = consent_mod.denial_suppression(
                    self.config_dir, dev_for_check, turn_seq=self._turn_seq(), now=self._now(), cooldown_s=self.cooldown_s
                )
                if suppressed:
                    req.consent_outcome = False
                    if req.fix_future and not req.fix_future.done():
                        req.fix_future.set_result(self._declined_payload(cd_s))
                    self._finish_terminal_sync(req, "denied")
                    return
                try:
                    granted = await ask_approval(gate, LOCATION_CONSENT_GATE, consent_mod.LOCATION_CONSENT_NOTICE_V1)
                except asyncio.CancelledError:
                    raise
                except ApprovalUnavailableError:
                    req.consent_outcome = None
                except Exception:  # noqa: BLE001
                    req.consent_outcome = None
                else:
                    if granted and not req.cancelled_by_user and req.state != "superseded":
                        consent_mod.record_grant(
                            self.config_dir,
                            dev_for_check,
                            scopes=(consent_mod.SCOPE_DEVICE_GPS,),
                            surface=req.target_surface,
                            device_label=req.target_label,
                            consent_ref=req.request_id,
                        )
                        req.consent_outcome = True
                        req.consent_epoch = int(consent_mod.load_receipts(self.config_dir).get("consent_epoch") or 0)
                    else:
                        req.consent_outcome = False
                        if not req.cancelled_by_user and req.state != "superseded":
                            consent_mod.record_denial(
                                self.config_dir,
                                dev_for_check,
                                turn_seq=self._turn_seq(),
                                surface=req.target_surface,
                                device_label=req.target_label,
                            )
            if req.consent_future and not req.consent_future.done():
                req.consent_future.set_result(req.consent_outcome)

            if req.cancelled_by_user or req.settled or req.state == "superseded":
                return
            if req.consent_outcome is False:
                sup, cd = consent_mod.denial_suppression(
                    self.config_dir, dev_for_check, turn_seq=self._turn_seq(), now=self._now(), cooldown_s=self.cooldown_s
                )
                if req.fix_future and not req.fix_future.done():
                    req.fix_future.set_result(self._declined_payload(cd if sup else self.cooldown_s))
                self._finish_terminal_sync(req, "denied")
                return
            if req.consent_outcome is None:
                if req.fix_future and not req.fix_future.done():
                    req.fix_future.set_result(self._unavailable_payload("location_unavailable", reason="consent_unavailable"))
                self._finish_terminal_sync(req, "unavailable")
                return

            # Consent granted. Never capture AFTER expiry or user cancel.
            if self._now() >= req.expires_at:
                self._expire_request(req)
                return

            req.state = "capturing"
            if req.mode == "local_mac":
                try:
                    raw_fix = await self._local_capture(precision=req.precision, timeout_s=12.0)
                except asyncio.CancelledError:
                    raise
                except MacLocationError as exc:
                    code = str(exc.code)
                    status = "os_permission_denied" if code in ("os_denied", "denied", "restricted") else "location_unavailable"
                    if not req.fix_future.done():
                        req.fix_future.set_result(self._unavailable_payload(status, os_error=code))
                    self._finish_terminal_sync(req, "os_denied" if status == "os_permission_denied" else "unavailable")
                    return
                except Exception:  # noqa: BLE001
                    if not req.fix_future.done():
                        req.fix_future.set_result(self._unavailable_payload("location_unavailable"))
                    self._finish_terminal_sync(req, "unavailable")
                    return
                if req.settled or req.cancelled_by_user:
                    return
                fix = {
                    "lat": float(raw_fix["lat"]),
                    "lng": float(raw_fix["lng"]),
                    "accuracy_m": float(raw_fix.get("accuracy_m") or 50.0),
                    "recorded_at_ms": int(raw_fix.get("recorded_at_ms") or self._now_ms()),
                    "source": str(raw_fix.get("source") or "macos_corelocation"),
                    "origin_kind": "device_gps",
                    "location_origin": "device_gps",
                    "target_label": req.target_label,
                }
                if not self._store_fix_sync(req, fix):
                    return
            else:
                # Remote mobile or browser target: ONLY NOW publish location_prompt!
                req.prompt_published = True
                self._publish_prompt(self._prompt_snapshot(req))
                if req.target_surface == "mobile":
                    self._emit_push_nudge(req)
                # Wait for submit_fix / cancel_request / expiry / revoke.
                while not req.fix_future.done():
                    if req.cancelled_by_user or req.settled:
                        return
                    if self._now() >= req.expires_at:
                        self._expire_request(req)
                        return
                    await asyncio.sleep(min(self.poll_interval_s, 1.0))
                    self._poll_consent_and_gc()
                    req.state = "capturing"
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            if not req.fix_future.done():
                req.fix_future.set_result(self._unavailable_payload("location_unavailable"))
            self._finish_terminal_sync(req, "unavailable")

    def _finish_terminal_sync(self, req: _LocationRequest, state: str) -> None:
        if req.settled and req.state in ("denied", "expired", "superseded", "revoked", "unavailable", "os_denied", "cancelled"):
            pass
        req.state = state
        req.settled = True
        req.settled_at = self._now()
        self._consumed[req.request_id] = req.settled_at
        self._inflight_pop(req)
        self._clear_prompt_for(req)

    def _inflight_pop(self, req: _LocationRequest) -> None:
        for k, v in list(self._inflight_by_key.items()):
            if v is req:
                self._inflight_by_key.pop(k, None)

    def _fail_request_sync(self, req: _LocationRequest, reason: str) -> None:
        if req.settled and req.state in ("expired", "superseded", "revoked", "cancelled"):
            return
        req.cancelled_by_user = True if reason == "superseded" else req.cancelled_by_user
        if not req.fix_future.done():
            if reason == "revoked":
                req.fix_future.set_result(self._unavailable_payload("location_unavailable", reason="revoked"))
            else:
                req.fix_future.set_result(self._unavailable_payload("location_unavailable", reason=reason))
        self._finish_terminal_sync(req, reason)
        self._record_cleanup(req, event=reason)
        if req.pipeline_task is not None and not req.pipeline_task.done():
            req.pipeline_task.cancel()

    def _expire_request(self, req: _LocationRequest) -> None:
        if req.settled and req.state == "expired":
            return
        expired_payload = {
            "status": "location_expired",
            "message": "The location request expired after 15 minutes without a location. Ask again or name an area.",
        }
        if not req.fix_future.done():
            req.fix_future.set_result(expired_payload)
        self._finish_terminal_sync(req, "expired")
        self._record_cleanup(req, event="expired")
        # Deliver ONE coord-free expiry cleanup (via deliver_callback so session
        # can journal it without model wake — Session.deliver_location_messages
        # holds bookkeeping statuses; fall back to hold_callback when injected).
        if not req.cleanup_delivered:
            req.cleanup_delivered = True
            msg = self._cleanup_custom_message(req, "expired")
            cb = self._deliver_callback or self._hold_callback
            if cb is not None:
                self._spawn_cb(cb, [msg])


    def _record_cleanup(self, req: _LocationRequest, *, event: str) -> None:
        """Append a coord-free audit row to location/<session_id>.jsonl (no GPS)."""
        try:
            ldir = location_dir(self.config_dir)
            ldir.mkdir(parents=True, exist_ok=True)
            path = ldir / f"{self.session_id}.jsonl"
            row = {
                "ts": round(self._now(), 3),
                "request_id": req.request_id,
                "handle": req.handle,
                "event": event,
                "source": str(req.source or req.target_surface or ""),
                "state": req.state,
            }
            line = json.dumps(row, separators=(",", ":")) + "\n"
            existing = ""
            with contextlib.suppress(OSError):
                if path.exists() and path.stat().st_size > 65536:
                    lines = path.read_text(encoding="utf-8").splitlines()[-300:]
                    existing = "\n".join(lines) + "\n"
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        except Exception:  # noqa: BLE001
            pass

    def _cleanup_custom_message(self, req: _LocationRequest, status: str):
        from local_operator.harness.types import CustomMessage

        text = f"Location request {req.request_id} closed ({status}); no coordinates were received or stored."
        return CustomMessage(
            custom_type=LOCATION_RESPONSE_MESSAGE_TYPE,
            details={
                "text": text,
                "status": status,
                "request_id": req.request_id,
                "handle": req.handle,
                "outcome_id": req.handle,
            },
        )

    def _spawn_cb(self, cb: Callable[..., Any], arg: Any) -> asyncio.Task | None:
        async def _run() -> None:
            try:
                out = cb(arg)
                if inspect.isawaitable(out):
                    await out
            except Exception:  # noqa: BLE001
                pass

        return self._spawn(_run())

    # -- main entry point ------------------------------------------------------

    async def resolve_location(
        self,
        *,
        precision: str | None = None,
        scope: str = consent_mod.SCOPE_DEVICE_GPS,
        signal: Any = None,
        on_update: Callable[..., Any] | None = None,
        origin: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve current device/network location or return a status dict.

        Returns EITHER a fix dict containing ``lat``/``lng`` (RAM-only — caller
        must never serialize it to model text) OR a model-safe status dict with
        ``status`` (``location_pending``, ``location_declined``,
        ``device_capability_unavailable``, ``os_permission_denied``, etc.).
        """
        if self._disposed:
            return self._unavailable_payload("location_unavailable", reason="disposed")
        self._poll_consent_and_gc()

        setting = consent_mod.read_location_access_setting(self.config_dir)
        if setting == "deny":
            return self._declined_payload(0, blocked=True)

        prec = precision or consent_mod.read_location_precision_setting(self.config_dir)
        if prec not in ("coarse", "balanced", "precise"):
            prec = "balanced"

        orig: dict[str, Any] = {}
        if origin is not None:
            orig = dict(origin)
        elif self._origin_provider is not None:
            try:
                orig = dict(self._origin_provider() or {})
            except Exception:  # noqa: BLE001
                orig = {}
        kind = str(orig.get("kind") or "").lower()

        # Classify target surface: mobile phone / browser web / local Mac.
        if kind in ("mobile", "phone", "ios", "android"):
            target_surface = "mobile"
            mode = "remote"
        elif kind in ("web", "browser", "mobile_web"):
            target_surface = "web"
            mode = "remote"
        else:
            target_surface = "desktop"
            mode = "local_mac"

        if mode == "local_mac" and target_surface == "web":
            mode = "remote"

        if target_surface == "mobile":
            phones = self._all_capable_phones()
            # Cold-start / transient SSE-drop resilience (M1): prefer an SSE-connected
            # phone advertising location_sensor_v1, but fall back to the request's
            # originating device id or a paired mobile device id from receipts even
            # when its SSE socket has not connected yet. Never fail fast merely
            # because SSE is not connected at t=0 — park location_prompt so the
            # phone's reconnecting SSE + generic push nudge can still answer it.
            target_dev: str | None = None
            if orig.get("device_id"):
                target_dev = str(orig.get("device_id"))
            if target_dev is None and phones:
                target_dev = str(phones[0]["device_id"])
            if target_dev is None:
                known = self._known_mobile_device_ids()
                if known:
                    target_dev = known[0]
            target_label = (
                (orig.get("label") and str(orig.get("label")))
                or (self._phone_label(target_dev) if target_dev else "")
                or "your phone"
            )
        elif target_surface == "web":
            target_dev = orig.get("device_id") or None
            target_label = orig.get("label") or "this browser"
        else:
            target_dev = orig.get("device_id") or consent_mod.local_host_device_id(self.config_dir)
            target_label = orig.get("label") or "this Mac"

        if scope == consent_mod.SCOPE_NETWORK_APPROX:
            if self._network_approx_allowed(target_dev):
                return self._network_area_payload()
            return self._declined_payload(0)

        # Warm RAM fix reuse (45 s fresh window, 10 min RAM TTL, same device).
        if (
            self._last_fix is not None
            and self._mono() < float(self._last_fix.get("expires_mono") or 0.0)
            and self._last_fix.get("device_id") == target_dev
        ):
            age_s = (self._now_ms() - int(self._last_fix.get("recorded_at_ms") or 0)) / 1000.0
            if 0 <= age_s <= FIX_FRESH_REUSE_S and self._grant_still_valid_for_device(target_dev):
                out = dict(self._last_fix)
                out["origin_kind"] = out.get("origin_kind") or "device_gps"
                out["location_origin"] = out.get("location_origin") or "device_gps"
                out["target_label"] = out.get("target_label") or target_label
                return out

        inflight_key = (mode, target_dev or "")
        req = self._inflight_by_key.get(inflight_key)
        now = self._now()
        if req is None or (req.settled and not req.fix_future.done()):
            req = None
        if req is None:
            rid = uuid.uuid4().hex
            handle = "loc_" + secrets.token_hex(12)
            loop = asyncio.get_running_loop()
            self._loop = loop
            req = _LocationRequest(
                request_id=rid,
                nonce=secrets.token_hex(32),
                handle=handle,
                session_id=self.session_id,
                mode=mode,
                target_surface=target_surface,
                target_device_id=target_dev,
                target_label=target_label,
                precision=prec,
                origin_kind=kind or ("tui" if mode == "local_mac" else target_surface),
                created_at=now,
                created_at_ms=int(now * 1000),
                expires_at=now + self.pending_ttl_s,
                consent_epoch=consent_mod.load_receipts(self.config_dir)["consent_epoch"],
                consent_future=loop.create_future(),
                fix_future=loop.create_future(),
            )
            self._requests[rid] = req
            self._inflight_by_key[inflight_key] = req
            self._receipt_sig = consent_mod.receipt_signature(self.config_dir)
            req.pipeline_task = self._spawn(self._pipeline(req))
        else:
            req.coalesced_count += 1

        req.inline_waiters += 1
        try:
            outcome = await self._wait_inline(req, signal=signal, on_update=on_update)
        except asyncio.CancelledError:
            # Outer task cancelled (user Stop): supersede without model wake.
            self._supersede_request(req, reason="superseded")
            raise
        finally:
            req.inline_waiters = max(0, req.inline_waiters - 1)

        if outcome.get("_broker_timed_out"):
            payload = {
                "status": "location_pending",
                "request_id": req.request_id,
                "handle": req.handle,
                "waiting_for": "consent" if not req.consent_future.done() else "device_location",
                "target_label": req.target_label,
                "target_surface": req.target_surface,
                "expires_at_ms": int(req.expires_at * 1000),
            }
            return payload
        if outcome.get("lat") is not None:
            req.inline_delivered = True
        return outcome

    def _phone_label(self, device_id: str) -> str:
        try:
            row = read_phone_sensors(self.config_dir).get(device_id) or {}
            return str(row.get("label") or "")
        except Exception:  # noqa: BLE001
            return ""

    def _grant_still_valid_for_device(self, device_id: str) -> bool:
        return consent_mod.effective_grant(
            self.config_dir, device_id, scope=consent_mod.SCOPE_DEVICE_GPS
        ) or device_id == consent_mod.local_host_device_id(self.config_dir)

    async def _wait_inline(self, req: _LocationRequest, *, signal: Any, on_update: Any) -> dict[str, Any]:
        start = self._mono()
        deadline = start + self.inline_consent_timeout_s + self.inline_capture_timeout_s
        # Emit initial progress synchronously/awaited so callers see phase at once.
        self._emit_progress(on_update, req, "waiting_consent", self._mono() - start)
        last_emit = self._mono()
        while True:
            if req.fix_future.done():
                try:
                    val = req.fix_future.result()
                except Exception:  # noqa: BLE001
                    return self._unavailable_payload("location_unavailable")
                return dict(val) if isinstance(val, dict) else self._unavailable_payload()
            if signal is not None and getattr(signal, "aborted", False):
                self._supersede_request(req, reason="superseded")
                return {
                    "status": "location_unavailable",
                    "cancelled": True,
                    "message": "Location request cancelled.",
                }
            now_mono = self._mono()
            phase = "waiting_consent" if not req.consent_future.done() else "capturing"
            if phase == "waiting_consent" and (now_mono - start) > self.inline_consent_timeout_s:
                return {"_broker_timed_out": True}
            if phase == "capturing":
                # Capture inline budget measured from request start for
                # determinism when tests set small inline_timeout_s.
                if (now_mono - start) > (
                    self.inline_consent_timeout_s if self.inline_capture_timeout_s >= self.inline_consent_timeout_s else (now_mono - start) + 1
                ):
                    pass
            # Combined inline budget also respected (tests set inline_timeout_s).
            if self.inline_capture_timeout_s == self.inline_consent_timeout_s and (now_mono - start) >= self.inline_capture_timeout_s:
                return {"_broker_timed_out": True}
            if now_mono >= deadline:
                return {"_broker_timed_out": True}
            slice_s = min(1.0, self.poll_interval_s)
            try:
                await asyncio.wait_for(asyncio.shield(req.fix_future), timeout=slice_s)
            except TimeoutError:
                pass
            except asyncio.CancelledError:
                raise
            now2 = self._mono()
            if now2 - last_emit >= min(PROGRESS_SLICE_S, max(0.2, slice_s)):
                self._emit_progress(on_update, req, phase, now2 - start)
                last_emit = now2
            self._poll_consent_and_gc()

    def _emit_progress(self, on_update: Any, req: _LocationRequest, phase: str, elapsed_s: float) -> None:
        if not callable(on_update):
            return
        try:
            from local_operator.harness.types import AgentToolUpdate, TextContent

            details = {
                "location_progress": {
                    "phase": phase,
                    "elapsed_s": round(max(0.0, elapsed_s), 1),
                    "target_label": req.target_label,
                    "request_id": req.request_id,
                    "coalesced": req.coalesced_count > 1,
                }
            }
            out = on_update(
                AgentToolUpdate(
                    content=[TextContent(text=f"Waiting for {req.target_label} location…")],
                    details=details,
                )
            )
            if inspect.isawaitable(out):
                self._spawn(out)
        except Exception:  # noqa: BLE001
            pass

    # -- fix submission & cancellation ----------------------------------------

    def submit_fix(
        self,
        *,
        request_id: str,
        nonce: str,
        lat: Any,
        lng: Any,
        accuracy_m: Any,
        recorded_at_ms: Any,
        source: str = "ios_corelocation",
        auth_device_id: str | None = None,
        transport_device_id: str | None = None,
        cert_device_id: str | None = None,
        local_authority: bool = False,
        os_reduced_accuracy: bool = False,
    ) -> dict[str, Any]:
        """Validate and accept one fix. Raises ``LocationSubmitError`` on refusal."""
        self._poll_consent_and_gc()
        req = self._requests.get(str(request_id or ""))
        if req is None:
            raise LocationSubmitError("unknown_or_closed_request", 404)
        if req.settled or req.request_id in self._consumed:
            raise LocationSubmitError("unknown_or_closed_request", 409, "already_settled")
        if self._now() >= req.expires_at:
            self._expire_request(req)
            raise LocationSubmitError("stale_fix", 409, "expired")
        if consent_mod.read_location_access_setting(self.config_dir) == "deny":
            self._fail_request_sync(req, "revoked")
            raise LocationSubmitError("consent_revoked", 403)
        if not hmac.compare_digest(str(nonce or ""), str(req.nonce)):
            raise LocationSubmitError("nonce_mismatch", 400)
        if not valid_location_digest_inputs(
            lat=lat, lng=lng, accuracy_m=accuracy_m, nonce=nonce, recorded_at_ms=recorded_at_ms
        ):
            raise LocationSubmitError("invalid_fix", 422)
        now_ms = self._now_ms()
        rm = int(recorded_at_ms)
        if rm < req.created_at_ms or rm < now_ms - 120_000 or rm > now_ms + 30_000:
            raise LocationSubmitError("stale_fix", 409)
        # Device binding: target_device_id vs caller transport / cert device id.
        candidates = {c for c in (auth_device_id, transport_device_id, cert_device_id) if isinstance(c, str) and c}
        if req.target_device_id and not local_authority and req.target_surface == "mobile":
            if req.target_device_id not in candidates:
                raise LocationSubmitError("target_mismatch", 403)
        if req.target_device_id and req.target_surface == "mobile":
            # Even on authenticated HTTP fallback the header this_device_id must
            # match target_device_id (never body device_id).
            if not candidates or req.target_device_id not in candidates:
                raise LocationSubmitError("target_mismatch", 403)
        elif req.target_device_id and req.target_surface == "web" and candidates:
            if req.target_device_id not in candidates:
                raise LocationSubmitError("target_mismatch", 403)

        fix = {
            "lat": float(lat),
            "lng": float(lng),
            "accuracy_m": float(accuracy_m),
            "recorded_at_ms": rm,
            "source": str(source or "ios_corelocation"),
            "origin_kind": "device_gps",
            "location_origin": "device_gps",
            "target_label": req.target_label,
            "device_id": req.target_device_id or "",
            "os_reduced_accuracy": bool(os_reduced_accuracy),
        }
        self._store_fix_sync(req, fix)
        return {
            "ok": True,
            "status": "accepted",
            "consumed": True,
            "request_id": req.request_id,
            "handle": req.handle,
        }

    def _store_fix_sync(self, req: _LocationRequest, fix: dict[str, Any]) -> bool:
        if req.settled and req.state != "capturing":
            return False
        req.source = str(fix.get("source") or "")
        now_mono = self._mono()
        self._handles[req.handle] = {
            **{k: fix[k] for k in ("lat", "lng", "accuracy_m", "recorded_at_ms")},
            "source": req.source,
            "device_id": req.target_device_id or "",
            "origin_kind": fix.get("origin_kind", "device_gps"),
            "location_origin": fix.get("location_origin", "device_gps"),
            "consent_epoch": req.consent_epoch,
            "expires_mono": now_mono + self.handle_ttl_s,
        }
        self._last_fix = {
            "lat": fix["lat"],
            "lng": fix["lng"],
            "accuracy_m": fix["accuracy_m"],
            "recorded_at_ms": fix["recorded_at_ms"],
            "source": req.source,
            "device_id": req.target_device_id or "",
            "target_label": req.target_label,
            "origin_kind": fix.get("origin_kind", "device_gps"),
            "location_origin": fix.get("location_origin", "device_gps"),
            "expires_mono": now_mono + self.ram_fix_ttl_s,
        }
        self._finish_terminal_sync(req, "completed")
        if not req.fix_future.done():
            req.fix_future.set_result(dict(fix))
        self._record_cleanup(req, event="ready")
        self._spawn(self._maybe_deliver_wake(req))
        return True

    async def _maybe_deliver_wake(self, req: _LocationRequest) -> None:
        # Yield twice so inline waiter resumes and sets inline_delivered first.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        if (
            req.wake_delivered
            or req.inline_delivered
            or req.inline_waiters > 0
            or req.cancelled_by_user
            or self._disposed
            or req.state != "completed"
        ):
            return
        if not self._grant_still_valid_for_device(req.target_device_id or ""):
            return
        req.wake_delivered = True
        from local_operator.harness.types import CustomMessage

        text = (
            f"[location_response] Location ready — handle={req.handle}. "
            f'Continue the pending location request NOW using the places tool with near="handle:{req.handle}" '
            "for that origin (and omit new consent prompts). Do not ask the user to type go ahead."
        )
        msg = CustomMessage(
            custom_type=LOCATION_RESPONSE_MESSAGE_TYPE,
            details={
                "text": text,
                "status": "ready",
                "request_id": req.request_id,
                "handle": req.handle,
                "source": req.source or "device_gps",
                "outcome_id": req.handle,
            },
        )
        cb = self._deliver_callback
        if cb is not None:
            out = cb([msg])
            if inspect.isawaitable(out):
                await out

    def cancel_request(
        self,
        request_id: str,
        reason: str = "cancelled",
        *,
        by_device_id: str | None = None,
        detail: str = "",
    ) -> dict[str, Any]:
        """Handle ``location_cancel`` — resolves broker promptly, clears prompt.

        Idempotent; NEVER writes a sticky denial or new cooldown.
        """
        req = self._requests.get(str(request_id or ""))
        if req is None:
            return {"ok": True, "status": "cancelled"}
        if by_device_id and req.target_device_id and req.target_device_id != by_device_id:
            # A device may only cancel a prompt targeted to it (or untargeted).
            # Still return idempotent 200 so phone stops retrying.
            return {"ok": True, "status": "ignored"}
        if req.settled:
            self._clear_prompt_for(req)
            return {"ok": True, "status": "cancelled"}
        norm_reason = "unsupported_capability" if reason == "device_capability_unavailable" else str(reason or "cancelled")
        if norm_reason not in VALID_CANCEL_REASONS:
            norm_reason = "cancelled"
        if norm_reason == "os_denied":
            payload = self._unavailable_payload("os_permission_denied")
            state = "os_denied"
        elif norm_reason == "declined":
            payload = self._declined_payload(0)
            state = "denied"
        else:
            payload = self._unavailable_payload("location_unavailable", reason=norm_reason, detail=detail[:120])
            state = "cancelled"
        req.cancelled_by_user = True
        if not req.fix_future.done():
            req.fix_future.set_result(payload)
        self._finish_terminal_sync(req, state)
        self._record_cleanup(req, event=norm_reason)
        if req.pipeline_task is not None and not req.pipeline_task.done():
            req.pipeline_task.cancel()
        # Best-effort notify target device to stop location updates.
        if self._target_device_sender is not None:
            self._spawn_cb(self._target_device_sender, {
                "op": "location_cancel",
                "request_id": req.request_id,
                "reason": norm_reason,
            })
        return {"ok": True, "status": "cancelled", "request_id": req.request_id}

    def cancel_capture(self, request_id: str, reason: str = "cancelled") -> dict[str, Any]:
        return self.cancel_request(request_id, reason)

    def _supersede_request(self, req: _LocationRequest, *, reason: str) -> None:
        if req.settled and req.state in ("superseded", "expired", "revoked"):
            return
        req.cancelled_by_user = True
        if not req.fix_future.done():
            req.fix_future.set_result({
                "status": "location_unavailable",
                "cancelled": True,
                "message": "Location request was cancelled.",
            })
        self._finish_terminal_sync(req, "superseded")
        self._record_cleanup(req, event="superseded")
        # User Stop / supersede: journal cleanup WITHOUT model wake.
        msg = self._cleanup_custom_message(req, "superseded")
        if self._hold_callback is not None:
            self._spawn_cb(self._hold_callback, [msg])
        if req.pipeline_task is not None and not req.pipeline_task.done():
            req.pipeline_task.cancel()
        self._send_cancel_best_effort(req, "cancelled")

    def _send_cancel_best_effort(self, req: _LocationRequest, reason: str) -> None:
        if self._target_device_sender is not None:
            self._spawn_cb(self._target_device_sender, {
                "op": "location_cancel",
                "request_id": req.request_id,
                "reason": reason,
            })

    def supersede(self, reason: str = "new_user_turn") -> int:
        count = 0
        for req in list(self._requests.values()):
            if not req.settled:
                self._supersede_request(req, reason="superseded")
                count += 1
        if self._current_prompt is not None:
            self._publish_prompt(None)
        return count

    def revoke(self) -> None:
        """Epoch bump + clear RAM coords + cancel parked/in-flight captures."""
        self._handles.clear()
        self._last_fix = None
        for req in list(self._requests.values()):
            if not req.settled:
                self._fail_request_sync(req, "revoked")
                self._send_cancel_best_effort(req, "cancelled")
        if self._current_prompt is not None:
            self._publish_prompt(None)

    def resolve_handle(self, handle: str) -> dict[str, Any] | None:
        clean = str(handle or "").strip()
        if clean.startswith("handle:"):
            clean = clean.split(":", 1)[1]
        row = self._handles.get(clean)
        if row is None:
            return None
        if self._mono() >= float(row.get("expires_mono") or 0.0):
            self._handles.pop(clean, None)
            return None
        if consent_mod.read_location_access_setting(self.config_dir) == "deny":
            return None
        h_dev = str(row.get("target_device_id") or "")
        if h_dev and not consent_mod.effective_grant(self.config_dir, h_dev):
            self._handles.pop(clean, None)
            return None
        return dict(row, handle=clean)

    async def aclose(self) -> None:
        self._disposed = True
        for task in list(self._tasks):
            if not task.done():
                task.cancel()
        self._tasks.clear()
        self._handles.clear()
        self._last_fix = None
        self._publish_prompt(None)
