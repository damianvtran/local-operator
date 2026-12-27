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
import hmac
import inspect
import json
import math
import os
import re
import secrets
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, cast

from local_operator.atomic_files import atomic_write_text, set_descriptor_mode
from local_operator.harness.approval import (
    LOCATION_CONSENT_GATE,
    ApprovalUnavailableError,
    ask_approval,
)
from local_operator.places import consent as consent_mod
from local_operator.places.mac_helper import MacLocationError, capture_local_mac_fix
from local_operator.wakes.lock import WakeWriteLock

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
        "user_cancelled",
        "user_declined",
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


def _set_path_mode(path: Path, mode: int) -> None:
    if os.name != "posix":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        set_descriptor_mode(fd, mode)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _set_path_mode(path.parent, 0o700)
    atomic_write_text(
        path,
        json.dumps(payload, separators=(",", ":")),
        mode=0o600,
        fsync=False,
    )


def record_phone_sensor(
    config_dir: Path | str,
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
        _set_path_mode(ldir, 0o700)
        lock = WakeWriteLock(
            ldir,
            timeout_s=10.0,
            name=".sensors.lock",
            busy_sentence="Sensor registry is busy.",
        )
        with lock:
            try:
                raw = json.loads(sensors_path(config_dir).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = {}
            raw_devs = raw.get("devices") if isinstance(raw, dict) else None
            devices: dict[str, Any] = dict(raw_devs) if isinstance(raw_devs, dict) else {}
            prev_raw = devices.get(this_device_id)
            prev: dict[str, Any] = dict(prev_raw) if isinstance(prev_raw, dict) else {}
            caps = (
                list(app_capabilities)
                if app_capabilities is not None
                else list(prev.get("app_capabilities") or [])
            )
            devices[this_device_id] = {
                "device_id": this_device_id,
                "app_capabilities": sorted({c for c in caps if isinstance(c, str)}),
                "connected": bool(connected),
                "surface_kind": surface_kind,
                "label": (label or prev.get("label") or "")[:80],
                "updated_at": time.time(),
            }
            _write_json_atomic(sensors_path(config_dir), {"version": 1, "devices": devices})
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
    session_id: str
    mode: str = "remote"  # "local_mac" | "remote"
    target_surface: str = "mobile"  # "desktop" | "mobile"
    target_device_id: str | None = None
    target_label: str = ""
    handle: str = ""
    precision: str = "precise"
    origin_kind: str = "mobile"
    created_at: float = 0.0
    created_at_ms: int = 0
    expires_at: float = 0.0
    consent_epoch: int = 0
    turn_key: str = ""
    expires_mono: float = 0.0
    inline_deadline_mono: float | None = None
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
    settled_at: float | None = None
    consent_future: asyncio.Future[Any] = field(init=False)
    fix_future: asyncio.Future[Any] = field(init=False)
    pipeline_task: asyncio.Task[Any] | None = None

    def __post_init__(self) -> None:
        if not self.handle:
            self.handle = secrets.token_hex(12)
        if self.created_at <= 0:
            self.created_at = time.time()
        if self.expires_at <= 0:
            self.expires_at = self.created_at + PENDING_TTL_S
        loop = asyncio.get_running_loop()
        self.consent_future = loop.create_future()
        self.fix_future = loop.create_future()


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
    if not all(math.isfinite(float(v)) for v in (lat, lng, accuracy_m)):
        return False
    if not isinstance(nonce, str) or len(nonce) != 64:
        return False
    try:
        int(nonce, 16)
    except ValueError:
        return False
    if type(recorded_at_ms) is not int or recorded_at_ms <= 0:  # noqa: E721
        return False
    return (
        -90 <= float(lat) <= 90 and -180 <= float(lng) <= 180 and 0 <= float(accuracy_m) <= 100000
    )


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

        self._inflight_by_key: dict[str, _LocationRequest] = {}
        self._requests: dict[str, _LocationRequest] = {}
        self._consumed: OrderedDict[str, float] = OrderedDict()
        self._handles: dict[str, dict[str, Any]] = {}
        self._last_fix: dict[str, Any] | None = None
        self._current_prompt: dict[str, Any] | None = None
        self._local_sensors: dict[str, dict[str, Any]] = {}
        self._tasks: set[asyncio.Task[Any]] = set()
        self._receipt_sig: tuple[int, int, int] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._disposed = False
        self._held_messages: list[Any] = []
        self._turn_text_provider: Callable[[], str] | None = None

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
        """Canonical device ids of paired non-revoked phones + known sensor rows."""
        # Canonical device ids of paired non-revoked phones + known sensor rows.
        # Includes devices whose SSE socket is currently disconnected so a
        # cold-started phone is still targetable instead of failing fast.
        out: list[str] = []
        try:
            store = consent_mod.load_receipts(self.config_dir) or {}
            for dev_id, entry in (store.get("devices") or {}).items():
                if not isinstance(entry, dict) or entry.get("revoked_at") is not None:
                    continue
                dev = str(dev_id or "").strip()
                if (
                    dev
                    and dev != consent_mod.local_host_device_id(self.config_dir)
                    and dev not in out
                ):
                    out.append(dev)
        except Exception:  # noqa: BLE001
            pass
        try:
            for dev_id in read_phone_sensors(self.config_dir):
                dev = str(dev_id or "").strip()
                if (
                    dev
                    and dev != consent_mod.local_host_device_id(self.config_dir)
                    and dev not in out
                ):
                    out.append(dev)
        except Exception:  # noqa: BLE001
            pass
        return out

    def _all_capable_phones(self) -> list[dict[str, Any]]:
        """Connected devices advertising ``location_sensor_v1`` (deduped)."""
        # Connected devices advertising ``location_sensor_v1`` (deduped).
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

    def _network_area_payload(self, label: str = "") -> dict[str, Any]:
        from local_operator.places.present import NETWORK_APPROX_NOTE

        return {
            "kind": "network_area",
            "label": label or "approximate network area",
            "origin_kind": "network_approx",
            "location_origin": "approximate_network",
            "use_network_area": True,
            "precision": "approximate",
            "source": "network_area",
            "accuracy_note": NETWORK_APPROX_NOTE,
        }

    def _unavailable_payload(
        self, status: str = "location_unavailable", **extra: Any
    ) -> dict[str, Any]:
        # ``message`` is human-facing (rendered verbatim on UI cards); ``instruction``
        # is model-only next-step guidance and never rendered on the card.
        msgs = {
            "device_capability_unavailable": (
                "This device can't share its GPS location with Local Operator yet.",
                "Offer to search around a neighborhood, landmark or address, "
                "or mention updating the Local Operator app on that device.",
            ),
            "os_permission_denied": (
                "Location permission is turned off for Local Operator in system settings.",
                "Mention enabling location permission in system settings, or offer "
                "to search around a named neighborhood, city or street address.",
            ),
            "location_unavailable": (
                "A current location fix wasn't available for this request.",
                "Offer to search around a named neighborhood, city or street address "
                "instead, or try location again later.",
            ),
        }
        msg, instr = msgs.get(status, msgs["location_unavailable"])
        payload: dict[str, Any] = {
            "status": status,
            "retryable": status not in ("device_capability_unavailable", "os_permission_denied"),
            "message": msg,
            "instruction": instr,
        }
        payload.update(extra)
        return payload

    def _declined_payload(
        self, cooldown_s: float = 0.0, *, blocked: bool = False
    ) -> dict[str, Any]:
        if blocked:
            msg = "Location access is turned off in Settings → Privacy → Location privacy."
        else:
            msg = "Location sharing was declined for this request."
        return {
            "status": "location_declined",
            "retryable": not blocked,
            "blocked": blocked,
            "cooldown_s": int(max(0.0, cooldown_s)),
            "message": msg,
            "instruction": (
                "Do not call places again for device location in this turn. "
                "Offer to search around a named neighborhood, city or address instead."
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

    def _spawn(self, coro: Any) -> asyncio.Task[Any] | None:
        try:
            task = asyncio.create_task(coro)
        except RuntimeError:
            with contextlib.suppress(Exception):
                coro.close()
            return None
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # -- cross-process epoch / revocation polling ------------------------------

    def _consent_device_key(self, req: _LocationRequest) -> str:
        """Receipt storage key for ``req`` (namespaced per surface, never host fallback)."""
        # Receipt storage key for ``req`` (namespaced per surface, never host fallback).
        # ``req.target_device_id`` stays the raw wire match value (``browserId``
        # for web prompts so UI ``prompt.target_device_id === browserId`` holds,
        # and verified ``install_id`` for phones). Consent receipts for web live
        # under ``"web:" + browserId`` so a browser grant never shares storage
        # with a phone install or this Mac's host receipt.
        if req.target_surface == "web":
            tid_w = str(req.target_device_id or "").strip()
            return f"web:{tid_w}" if tid_w else ""
        if req.mode == "local_mac" or req.target_surface in ("local_mac", "local", "desktop"):
            return consent_mod.local_host_device_id(self.config_dir)
        tid = str(req.target_device_id or "").strip()
        if not tid:
            return ""
        return tid

    def _grant_still_valid(self, req: _LocationRequest) -> bool:
        if consent_mod.read_location_access_setting(self.config_dir) == "deny":
            return False
        dev = self._consent_device_key(req)
        if not dev:
            return False
        return consent_mod.effective_grant(self.config_dir, dev, scope=consent_mod.SCOPE_DEVICE_GPS)

    def _grant_still_valid_for_device(self, device_id: str) -> bool:
        if not device_id or consent_mod.read_location_access_setting(self.config_dir) == "deny":
            return False
        return consent_mod.effective_grant(
            self.config_dir, device_id, scope=consent_mod.SCOPE_DEVICE_GPS
        )

    def _poll_consent_and_gc(self) -> None:
        now = self._now()
        mono = self._mono()
        # Expire handles past TTL (RAM only).
        for h in [
            h for h, row in self._handles.items() if mono >= float(row.get("expires_mono") or 0.0)
        ]:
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
            if fix_dev and not self._grant_still_valid_for_device(fix_dev):
                self._last_fix = None
        for h in list(self._handles):
            row = self._handles[h]
            h_dev = str(row.get("target_device_id") or row.get("device_id") or "")
            if not h_dev or not self._grant_still_valid_for_device(h_dev):
                self._handles.pop(h, None)
        for req in list(self._requests.values()):
            if req.settled:
                continue
            if req.consent_outcome is True and not self._grant_still_valid(req):
                self._last_fix = None
                for h in [
                    h
                    for h, r in self._handles.items()
                    if r.get("target_device_id") == req.target_device_id
                ]:
                    self._handles.pop(h, None)
                self._fail_request_sync(req, "revoked")

    # -- pipeline --------------------------------------------------------------

    def _unsupported_surface_payload(self, *, browser: bool) -> dict[str, Any]:
        if browser:
            msg = (
                "Automatic location isn't available from this remote browser view. "
                "Share a neighborhood, city or street address, or ask from the "
                "desktop or mobile app."
            )
        else:
            msg = (
                "Automatic location isn't available from this remote view. "
                "A neighborhood, city or street address can still be searched, or "
                "ask from the desktop or mobile app."
            )
        return {
            "status": "location_unavailable",
            "reason": "surface_unsupported",
            "retryable": False,
            "message": msg,
            "instruction": (
                "Do not retry device location on this surface. Ask for a neighborhood, "
                "city, or street address and search with that explicit origin."
            ),
        }

    async def _pipeline(self, req: _LocationRequest) -> None:
        try:
            req.state = "awaiting_consent"
            gate: Any = self._approval_gate
            # Receipt key is strictly per-surface: local Mac uses ONLY local host
            # id; remote phone uses ONLY its verified install id (never local host).
            dev_for_check = self._consent_device_key(req)
            if req.mode == "remote" and not dev_for_check:
                req.consent_outcome = False
                if not req.fix_future.done():
                    req.fix_future.set_result(
                        self._unavailable_payload("location_unavailable", reason="no_target_device")
                    )
                self._finish_terminal_sync(req, "unavailable")
                return
            if consent_mod.read_location_access_setting(self.config_dir) == "deny":
                req.consent_outcome = False
                if not req.fix_future.done():
                    req.fix_future.set_result(self._declined_payload(blocked=True))
                self._finish_terminal_sync(req, "denied")
                return
            if consent_mod.effective_grant(
                self.config_dir, dev_for_check, scope=consent_mod.SCOPE_DEVICE_GPS
            ):
                req.consent_outcome = True
            else:
                # Non-interactive with no gate: fail fast rather than park invisibly.
                if not callable(gate):
                    req.consent_outcome = None
                    if not req.fix_future.done():
                        req.fix_future.set_result(
                            self._unavailable_payload(
                                "location_unavailable", reason="no_approval_surface"
                            )
                        )
                    self._finish_terminal_sync(req, "unavailable")
                    return
                suppressed, cd_s = consent_mod.denial_suppression(
                    self.config_dir,
                    dev_for_check,
                    turn_seq=self._turn_seq(),
                    now=self._now(),
                    cooldown_s=self.cooldown_s,
                )
                if suppressed:
                    req.consent_outcome = False
                    if not req.fix_future.done():
                        req.fix_future.set_result(self._declined_payload(cd_s))
                    self._finish_terminal_sync(req, "denied")
                    return
                try:
                    granted = await ask_approval(
                        cast(Any, gate),
                        LOCATION_CONSENT_GATE,
                        consent_mod.LOCATION_CONSENT_NOTICE_V1,
                    )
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
                            surface=req.target_surface
                            or ("desktop" if req.mode == "local_mac" else "mobile"),
                            device_label=req.target_label,
                            consent_ref=req.request_id,
                        )
                        req.consent_outcome = True
                        req.consent_epoch = int(
                            consent_mod.load_receipts(self.config_dir).get("consent_epoch") or 0
                        )
                        self._receipt_sig = consent_mod.receipt_signature(self.config_dir)
                    else:
                        req.consent_outcome = False
                        if not req.cancelled_by_user and req.state != "superseded":
                            consent_mod.record_denial(
                                self.config_dir,
                                dev_for_check,
                                turn_seq=self._turn_seq(),
                                surface=req.target_surface
                                or ("desktop" if req.mode == "local_mac" else "mobile"),
                                device_label=req.target_label,
                            )
                            self._receipt_sig = consent_mod.receipt_signature(self.config_dir)
            if not req.consent_future.done():
                req.consent_future.set_result(req.consent_outcome)

            if req.cancelled_by_user or req.settled or req.state == "superseded":
                return
            if req.consent_outcome is False:
                _sup, cd = consent_mod.denial_suppression(
                    self.config_dir,
                    dev_for_check,
                    turn_seq=self._turn_seq(),
                    now=self._now(),
                    cooldown_s=self.cooldown_s,
                )
                if not req.fix_future.done():
                    req.fix_future.set_result(
                        self._declined_payload(cd if _sup else self.cooldown_s)
                    )
                self._finish_terminal_sync(req, "denied")
                return
            if req.consent_outcome is None:
                if not req.fix_future.done():
                    req.fix_future.set_result(
                        self._unavailable_payload(
                            "location_unavailable", reason="consent_unavailable"
                        )
                    )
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
                    if code in ("os_denied", "denied", "restricted"):
                        status = "os_permission_denied"
                        term = "os_denied"
                    elif code in ("helper_unavailable", "unsupported_platform"):
                        status = "device_capability_unavailable"
                        term = "unavailable"
                    else:
                        status = "location_unavailable"
                        term = "unavailable"
                    if not req.fix_future.done():
                        req.fix_future.set_result(self._unavailable_payload(status, os_error=code))
                    self._finish_terminal_sync(req, term)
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
                # Remote mobile target: ONLY NOW publish location_prompt!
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
                    # M8(a): re-check AFTER sleep and AFTER gc before touching state,
                    # so a settled completed/expired request never flips to capturing.
                    if req.cancelled_by_user or req.settled or req.fix_future.done():
                        return
                    self._poll_consent_and_gc()
                    if req.cancelled_by_user or req.settled or req.fix_future.done():
                        return
                    req.state = "capturing"
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            if not req.settled:
                if not req.fix_future.done():
                    req.fix_future.set_result(self._unavailable_payload("location_unavailable"))
                self._finish_terminal_sync(req, "unavailable")

    def _finish_terminal_sync(self, req: _LocationRequest, state: str) -> None:
        if req.settled:
            self._clear_prompt_for(req)
            return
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
        if req.settled:
            self._clear_prompt_for(req)
            return
        req.cancelled_by_user = (
            True if reason in ("superseded", "cancelled") else req.cancelled_by_user
        )
        if not req.fix_future.done():
            if reason == "revoked":
                req.fix_future.set_result(
                    self._unavailable_payload("location_unavailable", reason="revoked")
                )
            elif reason in ("superseded", "cancelled"):
                req.fix_future.set_result(
                    {
                        "status": "cancelled",
                        "cancelled": True,
                        "retryable": False,
                        "message": "The location request was cancelled.",
                        "instruction": (
                            "Continue with the user's newest instruction; do not retry "
                            "device location unless the user asks for it again."
                        ),
                    }
                )
            else:
                req.fix_future.set_result(
                    self._unavailable_payload("location_unavailable", reason=reason)
                )
        self._finish_terminal_sync(req, reason)
        self._record_cleanup(req, event=reason)
        if req.pipeline_task is not None and not req.pipeline_task.done():
            req.pipeline_task.cancel()

    def _expire_request(self, req: _LocationRequest) -> None:
        if req.settled:
            return
        expired_payload = {
            "status": "location_expired",
            "retryable": True,
            "message": "The location request expired after 15 minutes without a location fix.",
            "instruction": (
                "Offer to try location again or search around a named neighborhood "
                "or street address."
            ),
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
        # Append a coord-free audit row to location/<session_id>.jsonl (no GPS).
        try:
            ldir = location_dir(self.config_dir)
            ldir.mkdir(parents=True, exist_ok=True)
            _set_path_mode(ldir, 0o700)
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
            with contextlib.suppress(OSError):
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            _set_path_mode(path, 0o600)
        except Exception:  # noqa: BLE001
            pass

    def _spawn_cb(self, cb: Callable[..., Any], arg: Any) -> asyncio.Task[Any] | None:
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
        """Resolve current device/network location or return a model-safe status dict.

        Returns EITHER a fix dict containing ``lat``/``lng`` (RAM-only — caller
        must never serialize it to model text) OR a model-safe status dict.
        """
        del precision
        if self._disposed:
            return {
                "status": "location_unavailable",
                "message": "Location services are shutting down.",
                "instruction": "Continue without device location for now.",
            }
        self._poll_consent_and_gc()
        if isinstance(origin, dict) and origin.get("kind"):
            orig = dict(origin)
        elif callable(self._origin_provider):
            try:
                prov_out = self._origin_provider()
            except Exception:  # noqa: BLE001 — origin hint must never crash capture
                prov_out = None
            orig = dict(prov_out) if isinstance(prov_out, dict) else {}
            if isinstance(origin, dict):
                for ok_key in ("device_id", "label"):
                    if origin.get(ok_key) and not orig.get(ok_key):
                        orig[ok_key] = origin[ok_key]
        else:
            orig = dict(origin) if isinstance(origin, dict) else {}
        kind = str(orig.get("kind") or "").strip().lower()

        # Capture surfaces in Phase 1 are local_mac (desktop/tui/cli) and mobile
        # ONLY. Web/browser and remote/unknown views fail closed immediately: 0
        # gate calls, 0 published prompts, 0 receipts written.
        if kind in ("mobile_web", "mobile-web"):
            return self._unsupported_surface_payload(browser=True)
        if kind in ("web", "browser"):
            b_id = str(orig.get("device_id") or "").strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", b_id):
                # X-2: never emit an untargeted catch-all web prompt (0 gate calls,
                # 0 published prompts). Ask for a named area or browser session.
                return {
                    "status": "location_unavailable",
                    "reason": "no_browser_target",
                    "retryable": False,
                    "message": ("Browser location isn't linked to a specific browser session."),
                    "instruction": (
                        "Offer to search around a named neighborhood, city or street "
                        "address instead."
                    ),
                }
        if kind in ("remote_unknown", "remote", "unknown", "mesh", "peer"):
            return self._unsupported_surface_payload(browser=False)

        is_web = kind in ("web", "browser")
        is_mobile = kind in ("mobile", "phone", "ios", "android")
        target_surface = "web" if is_web else ("mobile" if is_mobile else "desktop")
        mode = "remote" if (is_mobile or is_web) else "local_mac"
        label = (
            str(orig.get("label") or "your phone")
            if is_mobile
            else (
                str(orig.get("label") or "this browser")
                if is_web
                else str(orig.get("label") or "this Mac")
            )
        )

        if is_mobile:
            target_dev = str(orig.get("device_id") or "").strip()
            if not target_dev:
                # No verified device_id on origin: target a phone ONLY when exactly
                # ONE live known mobile target exists — NEVER phones[0] when several
                # exist (never prompt the wrong phone).
                candidates: list[str] = []
                for row in self._all_capable_phones():
                    dev = str(row.get("device_id") or "").strip()
                    if dev and dev not in candidates:
                        candidates.append(dev)
                for dev in self._known_mobile_device_ids():
                    if dev and dev not in candidates:
                        candidates.append(dev)
                if len(candidates) != 1:
                    return {
                        "status": "location_unavailable",
                        "reason": "ambiguous_phone_target",
                        "retryable": True,
                        "message": (
                            "A single phone couldn't be identified to request location from."
                            if candidates
                            else "No connected phone is available to share location."
                        ),
                        "instruction": (
                            "Offer to search around a named neighborhood, city or street "
                            "address instead (or ask the user to send the request from "
                            "their phone app)."
                        ),
                    }
                target_dev = candidates[0]
            target_label = label or "your phone"
        elif is_web:
            target_dev = str(orig.get("device_id") or "").strip()
            target_label = label or "this browser"
        else:
            # local_mac always binds to THIS Mac's host receipt device id.
            target_dev = consent_mod.local_host_device_id(self.config_dir)
            target_label = label or "this Mac"

        if scope == consent_mod.SCOPE_NETWORK_APPROX:
            if self._network_approx_allowed(target_dev):
                return self._network_area_payload(label=target_label)
            return {
                "status": "network_area_unavailable",
                "retryable": False,
                "message": (
                    "Approximate network area isn't enabled for this device in "
                    "Location privacy settings."
                ),
                "instruction": (
                    "Offer to search around a neighborhood, city or street address, "
                    "or explain that approximate network area can be enabled in "
                    "Settings → Privacy → Location privacy."
                ),
            }

        # Scope is device_gps. For local_mac capture GPS on this Mac (Layer-1 gate
        # still enforced inside _pipeline). For mobile capture on target phone.
        inline_timeout = (
            self.inline_consent_timeout_s
            if self.inline_consent_timeout_s is not None
            else CONSENT_INLINE_TIMEOUT_S
        )
        cap_inline_timeout = (
            self.inline_capture_timeout_s
            if self.inline_capture_timeout_s is not None
            else CAPTURE_INLINE_TIMEOUT_S
        )

        req, coalesced = self._get_or_create_request(
            mode=mode,
            target_surface=target_surface,
            target_device_id=target_dev or None,
            target_label=target_label,
        )
        if req is None:
            return self._unavailable_payload("location_unavailable")

        # Mark the originating turn so an explicit user response cancels the
        # request; distinct concurrent turns may coalesce onto this request.
        self._last_turn_key = self._turn_key()

        req.inline_waiters += 1
        outcome: dict[str, Any] | None = None
        try:
            outcome = await self._wait_inline(
                req,
                signal=signal,
                on_update=on_update,
                label=target_label,
                consent_timeout_s=inline_timeout,
                capture_timeout_s=cap_inline_timeout,
            )
        finally:
            req.inline_waiters = max(0, req.inline_waiters - 1)
            if req.inline_waiters == 0 and not req.inline_delivered and req.state == "completed":
                self._maybe_deliver_wake(req, req.handle)

        if outcome is not None and outcome.get("lat") is not None:
            # Inline consumer takes ownership; suppress late wake.
            req.inline_delivered = True
            handle = str(outcome.get("handle") or self._ensure_handle_for_req(req, outcome))
            age_s = max(0.0, self._now() - float(outcome.get("ts") or self._now()))
            status_hint = str(outcome.get("source") or "gps")
            return {
                "status": "location_ready",
                "handle": f"handle:{handle}",
                "origin_kind": "device_gps",
                "location_origin": "device_gps",
                "use_handle": True,
                "handle_age_s": round(age_s, 1),
                "accuracy_note": "Precise device GPS location (handle resolves on server).",
                "source_hint": status_hint,
            }

        # network_approx fallback is allowed ONLY on capability-unavailable
        # (never on explicit user denial, OS permission denial, or plain timeout)
        # and ONLY when network_approx scope is granted for the target AND
        # privacy.location_ip_fallback is true.
        if (
            isinstance(outcome, dict)
            and (
                outcome.get("status") == "device_capability_unavailable"
                or outcome.get("reason") == "unsupported_capability"
            )
            and self._network_approx_allowed(target_dev)
        ):
            return self._network_area_payload(label=target_label)

        if isinstance(outcome, dict):
            clean = {k: v for k, v in outcome.items() if k not in ("lat", "lng")}
            return clean
        # Inline budget elapsed while prompt still open -> handle-free pending.
        return self._pending_payload(req)

    def _get_or_create_request(
        self,
        *,
        mode: str,
        target_surface: str,
        target_device_id: str | None,
        target_label: str,
    ) -> tuple[_LocationRequest | None, bool]:
        self._poll_consent_and_gc()
        key = f"{target_surface}:{target_device_id or ''}"
        existing = self._inflight_by_key.get(key)
        if existing is not None and not existing.settled:
            if self._turn_key() and existing.turn_key != self._turn_key():
                # A DIFFERENT human turn asked while one is in flight: supersede
                # the old prompt so it never rewrites a newer turn's answer.
                self._supersede_request(existing, reason="superseded")
            else:
                # Same turn (or parallel fan-out in one turn) coalesces onto
                # the existing inflight request instead of minting a duplicate.
                self._promote_request(existing)
                return existing, True

        # Pending unseen handle from the previous turn is superseded (never
        # consumed, still dropped so a late result cannot rewrite a new turn).
        for other in list(self._requests.values()):
            if not other.settled and other.target_surface == target_surface:
                self._supersede_request(other, reason="superseded")

        now = self._now()
        req = _LocationRequest(
            request_id=f"lr_{uuid.uuid4().hex[:20]}",
            nonce=secrets.token_hex(32),
            session_id=self.session_id,
            mode=mode,
            target_surface=target_surface,
            target_device_id=target_device_id,
            target_label=target_label,
            turn_key=self._turn_key(),
            created_at_ms=int(now * 1000),
            expires_at=now + PENDING_TTL_S,
            expires_mono=self._mono() + PENDING_TTL_S,
            inline_deadline_mono=self._mono()
            + (
                self.inline_consent_timeout_s
                if self.inline_consent_timeout_s is not None
                else CONSENT_INLINE_TIMEOUT_S
            ),
        )
        self._requests[req.request_id] = req
        self._inflight_by_key[key] = req
        task = self._spawn(self._pipeline(req))
        req.pipeline_task = task
        return req, False

    def _turn_key(self) -> str:
        seq = self._turn_seq()
        if seq is not None:
            return f"seq:{seq}"
        # Fallback: last human prompt text hash — avoids superseding a parallel
        # fan-out inside the same model turn.
        try:
            txt = str(self._turn_text_provider() or "") if self._turn_text_provider else ""
        except Exception:  # noqa: BLE001
            txt = ""
        import hashlib

        return f"txt:{hashlib.sha256(txt.encode('utf-8')).hexdigest()[:16]}"

    def _promote_request(self, req: _LocationRequest) -> None:
        """Upgrade a pending external request into the current turn's inline capture."""
        # Upgrade a pending external request into the current turn's inline capture.
        if req.inline_deadline_mono is None or self._mono() >= req.inline_deadline_mono:
            req.inline_deadline_mono = self._mono() + (
                self.inline_consent_timeout_s
                if self.inline_consent_timeout_s is not None
                else CONSENT_INLINE_TIMEOUT_S
            )
        req.turn_key = self._turn_key()

    async def _wait_inline(
        self,
        req: _LocationRequest,
        *,
        signal: Any = None,
        on_update: Callable[..., Any] | None = None,
        label: str = "",
        consent_timeout_s: float = CONSENT_INLINE_TIMEOUT_S,
        capture_timeout_s: float = CAPTURE_INLINE_TIMEOUT_S,
    ) -> dict[str, Any] | None:
        """Bounded inline wait with separate consent and capture budgets."""
        # Bounded inline wait with separate consent and capture budgets.
        # Emits immediately on phase transitions (``waiting_consent`` ->
        # ``capturing_gps``) and at most every ``PROGRESS_SLICE_S`` (5s, 0.2 Hz
        # << 0.25 Hz limit) steady-state. Never writes coordinates to progress.
        last_phase = ""
        last_emit = -1e9
        t0 = self._mono()
        capture_start: float | None = None

        def progress(phase: str) -> None:
            nonlocal last_phase, last_emit
            now_m = self._mono()
            changed = phase != last_phase
            if not changed and (now_m - last_emit) < PROGRESS_SLICE_S:
                return
            last_phase = phase
            last_emit = now_m
            if on_update is None:
                return
            text = location_progress_message(phase, label)
            lp_row = {
                "phase": phase,
                "request_id": req.request_id,
                "target_label": label,
                "elapsed_s": round(max(0.0, now_m - t0), 1),
                "coalesced": True,
            }
            update_payload = {
                "content": [{"type": "text", "text": text}],
                "details": {
                    "state": "pending",
                    "status": "location_pending",
                    "phase": phase,
                    "target_label": label,
                    "request_id": req.request_id,
                    "coalesced": True,
                    "expires_at_ms": int(req.expires_at * 1000),
                    "location_progress": lp_row,
                    "progress": lp_row,
                },
            }
            try:
                res = on_update(update_payload)
                if inspect.isawaitable(res):
                    # Tool on_update may be sync or async; schedule if coroutine.
                    self._spawn(res)  # type: ignore[arg-type]
            except Exception:  # noqa: BLE001
                pass

        # Emit initial phase immediately so tool cards never sit blank.
        progress("waiting_consent" if not req.consent_future.done() else "capturing_gps")
        if req.consent_future.done():
            capture_start = t0

        slice_s = max(0.02, min(self.poll_interval_s, 0.25))
        while True:
            if signal is not None and getattr(signal, "aborted", False):
                self._supersede_request(req, reason="cancelled")
                return {
                    "status": "cancelled",
                    "cancelled": True,
                    "message": "The location request was cancelled.",
                    "instruction": "Continue with the user's newest message.",
                }
            if req.fix_future.done():
                req.inline_delivered = True
                try:
                    val = req.fix_future.result()
                except Exception:  # noqa: BLE001
                    val = self._unavailable_payload("location_unavailable")
                return val if isinstance(val, dict) else None

            self._poll_consent_and_gc()
            now_m = self._mono()
            # Post-poll re-check: poll may have resolved or failed the request
            # synchronously (revocation / grant / expiry) — never clobber it.
            if req.settled or req.fix_future.done():
                continue

            if req.consent_future.done():
                if capture_start is None:
                    capture_start = now_m
                    progress("capturing_gps")
                    if req.fix_future.done() or req.settled:
                        continue
            else:
                progress("waiting_consent")

            if req.consent_future.done() and capture_start is not None:
                if (now_m - capture_start) >= capture_timeout_s:
                    # Capture budget elapsed — leave prompt open up to TTL for
                    # external resolution / wake, return handle-free pending.
                    return None
            else:
                if (now_m - t0) >= consent_timeout_s:
                    return None

            # Sleep in short slices so cancellation, revocation and phase flips
            # are observed promptly (never a 5s uninterruptible sleep).
            try:
                await asyncio.wait_for(asyncio.shield(req.fix_future), timeout=slice_s)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass

    def _pending_payload(self, req: _LocationRequest) -> dict[str, Any]:
        state = "consent_pending" if req.state == "awaiting_consent" else "capture_pending"
        return {
            "status": "location_pending",
            "state": "pending",
            "progress_state": state,
            "retryable": False,
            "request_id": req.request_id,
            "expires_at_ms": int(req.expires_at * 1000),
            "target_label": req.target_label,
            "message": (
                f"Waiting for location approval on {req.target_label}. "
                "Sharing can still be completed, or a neighborhood or address "
                "works immediately."
            ),
            "instruction": ("Location pending; auto-continues on approval. Do not poll."),
        }

    # -- fixes, cancel, disconnect, prompt completion ---------------------------

    def submit_fix(
        self,
        request_id: str,
        *,
        nonce: str,
        lat: Any,
        lng: Any,
        accuracy_m: Any,
        recorded_at_ms: Any,
        source: str = "ios_corelocation",
        os_reduced_accuracy: bool = False,
        auth_device_id: str | None = None,
        cert_device_id: str | None = None,
        sig_verified: bool = False,
        transport_verified: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Submit a GPS fix for a prompt. Raises ``LocationSubmitError`` on refusal.

        Target binding is STRICT: the prompt's non-empty ``target_device_id``
        must match a cryptographically/transport-verified caller device id:
        ``auth_device_id`` counts ONLY when ``transport_verified=True`` (set by
        server code after verifying daemon transport / local operator authority
        or an authenticated HTTP device-key header — NEVER from caller JSON),
        or ``cert_device_id`` from a verified hardware-key signature when
        ``sig_verified=True``. A bare ``auth_device_id`` with default
        ``transport_verified=False`` is rejected with 403 ``target_mismatch``.
        Caller-supplied ``local_device_id`` / unverified ``relay_auth_device_id``
        are NEVER accepted here. There is no ``local_authority`` bypass.
        """
        req = self._requests.get(str(request_id or ""))
        if req is None:
            raise LocationSubmitError("unknown_or_closed_request", 404)
        if req.settled or req.request_id in self._consumed:
            raise LocationSubmitError("unknown_or_closed_request", 409, "already_settled")
        if session_id is not None and str(session_id) and req.session_id != str(session_id):
            raise LocationSubmitError("session_mismatch", 400)
        now_ms = int(self._now() * 1000)
        if self._now() >= req.expires_at:
            self._expire_request(req)
            raise LocationSubmitError("stale_fix", 409)

        # 1. Target identity FIRST (non-destructive on mismatch so a wrong device
        #    can never grief the real target's open prompt).
        verified_ids: set[str] = set()
        if transport_verified and isinstance(auth_device_id, str) and auth_device_id.strip():
            verified_ids.add(auth_device_id.strip())
        if sig_verified and isinstance(cert_device_id, str) and cert_device_id.strip():
            verified_ids.add(cert_device_id.strip())
        target = str(req.target_device_id or "").strip()
        if not target or not verified_ids or target not in verified_ids:
            raise LocationSubmitError("target_mismatch", 403)

        # 2. From here caller IS the verified target device.
        if consent_mod.read_location_access_setting(self.config_dir) == "deny":
            self._fail_request_sync(req, "revoked")
            raise LocationSubmitError("consent_revoked", 403)
        if not self._grant_still_valid(req):
            self._fail_request_sync(req, "revoked")
            raise LocationSubmitError("consent_revoked", 403)
        if not isinstance(nonce, str) or not hmac.compare_digest(nonce, req.nonce):
            # Verified target cannot succeed with a stale/wrong nonce -> settle
            # cleanly so a late follow-up never hangs until expires_at.
            self._fail_request_sync(req, "nonce_mismatch")
            raise LocationSubmitError("nonce_mismatch", 403)
        if not valid_location_digest_inputs(
            lat=lat,
            lng=lng,
            accuracy_m=accuracy_m,
            nonce=nonce,
            recorded_at_ms=recorded_at_ms,
        ):
            self._fail_request_sync(req, "invalid_fix")
            raise LocationSubmitError("invalid_fix", 422)
        rm = int(recorded_at_ms)
        if rm < req.created_at_ms or rm < now_ms - 120_000 or rm > now_ms + 30_000:
            # Do NOT settle on stale_fix: mobile performs at most ONE fresh
            # recapture + POST retry on stale_fix while the prompt is still open.
            raise LocationSubmitError("stale_fix", 409)

        allowed_sources = {
            "browser_geolocation",
            "ios_corelocation",
            "android_fused",
            "macos_corelocation",
            "desktop_corelocation",
            "web_geolocation",
            "swift_helper",
            "corelocation",
        }
        fix = {
            "lat": float(lat),
            "lng": float(lng),
            "accuracy_m": float(accuracy_m),
            "ts": rm / 1000.0,
            "source": source if source in allowed_sources else "ios_corelocation",
            "os_reduced_accuracy": bool(os_reduced_accuracy),
            "device_id": target,
        }
        if not self._store_fix_sync(req, fix):
            raise LocationSubmitError("unknown_or_closed_request", 409, "already_settled")
        return {"ok": True, "status": "accepted", "request_id": req.request_id}

    def _ensure_handle_for_req(self, req: _LocationRequest, fix: dict[str, Any]) -> str:
        hid = req.handle
        dev = str(req.target_device_id or "")
        row = dict(fix)
        row["handle"] = hid
        row["target_device_id"] = dev
        row["device_id"] = dev
        # Consent key (namespaced web:<id> vs install_id) governs handle validity
        # so revoking a web/phone receipt invalidates its handles immediately.
        row["consent_device_id"] = self._consent_device_key(req)
        row["target_surface"] = req.target_surface
        row["target_label"] = req.target_label
        row["expires_mono"] = self._mono() + self.handle_ttl_s
        self._handles[hid] = row
        lf = dict(row)
        lf["expires_mono"] = self._mono() + self.ram_fix_ttl_s
        self._last_fix = lf
        return hid

    def _store_fix_sync(self, req: _LocationRequest, fix: dict[str, Any]) -> bool:
        # NEVER overwrite an already-settled request (no resurrection after expiry/cancel).
        if req.settled or req.fix_future.done():
            return False
        now_mono = self._mono()
        clean_fix = {
            "lat": float(fix["lat"]),
            "lng": float(fix["lng"]),
            "accuracy_m": float(fix.get("accuracy_m") or 0.0),
            "recorded_at_ms": int(fix.get("recorded_at_ms") or int(self._now() * 1000)),
            "source": str(fix.get("source") or "ios_corelocation"),
            "ts": self._now(),
        }
        self._ensure_handle_for_req(req, clean_fix)
        req.state = "completed"
        req.settled = True
        req.settled_at = self._now()
        req.source = clean_fix["source"]
        self._consumed[req.request_id] = req.settled_at
        inline_outcome = dict(clean_fix, handle=req.handle)
        if not req.fix_future.done():
            req.fix_future.set_result(inline_outcome)
        self._inflight_pop(req)
        self._clear_prompt_for(req)
        if req.pipeline_task is not None and not req.pipeline_task.done():
            req.pipeline_task.cancel()
        # Late arrival after inline waiter timed out (no one waiting on fix_future):
        # deliver exactly one handle-only wake if receipt is still valid.
        del now_mono
        if req.inline_waiters == 0 and not req.inline_delivered:
            self._maybe_deliver_wake(req, req.handle)
        return True

    def cancel_request(
        self,
        request_id: str,
        reason: str = "cancelled",
        by_device_id: str | None = None,
        *,
        by_transport_verified: bool = False,
        by_local_operator: bool = False,
    ) -> dict[str, Any]:
        """Idempotent cancel. Cancelling a prompt NEVER writes sticky denial.

        Caller authority is explicit and fail-closed:
        - ``by_device_id`` counts as a phone ``install_id`` ONLY when
          ``by_transport_verified=True`` (server-verified daemon/HTTP transport);
          only prompts targeted to THAT phone may be cancelled (a sibling phone
          gets non-destructive ``ignored``).
        - ``by_local_operator=True`` (validated local spawn-capability proof or
          local desktop HTTP authority) cancels as the local desktop user.
        - Any call with neither verified source is ignored non-destructively and
          NEVER records denial suppression or settles the prompt.
        """
        req = self._requests.get(str(request_id or ""))
        clean_reason = str(reason or "cancelled").strip() or "cancelled"
        if clean_reason not in VALID_CANCEL_REASONS:
            clean_reason = "cancelled"
        if req is None:
            return {"ok": True, "status": "ignored", "reason": "unknown_or_closed_request"}
        if req.settled:
            return {"ok": True, "status": "ignored", "state": req.state}

        verified_dev = (
            by_device_id.strip()
            if (by_transport_verified and isinstance(by_device_id, str) and by_device_id.strip())
            else None
        )
        if verified_dev is not None:
            tid = str(req.target_device_id or "").strip()
            if tid != verified_dev:
                return {"ok": True, "status": "ignored", "reason": "not_target_device"}
        elif not by_local_operator:
            return {"ok": True, "status": "ignored", "reason": "unverified_caller"}

        if clean_reason in ("declined", "user_declined"):
            # Explicit user refusal on the phone: record non-sticky per-turn +
            # 5-min same-device denial suppression, then resolve decline.
            dev = str(req.target_device_id or "")
            if dev:
                consent_mod.record_denial(
                    self.config_dir,
                    dev,
                    turn_seq=self._turn_seq(),
                    surface=req.target_surface,
                    device_label=req.target_label,
                )
            self._receipt_sig = consent_mod.receipt_signature(self.config_dir)
            req.consent_outcome = False
            if not req.consent_future.done():
                req.consent_future.set_result(False)
            if not req.fix_future.done():
                req.fix_future.set_result(self._declined_payload(0.0))
            self._finish_terminal_sync(req, "denied")
            self._record_cleanup(req, event="denied")
            if req.pipeline_task is not None and not req.pipeline_task.done():
                req.pipeline_task.cancel()
            return {"ok": True, "status": "cancelled", "reason": clean_reason}

        if clean_reason in ("os_denied", "unsupported_capability", "device_capability_unavailable"):
            status = (
                "os_permission_denied"
                if clean_reason == "os_denied"
                else "device_capability_unavailable"
            )
            req.consent_outcome = True
            if not req.consent_future.done():
                req.consent_future.set_result(True)
            if not req.fix_future.done():
                req.fix_future.set_result(self._unavailable_payload(status))
            self._finish_terminal_sync(
                req, "os_denied" if status == "os_permission_denied" else "unavailable"
            )
            self._record_cleanup(req, event=status)
            if req.pipeline_task is not None and not req.pipeline_task.done():
                req.pipeline_task.cancel()
            return {"ok": True, "status": "cancelled", "reason": clean_reason}

        # Neutral cancel (``cancelled``, ``fix_failed``, ``user_cancelled``) —
        # NEVER writes sticky denial so the user can be asked again next time.
        req.consent_outcome = False if not req.consent_future.done() else req.consent_outcome
        if not req.consent_future.done():
            req.consent_future.set_result(False)
        if not req.fix_future.done():
            req.fix_future.set_result(
                {
                    "status": "cancelled",
                    "cancelled": True,
                    "retryable": True,
                    "message": "The location request was cancelled.",
                    "instruction": (
                        "Offer to try again or search around a named neighborhood "
                        "or address; cancellation is not a permanent refusal."
                    ),
                }
            )
        self._finish_terminal_sync(req, "cancelled")
        self._record_cleanup(req, event="cancelled")
        if req.pipeline_task is not None and not req.pipeline_task.done():
            req.pipeline_task.cancel()
        return {"ok": True, "status": "cancelled", "reason": clean_reason}

    def on_connection_lost(self, target_device_id: str | None = None) -> int:
        count = 0
        dev_filter = str(target_device_id or "")
        for req in list(self._requests.values()):
            if req.settled:
                continue
            if dev_filter and req.target_device_id != dev_filter:
                continue
            # Only fail remote prompts whose target device went away.
            if req.mode != "remote":
                continue
            self.cancel_request(req.request_id, "cancelled")
            count += 1
        return count

    def on_prompt_completed(self, prompt: dict[str, Any] | None) -> None:
        if prompt is None:
            return
        rid = str(prompt.get("request_id") or "")
        req = self._requests.get(rid)
        if req is not None and not req.settled:
            # Prompt ignored/expired by publisher -> notify model once on next
            # turn via coord-free cleanup custom message.
            req.consent_outcome = False
            if not req.consent_future.done():
                req.consent_future.set_result(False)
            if not req.fix_future.done():
                req.fix_future.set_result(
                    self._unavailable_payload("location_unavailable", reason="prompt_closed")
                )
            self._finish_terminal_sync(req, "expired")

    def _cleanup_custom_message(self, req: _LocationRequest, event: str) -> Any:
        from local_operator.harness.types import CustomMessage

        text = (
            f"[location_response] The earlier location request ({event}) has closed. "
            "Do not wait for it."
        )
        return CustomMessage(
            custom_type=LOCATION_RESPONSE_MESSAGE_TYPE,
            details={
                "text": text,
                "status": event,
                "request_id": req.request_id,
                "handle": req.handle,
                "outcome_id": req.handle,
                "event": event,
            },
        )

    def _maybe_deliver_wake(self, req: _LocationRequest, handle: str | None = None) -> None:
        """Deliver a late fix into the session once when inline delivery missed it."""
        # Deliver a late fix into the session once when inline delivery missed it.
        # Works for targeted web, mobile (``remote``) and desktop captures so a
        # user who approves just after the inline budget still gets automatic
        # continuation without sending another message. Never delivers twice,
        # never while an inline waiter holds it, never after user Stop/cancel.
        if (
            req.wake_delivered
            or req.inline_delivered
            or req.inline_waiters > 0
            or req.cancelled_by_user
            or self._disposed
            or not req.settled
            or req.state != "completed"
        ):
            return
        hid_clean = str(handle or req.handle or "").removeprefix("handle:").strip()
        cd_key = self._consent_device_key(req)
        grant_ok = req.consent_outcome is True or (
            bool(cd_key)
            and consent_mod.effective_grant(
                self.config_dir, cd_key, scope=consent_mod.SCOPE_DEVICE_GPS
            )
        )
        if (
            not hid_clean
            or consent_mod.read_location_access_setting(self.config_dir) == "deny"
            or not grant_ok
        ):
            return
        req.wake_delivered = True
        text = (
            f"[location_response] Location ready — handle=handle:{hid_clean}. "
            + f'Call places now with near="handle:{hid_clean}" (or origin for routes) '
            + "to finish the user's earlier request. Do not ask for the address again."
        )
        from local_operator.harness.types import CustomMessage

        msg = CustomMessage(
            custom_type=LOCATION_RESPONSE_MESSAGE_TYPE,
            details={
                "text": text,
                "handle": hid_clean,
                "outcome_id": req.request_id,
                "status": "ready",
                "request_id": req.request_id,
                "source": str(req.source or ""),
            },
        )
        if self._deliver_callback is not None:
            self._spawn_cb(self._deliver_callback, [msg])
            return
        self._held_messages.append(msg)

    def _supersede_request(self, req: _LocationRequest, reason: str = "superseded") -> None:
        if req.settled:
            return
        req.cancelled_by_user = True
        if not req.consent_future.done():
            req.consent_future.set_result(False)
        if not req.fix_future.done():
            req.fix_future.set_result(
                {
                    "status": "cancelled",
                    "cancelled": True,
                    "retryable": False,
                    "message": "The location request was superseded by a newer request.",
                    "instruction": (
                        "Continue with the user's newest message; do not retry "
                        "device location unless they ask for it again."
                    ),
                }
            )
        self._finish_terminal_sync(req, "superseded")
        self._record_cleanup(req, event="superseded")
        # User Stop / supersede: journal cleanup WITHOUT model wake.
        msg = self._cleanup_custom_message(req, "superseded")
        if self._hold_callback is not None:
            self._spawn_cb(self._hold_callback, [msg])
        if req.pipeline_task is not None and not req.pipeline_task.done():
            req.pipeline_task.cancel()
        self._send_cancel_best_effort(req, "cancelled")
        del reason

    def _send_cancel_best_effort(self, req: _LocationRequest, reason: str) -> None:
        if self._target_device_sender is not None:
            self._spawn_cb(
                self._target_device_sender,
                {
                    "op": "location_cancel",
                    "request_id": req.request_id,
                    "reason": reason,
                },
            )

    def supersede(self, reason: str = "new_user_turn") -> int:
        del reason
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
        self._poll_consent_and_gc()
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
            self._handles.pop(clean, None)
            return None
        h_dev = str(
            row.get("consent_device_id")
            or row.get("target_device_id")
            or row.get("device_id")
            or ""
        )
        if not h_dev or not self._grant_still_valid_for_device(h_dev):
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


def location_progress_message(phase: str, target_label: str | None = None) -> str:
    """Short human progress line for ``on_update`` content (<=60 chars, no coords)."""
    label = (target_label or "your device").strip() or "your device"
    if phase == "waiting_consent":
        return "Waiting for location approval…"
    if phase == "awaiting_os_permission":
        return "Waiting for OS location permission…"
    if phase == "querying_places":
        return "Searching places…"
    if phase == "capturing_gps":
        text = f"Locating {label}…"
        return text if len(text) <= 60 else "Locating your device…"
    return "Working on location…"
