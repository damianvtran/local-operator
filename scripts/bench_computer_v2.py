#!/usr/bin/env python3
"""Computer v2 end-to-end benchmark harness (design §4.13).

Boots an isolated config root + a fake ``proto: 1`` companion (deterministic
fixtures), runs the scenarios from ``local_operator.computer_use.bench_scenarios``
through the real ``computer`` tool, reflex model call and desktop-voice ingress,
and writes a JSON receipt plus a Markdown summary.

Every receipt is honest about what ran: a scenario that needs a real companion
or a product feature that does not exist yet is reported ``skipped`` with the
missing capability named. A skipped explicit ``--scenario`` or ``--smoke`` case
also fails the command. Only the mixed full inventory expects unavailable hosts.

Tiers
-----
* ``--smoke`` — CI-friendly subset (fake companion + fake model, ~seconds).
* default     — every scenario; real-host-only ones are skipped on the fake
  driver and are meant for the release-QA run against a live companion.

Receipts
--------
``--receipts-dir`` (default: ``~/.local-operator/bench/receipts``, the user's
real config root captured before HOME is redirected into the scratch workdir —
the scratch root is deleted at the end of the run) stores
``receipt-<UTC stamp>.json`` / ``.md`` and refreshes ``latest.json`` / ``.md``.
``--baseline FILE --compare`` diffs the new receipt against a stored one and
exits non-zero when a previously passing scenario no longer passes.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import inspect
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, AsyncIterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from local_operator.computer_use.bench_scenarios import (  # noqa: E402
    APP_MAIL,
    APP_NOTES,
    APP_SHEET,
    APP_TABS,
    CAP_COVERED_WINDOW,
    CAP_FAKE_COMPANION,
    CAP_HUMAN_INTERFERENCE,
    CAP_HUNG_APP,
    CAP_MISSING_PERMISSION,
    CAP_PROVIDER_FAILOVER,
    CAP_SHEET_WINDOW,
    CAP_USER_POINTER,
    CAP_VOICE_INGRESS,
    STAGE_TRANSCRIPT_TO_FIRST_FEEDBACK,
    FailoverOutcome,
    ModelCallMeter,
    ReflexOutcome,
    StageMeter,
    ToolCallOutcome,
    VoiceTurnOutcome,
    build_receipt,
    compare_receipts,
    render_markdown,
    run_scenarios,
    select_scenarios,
    stage_for_tool_call,
)

APP_COVERED = "com.example.Covered"
APP_HUNG = "com.example.Hung"

_CURSOR_SCOPE_HEADER = "X-Lop-Cursor-Scope"


def _tiny_png_b64(
    width: int = 800,
    height: int = 500,
    color: tuple[int, int, int] = (24, 120, 210),
) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


#: Chrome-like tab bar served for ``APP_TABS``: four 115x41 AXRadioButton tabs
#: along the top of an 800x500 window, spaced 97 pt apart so neighbours share
#: the same 18 pt overlap strip real Chrome tabs expose (a later tab paints on
#: top of its left neighbour's right edge).
_TAB_FIXTURE: tuple[tuple[str, str, int], ...] = (
    ("e3", "YouTube", 114),
    ("e4", "Minerva | Account", 211),
    ("e5", "Portfolio overview \u00b7 Helix", 308),
    ("e6", "Costs \u00b7 Helix", 405),
)
_TAB_TOP = 33
_TAB_WIDTH = 115
_TAB_HEIGHT = 41
_TAB_COLORS: dict[str, tuple[int, int, int]] = {
    "e3": (24, 120, 210),
    "e4": (210, 120, 24),
    "e5": (24, 170, 90),
    "e6": (150, 60, 190),
}


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Fake proto: 1 companion
# ---------------------------------------------------------------------------

_LEASE_MIN_TTL_S = 5
_LEASE_MAX_TTL_S = 300
_LEASE_DEFAULT_TTL_S = {"input": 30, "stream": 60, "background": 30}


def _leases_conflict(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Mirror native ``LeaseInfo.conflicts(with:)``.

    Any non-background (``input``/``stream``) lease conflicts with everything;
    two background leases conflict only on the same app (case-insensitive) or
    the same pinned window.  The fake has no per-process background owner, so
    the native ``backgroundPID`` clause has no fixture analogue.
    """
    if a["mode"] != "background" or b["mode"] != "background":
        return True
    if (
        str(a["target"].get("app_id", "")).casefold()
        == str(b["target"].get("app_id", "")).casefold()
    ):
        return True
    window_a = a["target"].get("window_id")
    return window_a is not None and window_a == b["target"].get("window_id")


class FakeCompanion:
    """Real loopback HTTP/1.1 fake companion with deterministic fixtures.

    Leases mirror the native ``LeaseInfo.conflicts(with:)`` model: background
    (per-app/per-window) leases coexist across distinct apps and windows; any
    non-background (``input``/``stream``) lease conflicts with everything.  A
    conflicting acquire is refused ``409 desktop_busy`` (retryable,
    ``details.expires_in_s``) — there is no preemption.  Faults are keyed off
    fixture app bundle ids (``com.example.Covered`` / ``com.example.Hung``) and
    the ``user_interrupt_next_act`` flag (physical input).
    """

    def __init__(self, config_root: Path) -> None:
        self.config_root = config_root
        self.instance_id = "bench-v2-companion"
        self.session_key = "c" * 64
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.leases: dict[str, dict[str, Any]] = {}
        self._obs_seq = 0
        self.png_b64 = _tiny_png_b64()
        # The APP_TABS fixture: one screenshot per active tab so a real tab
        # switch changes the frame digest the ``command`` loop compares.
        self.active_tab = "e5"
        self.frontmost_app_id = APP_NOTES
        self.focus_changes: list[tuple[str, float]] = []
        self.extra_apps: list[dict[str, Any]] = []
        self.roster_unavailable = False
        self.png_b64_by_tab = {
            ref: _tiny_png_b64(color=color) for ref, color in _TAB_COLORS.items()
        }
        self.permissions: dict[str, str] = {
            "accessibility": "granted",
            "screen_recording": "granted",
            "microphone": "granted",
            "input": "granted",
        }
        self.user_interrupt_next_act = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # -- record helpers -----------------------------------------------------

    def wire(self, path: str) -> list[Mapping[str, Any]]:
        with self._lock:
            return [dict(r["params"]) for r in self.requests if r["path"] == path]

    def _record(self, path: str, params: Mapping[str, Any], cursor_scope: str) -> None:
        with self._lock:
            self.requests.append({"path": path, "params": dict(params), "scope": cursor_scope})

    # -- protocol helpers ---------------------------------------------------

    def _ok(self, req_id: str, result: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, {
            "proto": 1,
            "instance_id": self.instance_id,
            "request_id": req_id,
            "ok": True,
            "result": result,
        }

    def _err(
        self,
        status: int,
        req_id: str,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: Mapping[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        return status, {
            "proto": 1,
            "instance_id": self.instance_id,
            "request_id": req_id,
            "ok": False,
            "error": {
                "code": code,
                "message": message,
                "retryable": retryable,
                "details": dict(details or {}),
            },
        }

    # -- lease helpers ------------------------------------------------------

    def reset_leases(self) -> None:
        """Scenario-boundary reset: drop every lease the fake companion holds.

        The fake models one machine shared by every scenario in a run; native
        leases conflict instead of preempting, so a lease left by a previous
        scenario's session would otherwise block the next scenario's acquire.
        """
        with self._lock:
            self.leases.clear()

    def _live_leases_locked(self, now: float | None = None) -> dict[str, dict[str, Any]]:
        """Drop expired leases (native ``withLiveLeases`` purges on every access)."""
        current = time.time() if now is None else now
        for expired in [k for k, lease in self.leases.items() if lease["expires_at"] <= current]:
            del self.leases[expired]
        return self.leases

    def _status_lease(self, session_id: str | None, worker_id: str | None) -> dict[str, Any] | None:
        """Native ``statusLease``: the caller's own lease, else a redacted busy slot."""
        with self._lock:
            live = self._live_leases_locked()
            for lease in live.values():
                if lease["session_id"] == session_id and lease["worker_id"] == worker_id:
                    return {**lease, "target": dict(lease["target"])}
            if not live:
                return None
            other = next(iter(live.values()))
            return {
                "lease_id": "busy",
                "mode": other["mode"],
                "session_id": "busy",
                "target": {"app_id": "busy"},
                "acquired_at": other["acquired_at"],
                "expires_at": other["expires_at"],
            }

    @staticmethod
    def _ttl_error(raw_ttl: Any) -> str | None:
        if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int):
            return f"Lease ttl_s {raw_ttl!r} must be within 5...300 seconds."
        if raw_ttl < _LEASE_MIN_TTL_S or raw_ttl > _LEASE_MAX_TTL_S:
            return (
                f"Lease ttl_s {raw_ttl} must be within "
                f"{_LEASE_MIN_TTL_S}...{_LEASE_MAX_TTL_S} seconds."
            )
        return None

    def _lease(
        self,
        req_id: str,
        params: Mapping[str, Any],
        session_id: str | None,
        lease_id: str | None,
        turn_id: str | None = None,
        worker_id: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """``/lease`` route with the native conflict/refusal semantics."""
        operation = params.get("operation")
        if operation == "acquire":
            mode = str(params.get("mode") or "input")
            if mode not in _LEASE_DEFAULT_TTL_S:
                return self._err(400, req_id, "invalid_params", f"Invalid lease mode {mode!r}.")
            raw_target = params.get("target")
            target = raw_target if isinstance(raw_target, Mapping) else {}
            app_id = str(target.get("app_id") or "").strip()
            window_id = str(target.get("window_id") or "").strip()
            if not app_id or (mode == "background" and not window_id):
                return self._err(400, req_id, "invalid_params", "Lease acquire requires a target.")
            raw_ttl = params.get("ttl_s")
            if raw_ttl is not None:
                ttl_error = self._ttl_error(raw_ttl)
                if ttl_error is not None:
                    return self._err(400, req_id, "invalid_params", ttl_error)
            ttl_s = int(raw_ttl) if raw_ttl is not None else _LEASE_DEFAULT_TTL_S[mode]
            now = time.time()
            clean_target: dict[str, Any] = {"app_id": app_id}
            if window_id:
                clean_target["window_id"] = window_id
            lease = {
                "lease_id": f"bench-lease-{uuid.uuid4().hex[:8]}",
                "mode": mode,
                "session_id": session_id or "bench",
                # Reflex dispatch rechecks the exact owner against /status
                # after acquisition. Omitting turn_id makes a real turn fail.
                "turn_id": turn_id,
                "worker_id": worker_id,
                "target": clean_target,
                "acquired_at": now,
                "expires_at": now + float(ttl_s),
                "ttl_s": ttl_s,
                "interrupted": False,
            }
            with self._lock:
                live = self._live_leases_locked(now)
                conflict = next(
                    (held for held in live.values() if _leases_conflict(lease, held)), None
                )
                if conflict is not None:
                    return self._err(
                        409,
                        req_id,
                        "desktop_busy",
                        "Another desktop lease conflicts with this request.",
                        retryable=True,
                        details={"expires_in_s": max(0.0, conflict["expires_at"] - now)},
                    )
                self.leases[lease["lease_id"]] = lease
            return self._ok(req_id, {"lease_id": lease["lease_id"], "lease": {**lease}})
        if operation in ("renew", "update"):
            action = params.get("action") or "renew"
            # ``lease_update`` sends operation="update" + action="renew";
            # ``lease_renew`` sends operation="renew".  Both need the lease.
            if operation == "update" and action not in (
                "renew",
                "pause_stream",
                "resume_stream",
            ):
                return self._err(
                    400, req_id, "invalid_params", f"Unsupported lease action {action!r}."
                )
            target_id = str(params.get("lease_id") or lease_id or "")
            with self._lock:
                now = time.time()
                live = self._live_leases_locked(now)
                lease = live.get(target_id)
                if lease is None:
                    return self._err(
                        409, req_id, "lease_expired", "lease is no longer active", retryable=True
                    )
                if session_id is not None and lease["session_id"] != session_id:
                    return self._err(
                        409, req_id, "lease_owner_mismatch", "Lease belongs to another session."
                    )
                if action == "renew":
                    raw_ttl = params.get("ttl_s")
                    if raw_ttl is not None:
                        ttl_error = self._ttl_error(raw_ttl)
                        if ttl_error is not None:
                            return self._err(400, req_id, "invalid_params", ttl_error)
                    # Native renew resets to the mode default when ttl_s is omitted.
                    ttl_s = (
                        int(raw_ttl)
                        if raw_ttl is not None
                        else _LEASE_DEFAULT_TTL_S[str(lease["mode"])]
                    )
                    lease["ttl_s"] = ttl_s
                    lease["expires_at"] = now + float(ttl_s)
                return self._ok(req_id, {"lease_id": lease["lease_id"], "lease": {**lease}})
        if operation == "release":
            target_id = str(params.get("lease_id") or lease_id or "")
            with self._lock:
                self._live_leases_locked()
                lease = self.leases.get(target_id)
                if lease is None:
                    return self._err(
                        409, req_id, "lease_expired", "lease is no longer active", retryable=True
                    )
                if session_id is not None and lease["session_id"] != session_id:
                    return self._err(
                        409, req_id, "lease_owner_mismatch", "Lease belongs to another session."
                    )
                del self.leases[target_id]
            return self._ok(req_id, {"lease_id": target_id, "lease": None})
        return self._ok(req_id, {"ok": True})

    # -- dispatch -----------------------------------------------------------

    def _apply_tabs_action(self, app_id: str, action: Mapping[str, Any]) -> None:
        """Switch the APP_TABS active tab only when an action lands on that tab."""
        if app_id != APP_TABS:
            return
        kind = action.get("kind")
        if kind == "ax_action" and action.get("ax_op") == "press":
            ref = str(action.get("ref") or "")
            if any(ref == tab_ref for tab_ref, _, _ in _TAB_FIXTURE):
                self.active_tab = ref
            return
        if kind in ("click", "double_click"):
            # The native host uses normalized points in preference to the
            # integer fallback. Ignoring them masks a miss whenever u/v and
            # the legacy model pixel disagree. This fixture covers 800x500 pt.
            if "u" in action or "v" in action:
                lx = 800 * float(action["u"])
                ly = 500 * float(action["v"])
            else:
                raw_x, raw_y = action.get("x"), action.get("y")
                if not isinstance(raw_x, (int, float)) or not isinstance(raw_y, (int, float)):
                    return
                lx = float(raw_x) + 0.5
                ly = float(raw_y) + 0.5
            if not (_TAB_TOP <= ly <= _TAB_TOP + _TAB_HEIGHT):
                return
            hits = [(x0, ref) for ref, _, x0 in _TAB_FIXTURE if x0 <= lx <= x0 + _TAB_WIDTH]
            if hits:
                # The later tab paints on top of the overlap strip.
                self.active_tab = max(hits)[1]

    def _observe(self, req_id: str, params: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.permissions.get("accessibility") != "granted":
            return self._err(
                403,
                req_id,
                "permission_denied",
                "Accessibility permission is required to observe apps.",
                details={"permission": "accessibility", "state": "denied"},
            )
        self._obs_seq += 1
        obs_id = f"obs-{self._obs_seq}"
        mode = str(params.get("mode") or "ax")
        target = params.get("target") or {"app_id": APP_NOTES}
        app_id = (
            str(target.get("app_id") or APP_NOTES) if isinstance(target, Mapping) else APP_NOTES
        )
        if app_id == APP_SHEET:
            nodes = [
                {
                    "ref": "e1",
                    "parent": None,
                    "index": 0,
                    "role": "AXWindow",
                    "name": "Save As",
                    "value": None,
                    "enabled": True,
                    "focused": True,
                    "bounds": {"x": 0, "y": 0, "width": 800, "height": 500},
                    "actions": ["raise"],
                    "redacted": False,
                },
                {
                    "ref": "e2",
                    "parent": "e1",
                    "index": 0,
                    "role": "AXSheet",
                    "name": "Save As sheet",
                    "value": None,
                    "enabled": True,
                    "focused": False,
                    "bounds": {"x": 120, "y": 90, "width": 520, "height": 320},
                    "actions": [],
                    "redacted": False,
                },
                {
                    "ref": "e3",
                    "parent": "e2",
                    "index": 0,
                    "role": "AXButton",
                    "name": "Save",
                    "value": None,
                    "enabled": True,
                    "focused": False,
                    "bounds": {"x": 560, "y": 370, "width": 64, "height": 28},
                    "actions": ["press"],
                    "redacted": False,
                },
            ]
        elif app_id == APP_TABS:
            nodes = [
                {
                    "ref": "e1",
                    "parent": None,
                    "index": 0,
                    "role": "AXWindow",
                    "name": "Tabs - Google Chrome",
                    "value": None,
                    "enabled": True,
                    "focused": True,
                    "bounds": {"x": 0, "y": 0, "width": 800, "height": 500},
                    "actions": ["raise"],
                    "redacted": False,
                },
                {
                    "ref": "e2",
                    "parent": "e1",
                    "index": 0,
                    "role": "AXTabGroup",
                    "name": None,
                    "value": None,
                    "enabled": True,
                    "focused": False,
                    "bounds": {"x": 114, "y": _TAB_TOP, "width": 406, "height": _TAB_HEIGHT},
                    "actions": [],
                    "redacted": False,
                },
            ]
            for tab_index, (ref, title, x) in enumerate(_TAB_FIXTURE):
                active = ref == self.active_tab
                nodes.append(
                    {
                        "ref": ref,
                        "parent": "e2",
                        "index": tab_index,
                        "role": "AXRadioButton",
                        "name": title,
                        "value": "true" if active else "false",
                        "enabled": True,
                        "focused": active,
                        "bounds": {
                            "x": x,
                            "y": _TAB_TOP,
                            "width": _TAB_WIDTH,
                            "height": _TAB_HEIGHT,
                        },
                        "actions": ["AXPress", "AXShowMenu"],
                        "redacted": False,
                    }
                )
        else:
            app_name = "Mail" if app_id == APP_MAIL else "Notes"
            nodes = [
                {
                    "ref": "e1",
                    "parent": None,
                    "index": 0,
                    "role": "AXWindow",
                    "name": app_name,
                    "value": None,
                    "enabled": True,
                    "focused": True,
                    "bounds": {"x": 0, "y": 0, "width": 800, "height": 500},
                    "actions": ["raise"],
                    "redacted": False,
                },
                {
                    "ref": "e2",
                    "parent": "e1",
                    "index": 0,
                    "role": "AXButton",
                    "name": "Save",
                    "value": None,
                    "enabled": True,
                    "focused": False,
                    "bounds": {"x": 100, "y": 60, "width": 80, "height": 32},
                    "actions": ["press"],
                    "redacted": False,
                },
                {
                    "ref": "e3",
                    "parent": "e1",
                    "index": 1,
                    "role": "AXTextArea",
                    "name": "Body",
                    "value": "",
                    "enabled": True,
                    "focused": True,
                    "bounds": {"x": 20, "y": 100, "width": 760, "height": 360},
                    "actions": [],
                    "redacted": False,
                },
            ]
        geometry = {
            "native": {"width": 1600, "height": 1000, "origin": "top_left", "unit": "pixel"},
            "model_visible": {"width": 800, "height": 500, "origin": "top_left", "unit": "pixel"},
        }
        frame = None
        if mode in ("window_screenshot", "screenshot"):
            frame_b64 = self.png_b64
            if app_id == APP_TABS:
                frame_b64 = self.png_b64_by_tab[self.active_tab]
            frame = {
                "frame_id": f"frame-{self._obs_seq}",
                "mime_type": "image/png",
                "data_b64": frame_b64,
                "geometry": geometry,
            }
        payload: dict[str, Any] = {
            "observation_id": obs_id,
            "target": target,
            "mode": mode,
            "captured_at": time.time(),
            "tree": {
                "kind": "full",
                "nodes": nodes,
                "removed": [],
                "truncated": False,
            },
            "frame": frame,
            # Native ``user_pointer`` (local-operator-ui #2677): position in
            # display points + the element under the pointer. Present on every
            # observation, independent of ``pointer_history_s``.
            "user_pointer": {
                "x": 140.0,
                "y": 76.0,
                "display_id": "main",
                "element": {
                    "app_id": app_id,
                    "role": "AXButton",
                    "name": "Save",
                },
            },
        }
        if params.get("pointer_history_s") is not None:
            span_s = float(params.get("pointer_history_s") or 0.0)
            span_s = max(0.0, min(span_s, 30.0))
            payload["pointer_trail"] = {
                "span_s": span_s,
                "points": [
                    {"x": 118.0, "y": 74.0, "t_ms": 900},
                    {"x": 132.0, "y": 90.0, "t_ms": 600},
                    {"x": 148.0, "y": 82.0, "t_ms": 300},
                    {"x": 140.0, "y": 76.0, "t_ms": 20},
                ],
                "clicks": [{"x": 140.0, "y": 76.0, "t_ms": 80}],
                "bbox": {"x": 118.0, "y": 74.0, "width": 30.0, "height": 16.0},
                "dwells": [
                    {
                        "x": 140.0,
                        "y": 76.0,
                        "start_ms": 420,
                        "end_ms": 60,
                        "duration_ms": 360,
                    }
                ],
            }
        return self._ok(req_id, payload)

    def _act(
        self,
        req_id: str,
        params: Mapping[str, Any],
        lease_id: str | None,
    ) -> tuple[int, dict[str, Any]]:
        if self.permissions.get("accessibility") != "granted":
            return self._err(
                403,
                req_id,
                "permission_denied",
                "Accessibility permission is required to act.",
                details={"permission": "accessibility", "state": "denied"},
            )
        if self.user_interrupt_next_act:
            self.user_interrupt_next_act = False
            with self._lock:
                self.leases.clear()
            return self._err(409, req_id, "user_interrupted", "physical input detected")
        if lease_id:
            with self._lock:
                lease_active = lease_id in self._live_leases_locked()
            if not lease_active:
                return self._err(409, req_id, "lease_expired", "lease is no longer active")
        action = params.get("action") or {}
        target = params.get("target") or {}
        app_id = (
            str(target.get("app_id") or APP_NOTES) if isinstance(target, Mapping) else APP_NOTES
        )
        if app_id == APP_COVERED:
            return self._err(
                409,
                req_id,
                "action_failed",
                "target window is occluded by another window",
                details={
                    "occluder_owner": "com.example.Terminal",
                    "occluder_window_id": "w-occ",
                    "occluder_layer": 0,
                    "occluder_alpha": 0.96,
                },
            )
        if app_id == APP_HUNG:
            return self._err(504, req_id, "timeout", "app did not respond within the deadline")
        self._apply_tabs_action(app_id, action)
        return self._ok(
            req_id,
            {
                "action_kind": action.get("kind", "unknown"),
                "observation_id": action.get("observation_id") or "obs-1",
                "ok": True,
                "elapsed_ms": 1.5,
                "settled": True,
                "details": {"bench": True},
            },
        )

    def _dispatch(
        self,
        path: str,
        params: Mapping[str, Any],
        req_id: str,
        session_id: str | None,
        lease_id: str | None,
        cursor_scope: str,
        worker_id: str | None = None,
        turn_id: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        self._record(path, params, cursor_scope)
        if path == "/status":
            return self._ok(
                req_id,
                {
                    "platform": "darwin",
                    "arch": "arm64",
                    "app_version": "0.2.0-bench",
                    "capabilities": sorted(_known_capabilities()),
                    "permissions": dict(self.permissions),
                    "secure_input": False,
                    "frontmost_app_id": self.frontmost_app_id,
                    "displays": [
                        {
                            "display_id": "main",
                            "bounds": {"x": 0, "y": 0, "width": 1600, "height": 1000},
                            "native_width": 1600,
                            "native_height": 1000,
                            "scale_x": 2.0,
                            "scale_y": 2.0,
                        }
                    ],
                    "active_lease": self._status_lease(session_id, worker_id),
                    "listening": False,
                    # Native user pointer: position in display points, display
                    # id, and the element under the pointer.
                    "user_pointer": {
                        "x": 140.0,
                        "y": 76.0,
                        "display_id": "main",
                        "element": {
                            "app_id": APP_NOTES,
                            "role": "AXButton",
                            "name": "Save",
                        },
                    },
                    "capture_tier": 0,
                },
            )
        if path == "/apps":
            if self.roster_unavailable and params.get("operation") == "list":
                return self._err(504, req_id, "timeout", "Running apps could not be read.")
            # A focus receipt is not evidence that the app came to the front.
            # Expose the changed state independently on /status and /apps.
            if params.get("operation") in ("focus", "launch"):
                target = params.get("target") or {}
                with self._lock:
                    lease = self._live_leases_locked().get(lease_id or "")
                    if not (
                        lease
                        and lease["mode"] == "input"
                        and lease["session_id"] == session_id
                        and lease["worker_id"] == worker_id
                        and lease["turn_id"] == turn_id
                        and lease["target"] == target
                    ):
                        return self._err(409, req_id, "lease_required", "No matching input lease.")
                    for app_id in (APP_MAIL, APP_NOTES):
                        if app_id.lower() == str(target.get("app_id")).lower():
                            self.frontmost_app_id = app_id
                            self.focus_changes.append((app_id, time.perf_counter()))
            notes_active = self.frontmost_app_id == APP_NOTES
            return self._ok(
                req_id,
                {
                    "apps": [
                        {
                            "app_id": APP_NOTES,
                            "name": "Notes",
                            "pid": 4242,
                            "frontmost": notes_active,
                            "windows": [
                                {
                                    "window_id": "w1",
                                    "app_id": APP_NOTES,
                                    "title": "Untitled",
                                    "bounds": {"x": 10, "y": 20, "width": 800, "height": 500},
                                    "focused": notes_active,
                                    "onscreen": True,
                                }
                            ],
                        },
                        *self.extra_apps,
                        {
                            "app_id": APP_MAIL,
                            "name": "Mail",
                            "pid": 4300,
                            "frontmost": not notes_active,
                            "windows": [
                                {
                                    "window_id": "w2",
                                    "app_id": APP_MAIL,
                                    "title": "Inbox",
                                    "bounds": {"x": 60, "y": 60, "width": 900, "height": 560},
                                    "focused": not notes_active,
                                    "onscreen": True,
                                }
                            ],
                        },
                    ],
                    "focused_window_id": "w1" if notes_active else "w2",
                },
            )
        if path == "/observe":
            return self._observe(req_id, params)
        if path == "/act":
            return self._act(req_id, params, lease_id)
        if path == "/batch":
            actions = params.get("actions") or []
            batch_target = params.get("target") or {}
            batch_app = (
                str(batch_target.get("app_id") or "") if isinstance(batch_target, Mapping) else ""
            )
            for batch_action in actions:
                if isinstance(batch_action, Mapping):
                    self._apply_tabs_action(batch_app, batch_action)
            receipts = [
                {
                    "action_kind": str(a.get("kind", "unknown")),
                    "observation_id": a.get("observation_id"),
                    "ok": True,
                    "elapsed_ms": 1.0,
                    "settled": True,
                    "details": {"index": idx},
                }
                for idx, a in enumerate(actions)
            ]
            return self._ok(
                req_id,
                {
                    "receipts": receipts,
                    "completed": len(receipts),
                    "failed_index": None,
                    "remaining": 0,
                },
            )
        if path == "/lease":
            return self._lease(req_id, params, session_id, lease_id, turn_id, worker_id)
        if path == "/permissions/guide":
            permission = str(params.get("permission", "accessibility"))
            return self._ok(
                req_id,
                {
                    "permission": permission,
                    "state": self.permissions.get(permission, "unknown"),
                    "opened": bool(params.get("open")),
                    "restart_required": False,
                    "instructions": "Open Privacy & Security in System Settings.",
                },
            )
        if path == "/cursor/state":
            return self._ok(req_id, {"supported": True, "mode": params.get("mode", "pointer")})
        if path == "/hud/show":
            return self._ok(req_id, {"visible": True})
        return self._err(404, req_id, "invalid_request", f"unknown path {path}")

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> int:
        from local_operator.computer_use import state as state_store

        companion = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def _send_json(self, status: int, body: Mapping[str, Any]) -> None:
                raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path != "/health":
                    self._send_json(404, {"ok": False})
                    return
                self._send_json(
                    200,
                    {
                        "proto": 1,
                        "ok": True,
                        "host": "computer",
                        "instance_id": companion.instance_id,
                        "ready": True,
                    },
                )

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                envelope = json.loads(raw.decode("utf-8"))
                req_id = str(envelope.get("request_id", "req"))
                params = envelope.get("params") or {}
                status, payload = companion._dispatch(
                    self.path,
                    params,
                    req_id,
                    envelope.get("session_id"),
                    envelope.get("lease_id"),
                    self.headers.get(_CURSOR_SCOPE_HEADER, "app"),
                    envelope.get("worker_id"),
                    envelope.get("turn_id"),
                )
                self._send_json(status, payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        port = int(server.server_address[1])
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        state_store.publish(
            state_store.ComputerHostState(
                instance_id=self.instance_id,
                pid=os.getpid(),
                port=port,
                session_key=self.session_key,
                platform="darwin",
                arch="arm64",
                app_version="0.2.0-bench",
                capabilities=_known_capabilities(),
            ),
            self.config_root,
        )
        return port

    def stop(self) -> None:
        from local_operator.computer_use import state as state_store

        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        state_store.remove(self.config_root)


def _known_capabilities() -> list[str]:
    from local_operator.computer_use import state as state_store

    # The native companion advertises ``background_ax`` (Protocol.swift
    # ``defaultCapabilities``), and ``lease_acquire(mode='background')`` gates on
    # it, so the fake must advertise it too.
    return sorted(set(state_store.KNOWN_CAPABILITIES) | {"background_ax"})


# ---------------------------------------------------------------------------
# Fake model driver (fast-tier reflex + provider failover)
# ---------------------------------------------------------------------------


@dataclass
class FakeModelDriver:
    """Scripted fake models so the reflex, command-plan and failover paths need no network."""

    meter: ModelCallMeter
    _next_decision: dict[str, Any] | None = None
    _command_plan: list[dict[str, Any]] = field(default_factory=list)

    def queue_decision(self, decision: Mapping[str, Any] | None) -> None:
        self._next_decision = dict(decision) if decision is not None else None

    def take_decision(self) -> dict[str, Any] | None:
        decision = self._next_decision
        self._next_decision = None
        return decision

    def queue_command_plan(self, decisions: Sequence[Mapping[str, Any]]) -> None:
        """Script the fast vision model's per-step ``computer(op='command')`` replies."""
        self._command_plan = [dict(decision) for decision in decisions]

    def take_command_decision(self) -> dict[str, Any]:
        if not self._command_plan:
            return {"done": True, "actions": [], "note": "bench command plan exhausted"}
        return self._command_plan.pop(0)

    def reflex_stream_fn(self, request: Any, abort: Any = None) -> AsyncIterator[Any]:
        from local_operator.harness.types import StreamTextDelta

        decision = self.take_decision()
        text = json.dumps(decision) if decision is not None else ""
        prompt_text = json.dumps([getattr(m, "content", "") for m in request.messages], default=str)
        self.meter.record(
            tier="fast",
            purpose=str(getattr(request, "purpose", None) or "computer_reflex"),
            prompt_tokens=_estimate_tokens(prompt_text),
            completion_tokens=_estimate_tokens(text),
            cost_usd=_fixture_cost("fast", prompt_text, text),
            served_by="fake/anthropic/claude-haiku-4-5",
        )

        async def _gen() -> AsyncIterator[Any]:
            yield StreamTextDelta(delta=text)

        return _gen()


#: Fixture rates (USD per 1M tokens) so the receipt has a stable cost basis
#: without touching the network; labelled ``fixture_rates`` in the receipt.
_FIXTURE_RATES = {"fast": (0.8, 4.0), "large": (3.0, 15.0)}


def _fixture_cost(tier: str, prompt_text: str, completion_text: str) -> float:
    prompt_rate, completion_rate = _FIXTURE_RATES.get(tier, _FIXTURE_RATES["large"])
    return (
        _estimate_tokens(prompt_text) * prompt_rate
        + _estimate_tokens(completion_text) * completion_rate
    ) / 1_000_000.0


def _bench_snapshot() -> Any:
    from local_operator.computer_use.dual_process import FrontmostContextSnapshot

    return FrontmostContextSnapshot(
        captured_at_ms=int(time.time() * 1000),
        focus_epoch=None,
        app_id=APP_NOTES,
        app_name="Notes",
        window_title="Untitled",
        secure_input=False,
        running_apps=((APP_NOTES, "Notes"), (APP_MAIL, "Mail")),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name="Aida",
        companion_available=True,
    )


# ---------------------------------------------------------------------------
# Tool-backed scenario env
# ---------------------------------------------------------------------------


class _StepCounter:
    """Shared step counter + session registry for one benchmark run."""

    def __init__(self) -> None:
        self.count = 0
        self.envs: list[Any] = []


class ToolBenchEnv:
    """``ScenarioEnv`` over the real ``computer`` tool + fake companion."""

    _CAPS: frozenset[str] = frozenset(
        {
            CAP_FAKE_COMPANION,
            CAP_VOICE_INGRESS,
            CAP_PROVIDER_FAILOVER,
            CAP_HUMAN_INTERFERENCE,
            CAP_SHEET_WINDOW,
            CAP_COVERED_WINDOW,
            CAP_HUNG_APP,
            CAP_MISSING_PERMISSION,
            CAP_USER_POINTER,
        }
    )

    def __init__(
        self,
        *,
        companion: FakeCompanion,
        config_root: Path,
        workdir: Path,
        session_id: str,
        meter: ModelCallMeter,
        stages: StageMeter,
        model: FakeModelDriver,
        voice: "VoiceIngressRig | None" = None,
        runner_factory: Any = None,
        steps_counter: "_StepCounter | None" = None,
    ) -> None:
        self._companion = companion
        self._config_root = config_root
        self._workdir = workdir
        self._session_id = session_id
        self._meter = meter
        self._stages = stages
        self._model = model
        self._voice = voice
        self._runner_factory = runner_factory
        self._tool: Any = None
        self._ctx: Any = None
        self._controller: Any = None
        self._controller_override: Any = None
        self._shared_steps = steps_counter if steps_counter is not None else _StepCounter()
        self._shared_steps.envs.append(self)

    # -- ScenarioEnv --------------------------------------------------------

    @property
    def capabilities(self) -> frozenset[str]:
        return self._CAPS

    @property
    def steps(self) -> int:
        return self._shared_steps.count

    def _ensure(self) -> None:
        if self._tool is not None:
            return
        from local_operator.computer_use.tool import build_computer_tool
        from local_operator.computer_use.worker import ComputerUseWorkerController
        from local_operator.harness.types import ToolContext

        if self._runner_factory is not None:
            controller = ComputerUseWorkerController(
                session_id=self._session_id,
                config_dir=self._config_root,
                session_dir=self._workdir / "sessions" / self._session_id,
                runner_factory=self._runner_factory,
                system1_adapter=self._scripted_vision_adapter(),
            )
            tool = build_computer_tool(None, controller_override=controller)
        else:
            controller = None
            tool = None
        if tool is None:
            tool = build_computer_tool(None)
        self._controller = controller
        self._tool = tool
        self._ctx = ToolContext(
            session_id=self._session_id, memory_config_dir=str(self._config_root)
        )

    def _scripted_vision_adapter(self) -> Any:
        """Fast-tier System 1 adapter whose ONE vision call replays the scripted plan."""
        from local_operator.computer_use.system1 import System1VisualAdapter

        class _BenchVisionSpec:
            provider = "fake"
            model_id = "fast-vision"

        adapter = System1VisualAdapter(config_dir=self._config_root, session_id=self._session_id)
        adapter._vision_model_spec = lambda: _BenchVisionSpec()  # type: ignore[method-assign]

        async def _run_vision_json(
            *,
            system_prompt: str,
            user_prompt: str,
            image_bytes: bytes | None,
            mime_type: str,
            timeout_s: float,
        ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], float | None, str | None]:
            del system_prompt, image_bytes, mime_type, timeout_s
            payload = self._model.take_command_decision()
            text = json.dumps(payload)
            self._meter.record(
                tier="fast",
                purpose="computer_command_plan",
                prompt_tokens=_estimate_tokens(user_prompt),
                completion_tokens=_estimate_tokens(text),
                cost_usd=_fixture_cost("fast", user_prompt, text),
                served_by="fake/fast-vision",
            )
            return payload, [{"vendor": "fake"}], 0.0, None

        adapter._run_vision_json = _run_vision_json  # type: ignore[method-assign]
        return adapter

    def script_command(self, decisions: Sequence[Mapping[str, Any]]) -> None:
        """Queue the fake fast vision model's replies for ``op='command'``."""
        self._model.queue_command_plan(decisions)

    async def call(self, params: Mapping[str, Any], *, stage: str | None = None) -> ToolCallOutcome:
        self._ensure()
        started = time.perf_counter()
        result = await self._tool.execute(
            f"bench-{self._session_id}-{self._shared_steps.count}",
            dict(params),
            None,
            None,
            self._ctx,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._shared_steps.count += 1
        details = result.details if isinstance(result.details, Mapping) else {}
        code = details.get("code") if result.is_error else None
        text = " ".join(str(getattr(item, "text", item)) for item in (result.content or []))
        recorded = stage if stage is not None else stage_for_tool_call(params)
        if recorded:
            self._stages.record(recorded, elapsed_ms)
        return ToolCallOutcome(
            is_error=bool(result.is_error),
            code=str(code) if code is not None else None,
            text=text,
            details=details,
            elapsed_ms=elapsed_ms,
        )

    async def aclose(self) -> None:
        controller = self._controller
        # ``dispose`` stops the cursor heartbeat loop and cancels the controller's
        # background tasks; closing only the HTTP client left those pending and
        # pytest-asyncio's loop close could wait on them (intermittent teardown hang).
        dispose = getattr(controller, "dispose", None) if controller is not None else None
        if callable(dispose):
            disposed = dispose()
            if inspect.isawaitable(disposed):
                await disposed
            return
        client = getattr(controller, "_client", None) if controller is not None else None
        closer = getattr(client, "aclose", None)
        if callable(closer):
            closing = closer()
            if inspect.isawaitable(closing):
                await closing

    def fresh(self, label: str) -> "ToolBenchEnv":
        safe = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in label)[:40]
        # A new scenario starts from a clean host lease table (see reset_leases).
        self._companion.reset_leases()
        return self.sibling(f"bench-{safe}-{uuid.uuid4().hex[:6]}")

    def sibling(self, session_id: str) -> "ToolBenchEnv":
        return ToolBenchEnv(
            companion=self._companion,
            config_root=self._config_root,
            workdir=self._workdir,
            session_id=session_id,
            meter=self._meter,
            stages=self._stages,
            model=self._model,
            voice=self._voice,
            runner_factory=self._runner_factory,
            steps_counter=self._shared_steps,
        )

    def wire(self, path: str) -> Sequence[Mapping[str, Any]]:
        return self._companion.wire(path)

    async def _reflex_snapshot(self) -> Any:
        """Build the reflex snapshot through the real desktop-context path.

        ``status`` supplies the current ``user_pointer``; the speech-onset warm
        observation (``include_observation=True``) requests ``pointer_history_s``
        from the companion, so the snapshot's ``pointer_trail`` comes from the same
        code path a live utterance uses — never hand-assembled.
        """
        from local_operator.computer_use.dual_process import DesktopContextCache

        cache = DesktopContextCache(config_dir=self._config_root, session_id=self._session_id)
        try:
            await cache.prewarm(force=True, include_observation=True)
            warm = getattr(cache, "_warm_obs_task", None)
            if warm is not None:
                await asyncio.wait({warm}, timeout=2.0)
            return await cache.snapshot(force_refresh=True)
        finally:
            closer = getattr(cache, "aclose", None)
            if callable(closer):
                closed = closer()
                if inspect.isawaitable(closed):
                    await closed

    async def reflex(
        self, utterance: str, *, scripted: Mapping[str, Any] | None = None
    ) -> ReflexOutcome:
        from local_operator.computer_use.dual_process import (
            build_reflex_user_prompt,
            invoke_reflex_model,
        )
        from local_operator.harness.types import AbortSignal
        from local_operator.providers.model_tiers import TierTarget

        self._shared_steps.count += 1
        snapshot = await self._reflex_snapshot()
        prompt_text = build_reflex_user_prompt(utterance, snapshot)
        self._model.queue_decision(scripted)
        started = time.perf_counter()
        error: str | None = None
        decision: Any = None
        try:
            decision = await invoke_reflex_model(
                self._model.reflex_stream_fn,
                tier=TierTarget("anthropic", "claude-haiku-4-5"),
                utterance=utterance,
                snapshot=snapshot,
                abort=AbortSignal(),
                timeout_s=10.0,
            )
        except Exception as exc:  # noqa: BLE001 - reported on the outcome
            error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._stages.record(STAGE_TRANSCRIPT_TO_FIRST_FEEDBACK, elapsed_ms)
        return ReflexOutcome(
            decision=decision.model_dump() if decision is not None else None,
            prompt_text=prompt_text,
            elapsed_ms=elapsed_ms,
            error=error,
        )

    async def voice_turn(self, text: str) -> VoiceTurnOutcome:
        self._shared_steps.count += 1
        if self._voice is None:
            return VoiceTurnOutcome(accepted=False, status_code=0, text="", error="no voice rig")
        turn = await self._voice.utterance(text)
        if turn.transcript_to_first_feedback_ms is not None:
            self._stages.record(
                STAGE_TRANSCRIPT_TO_FIRST_FEEDBACK, turn.transcript_to_first_feedback_ms
            )
        return turn

    async def failover_both_loops(self) -> FailoverOutcome:
        self._shared_steps.count += 1
        return await _run_failover(self._config_root, self._model)

    def inject_user_input(self) -> None:
        self._companion.user_interrupt_next_act = True

    def set_permissions(self, permissions: Mapping[str, str] | None) -> None:
        if permissions is None:
            self._companion.permissions = {
                "accessibility": "granted",
                "screen_recording": "granted",
                "microphone": "granted",
                "input": "granted",
            }
        else:
            self._companion.permissions = dict(permissions)

    # -- live-host protocol surface: the fake driver hosts none of it ----------
    # Scenarios needing these advertise CAP_AUDIO_STT / CAP_APP_FIXTURE /
    # CAP_EVIDENCE / CAP_SECURE_INPUT, which the fake driver never claims, so
    # they are reported ``skipped`` before reaching these methods.

    async def voice_audio_turn(self, clip: Any) -> VoiceTurnOutcome:
        raise NotImplementedError("the fake companion has no audio door")

    async def probe(self, name: str, spec: Mapping[str, Any]) -> Any:
        from local_operator.computer_use.bench_scenarios import ProbeResult

        return ProbeResult(name=name, ok=False, error="the fake driver has no live probes")

    async def arrange(self, fixture: Mapping[str, Any]) -> Any:
        from local_operator.computer_use.bench_scenarios import ArrangeResult

        return ArrangeResult(
            name=str(fixture.get("kind") or ""), ok=False, error="the fake driver arranges nothing"
        )

    async def inject(self, fault: str, spec: Mapping[str, Any]) -> None:
        raise NotImplementedError(f"the fake driver cannot inject {fault!r}")

    def host_facts(self) -> Mapping[str, Any]:
        return {"host": "fake"}


# ---------------------------------------------------------------------------
# Provider failover (primary 429 -> secondary serves both loops)
# ---------------------------------------------------------------------------

_FAST_TIER = ("anthropic", "claude-haiku-4-5")
_LARGE_TIER = ("anthropic", "claude-opus-5")
_SECONDARY_TIER = ("openai", "gpt-5.4")
_SECONDARY_LABEL = "openai/gpt-5.4"
_REFLEX_ANSWER = {
    "intent_class": "instant_answer",
    "action_kind": "hud_answer",
    "confidence": 0.9,
    "needs_system2": False,
    "hud_step": "Answering",
    "hud_text": "Notes is frontmost.",
    "speak": True,
}


async def _run_failover(config_root: Path, model: FakeModelDriver) -> FailoverOutcome:
    from local_operator.harness.types import (
        AbortSignal,
        ChatRequest,
        Message,
        StreamTextDelta,
    )
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.failover import (
        FailoverRouteState,
        ProviderError,
        stream_with_failover,
    )
    from local_operator.providers.model_tiers import TierTarget

    store = AuthStore(config_root / "bench-v2-auth.db")
    store.upsert_credential("anthropic", {"key": "fixture-ant", "type": "api_key"})
    store.upsert_credential("openai", {"key": "fixture-oai", "type": "api_key"})
    settings = {"retry": {"fallbackChains": {"default": [_SECONDARY_LABEL]}}}
    route = FailoverRouteState()
    model.queue_decision(_REFLEX_ANSWER)

    class _Client:
        def __init__(self) -> None:
            self.primary_attempts = 0
            self.secondary_attempts = 0

        async def stream(self, request: ChatRequest, api_key: str, signal: Any = None, **_kw: Any):
            provider = request.model.provider
            if provider == "anthropic":
                self.primary_attempts += 1
                raise ProviderError(429, "quota exhausted", retryable=True)
            self.secondary_attempts += 1
            purpose = str(getattr(request, "purpose", None) or "")
            if purpose == "computer_reflex":
                text = json.dumps(model.take_decision() or _REFLEX_ANSWER)
                tier = "fast"
            else:
                text = "Done: renamed the document and saved it."
                tier = "large"
            prompt_text = json.dumps(
                [getattr(m, "content", "") for m in request.messages], default=str
            )
            model.meter.record(
                tier=tier,
                purpose=purpose or "bench_background",
                prompt_tokens=_estimate_tokens(prompt_text),
                completion_tokens=_estimate_tokens(text),
                cost_usd=_fixture_cost(tier, prompt_text, text),
                served_by=f"{request.model.provider}/{request.model.model_id}",
            )
            yield StreamTextDelta(delta=text)

    client = _Client()

    def client_for(_spec: Any) -> Any:
        return client

    def stream_fn(request: ChatRequest, abort: Any = None) -> AsyncIterator[Any]:
        return stream_with_failover(
            request,
            store,
            settings,
            client_for,
            session_id="bench-v2-failover",
            route_state=route,
        )

    error: str | None = None
    reflex_decision: Mapping[str, Any] | None = None
    reflex_served_by: str | None = None
    background_text = ""
    background_served_by: str | None = None
    try:
        # The reflex loop's own cascade: mini + mini_fallbacks.  Isolated reflex
        # requests never touch the shared route state, so the session benches a
        # failing candidate and serves the same turn from the next one.
        from local_operator.computer_use.dual_process import (
            ReflexRouteBench,
            resolve_reflex_decision,
        )

        decision = await resolve_reflex_decision(
            stream_fn,
            candidates=[TierTarget(*_FAST_TIER), TierTarget(*_SECONDARY_TIER)],
            bench=ReflexRouteBench(),
            utterance="What's on my screen?",
            snapshot=_bench_snapshot(),
            abort=AbortSignal(),
            timeout_s=10.0,
        )
        reflex_decision = decision.model_dump() if decision is not None else None
        reflex_served_by = _recorded_served_by(model, "computer_reflex")
        request = ChatRequest(
            model=TierTarget(*_LARGE_TIER).to_model_spec(),
            messages=[Message.user("Rename the note to Bench Notes and save it.")],
            purpose="bench_background",
        )
        chunks: list[str] = []
        async for event in stream_fn(request):
            delta = getattr(event, "delta", None)
            if isinstance(delta, str):
                chunks.append(delta)
        background_text = "".join(chunks)
        background_served_by = _recorded_served_by(model, "bench_background")
    except Exception as exc:  # noqa: BLE001 - reported on the outcome
        error = f"{type(exc).__name__}: {exc}"
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()
    active_route = getattr(route, "active", None)
    route_after = (
        getattr(active_route, "selector", None) or str(active_route) if active_route else None
    )
    return FailoverOutcome(
        reflex_decision=reflex_decision,
        reflex_served_by=reflex_served_by,
        background_text=background_text,
        background_served_by=background_served_by,
        primary_attempts=client.primary_attempts,
        secondary_attempts=client.secondary_attempts,
        route_after=route_after,
        secondary_label=_SECONDARY_LABEL,
        error=error,
    )


def _recorded_served_by(model: FakeModelDriver, purpose: str) -> str | None:
    for rec in reversed(model.meter.records):
        if rec.purpose == purpose:
            return rec.served_by
    return None


# ---------------------------------------------------------------------------
# Desktop-voice ingress rig (real router, fake session pool)
# ---------------------------------------------------------------------------


class _FakeRemote:
    def __init__(self) -> None:
        self.is_streaming = False
        self.pending_gate: Any = None
        self.queued_engine_live = False
        self.admissions: list[dict[str, Any]] = []

    async def admit_prompt(self, text: str, *, command_id: str, steer: bool = False, **fields: Any):
        self.admissions.append({"text": text, "command_id": command_id, "steer": steer, **fields})
        return ("steering queued" if steer else "prompt admitted", False)

    async def answer_gate(self, *args: Any, **kwargs: Any) -> str:  # pragma: no cover
        raise AssertionError("voice must never answer a gate")


class _FakeBridge:
    awaits_owner = False

    def __init__(self, remote: _FakeRemote) -> None:
        self.remote = remote
        self.published: list[tuple[str, dict[str, Any]]] = []

    async def prepare_peer_images(self, images: list[dict[str, str]]) -> list[dict[str, str]]:
        return images

    async def refresh_watch(self) -> None:
        return None

    async def history(self, *, around_id: str, **_: Any) -> dict[str, Any]:
        return {"entries": [], "has_more": False, "cursor_missing": True}

    def publish(self, kind: str, payload: dict[str, Any], *, replay: bool = True) -> None:
        self.published.append((kind, payload))


class _FakePool:
    def __init__(self, root: Path, session_id: str) -> None:
        self.root = root
        self.session_id = session_id
        self.remote = _FakeRemote()
        self.bridge = _FakeBridge(self.remote)

    @contextlib.asynccontextmanager
    async def session(self, session_id: str, *, read: bool = False, allow_draft: bool = False):
        if session_id != self.session_id:
            raise KeyError("Unknown session")
        yield self.bridge

    async def announce_admission(self, *_: Any, **__: Any) -> bool:
        return False

    async def announce_admission_failure(self, *_: Any, **__: Any) -> bool:
        return False

    async def delete(self, session_id: str) -> dict[str, Any]:
        return {"session_id": session_id, "deleted": True}


class VoiceIngressRig:
    """Drives the real ``/v1/desktop/voice`` router over ASGI with fakes."""

    TOKEN = "bench-v2-voice-token"
    SESSION_ID = "b0b0b0b0b0b0"

    def __init__(self, config_root: Path) -> None:
        self.config_root = config_root
        self._client: Any = None
        self._client_cm: Any = None
        self._pool: _FakePool | None = None

    async def start(self) -> None:
        from fastapi import FastAPI
        from httpx import ASGITransport, AsyncClient

        from local_operator.config import ConfigManager
        from local_operator.server.dependencies import get_provider_auth_store
        from local_operator.server.routes import desktop_sessions, desktop_voice

        os.environ["LOCAL_OPERATOR_DESKTOP_TOKEN"] = self.TOKEN
        (self.config_root / "sessions" / self.SESSION_ID).mkdir(parents=True, exist_ok=True)
        app = FastAPI()
        app.state.config_manager = ConfigManager(self.config_root)
        app.state.env_config = _SimpleNamespace(radient_api_base_url="http://radient.invalid")
        app.state.instance_id = "bench-v2-instance"
        self._pool = _FakePool(self.config_root, self.SESSION_ID)
        app.state.desktop_sessions = self._pool
        app.include_router(desktop_voice.router)
        app.include_router(desktop_sessions.router)

        async def _no_store() -> Any:
            return _SimpleNamespace(close=lambda: None)

        app.dependency_overrides[get_provider_auth_store] = _no_store
        self._client_cm = AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {self.TOKEN}"},
        )
        self._client = await self._client_cm.__aenter__()
        await self._client.post(
            "/v1/desktop/voice", json={"op": "enable", "session_id": self.SESSION_ID}
        )

    async def utterance(self, text: str) -> VoiceTurnOutcome:
        if self._client is None:
            return VoiceTurnOutcome(
                accepted=False, status_code=0, text="", error="voice rig not started"
            )
        started = time.perf_counter()
        response = await self._client.post(
            "/v1/desktop/voice/utterance",
            data={
                "session_id": self.SESSION_ID,
                "request_id": str(uuid.uuid4()),
                "text": text,
            },
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        body: dict[str, Any] = {}
        try:
            body = response.json()
        except Exception:  # noqa: BLE001 - non-JSON error body
            body = {}
        result = (body.get("result") or {}) if isinstance(body, Mapping) else {}
        admission = result.get("admission") if isinstance(result, Mapping) else None
        return VoiceTurnOutcome(
            accepted=response.status_code == 200,
            status_code=response.status_code,
            text=str(result.get("text") or "") if isinstance(result, Mapping) else "",
            admission=admission if isinstance(admission, Mapping) else {},
            speech_end_to_transcript_ms=None,
            transcript_to_first_feedback_ms=elapsed_ms,
            error=None if response.status_code == 200 else response.text[:300],
        )

    async def stop(self) -> None:
        if self._client_cm is not None:
            await self._client_cm.__aexit__(None, None, None)
            self._client_cm = None
            self._client = None


def _SimpleNamespace(**kwargs: Any) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(**kwargs)


def _worker_runner(summary: str, config_root: Path) -> Any:
    """Fake background runner: drives the real worker tool through a short plan."""

    async def _run(record: Any, worker_tool: Any) -> str:
        from local_operator.harness.types import ToolContext

        target_app = record.target.app_id if record.target is not None else APP_NOTES
        ctx = ToolContext(session_id=record.session_id, memory_config_dir=str(config_root))
        for params in (
            {"op": "observe", "mode": "ax", "app_id": target_app},
            {
                "op": "act",
                "app_id": target_app,
                "action": {"kind": "type", "text": "Bench Notes"},
                "settle": "none",
            },
            {
                "op": "act",
                "app_id": target_app,
                "action": {"kind": "key", "keys": ["meta", "s"]},
                "settle": "none",
            },
        ):
            result = await worker_tool.execute("worker-step", params, None, None, ctx)
            if getattr(result, "is_error", False):
                details = result.details if isinstance(result.details, Mapping) else {}
                text = " ".join(str(getattr(item, "text", item)) for item in (result.content or []))
                # A failed worker step must fail the worker, not report completed.
                raise RuntimeError(
                    f"worker step op={params.get('op')} failed "
                    f"(code={details.get('code')}): {text[:200]}"
                )
        return summary

    return _run


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class BenchRun:
    receipt: dict[str, Any]
    markdown: str
    receipts_dir: Path
    json_path: Path
    markdown_path: Path
    comparison: dict[str, Any] | None = None
    exit_code: int = 0


@dataclass
class _Roots:
    workdir: Path
    config_root: Path
    receipts_dir: Path


def _prepare_roots(workdir: Path | None, receipts_dir: Path | None) -> _Roots:
    # Resolve the temp root: on macOS mkdtemp returns a /var/folders/... path
    # that walks through the /var symlink, and Guard's fail-closed seal check
    # (O_NOFOLLOW root walk) then treats the bench session as sealed.
    # Default receipts live in the user's REAL config root, captured before HOME
    # is redirected: the scratch workdir is removed at the end of the run, so a
    # receipt written under it would be deleted before it is written.
    real_config_root = Path(
        os.environ.get("LOCAL_OPERATOR_CONFIG_DIR") or (Path.home() / ".local-operator")
    )
    root = (
        Path(workdir).resolve()
        if workdir
        else Path(tempfile.mkdtemp(prefix="lop-bench-v2-")).resolve()
    )
    config_root = root / ".local-operator"
    config_root.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(root)
    os.environ["LOCAL_OPERATOR_CONFIG_DIR"] = str(config_root)
    receipts = (
        Path(receipts_dir).resolve()
        if receipts_dir
        else real_config_root.resolve() / "bench" / "receipts"
    )
    receipts.mkdir(parents=True, exist_ok=True)
    return _Roots(workdir=root, config_root=config_root, receipts_dir=receipts)


def _is_within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


async def run_bench(
    *,
    smoke: bool = False,
    scenarios: Sequence[str] | None = None,
    receipts_dir: Path | None = None,
    workdir: Path | None = None,
    baseline: Path | None = None,
    compare: bool = False,
    keep_root: bool = False,
) -> BenchRun:
    """Run the selected scenarios and write receipts.  Returns the full run."""
    selected = select_scenarios(smoke=smoke, names=scenarios)
    roots = _prepare_roots(workdir, receipts_dir)
    started = time.perf_counter()

    companion = FakeCompanion(roots.config_root)
    companion.start()
    meter = ModelCallMeter(cost_basis="fixture_rates")
    stages = StageMeter()
    model = FakeModelDriver(meter=meter)
    voice = VoiceIngressRig(roots.config_root)
    await voice.start()
    env = ToolBenchEnv(
        companion=companion,
        config_root=roots.config_root,
        workdir=roots.workdir,
        session_id="bench-v2-main",
        meter=meter,
        stages=stages,
        model=model,
        voice=voice,
        runner_factory=_worker_runner("Renamed and saved.", roots.config_root),
    )
    try:
        receipts = await run_scenarios(env, selected)
    finally:
        for session_env in list(env._shared_steps.envs):
            await session_env.aclose()
        await voice.stop()
        companion.stop()
        if not keep_root and workdir is None and not _is_within(roots.receipts_dir, roots.workdir):
            shutil.rmtree(roots.workdir, ignore_errors=True)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    receipt = build_receipt(
        tier="smoke" if smoke else "full",
        driver={
            "name": "bench_computer_v2",
            "companion": "fake",
            "model": "fake",
            "voice": "real-router-fake-pool",
            "python": sys.version.split()[0],
        },
        receipts=receipts,
        stages=stages,
        meter=meter,
        elapsed_ms=elapsed_ms,
    )
    markdown = render_markdown(receipt)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    json_path = roots.receipts_dir / f"receipt-{stamp}.json"
    markdown_path = roots.receipts_dir / f"receipt-{stamp}.md"
    json_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    markdown_path.write_text(markdown, encoding="utf-8")
    (roots.receipts_dir / "latest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    (roots.receipts_dir / "latest.md").write_text(markdown, encoding="utf-8")

    comparison: dict[str, Any] | None = None
    exit_code = 0
    # A green process exit is often the only signal seen by automation.
    # Unavailable live cases are expected in the mixed default inventory,
    # but explicitly requested or CI smoke cases must actually pass.
    require_all = bool(scenarios) or smoke
    if any(r.status == "failed" or (require_all and r.status == "skipped") for r in receipts):
        exit_code = 1
    if compare:
        if baseline is None:
            raise SystemExit("--compare requires --baseline FILE")
        base = json.loads(Path(baseline).read_text(encoding="utf-8"))
        comparison = compare_receipts(base, receipt)
        if not comparison["ok"]:
            exit_code = 2
    return BenchRun(
        receipt=receipt,
        markdown=markdown,
        receipts_dir=roots.receipts_dir,
        json_path=json_path,
        markdown_path=markdown_path,
        comparison=comparison,
        exit_code=exit_code,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local Operator Computer v2 end-to-end benchmark harness (§4.13)"
    )
    parser.add_argument("--smoke", action="store_true", help="CI-friendly smoke subset only")
    parser.add_argument(
        "--scenario",
        action="append",
        default=None,
        metavar="NAME",
        help="Run only this scenario (repeatable)",
    )
    parser.add_argument(
        "--receipts-dir",
        type=Path,
        default=None,
        help="Where receipts are stored (default: <scratch config root>/bench/receipts)",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Scratch HOME / config root (default: a fresh temp directory)",
    )
    parser.add_argument(
        "--baseline", type=Path, default=None, help="Stored receipt to diff against"
    )
    parser.add_argument(
        "--compare", action="store_true", help="Diff against --baseline; non-zero on regression"
    )
    parser.add_argument(
        "--json-out", type=Path, default=None, help="Also copy the receipt JSON here"
    )
    parser.add_argument("--md-out", type=Path, default=None, help="Also copy the Markdown here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.compare and args.baseline is None:
        raise SystemExit("--compare requires --baseline FILE")
    run = asyncio.run(
        run_bench(
            smoke=args.smoke,
            scenarios=args.scenario,
            receipts_dir=args.receipts_dir,
            workdir=args.workdir,
            baseline=args.baseline,
            compare=args.compare,
        )
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(run.receipt, indent=2), encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(run.markdown, encoding="utf-8")
    print(run.markdown)
    print(f"receipts: {run.json_path} | {run.markdown_path}")
    if run.comparison is not None:
        comp = run.comparison
        print(
            "baseline compare: "
            f"ok={comp['ok']} regressions={len(comp['regressions'])} "
            f"improvements={len(comp['improvements'])} new={len(comp['new'])}"
        )
        for row in comp["regressions"]:
            print(
                f"  REGRESSION {row['name']}: {row['baseline']} -> {row['current']} {row['detail']}"
            )
    return run.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
