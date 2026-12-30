"""Shared real loopback HTTP/1.1 ``proto: 1`` mock companion for tests."""

from __future__ import annotations

import base64
import hmac
import json
import os
import secrets
import socket
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use import state as state_store
from local_operator.computer_use.protocol import (
    HEADER_CONTROL_KEY,
    HEADER_INSTANCE_ID,
    HEADER_SESSION_KEY,
    PROTO_VERSION,
    decode_strict_json,
)


def make_tiny_png_b64(
    width: int = 8, height: int = 8, color: tuple[int, int, int] = (24, 120, 210)
) -> str:
    """Create a valid minimal PNG image (8x8 RGB) encoded as base64."""
    from PIL import Image

    buf = BytesIO()
    img = Image.new("RGB", (width, height), color=color)
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class MockComputerHostServer:
    """Real loopback HTTP/1.1 ``127.0.0.1:0`` ``proto: 1`` test server."""

    def __init__(
        self,
        config_root: Path,
        *,
        instance_id: str | None = None,
        session_key: str | None = None,
        control_key: str | None = None,
    ) -> None:
        self.config_root = config_root
        self.instance_id = instance_id or uuid.uuid4().hex
        self.session_key = session_key or secrets.token_hex(32)
        self.control_key = control_key or secrets.token_hex(32)
        self.requests: list[dict[str, Any]] = []
        self.health_requests: int = 0
        self.active_lease: dict[str, Any] | None = None
        self.released_leases: list[str | None] = []
        self.fail_batch_at_index: int | None = None
        self.act_delay_s: float = 0.0
        self.drop_connection_on_act: bool = False
        self.user_interrupt_next_act: bool = False
        self.next_act_ok: bool = True
        self.next_act_details: dict[str, Any] = {"mock": True}
        self.next_act_inline_screenshot_b64: str | None = None
        self.next_act_screenshot_unchanged: bool = False
        self.next_batch_inline_screenshot_b64: str | None = None
        self.next_batch_screenshot_unchanged: bool = False
        self.next_observe_overrides: list[dict[str, Any]] = []
        self.next_observe_error: tuple[int, str, str, dict[str, Any]] | None = None
        self.permissions: dict[str, str] = {
            "accessibility": "granted",
            "screen_recording": "granted",
            "microphone": "not_determined",
            "input": "granted",
        }
        self.support_cursor_state: bool = True
        self.cursor_states: list[dict[str, Any]] = []
        # Advertised host capabilities (tests can drop entries to model older
        # companions and call publish_state() to refresh host.json).
        self.advertised_capabilities: list[str] = sorted(state_store.KNOWN_CAPABILITIES)
        # Optional logical capture_bounds emitted on un-cropped window captures
        # (mirrors Swift companions that always report their logical span).
        self.default_capture_bounds: dict[str, Any] | None = None
        self.guide_calls: list[dict[str, Any]] = []
        self.windows_created: int = 0
        self.focus_changes: int = 0
        self._obs_counter = 0
        self._tiny_png_b64 = make_tiny_png_b64(16, 10)

        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_session_key(self) -> bool:
                key = self.headers.get(HEADER_SESSION_KEY, "")
                return bool(key) and hmac.compare_digest(key, owner.session_key)

            def do_GET(self) -> None:  # noqa: N802
                if self.path != "/health":
                    self._send_json(404, {"ok": False})
                    return
                owner.health_requests += 1
                if not self._check_session_key():
                    self._send_json(
                        401,
                        {
                            "proto": PROTO_VERSION,
                            "ok": False,
                            "error": {"code": "unauthorized", "message": "invalid session key"},
                        },
                    )
                    return
                self._send_json(
                    200,
                    {
                        "proto": PROTO_VERSION,
                        "ok": True,
                        "host": "computer",
                        "instance_id": owner.instance_id,
                        "ready": True,
                    },
                )

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_session_key():
                    self._send_json(
                        401,
                        {
                            "proto": PROTO_VERSION,
                            "instance_id": owner.instance_id,
                            "request_id": "auth",
                            "ok": False,
                            "error": {
                                "code": "unauthorized",
                                "message": "invalid session key",
                                "retryable": False,
                                "details": {},
                            },
                        },
                    )
                    return
                inst = self.headers.get(HEADER_INSTANCE_ID, "")
                if not hmac.compare_digest(inst, owner.instance_id):
                    self._send_json(
                        409,
                        {
                            "proto": PROTO_VERSION,
                            "instance_id": owner.instance_id,
                            "request_id": "inst",
                            "ok": False,
                            "error": {
                                "code": "instance_mismatch",
                                "message": "instance_id mismatch",
                                "retryable": True,
                                "details": {},
                            },
                        },
                    )
                    return

                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    env = decode_strict_json(raw)
                except ValueError as exc:
                    self._send_json(
                        400,
                        {
                            "proto": PROTO_VERSION,
                            "instance_id": owner.instance_id,
                            "request_id": "invalid",
                            "ok": False,
                            "error": {
                                "code": "invalid_request",
                                "message": str(exc),
                                "retryable": False,
                                "details": {},
                            },
                        },
                    )
                    return

                req_id = str(env.get("request_id", "req"))
                source = env.get("invocation_source")
                params = env.get("params") or {}
                owner.requests.append(
                    {
                        "path": self.path,
                        "headers": dict(self.headers.items()),
                        "envelope": env,
                    }
                )

                # Private direct-control channel enforcement
                control_required = self.path in {
                    "/hud/show",
                    "/hud/hide",
                    "/hud/display",
                    "/voice/toggle",
                    "/restart",
                } or (self.path == "/permissions/guide" and bool(params.get("open")))
                if control_required:
                    ctrl_hdr = self.headers.get(HEADER_CONTROL_KEY, "")
                    if source != "direct_ui" or not hmac.compare_digest(
                        ctrl_hdr, owner.control_key
                    ):
                        self._send_json(
                            403,
                            {
                                "proto": PROTO_VERSION,
                                "instance_id": owner.instance_id,
                                "request_id": req_id,
                                "ok": False,
                                "error": {
                                    "code": "source_forbidden",
                                    "message": "direct_ui + control key required",
                                    "retryable": False,
                                    "details": {},
                                },
                            },
                        )
                        return

                status_code, payload = owner._dispatch(self.path, env)
                if status_code == -1:
                    # Simulate mid-request abrupt disconnect after delivery.
                    self.connection.close()
                    return
                self._send_json(status_code, payload)

        self._active_sockets_lock = threading.Lock()
        self._active_sockets: set[socket.socket] = set()
        self._handler_threads: list[threading.Thread] = []

        class _CleanThreadingHTTPServer(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

            def process_request(self, request: Any, client_address: Any) -> None:
                if isinstance(request, socket.socket):
                    with owner._active_sockets_lock:
                        owner._active_sockets.add(request)
                t = threading.Thread(
                    target=self.process_request_thread,
                    args=(request, client_address),
                    daemon=True,
                )
                with owner._active_sockets_lock:
                    owner._handler_threads.append(t)
                t.start()

            def shutdown_request(self, request: Any) -> None:
                if isinstance(request, socket.socket):
                    with owner._active_sockets_lock:
                        owner._active_sockets.discard(request)
                super().shutdown_request(request)

        self._server = _CleanThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.publish_state()

    def publish_state(self) -> state_store.ComputerHostState:
        rec = state_store.ComputerHostState(
            instance_id=self.instance_id,
            pid=os.getpid(),
            port=self.port,
            session_key=self.session_key,
            platform="darwin",
            arch="arm64",
            app_version="0.1.0-test",
            capabilities=sorted(self.advertised_capabilities),
        )
        state_store.publish(rec, self.config_root)
        return rec

    def _ok(self, req_id: str, result: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, {
            "proto": PROTO_VERSION,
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
        details: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        return status, {
            "proto": PROTO_VERSION,
            "instance_id": self.instance_id,
            "request_id": req_id,
            "ok": False,
            "error": {
                "code": code,
                "message": message,
                "retryable": retryable,
                "details": details or {},
            },
        }

    def _dispatch(self, path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req_id = str(env.get("request_id", "req"))
        params = env.get("params") or {}

        if path == "/status":
            return self._ok(
                req_id,
                {
                    "platform": "darwin",
                    "arch": "arm64",
                    "app_version": "0.1.0-test",
                    "capabilities": sorted(self.advertised_capabilities),
                    "permissions": dict(self.permissions),
                    "frontmost_app_id": "com.example.Notes",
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
                    "active_lease": self.active_lease,
                    "listening": False,
                    "capture_tier": 0,
                },
            )

        if path == "/apps":
            op = params.get("operation", "list")
            if op == "list":
                return self._ok(
                    req_id,
                    {
                        "apps": [
                            {
                                "app_id": "com.example.Notes",
                                "name": "Notes",
                                "pid": 4242,
                                "active": True,
                                "windows": [
                                    {
                                        "window_id": "w1",
                                        "app_id": "com.example.Notes",
                                        "title": "Untitled",
                                        "bounds": {"x": 10, "y": 20, "width": 800, "height": 500},
                                        "focused": True,
                                        "onscreen": True,
                                    }
                                ],
                            }
                        ],
                        "focused_window_id": "w1",
                    },
                )
            return self._ok(
                req_id,
                {"apps": [], "focused_window_id": "w1"},
            )

        if path == "/observe":
            if self.next_observe_error is not None:
                err_status, err_code, err_msg, err_details = self.next_observe_error
                self.next_observe_error = None
                return self._err(err_status, req_id, err_code, err_msg, details=err_details)
            self._obs_counter += 1
            obs_id = f"obs-{self._obs_counter}"
            mode = params.get("mode", "ax")
            raw_target = params.get("target")
            if raw_target is None and (
                mode == "screenshot" or (mode == "ocr" and params.get("display_id") is not None)
            ):
                target: dict[str, Any] | None = None
            else:
                target = raw_target or {"app_id": "com.example.Notes"}
            tree: dict[str, Any] | None = (
                None
                if (target is None and mode in {"screenshot", "ocr"})
                else {
                    "kind": (
                        "diff"
                        if mode == "ax_diff" and params.get("base_observation_id")
                        else "full"
                    ),
                    "base_observation_id": (
                        params.get("base_observation_id") if mode == "ax_diff" else None
                    ),
                    "nodes": [
                        {
                            "ref": "e1",
                            "parent": None,
                            "index": 0,
                            "role": "AXWindow",
                            "name": "Notes",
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
                    ],
                    "removed": [],
                    "truncated": False,
                }
            )
            frame: dict[str, Any] | None = None
            if mode in {"window_screenshot", "screenshot"}:
                geometry: dict[str, Any] = {
                    "native": {
                        "width": 1600,
                        "height": 1000,
                        "origin": "top_left",
                        "unit": "pixel",
                    },
                    "model_visible": {
                        "width": 800,
                        "height": 500,
                        "origin": "top_left",
                        "unit": "pixel",
                    },
                }
                crop = params.get("crop")
                if isinstance(crop, dict) and "width" in crop and "height" in crop:
                    # Mirror the Swift companion's capture geometry for a crop:
                    # capture_bounds = window origin + crop rect (logical points),
                    # native = crop * backing scale (2x), model_visible = crop points.
                    cx = float(crop.get("x", 0.0))
                    cy = float(crop.get("y", 0.0))
                    cw = max(1.0, float(crop["width"]))
                    ch = max(1.0, float(crop["height"]))
                    geometry = {
                        "native": {
                            "width": int(round(cw * 2.0)),
                            "height": int(round(ch * 2.0)),
                            "origin": "top_left",
                            "unit": "pixel",
                        },
                        "model_visible": {
                            "width": max(1, int(round(cw))),
                            "height": max(1, int(round(ch))),
                            "origin": "top_left",
                            "unit": "pixel",
                        },
                        "capture_bounds": {
                            "x": cx,
                            "y": cy,
                            "width": cw,
                            "height": ch,
                        },
                    }
                elif self.default_capture_bounds is not None:
                    geometry["capture_bounds"] = dict(self.default_capture_bounds)
                frame = {
                    "frame_id": f"frame-{self._obs_counter}",
                    "mime_type": "image/png",
                    "data_b64": self._tiny_png_b64,
                    "geometry": geometry,
                }
            obs_payload: dict[str, Any] = {
                "observation_id": obs_id,
                "target": target,
                "mode": mode,
                "captured_at": 1797350000.0 + self._obs_counter,
                "tree": tree,
                "frame": frame,
            }
            if self.next_observe_overrides:
                override = self.next_observe_overrides.pop(0)
                obs_payload.update(override)
            return self._ok(req_id, obs_payload)

        if path == "/act":
            if self.act_delay_s > 0:
                import time

                time.sleep(self.act_delay_s)
            if self.drop_connection_on_act:
                return -1, {}
            if self.user_interrupt_next_act:
                self.user_interrupt_next_act = False
                self.active_lease = None
                return self._err(409, req_id, "user_interrupted", "human input detected")
            action = params.get("action") or {}
            act_ok = self.next_act_ok
            act_details = dict(self.next_act_details)
            self.next_act_ok = True
            self.next_act_details = {"mock": True}
            receipt_payload: dict[str, Any] = {
                "action_kind": action.get("kind", "unknown"),
                "observation_id": action.get("observation_id", "obs-1"),
                "ok": act_ok,
                "elapsed_ms": 5.0,
                "settled": act_ok,
                "details": act_details,
            }
            if params.get("return_diff") and act_ok:
                self._obs_counter += 1
                new_obs_id = f"obs-{self._obs_counter}"
                receipt_payload["new_observation_id"] = new_obs_id
                receipt_payload["post_observation"] = {
                    "observation_id": new_obs_id,
                    "target": params.get("target") or {"app_id": "com.example.Notes"},
                    "mode": "ax_diff",
                    "captured_at": 1797350000.0 + self._obs_counter,
                    "tree": {
                        "kind": "diff",
                        "base_observation_id": action.get("observation_id", "obs-1"),
                        "nodes": [
                            {
                                "ref": "e9",
                                "parent": "e1",
                                "index": 1,
                                "role": "AXStaticText",
                                "name": "Saved",
                                "value": "Saved",
                                "enabled": True,
                                "focused": False,
                                "actions": [],
                                "redacted": False,
                            }
                        ],
                        "removed": [],
                        "truncated": False,
                    },
                    "frame": None,
                }
            if params.get("return_screenshot") and act_ok:
                unchanged = self.next_act_screenshot_unchanged
                inline_b64 = self.next_act_inline_screenshot_b64
                self.next_act_screenshot_unchanged = False
                self.next_act_inline_screenshot_b64 = None
                if unchanged:
                    receipt_payload["screenshot_unchanged"] = True
                if inline_b64 is not None:
                    self._obs_counter += 1
                    shot_obs_id = receipt_payload.get("new_observation_id") or (
                        f"obs-{self._obs_counter}"
                    )
                    shot_fid = f"frame-{self._obs_counter}"
                    receipt_payload["new_observation_id"] = shot_obs_id
                    receipt_payload["frame_id"] = shot_fid
                    receipt_payload["screenshot"] = {
                        "frame_id": shot_fid,
                        "mime_type": "image/png",
                        "data_b64": inline_b64,
                        "geometry": {
                            "native": {
                                "width": 1600,
                                "height": 1000,
                                "origin": "top_left",
                                "unit": "pixel",
                            },
                            "model_visible": {
                                "width": 800,
                                "height": 500,
                                "origin": "top_left",
                                "unit": "pixel",
                            },
                        },
                    }
            return self._ok(req_id, receipt_payload)

        if path == "/batch":
            actions = params.get("actions") or []
            receipts: list[dict[str, Any]] = []
            for idx, action in enumerate(actions):
                if self.fail_batch_at_index is not None and idx == self.fail_batch_at_index:
                    return self._err(
                        409,
                        req_id,
                        "batch_failed",
                        f"action at index {idx} failed",
                        details={
                            "receipts": receipts,
                            "completed": len(receipts),
                            "failed_index": idx,
                            "remaining": len(actions) - idx,
                        },
                    )
                receipts.append(
                    {
                        "action_kind": action.get("kind", "unknown"),
                        "observation_id": action.get("observation_id", "obs-1"),
                        "ok": True,
                        "elapsed_ms": 3.0,
                        "settled": True,
                        "details": {"index": idx},
                    }
                )
            batch_payload: dict[str, Any] = {
                "receipts": receipts,
                "completed": len(receipts),
                "failed_index": None,
                "remaining": 0,
            }
            if params.get("return_diff") and actions:
                self._obs_counter += 1
                new_obs_id = f"obs-{self._obs_counter}"
                batch_payload["post_observation"] = {
                    "observation_id": new_obs_id,
                    "target": params.get("target") or {"app_id": "com.example.Notes"},
                    "mode": "ax_diff",
                    "captured_at": 1797350000.0 + self._obs_counter,
                    "tree": {
                        "kind": "diff",
                        "base_observation_id": actions[0].get("observation_id", "obs-1"),
                        "nodes": [
                            {
                                "ref": "e10",
                                "parent": "e1",
                                "index": 2,
                                "role": "AXStaticText",
                                "name": "BatchDone",
                                "value": "BatchDone",
                                "enabled": True,
                                "focused": False,
                                "actions": [],
                                "redacted": False,
                            }
                        ],
                        "removed": [],
                        "truncated": False,
                    },
                    "frame": None,
                }
            if params.get("return_screenshot") and actions:
                unchanged = self.next_batch_screenshot_unchanged
                inline_b64 = self.next_batch_inline_screenshot_b64
                self.next_batch_screenshot_unchanged = False
                self.next_batch_inline_screenshot_b64 = None
                if unchanged:
                    batch_payload["screenshot_unchanged"] = True
                if inline_b64 is not None:
                    self._obs_counter += 1
                    shot_obs_id = f"obs-{self._obs_counter}"
                    shot_fid = f"frame-{self._obs_counter}"
                    batch_payload["observation_id"] = shot_obs_id
                    batch_payload["frame_id"] = shot_fid
                    batch_payload["screenshot"] = {
                        "frame_id": shot_fid,
                        "mime_type": "image/png",
                        "data_b64": inline_b64,
                        "geometry": {
                            "native": {
                                "width": 1600,
                                "height": 1000,
                                "origin": "top_left",
                                "unit": "pixel",
                            },
                            "model_visible": {
                                "width": 800,
                                "height": 500,
                                "origin": "top_left",
                                "unit": "pixel",
                            },
                        },
                    }
            return self._ok(req_id, batch_payload)

        if path == "/lease":
            op = params.get("operation")
            if op == "acquire":
                lease_id = f"lease-{uuid.uuid4().hex[:8]}"
                self.active_lease = {
                    "lease_id": lease_id,
                    "mode": params.get("mode", "input"),
                    "session_id": env.get("session_id"),
                    "worker_id": env.get("worker_id"),
                    "target": params.get("target"),
                    "acquired_at": 1797350000.0,
                    "expires_at": 1797350060.0,
                    "ttl_s": int(params.get("ttl_s") or 60),
                }
                return self._ok(req_id, {"lease_id": lease_id, "lease": self.active_lease})
            if op == "renew":
                return self._ok(
                    req_id,
                    {"lease_id": env.get("lease_id"), "lease": self.active_lease},
                )
            if op == "release":
                self.released_leases.append(env.get("lease_id"))
                self.active_lease = None
                return self._ok(req_id, {"lease_id": env.get("lease_id"), "lease": None})

        if path == "/permissions/guide":
            perm = str(params.get("permission", "accessibility"))
            opened = bool(params.get("open"))
            self.guide_calls.append({"permission": perm, "open": opened})
            return self._ok(
                req_id,
                {
                    "permission": perm,
                    "state": self.permissions.get(perm, "unknown"),
                    "opened": opened,
                    "restart_required": False,
                    "instructions": "Open Privacy & Security in System Settings.",
                },
            )

        if path == "/cursor/state":
            if not self.support_cursor_state:
                return self._err(404, req_id, "invalid_request", "unknown path /cursor/state")
            self.cursor_states.append(dict(params))
            return self._ok(req_id, {"supported": True, "mode": params.get("mode", "pointer")})

        if path == "/hud/show":
            self.windows_created += 1
            return self._ok(req_id, {"visible": True})

        return self._err(404, req_id, "invalid_request", f"unknown path {path}")

    def close(self) -> None:
        self._server.shutdown()
        # Close any keep-alive client sockets so handler threads unwind immediately.
        with self._active_sockets_lock:
            sockets = list(self._active_sockets)
            threads = list(self._handler_threads)
            self._active_sockets.clear()
            self._handler_threads.clear()
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        for t in threads:
            t.join(timeout=1.0)
        self._server.server_close()
        self._thread.join(timeout=2.0)
        state_store.remove(self.config_root)


@pytest.fixture()
def isolated_config_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "config"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    return root


@pytest.fixture()
def mock_computer_host(isolated_config_root: Path):
    server = MockComputerHostServer(isolated_config_root)
    try:
        yield server
    finally:
        server.close()
