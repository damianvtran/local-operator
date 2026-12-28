"""Cross-repo ``proto: 1`` wire contract tests between Swift companion & Core Python.

Validates realistic JSON payloads matching every Swift ``Codable`` struct emitted
by ``local-operator-ui``'s native ``Local Operator Computer`` companion against
Core's strict ``extra="forbid"`` Pydantic wire models.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from local_operator.computer_use.backend import (
    ComputerHostClient,
    _serialize_action_for_host,
)
from local_operator.computer_use.protocol import (
    PROTO_VERSION,
    App,
    AxAction,
    BatchResult,
    ClickAction,
    ComputerAction,
    CoordinateSpace,
    DoubleClickAction,
    DragAction,
    ErrorCode,
    FrameGeometry,
    HostStatusResult,
    KeyAction,
    LeaseInfo,
    Observation,
    ObserveParams,
    OcrBlock,
    PasteTextAction,
    Permissions,
    Point,
    Receipt,
    RecordStartResult,
    RecordStatusResult,
    RecordStopResult,
    Rect,
    RpcErrorResponse,
    RpcSuccessResponse,
    ScrollAction,
    StreamFrameItem,
    StreamTelemetry,
    TypeAction,
    WaitAction,
    WaitUntilAction,
    Window,
    format_permissions,
    parse_response_bytes,
    validate_action_for_observation,
)
from local_operator.computer_use.system1 import NormalizedBox, map_normalized_box
from local_operator.computer_use.tool import ComputerParams, _strip_frame_b64


def test_permissions_accept_device_control_and_tolerate_newer_companions() -> None:
    """``/status.permissions`` may gain keys/states from a newer companion."""
    # New companion (UI PR #2784): the added ``device_control`` key decodes and is shown.
    status = HostStatusResult.model_validate(
        {
            "platform": "darwin",
            "arch": "arm64",
            "permissions": {
                "accessibility": "granted",
                "screen_recording": "granted",
                "microphone": "not_determined",
                "input": "granted",
                "device_control": "denied",
            },
        }
    )
    assert status.permissions.device_control == "denied"
    assert "device_control=denied" in format_permissions(status.permissions)

    # Older companion (no ``device_control``): absent key reads as unknown.
    legacy = Permissions.model_validate({"accessibility": "granted"})
    assert legacy.device_control == "unknown"
    assert "device_control=unknown" in format_permissions(legacy)

    # A state this harness does not know yet degrades to unknown instead of
    # failing the strict wire model (which would break the whole /status probe).
    drifted = Permissions.model_validate({"device_control": "limited"})
    assert drifted.device_control == "unknown"

    # Raw /status mappings newer than PERMISSION_NAMES still surface their keys.
    rendered = format_permissions({"device_control": "granted", "future_permission": "denied"})
    assert "device_control=granted" in rendered
    assert "future_permission=denied" in rendered

    # The permissions_guide op accepts the new permission name.
    assert ComputerParams(op="permissions_guide", permission="device_control").permission == (
        "device_control"
    )


def _envelope_ok(result: dict[str, Any], *, req_id: str = "req-1") -> bytes:
    return json.dumps(
        {
            "proto": PROTO_VERSION,
            "instance_id": "inst-swift-01",
            "request_id": req_id,
            "ok": True,
            "result": result,
        }
    ).encode("utf-8")


def _envelope_err(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
    req_id: str = "req-err-1",
) -> bytes:
    return json.dumps(
        {
            "proto": PROTO_VERSION,
            "instance_id": "inst-swift-01",
            "request_id": req_id,
            "ok": False,
            "error": {
                "code": code,
                "message": message,
                "retryable": retryable,
                "details": details or {},
            },
        }
    ).encode("utf-8")


def _swift_geometry(*, with_capture_bounds: bool = True) -> dict[str, Any]:
    geo: dict[str, Any] = {
        "native": {"width": 2880, "height": 1800, "origin": "top_left", "unit": "pixel"},
        "model_visible": {"width": 1440, "height": 900, "origin": "top_left", "unit": "pixel"},
    }
    if with_capture_bounds:
        geo["capture_bounds"] = {"x": 184.0, "y": 95.0, "width": 1440.0, "height": 900.0}
    return geo


def test_swift_observation_ax_and_ax_diff() -> None:
    ax_raw = _envelope_ok(
        {
            "observation_id": "obs-ax-1",
            "target": {"app_id": "com.apple.Notes", "window_id": "win-101"},
            "captured_at": 1797350001.25,
            "mode": "ax",
            "window_title": "Meeting Notes",
            "secure_input": False,
            "tree": {
                "kind": "full",
                "base_observation_id": None,
                "nodes": [
                    {
                        "ref": "e1",
                        "parent": None,
                        "index": 0,
                        "role": "AXWindow",
                        "name": "Meeting Notes",
                        "enabled": True,
                        "focused": True,
                        "bounds": {"x": 184.0, "y": 95.0, "width": 1440.0, "height": 900.0},
                        "actions": ["raise"],
                        "redacted": False,
                    }
                ],
                "removed": [],
                "truncated": False,
            },
        }
    )
    resp = parse_response_bytes(ax_raw)
    assert isinstance(resp, RpcSuccessResponse)
    obs = Observation.model_validate(resp.result)
    assert obs.mode == "ax"
    assert obs.tree is not None and obs.tree.kind == "full"

    diff_raw = _envelope_ok(
        {
            "observation_id": "obs-ax-2",
            "target": {"app_id": "com.apple.Notes", "window_id": "win-101"},
            "captured_at": 1797350002.5,
            "mode": "ax_diff",
            "tree": {
                "kind": "diff",
                "base_observation_id": "obs-ax-1",
                "nodes": [
                    {
                        "ref": "e2",
                        "parent": "e1",
                        "index": 1,
                        "role": "AXButton",
                        "name": "Allow",
                        "actions": ["press"],
                    }
                ],
                "removed": [],
                "truncated": False,
            },
        }
    )
    diff_resp = parse_response_bytes(diff_raw)
    assert isinstance(diff_resp, RpcSuccessResponse)
    diff_obs = Observation.model_validate(diff_resp.result)
    assert diff_obs.mode == "ax_diff"
    assert diff_obs.tree is not None and diff_obs.tree.base_observation_id == "obs-ax-1"


def test_swift_window_screenshot_with_capture_bounds_and_projection() -> None:
    payload = _envelope_ok(
        {
            "observation_id": "obs-win-1",
            "target": {"app_id": "com.apple.TextEdit", "window_id": "win-42"},
            "captured_at": 1797350010.0,
            "mode": "window_screenshot",
            "frame": {
                "frame_id": "frm-42",
                "mime_type": "image/jpeg",
                "data_b64": "AAAA",
                "sha256": "deadbeef" * 8,
                "geometry": _swift_geometry(with_capture_bounds=True),
            },
        }
    )
    resp = parse_response_bytes(payload)
    assert isinstance(resp, RpcSuccessResponse)
    obs = Observation.model_validate(resp.result)
    assert obs.frame is not None
    assert obs.frame.geometry.capture_bounds == Rect(x=184.0, y=95.0, width=1440.0, height=900.0)

    # Verify _resolve_coordinate_span prefers capture_bounds for screen_point projection.
    box = NormalizedBox(top=0.5, bottom=0.5, left=0.5, right=0.5)
    screen_pt, screen_box = map_normalized_box(box, frame_geometry=obs.frame.geometry)
    assert screen_pt == (184 + 720, 95 + 450)
    assert screen_box == Rect(x=904.0, y=545.0, width=0.0, height=0.0)

    # Backwards-compat fallback when capture_bounds is None uses origin_x/y + crop_rect.
    legacy_geo = FrameGeometry(
        native=CoordinateSpace(width=2880, height=1800),
        model_visible=CoordinateSpace(width=1440, height=900),
        origin_x=100.0,
        origin_y=50.0,
        crop_rect=Rect(x=20.0, y=30.0, width=400.0, height=200.0),
    )
    legacy_pt, _ = map_normalized_box(box, frame_geometry=legacy_geo)
    assert legacy_pt == (320, 180)


def test_swift_screenshot_and_ocr_modes_and_combined_include_ocr() -> None:
    # Full screenshot mode
    ss_obs = Observation.model_validate(
        {
            "observation_id": "obs-ss-1",
            "target": {"app_id": "com.apple.Finder"},
            "captured_at": 1797350011.0,
            "mode": "screenshot",
            "frame": {
                "frame_id": "frm-ss-1",
                "mime_type": "image/jpeg",
                "data_b64": "AAAA",
                "geometry": _swift_geometry(with_capture_bounds=True),
            },
        }
    )
    assert ss_obs.mode == "screenshot"

    sample_block = {
        "text": "Allow",
        "confidence": 0.98,
        "bounds": {"x": 612.0, "y": 480.0, "width": 68.0, "height": 24.0},
        "normalized_bounds": {"x": 0.425, "y": 0.533, "width": 0.047, "height": 0.027},
        "desktop_bounds": {"x": 796.0, "y": 575.0, "width": 68.0, "height": 24.0},
    }

    # mode="ocr" with data_b64 omitted (tiny payload, cached frame_id still clickable!)
    ocr_only_resp = parse_response_bytes(
        _envelope_ok(
            {
                "observation_id": "obs-ocr-1",
                "target": {"app_id": "com.apple.Notes", "window_id": "win-1"},
                "captured_at": 1797350012.0,
                "mode": "ocr",
                "frame": {
                    "frame_id": "frm-ocr-1",
                    "mime_type": "image/png",
                    "sha256": "abcd" * 16,
                    "geometry": _swift_geometry(with_capture_bounds=True),
                },
                "ocr_blocks": [sample_block],
                "ocr_latency_ms": 84.3,
            }
        )
    )
    assert isinstance(ocr_only_resp, RpcSuccessResponse)
    ocr_obs = Observation.model_validate(ocr_only_resp.result)
    assert ocr_obs.mode == "ocr"
    assert ocr_obs.frame is not None and ocr_obs.frame.data_b64 is None
    assert ocr_obs.ocr_blocks is not None and len(ocr_obs.ocr_blocks) == 1
    assert isinstance(ocr_obs.ocr_blocks[0], OcrBlock)
    assert ocr_obs.ocr_blocks[0].text == "Allow"
    assert ocr_obs.ocr_latency_ms == pytest.approx(84.3)
    # ClickAction validates cleanly against data_b64=None OCR frame!
    validate_action_for_observation(
        ClickAction(observation_id="obs-ocr-1", frame_id="frm-ocr-1", x=646, y=492),
        ocr_obs,
    )

    # window_screenshot + include_ocr=True returns BOTH frame.data_b64 and ocr_blocks
    combined_obs = Observation.model_validate(
        {
            "observation_id": "obs-combo-1",
            "target": {"app_id": "com.apple.Notes", "window_id": "win-1"},
            "captured_at": 1797350013.0,
            "mode": "window_screenshot",
            "frame": {
                "frame_id": "frm-combo-1",
                "mime_type": "image/jpeg",
                "data_b64": "AAAA",
                "geometry": _swift_geometry(with_capture_bounds=True),
            },
            "ocr_blocks": [sample_block],
            "ocr_latency_ms": 91.5,
        }
    )
    assert combined_obs.frame is not None and combined_obs.frame.data_b64 == "AAAA"
    assert combined_obs.ocr_blocks is not None and len(combined_obs.ocr_blocks) == 1

    # ObserveParams supports mode="ocr", include_ocr, and max_frames
    obs_params = ObserveParams.model_validate(
        {
            "target": {"app_id": "com.apple.Notes", "window_id": "win-1"},
            "mode": "ocr",
            "include_ocr": True,
            "max_frames": 4,
        }
    )
    assert obs_params.mode == "ocr"
    assert obs_params.include_ocr is True
    assert obs_params.max_frames == 4


def test_swift_stream_frames_with_wrapped_items_and_telemetry() -> None:
    stream_resp = parse_response_bytes(
        _envelope_ok(
            {
                "observation_id": "obs-stream-1",
                "target": {"app_id": "com.apple.Notes", "window_id": "win-1"},
                "captured_at": 1797350020.0,
                "mode": "stream_frames",
                "frames": [
                    {
                        "seq": 41,
                        "pts_ns": 1000000000,
                        "captured_at": 1797350019.9,
                        "frame": {
                            "frame_id": "sf-41",
                            "mime_type": "image/jpeg",
                            "data_b64": "SECRETB64",
                            "geometry": _swift_geometry(with_capture_bounds=True),
                        },
                    },
                    {
                        "seq": 42,
                        "pts_ns": 1066666666,
                        "captured_at": 1797350020.0,
                        "frame": {
                            "frame_id": "sf-42",
                            "mime_type": "image/jpeg",
                            "data_b64": "SECRETB64_2",
                            "geometry": _swift_geometry(with_capture_bounds=True),
                        },
                    },
                ],
                "stream_telemetry": {
                    "delivered_fps": 14.8,
                    "target_fps": 15,
                    "latest_seq": 42,
                    "dropped_ring_overwrite": 2,
                    "dropped_secure_input": 0,
                    "capture_to_encode_ms": 6.4,
                    "ring_bytes": 1843200,
                    "paused": False,
                },
            }
        )
    )
    assert isinstance(stream_resp, RpcSuccessResponse)
    obs = Observation.model_validate(stream_resp.result)
    assert obs.frames is not None and len(obs.frames) == 2
    assert isinstance(obs.frames[0], StreamFrameItem)
    assert isinstance(obs.frames[1], StreamFrameItem)
    assert obs.frames[1].seq == 42
    assert obs.frames[1].frame.frame_id == "sf-42"
    assert isinstance(obs.stream_telemetry, StreamTelemetry)
    assert obs.stream_telemetry.delivered_fps == pytest.approx(14.8)
    assert obs.stream_telemetry.latest_seq == 42
    assert obs.stream_telemetry.dropped_ring_overwrite == 2
    assert obs.stream_telemetry.capture_to_encode_ms == pytest.approx(6.4)
    assert obs.stream_telemetry.ring_bytes == 1843200

    # Pointer validation unwraps StreamFrameItem cleanly.
    validate_action_for_observation(
        ClickAction(observation_id="obs-stream-1", frame_id="sf-42", x=100, y=200),
        obs,
    )

    # _strip_frame_b64 strips base64 from nested StreamFrameItem.frame too.
    dumped = _strip_frame_b64(obs.model_dump(mode="json"))
    assert "SECRETB64" not in json.dumps(dumped)


def test_swift_status_apps_windows_lease_receipt_batch_and_recording_structs() -> None:
    status = HostStatusResult.model_validate(
        {
            "platform": "darwin",
            "arch": "arm64",
            "app_version": "0.128.0",
            "capabilities": [
                "ax",
                "ax_diff",
                "window_screenshot",
                "input",
                "batch",
                "lease",
                "background_ax",
                "screen_recording_video",
                "stream_frames",
                "vision_ocr",
            ],
            "permissions": {
                "accessibility": "granted",
                "screen_recording": "granted",
                "microphone": "not_determined",
                "input": "granted",
            },
            "frontmost_app_id": "com.apple.Notes",
            "displays": [
                {
                    "display_id": "display-1",
                    "bounds": {"x": 0.0, "y": 0.0, "width": 1728.0, "height": 1117.0},
                    "native_width": 3456,
                    "native_height": 2234,
                    "scale_x": 2.0,
                    "scale_y": 2.0,
                }
            ],
            "active_lease": {
                "lease_id": "lease-99",
                "mode": "input",
                "session_id": "sess-1",
                "turn_id": "turn-1",
                "worker_id": None,
                "target": {"app_id": "com.apple.Notes", "window_id": "win-1"},
                "acquired_at": 1797350000.0,
                "expires_at": 1797350060.0,
                "ttl_s": 60,
                "interrupted": False,
            },
            "listening": False,
            "capture_tier": 1,
        }
    )
    assert "vision_ocr" in status.capabilities
    assert isinstance(status.active_lease, LeaseInfo)

    app = App.model_validate(
        {
            "app_id": "com.apple.Notes",
            "name": "Notes",
            "pid": 1234,
            "frontmost": True,
            "windows": [
                {
                    "window_id": "win-1",
                    "title": "Scratchpad",
                    "bounds": {"x": 100.0, "y": 80.0, "width": 900.0, "height": 640.0},
                    "focused": True,
                    "minimized": False,
                    "onscreen": True,
                    "is_main": True,
                    "has_ax_window": True,
                    "layer": 0,
                },
                {
                    "window_id": "win-2",
                    "title": "Other Space",
                    "bounds": {"x": 0.0, "y": 0.0, "width": 800.0, "height": 500.0},
                    "focused": False,
                    "minimized": False,
                    "onscreen": False,
                    "is_main": False,
                    "has_ax_window": False,
                    "layer": 0,
                },
            ],
        }
    )
    assert isinstance(app.windows[0], Window)
    assert app.windows[0].is_main is True
    assert app.windows[0].has_ax_window is True
    assert app.windows[0].layer == 0
    assert app.windows[1].onscreen is False

    receipt = Receipt.model_validate(
        {
            "action_kind": "drag",
            "observation_id": "obs-win-1",
            "ok": True,
            "elapsed_ms": 42.5,
            "settled": True,
            "new_observation_id": "obs-win-2",
            "details": {"synthetic": True},
            "drag_path_receipt": {
                "start": {"x": 10, "y": 20},
                "end": {"x": 200, "y": 240},
                "waypoint_count": 1,
                "steps_executed": 12,
                "released": True,
            },
        }
    )
    assert receipt.drag_path_receipt is not None
    assert receipt.drag_path_receipt.steps_executed == 12

    batch = BatchResult.model_validate(
        {
            "receipts": [receipt.model_dump(mode="json")],
            "completed": 1,
            "failed_index": None,
            "remaining": 0,
        }
    )
    assert batch.completed == 1

    rec_start = RecordStartResult.model_validate(
        {
            "recording_id": "rec-001",
            "path": "/tmp/demo.mp4",
            "events_path": "/tmp/demo.events.jsonl",
            "scope": "display",
            "app_id": None,
            "window_id": None,
            "width": 1920,
            "height": 1080,
            "fps": 30,
            "show_cursor": True,
            "timeout_s": 120,
            "max_bytes": 67108864,
            "started_at": 1797350000.0,
            "capture_bounds": {"x": 0.0, "y": 0.0, "width": 1728.0, "height": 1117.0},
            "backing_scale": 2.0,
        }
    )
    rec_stop = RecordStopResult.model_validate(
        {
            "recording_id": "rec-001",
            "path": "/tmp/demo.mp4",
            "events_path": "/tmp/demo.events.jsonl",
            "status": "stopped",
            "duration_s": 12.4,
            "frame_count": 372,
            "measured_fps": 30.0,
            "bytes": 4194304,
            "width": 1920,
            "height": 1080,
            "codec": "h264",
            "dropped_secure_frames": 0,
            "event_count": 18,
            "capture_bounds": {"x": 0.0, "y": 0.0, "width": 1728.0, "height": 1117.0},
            "backing_scale": 2.0,
        }
    )
    rec_status = RecordStatusResult.model_validate(
        {
            "active": False,
            "recording_id": None,
            "elapsed_s": 0.0,
            "frame_count": 0,
            "bytes": 0,
            "last_stopped": rec_stop.model_dump(mode="json"),
        }
    )
    assert rec_start.recording_id == "rec-001"
    assert rec_status.last_stopped is not None and rec_status.last_stopped.event_count == 18


def test_swift_error_envelopes_stale_observation_and_window_off_space() -> None:
    stale_resp = parse_response_bytes(
        _envelope_err(
            ErrorCode.STALE_OBSERVATION.value,
            "Target window is occluded at click point",
            retryable=True,
            details={
                "reason": "occluded",
                "target_pid": 4242,
                "frontmost_pid": 4242,
                "target_window_id": "win-101",
                "occluder_window_id": "win-999",
                "occluder_pid": 8888,
                "occluder_owner": "Finder",
                "occluder_layer": 0,
                "occluder_alpha": 1.0,
            },
        )
    )
    assert isinstance(stale_resp, RpcErrorResponse)
    assert stale_resp.error.code == "stale_observation"
    assert stale_resp.error.details["occluder_owner"] == "Finder"
    assert stale_resp.error.details["occluder_alpha"] == 1.0

    off_space_resp = parse_response_bytes(
        _envelope_err(
            ErrorCode.WINDOW_OFF_SPACE.value,
            "Window is on an inactive Space",
            retryable=True,
            details={
                "app_id": "com.apple.Safari",
                "window_id": "win-77",
                "sc_error_code": -3808,
                "reason": "window_not_on_current_space",
            },
        )
    )
    assert isinstance(off_space_resp, RpcErrorResponse)
    assert off_space_resp.error.code == "window_off_space"
    assert off_space_resp.error.retryable is True
    assert off_space_resp.error.details["sc_error_code"] == -3808


def test_wire_models_keep_extra_forbid_strictness() -> None:
    with pytest.raises(ValidationError):
        FrameGeometry.model_validate(
            {
                **_swift_geometry(),
                "unexpected_swift_field": True,
            }
        )
    with pytest.raises(ValidationError):
        OcrBlock.model_validate(
            {
                "text": "OK",
                "confidence": 1.5,  # out of [0, 1]
                "bounds": {"x": 0, "y": 0, "width": 10, "height": 10},
                "normalized_bounds": {"x": 0, "y": 0, "width": 0.1, "height": 0.1},
            }
        )


#: Exact ``checkAllowedKeys`` allowlists from Swift ``ComputerCore/Protocol.swift``.
_SWIFT_ACTION_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "click": frozenset({"kind", "observation_id", "frame_id", "x", "y", "button", "modifiers"}),
    "double_click": frozenset(
        {"kind", "observation_id", "frame_id", "x", "y", "button", "modifiers"}
    ),
    "drag": frozenset(
        {
            "kind",
            "observation_id",
            "frame_id",
            "start_x",
            "start_y",
            "end_x",
            "end_y",
            "button",
            "duration_ms",
            "modifiers",
            "waypoints",
        }
    ),
    "scroll": frozenset(
        {"kind", "observation_id", "frame_id", "x", "y", "delta_x", "delta_y", "modifiers"}
    ),
    "type": frozenset({"kind", "observation_id", "text"}),
    "key": frozenset({"kind", "observation_id", "keys", "phase"}),
    "paste_text": frozenset({"kind", "observation_id", "text", "keys", "clipboard_policy"}),
    "wait": frozenset({"kind", "observation_id", "duration_ms"}),
    "ax_action": frozenset({"kind", "observation_id", "ref", "ax_op", "value"}),
    "wait_until": frozenset(
        {"kind", "observation_id", "until", "match", "timeout_ms", "region", "threshold"}
    ),
}


def test_serialize_action_for_host_matches_swift_check_allowed_keys() -> None:
    """All 10 default actions emit only Swift-allowed keys; non-default overrides stay intact."""
    default_actions: list[ComputerAction] = [
        ClickAction(observation_id="obs-1", frame_id="frm-1", x=10, y=20),
        DoubleClickAction(observation_id="obs-1", frame_id="frm-1", x=10, y=20),
        DragAction(
            observation_id="obs-1",
            frame_id="frm-1",
            start_x=10,
            start_y=20,
            end_x=100,
            end_y=120,
        ),
        ScrollAction(observation_id="obs-1", frame_id="frm-1", x=10, y=20, delta_y=-120),
        TypeAction(observation_id="obs-1", text="hello"),
        KeyAction(observation_id="obs-1", keys=("return",)),
        PasteTextAction(
            observation_id="obs-1",
            text="hello",
            keys=("meta", "v"),
            clipboard_policy="overwrite",
        ),
        WaitAction(observation_id="obs-1", duration_ms=250),
        AxAction(observation_id="obs-1", ref="e1", ax_op="press"),
        WaitUntilAction(observation_id="obs-1", until="ax_change"),
    ]
    assert {a.kind for a in default_actions} == set(_SWIFT_ACTION_ALLOWED_KEYS)

    for action in default_actions:
        payload = _serialize_action_for_host(action)
        unexpected = set(payload) - _SWIFT_ACTION_ALLOWED_KEYS[action.kind]
        assert unexpected == set(), f"{action.kind} emitted keys rejected by Swift: {unexpected}"

    # Default KeyAction omits simultaneous=True while keeping Swift-accepted phase="press".
    key_default = _serialize_action_for_host(KeyAction(observation_id="obs-1", keys=("return",)))
    assert "simultaneous" not in key_default
    assert key_default["phase"] == "press"

    # Default DragAction omits cancel=False, and optional Swift-supported fields still serialize.
    drag_with_waypoints = _serialize_action_for_host(
        DragAction(
            observation_id="obs-1",
            frame_id="frm-1",
            start_x=10,
            start_y=20,
            end_x=100,
            end_y=120,
            modifiers=("shift",),
            waypoints=[Point(x=50, y=60)],
        )
    )
    assert "cancel" not in drag_with_waypoints
    assert set(drag_with_waypoints) <= _SWIFT_ACTION_ALLOWED_KEYS["drag"]

    # Explicit non-default overrides remain preserved on the wire for capable hosts.
    key_ordered = _serialize_action_for_host(
        KeyAction(observation_id="obs-1", keys=("shift", "a"), phase="down", simultaneous=False)
    )
    assert key_ordered["simultaneous"] is False
    assert key_ordered["phase"] == "down"

    drag_cancel = _serialize_action_for_host(
        DragAction(
            observation_id="obs-1",
            frame_id="frm-1",
            start_x=10,
            start_y=20,
            end_x=100,
            end_y=120,
            cancel=True,
        )
    )
    assert drag_cancel["cancel"] is True


@pytest.mark.asyncio
async def test_client_act_and_batch_use_host_action_serialization() -> None:
    """Both ComputerHostClient.act and .batch strip default simultaneous/cancel on wire."""
    captured: list[tuple[str, dict[str, Any]]] = []
    client = ComputerHostClient(verify_codesign=False)

    async def _fake_call(endpoint: str, params: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        captured.append((endpoint, dict(params)))
        if endpoint == "/act":
            return {"action_kind": "key", "observation_id": "obs-1", "ok": True, "elapsed_ms": 1.0}
        return {"receipts": [], "completed": 2, "failed_index": None, "remaining": 0}

    client.call = _fake_call  # type: ignore[method-assign]
    client._validate_actions_for_host = lambda _actions: None  # type: ignore[method-assign]
    try:
        key_action = KeyAction(observation_id="obs-1", keys=("return",))
        drag_action = DragAction(
            observation_id="obs-1",
            frame_id="frm-1",
            start_x=10,
            start_y=20,
            end_x=100,
            end_y=120,
        )
        await client.act(action=key_action, session_id="sess-wire")
        await client.batch(
            actions=[
                key_action,
                drag_action,
                KeyAction(observation_id="obs-1", keys=("shift",), simultaneous=False),
                DragAction(
                    observation_id="obs-1",
                    frame_id="frm-1",
                    start_x=10,
                    start_y=20,
                    end_x=100,
                    end_y=120,
                    cancel=True,
                ),
            ],
            session_id="sess-wire",
        )
    finally:
        await client.aclose()

    assert captured[0][0] == "/act"
    assert "simultaneous" not in captured[0][1]["action"]
    assert set(captured[0][1]["action"]) <= _SWIFT_ACTION_ALLOWED_KEYS["key"]

    assert captured[1][0] == "/batch"
    batch_actions = captured[1][1]["actions"]
    assert "simultaneous" not in batch_actions[0]
    assert "cancel" not in batch_actions[1]
    assert batch_actions[2]["simultaneous"] is False
    assert batch_actions[3]["cancel"] is True


@pytest.mark.asyncio
async def test_observe_params_and_client_display_scoped_wire_contract() -> None:
    """Display-scoped ObserveParams omits target cleanly for screenshot and display OCR."""
    # Valid display-scoped ObserveParams without target
    ss_primary = ObserveParams.model_validate({"mode": "screenshot"})
    assert ss_primary.target is None
    assert ss_primary.model_dump(mode="json", exclude_none=True) == {"mode": "screenshot"}

    ss_display = ObserveParams.model_validate({"mode": "screenshot", "display_id": "display-2"})
    assert ss_display.target is None
    assert ss_display.display_id == "display-2"

    ocr_display = ObserveParams.model_validate({"mode": "ocr", "display_id": "display-2"})
    assert ocr_display.target is None
    assert ocr_display.display_id == "display-2"

    # Modes requiring target MUST reject target=None (including ocr without display_id)
    for invalid_payload in (
        {"mode": "ax"},
        {"mode": "ax_diff"},
        {"mode": "window_screenshot"},
        {"mode": "stream_frames"},
        {"mode": "ocr"},
        {"mode": "ocr", "display_id": "   "},
    ):
        with pytest.raises(ValidationError):
            ObserveParams.model_validate(invalid_payload)

    # ComputerHostClient.observe(target=None, mode="screenshot") omits "target" on the wire
    captured: list[tuple[str, dict[str, Any]]] = []
    client = ComputerHostClient(verify_codesign=False)

    async def _fake_call(endpoint: str, params: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        captured.append((endpoint, dict(params)))
        return {
            "observation_id": "obs-disp-1",
            "target": None,
            "captured_at": 1797350030.0,
            "mode": params["mode"],
            "frame": {
                "frame_id": "frm-disp-1",
                "mime_type": "image/jpeg",
                "data_b64": "AAAA",
                "geometry": _swift_geometry(with_capture_bounds=True),
            },
        }

    client.call = _fake_call  # type: ignore[method-assign]
    try:
        obs1 = await client.observe(target=None, mode="screenshot", session_id="sess-wire")
        obs2 = await client.observe(
            target=None,
            mode="screenshot",
            display_id="display-2",
            session_id="sess-wire",
        )
        with pytest.raises(ValidationError):
            await client.observe(target=None, mode="ax", session_id="sess-wire")
    finally:
        await client.aclose()

    assert obs1.target is None and obs1.mode == "screenshot"
    assert obs2.target is None and obs2.mode == "screenshot"
    assert captured == [
        ("/observe", {"mode": "screenshot"}),
        ("/observe", {"mode": "screenshot", "display_id": "display-2"}),
    ]
