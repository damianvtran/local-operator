"""Stage C tests: Stage-0 hardware correctness, pipeline speedups, and
full Hardware & HFR Video protocol extensions."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from local_operator.computer_use import state as state_store
from local_operator.computer_use.backend import ComputerHostClient, ComputerHostError
from local_operator.computer_use.protocol import (
    CaptureStreamConfig,
    CoordinateSpace,
    DragAction,
    DragPathReceipt,
    ErrorCode,
    Frame,
    FrameGeometry,
    Identifier,
    KeyAction,
    LeaseParams,
    LeaseUpdateParams,
    Observation,
    ObserveParams,
    Point,
    Receipt,
    Rect,
    StreamTelemetry,
    Target,
    WaitUntilAction,
    validate_action,
    validate_action_for_observation,
)
from local_operator.computer_use.system1 import (
    NormalizedBox,
    System1VisualAdapter,
    VisualGroundingResult,
    suggested_drag_action,
    suggested_marquee_drag_action,
)
from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.trajectory import TrajectoryStore
from local_operator.computer_use.worker import (
    ComputerLease,
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)
from local_operator.harness.types import ToolContext


def _make_image_bytes(width: int, height: int, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(20, 80, 160)).save(buf, format=fmt)
    return buf.getvalue()


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _sample_geometry(mv_w: int = 800, mv_h: int = 600, nat_w: int = 1600, nat_h: int = 1200):
    return FrameGeometry(
        native=CoordinateSpace(width=nat_w, height=nat_h),
        model_visible=CoordinateSpace(width=mv_w, height=mv_h),
    )


class _StubHostClient:
    """In-memory stub for ComputerHostClient exercising tool.py end-to-end."""

    def __init__(self, *, platform: str = "darwin", capabilities: list[str] | None = None) -> None:
        self.platform = platform
        self.capabilities = capabilities or [
            "ax",
            "ax_diff",
            "window_screenshot",
            "input",
            "batch",
            "lease",
            "key_phases",
            "drag_waypoints",
            "stream_frames",
            "visual_wait",
            "jpeg_observe",
        ]
        self.observe_calls: list[dict[str, Any]] = []
        self.act_calls: list[dict[str, Any]] = []
        self.lease_acquire_calls: list[dict[str, Any]] = []
        self.lease_update_calls: list[dict[str, Any]] = []
        self.next_observation: Observation | None = None
        self.next_receipt: Receipt | None = None

    async def observe(self, **kwargs: Any) -> Observation:
        self.observe_calls.append(dict(kwargs))
        assert self.next_observation is not None
        return self.next_observation

    async def act(self, **kwargs: Any) -> Receipt:
        self.act_calls.append(dict(kwargs))
        action = kwargs["action"]
        if isinstance(action, KeyAction):
            from local_operator.computer_use.protocol import (
                unsupported_keys_for_platform,
            )

            bad = unsupported_keys_for_platform(action, self.platform)
            if bad:
                raise ComputerHostError(
                    ErrorCode.UNSUPPORTED_KEY.value,
                    f"Unsupported keys: {bad}",
                    http_status=400,
                )
        if self.next_receipt is not None:
            return self.next_receipt
        return Receipt(
            action_kind=action.kind,
            # The stub companion echoes the action's id; Receipt validates it, so
            # a frame-less action still fails here exactly as before.
            observation_id=cast(Identifier, action.observation_id),
            ok=True,
            elapsed_ms=2.0,
        )

    async def batch(self, **kwargs: Any) -> dict[str, Any]:
        return {"receipts": [], "completed": len(kwargs["actions"]), "remaining": 0}

    async def lease_acquire(self, **kwargs: Any) -> dict[str, Any]:
        self.lease_acquire_calls.append(dict(kwargs))
        return {
            "lease_id": "lease-abc123",
            "mode": kwargs["mode"],
            "ttl_s": kwargs.get("ttl_s") or 60,
        }

    async def lease_update(self, **kwargs: Any) -> dict[str, Any]:
        self.lease_update_calls.append(dict(kwargs))
        return {"lease_id": kwargs["lease_id"], "action": kwargs["action"], "ok": True}

    async def lease_release(self, **kwargs: Any) -> dict[str, Any]:
        return {"released": True}


def _make_controller(
    tmp_path: Path, client: _StubHostClient
) -> tuple[ComputerUseWorkerController, ComputerUseWorkerRecord, ToolContext]:
    sess_dir = tmp_path / "sessions" / "aabbccddeeff"
    sess_dir.mkdir(parents=True)
    controller = ComputerUseWorkerController(
        config_dir=tmp_path,
        session_dir=sess_dir,
        session_id="aabbccddeeff",
        client=client,  # type: ignore[arg-type]
    )
    traj = TrajectoryStore(sess_dir, "w1", "aabbccddeeff")
    worker_rec = ComputerUseWorkerRecord(
        worker_id="w1",
        session_id="aabbccddeeff",
        goal="test hardware",
        trajectory=traj,
        state="running",
        generation=1,
    )
    ctx = ToolContext(
        cwd=str(tmp_path),
        session_id="aabbccddeeff",
        session_dir=str(sess_dir),
        memory_config_dir=str(tmp_path),
    )
    return controller, worker_rec, ctx


# ---------------------------------------------------------------------------
# Stage-0(a): Secure Input visual refusal (fail closed)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_secure_input_active_refuses_visual_frame_and_stream_frames(tmp_path: Path) -> None:
    stub = _StubHostClient()
    controller, worker_rec, ctx = _make_controller(tmp_path, stub)
    tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_rec,
        controller_override=controller,
    )
    assert tool is not None

    jpg = _make_image_bytes(320, 240, fmt="JPEG")
    stub.next_observation = Observation(
        observation_id="obs_sec1",
        target=Target(app_id="com.apple.TextEdit"),
        mode="window_screenshot",
        secure_input=True,
        frame=Frame(
            frame_id="fr_sec1",
            mime_type="image/jpeg",
            data_b64=_b64(jpg),
            geometry=_sample_geometry(320, 240, 640, 480),
        ),
    )
    res = await tool.execute(
        "c1",
        {"op": "observe", "app_id": "com.apple.TextEdit", "mode": "window_screenshot"},
        None,
        None,
        ctx,
    )
    assert res.is_error is True
    assert res.details is not None
    assert res.details["code"] == ErrorCode.SECURE_INPUT_ACTIVE.value
    # Must NEVER cache the refused visual frame.
    assert controller.get_cached_observation("obs_sec1") is None

    # Same fail-closed check for mode='stream_frames'.
    stub.next_observation = Observation(
        observation_id="obs_sec2",
        target=Target(app_id="com.apple.TextEdit"),
        mode="stream_frames",
        secure_input=True,
        frames=(
            Frame(
                frame_id="fr_s1",
                mime_type="image/jpeg",
                data_b64=_b64(jpg),
                geometry=_sample_geometry(320, 240, 640, 480),
                seq=1,
                pts_ns=1000,
            ),
        ),
    )
    res2 = await tool.execute(
        "c2",
        {"op": "observe", "app_id": "com.apple.TextEdit", "mode": "stream_frames"},
        None,
        None,
        ctx,
    )
    assert res2.is_error is True
    assert res2.details is not None
    assert res2.details["code"] == ErrorCode.SECURE_INPUT_ACTIVE.value
    assert controller.get_cached_observation("obs_sec2") is None


# ---------------------------------------------------------------------------
# Stage-0(b) & (c): JPEG+max_edge passthrough, FrameGeometry resize sync,
# truthful artifact MIME/dimensions + trajectory artifact_ref
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_observe_passes_jpeg_max_edge_syncs_geometry_and_records_truthful_artifact(
    tmp_path: Path,
) -> None:
    stub = _StubHostClient()
    controller, worker_rec, ctx = _make_controller(tmp_path, stub)
    tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_rec,
        controller_override=controller,
    )
    assert tool is not None

    # Host sends a huge 2400x1800 PNG claiming model_visible=2400x1800; Python
    # bounds it down to max_edge -> FrameGeometry.model_visible MUST sync to
    # actual resized dimensions, while the saved raw artifact keeps truthful PNG
    # MIME + 2400x1800 dimensions and attaches artifact_ref to the trajectory!
    raw_png = _make_image_bytes(2400, 1800, fmt="PNG")
    stub.next_observation = Observation(
        observation_id="obs_big1",
        target=Target(app_id="com.apple.TextEdit"),
        mode="window_screenshot",
        frame=Frame(
            frame_id="fr_big1",
            mime_type="image/png",
            data_b64=_b64(raw_png),
            geometry=_sample_geometry(2400, 1800, 2400, 1800),
        ),
    )
    res = await tool.execute(
        "c3",
        {
            "op": "observe",
            "app_id": "com.apple.TextEdit",
            "mode": "window_screenshot",
            "display_id": "disp-1",
            "crop": {"x": 10, "y": 20, "width": 800, "height": 600},
            "jpeg_quality": 0.82,
        },
        None,
        None,
        ctx,
    )
    assert res.is_error is False
    # Native /observe received default format='jpeg' + bounded max_edge + display/crop!
    call = stub.observe_calls[-1]
    assert call["format"] == "jpeg"
    assert isinstance(call["max_edge"], int) and call["max_edge"] > 0
    assert call["display_id"] == "disp-1"
    assert call["crop"] == Rect(x=10, y=20, width=800, height=600)
    assert call["jpeg_quality"] == pytest.approx(0.82)

    # Cached observation geometry was truthfully synchronized to resized output size.
    cached = controller.get_cached_observation("obs_big1")
    assert cached is not None
    mv = cached["frame"]["geometry"]["model_visible"]
    assert max(mv["width"], mv["height"]) <= call["max_edge"]
    assert mv["width"] != 2400  # resized down from 2400

    # Trajectory observe event carries artifact_ref pointing to a real PNG artifact.
    qres = worker_rec.trajectory.query(tail=10)
    obs_ev = [e for e in qres.events if e.event_type == "observe"][-1]
    artifact_ref = obs_ev.data.get("artifact_ref")
    assert isinstance(artifact_ref, str) and artifact_ref.endswith(".png")
    assert Path(artifact_ref).exists()
    assert artifact_ref.endswith(".png")


# ---------------------------------------------------------------------------
# System 1: box_confidence gating, lazy b64_image, suggested_drag_action
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_system1_box_confidence_gating_lazy_b64_and_drag_helpers() -> None:
    png = _make_image_bytes(400, 300, fmt="PNG")

    # 1) Low box_confidence MUST fail closed even when present_confidence is 0.99.
    def _low_box_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14",
                "answers": {
                    "present": {"noul": 0.99},
                    "where": {
                        "box": {"top": 0.1, "bottom": 0.3, "left": 0.2, "right": 0.4},
                        "confidence": 0.35,
                    },
                },
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_low_box_handler))
    adapter = System1VisualAdapter(client=client)
    try:
        with patch.object(
            adapter._native_legs[0],
            "credential",
            return_value=pytest.importorskip("pydantic").SecretStr("tok"),
        ):
            res = await adapter.ground_target(
                png,
                "image/png",
                "Submit button",
                min_confidence=0.75,
                frame_geometry=_sample_geometry(400, 300, 800, 600),
            )
        assert res.found is False
        assert res.frame_point is None
        assert res.screen_point is None
        assert res.box_confidence == pytest.approx(0.35)
    finally:
        await client.aclose()

    # 2) suggested_drag_action + suggested_marquee_drag_action
    start = VisualGroundingResult(
        found=True,
        present_confidence=0.95,
        box_confidence=0.92,
        normalized_box=NormalizedBox(top=0.1, bottom=0.2, left=0.1, right=0.2),
        frame_point=(50, 40),
        screen_point=(100, 80),
    )
    end = VisualGroundingResult(
        found=True,
        present_confidence=0.95,
        box_confidence=0.92,
        normalized_box=NormalizedBox(top=0.7, bottom=0.8, left=0.7, right=0.8),
        frame_point=(300, 220),
        screen_point=(600, 440),
    )
    drag = suggested_drag_action(
        start,
        end,
        observation_id="obs_1",
        frame_id="fr_1",
        waypoints=[{"x": 150, "y": 120}],
    )
    assert drag is not None
    parsed_drag = validate_action(drag)
    assert isinstance(parsed_drag, DragAction)
    assert parsed_drag.waypoints == [Point(x=150, y=120)]

    marquee = suggested_marquee_drag_action(
        start,
        observation_id="obs_1",
        frame_id="fr_1",
        frame_geometry=_sample_geometry(400, 300, 800, 600),
    )
    assert marquee is not None
    assert marquee["start_x"] < marquee["end_x"]
    assert marquee["start_y"] < marquee["end_y"]


# ---------------------------------------------------------------------------
# Host state (mtime_ns, size) cache + ComputerHostClient 5s health TTL cache
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_host_state_cache_zero_reads_within_ttl_and_invalidates_on_error(
    tmp_path: Path,
) -> None:
    record = state_store.ComputerHostState(
        instance_id="inst-cache-1",
        pid=os.getpid(),
        port=45999,
        session_key="a" * 64,
        platform="darwin",
        arch="arm64",
        capabilities=["ax", "input", "key_phases", "drag_waypoints"],
    )
    state_store.publish(record, tmp_path)
    state_store.invalidate_state_cache(tmp_path)

    # First read hits disk; second read hits (mtime_ns, size) cache.
    with patch.object(
        state_store._bridge_state, "read", wraps=state_store._bridge_state.read
    ) as spy_read:
        r1 = state_store.read(tmp_path)
        r2 = state_store.read(tmp_path)
        assert r1 == record and r2 == record
        assert spy_read.call_count == 1

    # Client caches ComputerHostState within health TTL and clears on invalidation.
    client = ComputerHostClient(tmp_path, health_cache_ttl_s=5.0)
    try:
        client._mark_health_verified(record)
        with patch.object(
            state_store, "liveness", side_effect=AssertionError("should use TTL cache")
        ):
            live = await client._discover_live_state(
                auto_start=False, deadline=time.monotonic() + 5
            )
            assert live.instance_id == "inst-cache-1"
        client._invalidate_health_cache()
        assert client._cached_live_state is None
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# Hardware & HFR Video Protocol Extensions
# ---------------------------------------------------------------------------


def test_key_phases_f21_f24_macos_refusal_and_drag_waypoints_receipt() -> None:
    # KeyAction additive live-only fields
    ka_down = validate_action(
        {
            "kind": "key",
            "observation_id": "obs1",
            "keys": ["shift"],
            "phase": "down",
            "simultaneous": False,
        }
    )
    assert isinstance(ka_down, KeyAction)
    assert ka_down.phase == "down"
    assert ka_down.simultaneous is False

    # DragAction waypoints (<=32 allowed, >32 rejected) + cancel + DragPathReceipt
    obs = Observation(
        observation_id="obs1",
        target=Target(app_id="com.apple.TextEdit"),
        mode="window_screenshot",
        frame=Frame(
            frame_id="fr1",
            geometry=_sample_geometry(800, 600, 1600, 1200),
        ),
    )
    da = validate_action(
        {
            "kind": "drag",
            "observation_id": "obs1",
            "frame_id": "fr1",
            "start_x": 10,
            "start_y": 10,
            "end_x": 400,
            "end_y": 300,
            "waypoints": [{"x": 100, "y": 80}, {"x": 250, "y": 190}],
            "cancel": True,
        }
    )
    assert isinstance(da, DragAction)
    assert da.cancel is True
    assert da.waypoints is not None and len(da.waypoints) == 2
    validate_action_for_observation(da, obs)

    # Waypoint out of bounds fails cleanly.
    da_oob = validate_action(
        {
            "kind": "drag",
            "observation_id": "obs1",
            "frame_id": "fr1",
            "start_x": 10,
            "start_y": 10,
            "end_x": 400,
            "end_y": 300,
            "waypoints": [{"x": 9999, "y": 80}],
        }
    )
    with pytest.raises(ValueError):
        validate_action_for_observation(da_oob, obs)

    # Long timeline drags (arbitrary duration_ms >= 0) and high waypoint counts succeed;
    # only parsing-safety ceiling (MAX_DRAG_WAYPOINTS + 1) is rejected.
    from local_operator.computer_use.protocol import MAX_DRAG_WAYPOINTS

    long_drag = DragAction(
        observation_id="obs1",
        frame_id="fr1",
        start_x=1,
        start_y=1,
        end_x=10,
        end_y=10,
        duration_ms=60_000,
        waypoints=[Point(x=i % 200, y=i % 200) for i in range(200)],
    )
    assert long_drag.duration_ms == 60_000
    assert long_drag.waypoints is not None and len(long_drag.waypoints) == 200

    with pytest.raises(ValidationError):
        DragAction(
            observation_id="obs1",
            frame_id="fr1",
            start_x=1,
            start_y=1,
            end_x=10,
            end_y=10,
            waypoints=[Point(x=i % 200, y=i % 200) for i in range(MAX_DRAG_WAYPOINTS + 1)],
        )

    receipt = Receipt(
        action_kind="drag",
        observation_id="obs1",
        ok=True,
        drag_path_receipt=DragPathReceipt(
            start=Point(x=10, y=10),
            end=Point(x=400, y=300),
            waypoint_count=2,
            steps_executed=14,
            released=True,
        ),
    )
    assert receipt.drag_path_receipt is not None
    assert receipt.drag_path_receipt.waypoint_count == 2

    # WaitUntilAction visual_change + motion_stop
    wu_vc = validate_action(
        {
            "kind": "wait_until",
            "observation_id": "obs1",
            "until": "visual_change",
            "region": {"x": 0, "y": 0, "width": 200, "height": 150},
            "threshold": 0.05,
            "timeout_ms": 3000,
        }
    )
    assert isinstance(wu_vc, WaitUntilAction)
    assert wu_vc.until == "visual_change"
    assert wu_vc.threshold == pytest.approx(0.05)

    wu_ms = validate_action(
        {"kind": "wait_until", "observation_id": "obs1", "until": "motion_stop", "timeout_ms": 2000}
    )
    assert isinstance(wu_ms, WaitUntilAction)
    assert wu_ms.until == "motion_stop"

    # ObserveParams & LeaseParams / LeaseUpdateParams schema checks (300s hard cap!)
    op = ObserveParams(
        target=Target(app_id="com.apple.TextEdit"),
        mode="stream_frames",
        count=4,
        after_seq=10,
        window_ms=500,
        wait_ms=250,
    )
    assert op.count == 4 and op.after_seq == 10

    lp = LeaseParams(
        mode="input",
        target=Target(app_id="com.apple.TextEdit"),
        ttl_s=300,
        capture_stream=CaptureStreamConfig(enabled=True, target_fps=15, ring_capacity=24),
    )
    assert lp.capture_stream is not None and lp.capture_stream.target_fps == 15
    with pytest.raises(ValidationError):
        LeaseUpdateParams(lease_id="l1", action="renew", ttl_s=301)


@pytest.mark.asyncio
async def test_f21_f24_macos_refusal_stream_frames_watch_and_act_lease_update_and_readonly_stream(
    tmp_path: Path,
) -> None:
    stub = _StubHostClient(platform="darwin")
    controller, worker_rec, ctx = _make_controller(tmp_path, stub)
    tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_rec,
        controller_override=controller,
    )
    assert tool is not None

    # 1) Watch-and-act mode='input' lease with capture_stream + lease_update
    acq = await tool.execute(
        "c10",
        {
            "op": "lease_acquire",
            "app_id": "com.apple.TextEdit",
            "lease_mode": "input",
            "ttl_s": 120,
            "capture_stream": {
                "enabled": True,
                "target_fps": 20,
                "max_edge": 1024,
                "format": "jpeg",
                "jpeg_quality": 0.78,
                "ring_capacity": 24,
            },
        },
        None,
        None,
        ctx,
    )
    assert acq.is_error is False
    assert stub.lease_acquire_calls[-1]["capture_stream"] is not None

    upd = await tool.execute(
        "c11",
        {"op": "lease_update", "lease_action": "pause_stream"},
        None,
        None,
        ctx,
    )
    assert upd.is_error is False
    assert stub.lease_update_calls[-1]["action"] == "pause_stream"

    upd2 = await tool.execute(
        "c12",
        {"op": "lease_update", "lease_action": "renew", "ttl_s": 300},
        None,
        None,
        ctx,
    )
    assert upd2.is_error is False
    assert stub.lease_update_calls[-1]["ttl_s"] == 300

    # 2) mode='stream_frames' returns ordered sequenced frames + telemetry
    jpg1 = _make_image_bytes(320, 240, fmt="JPEG")
    jpg2 = _make_image_bytes(320, 240, fmt="JPEG")
    stub.next_observation = Observation(
        observation_id="obs_stream1",
        target=Target(app_id="com.apple.TextEdit"),
        mode="stream_frames",
        frames=(
            Frame(
                frame_id="sf1",
                mime_type="image/jpeg",
                data_b64=_b64(jpg1),
                geometry=_sample_geometry(320, 240, 640, 480),
                seq=11,
                pts_ns=1_000_000,
            ),
            Frame(
                frame_id="sf2",
                mime_type="image/jpeg",
                data_b64=_b64(jpg2),
                geometry=_sample_geometry(320, 240, 640, 480),
                seq=12,
                pts_ns=1_066_000,
            ),
        ),
        stream_telemetry=StreamTelemetry(
            target_fps=15, actual_fps=14.9, dropped_frames=0, ring_capacity=24
        ),
    )
    burst = await tool.execute(
        "c13",
        {
            "op": "observe",
            "app_id": "com.apple.TextEdit",
            "mode": "stream_frames",
            "count": 2,
            "after_seq": 10,
            "window_ms": 200,
            "wait_ms": 100,
        },
        None,
        None,
        ctx,
    )
    assert burst.is_error is False
    assert burst.details is not None
    assert len(burst.details["frames"]) == 2
    assert burst.details["frames"][0]["seq"] == 11
    assert burst.details["frames"][1]["seq"] == 12
    assert burst.details["stream_telemetry"]["actual_fps"] == pytest.approx(14.9)

    # 3) macOS f21-f24 refused with structured unsupported_key error
    f24_res = await tool.execute(
        "c14",
        {
            "op": "act",
            "app_id": "com.apple.TextEdit",
            "action": {"kind": "key", "observation_id": "obs_stream1", "keys": ["f24"]},
        },
        None,
        None,
        ctx,
    )
    assert f24_res.is_error is True
    assert f24_res.details is not None
    assert f24_res.details["code"] == ErrorCode.UNSUPPORTED_KEY.value

    # 4) mode='stream' lease stays strictly read-only (refuses act, batch, apps focus/launch!)
    worker_rec.lease = ComputerLease(
        lease_id="lease-ro",
        mode="stream",
        target=Target(app_id="com.apple.TextEdit"),
        cursor_scope="app",
        turn_id=None,
    )
    ro_act = await tool.execute(
        "c15",
        {
            "op": "act",
            "app_id": "com.apple.TextEdit",
            "action": {"kind": "key", "observation_id": "obs_stream1", "keys": ["enter"]},
        },
        None,
        None,
        ctx,
    )
    assert ro_act.is_error is True
    assert ro_act.details is not None
    assert ro_act.details["code"] == ErrorCode.POLICY_DENIED.value

    ro_batch = await tool.execute(
        "c16",
        {
            "op": "batch",
            "app_id": "com.apple.TextEdit",
            "actions": [{"kind": "key", "observation_id": "obs_stream1", "keys": ["enter"]}],
        },
        None,
        None,
        ctx,
    )
    assert ro_batch.is_error is True
    assert ro_batch.details is not None
    assert ro_batch.details["code"] == ErrorCode.POLICY_DENIED.value

    for op_name in ("focus", "launch"):
        ro_app = await tool.execute(
            f"c17-{op_name}",
            {"op": "apps", "operation": op_name, "app_id": "com.apple.TextEdit"},
            None,
            None,
            ctx,
        )
        assert ro_app.is_error is True
        assert ro_app.details is not None
        assert ro_app.details["code"] == ErrorCode.POLICY_DENIED.value


@pytest.mark.asyncio
async def test_r2_b2_unleased_required_mode_stream_refuses_mutations(tmp_path: Path) -> None:
    """R2-B2: Unleased worker with required_mode='stream' refuses act/batch/apps(focus|launch)."""
    stub = _StubHostClient(platform="darwin")
    controller, worker_rec, ctx = _make_controller(tmp_path, stub)
    worker_rec.lease = None
    worker_rec.required_mode = "stream"
    tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_rec,
        controller_override=controller,
    )
    assert tool is not None

    act_res = await tool.execute(
        "u1",
        {
            "op": "act",
            "app_id": "com.apple.TextEdit",
            "action": {"kind": "key", "observation_id": "obs_u1", "keys": ["enter"]},
        },
        None,
        None,
        ctx,
    )
    assert act_res.is_error is True
    assert act_res.details is not None
    assert act_res.details["code"] == ErrorCode.POLICY_DENIED.value

    batch_res = await tool.execute(
        "u2",
        {
            "op": "batch",
            "app_id": "com.apple.TextEdit",
            "actions": [{"kind": "key", "observation_id": "obs_u1", "keys": ["enter"]}],
        },
        None,
        None,
        ctx,
    )
    assert batch_res.is_error is True
    assert batch_res.details is not None
    assert batch_res.details["code"] == ErrorCode.POLICY_DENIED.value

    for op_name in ("focus", "launch"):
        app_res = await tool.execute(
            f"u3-{op_name}",
            {"op": "apps", "operation": op_name, "app_id": "com.apple.TextEdit"},
            None,
            None,
            ctx,
        )
        assert app_res.is_error is True
        assert app_res.details is not None
        assert app_res.details["code"] == ErrorCode.POLICY_DENIED.value


def test_r2_m4_validate_action_for_stream_frames_observation() -> None:
    """R2-M4: Pointer validation resolves frame_id across HFR observation.frames."""
    from local_operator.computer_use.protocol import ClickAction

    sf1 = Frame(
        frame_id="sf1",
        mime_type="image/jpeg",
        geometry=_sample_geometry(320, 240, 640, 480),
        seq=1,
    )
    sf2 = Frame(
        frame_id="sf2",
        mime_type="image/jpeg",
        geometry=_sample_geometry(400, 300, 800, 600),
        seq=2,
    )
    obs = Observation(
        observation_id="obs_hfr",
        target=Target(app_id="com.apple.TextEdit"),
        mode="stream_frames",
        frame=None,
        frames=(sf1, sf2),
    )

    # In-bounds click on sf2 succeeds.
    validate_action_for_observation(
        ClickAction(observation_id="obs_hfr", frame_id="sf2", x=100, y=100), obs
    )
    # Out-of-bounds click on sf2 (>400x300 model_visible) is rejected.
    with pytest.raises(ValueError):
        validate_action_for_observation(
            ClickAction(observation_id="obs_hfr", frame_id="sf2", x=450, y=100), obs
        )
    # Unknown frame_id is rejected.
    with pytest.raises(ValueError):
        validate_action_for_observation(
            ClickAction(observation_id="obs_hfr", frame_id="sf99", x=10, y=10), obs
        )


def test_r2_m6_decode_frame_handles_heif_none_dimensions_without_typeerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-M6: HEIF ImageInfo(width=None, height=None) never raises TypeError in frame decode."""
    from local_operator import media as media_mod
    from local_operator.computer_use.tool import _decode_frame_to_image_content
    from local_operator.media import ImageInfo

    # Synthesize a minimal HEIF-like header that sniff_image classifies with
    # width=None, height=None.
    fake_heif = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic"
    monkeypatch.setattr(
        media_mod,
        "sniff_image",
        lambda _raw: ImageInfo(mime_type="image/heic", width=None, height=None),
    )
    frame = Frame(
        frame_id="fr_heif",
        mime_type="image/heic",
        geometry=_sample_geometry(320, 240, 640, 480),
    )
    img_block, caption, synced_geo, artifact_ref = _decode_frame_to_image_content(
        frame, raw_bytes=fake_heif
    )
    # Must never crash with TypeError; returns a clean structured screenshot error caption.
    assert img_block is None
    assert caption is not None and "[screenshot error:" in caption
    assert synced_geo is None
    assert artifact_ref is None
