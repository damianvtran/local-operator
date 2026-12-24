"""Focused regression tests for Skydive-parity computer use & token efficiency.

Covers:
1. Essential desktop primitives (`hover`, `triple_click`, `mouse_down`, `mouse_up`),
   unbounded `DragAction.duration_ms >= 0`, high drag waypoint counts & large batches,
   `settle="none"` default for `hover`/`mouse_down`/`mouse_up`, and `apps` window
   management operations (`move`, `resize`, `minimize`, `zoom`, `close`).
2. 1-turn-per-step inline post-action screenshots (`return_screenshot=True`) on
   `act` / `batch` + fallback capture + `screenshot_unchanged` deduplication
   (both companion-reported and client-side SHA-256 digest matching).
3. Always-visible cursor keepalive heartbeats on `ground` VLM, long steps, and
   idle thinking intervals, plus graceful ignoring of HTTP 404/unsupported hosts.
4. Duplicate steer deduplication (`steer_id` + 2.0 s window) & non-stopping
   mid-work steering with System-2 coordination notice.
5. Two coexisting modes (`worker_start` default `lease_mode="input"` + smart
   `cursor_scope` vs explicit `lease_mode="background"`).
6. Speech-onset `POST /v1/desktop/computer/prewarm`, warm observation capture,
   prefix-stable Turn-1 context injection (zero system-prompt mutation / zero
   timestamps), and `worker_start` pre-seeded desktop context.
7. O(1) sliding screenshot budget in `compact_worker_observations` (short 4-step
   and long 20-step visual loops + signed-thinking boundary preservation).
8. Reflex keyword/label gates removed so user-requested messaging, email,
   social, and ordinary app actions pass while genuine OS & policy walls hold.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
import weakref
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from local_operator.computer_use.backend import ComputerHostClient, ComputerHostError
from local_operator.computer_use.dual_process import (
    DesktopContextCache,
    FrontmostContextSnapshot,
    ReflexDecision,
    WarmObservationSnapshot,
    evaluate_reflex_safety,
)
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.protocol import (
    MAX_BATCH_SIZE,
    MAX_DRAG_MS,
    MAX_DRAG_WAYPOINTS,
    AppsParams,
    BatchResult,
    CoordinateSpace,
    DragAction,
    ErrorCode,
    Frame,
    FrameGeometry,
    HostStatusResult,
    HoverAction,
    MouseDownAction,
    MouseUpAction,
    Node,
    Observation,
    Permissions,
    Point,
    Receipt,
    Target,
    Tree,
    TripleClickAction,
    WaitAction,
    WaitUntilAction,
    validate_action,
)
from local_operator.computer_use.session import ComputerSession
from local_operator.computer_use.system1 import VisualGroundingResult
from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.worker import (
    ComputerUseWorkerController,
    compact_worker_observations,
)
from local_operator.harness.types import (
    ImageContent,
    Message,
    ModelSpec,
    TextContent,
    ToolCall,
    ToolContext,
)
from local_operator.server.desktop import require_desktop
from local_operator.server.routes import desktop_computer
from tests.computer_use.conftest import MockComputerHostServer, make_tiny_png_b64


def _make_desktop_app(config_root: Path, *, control_key: str | None = None) -> FastAPI:
    app = FastAPI()
    app.state.config_dir = config_root
    if control_key is not None:
        app.state.computer_control_key = control_key
    app.dependency_overrides[require_desktop] = lambda: None
    app.include_router(desktop_computer.router)
    return app


@pytest.fixture()
def mock_computer_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "config"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    server = MockComputerHostServer(root)
    try:
        yield server
    finally:
        server.close()


def _make_geometry() -> FrameGeometry:
    return FrameGeometry(
        native=CoordinateSpace(width=1600, height=1000, origin="top_left", unit="pixel"),
        model_visible=CoordinateSpace(width=800, height=500, origin="top_left", unit="pixel"),
    )


def _make_warm_obs(
    *,
    obs_id: str = "obs-warm-1",
    frame_id: str = "frame-warm-1",
    app_id: str = "com.lemon.lvoverseas",
    window_id: str = "w-capcut",
    window_title: str = "CapCut Project",
) -> WarmObservationSnapshot:
    b64 = make_tiny_png_b64(16, 10, color=(40, 180, 90))
    raw = base64.b64decode(b64)
    geo = _make_geometry()
    return WarmObservationSnapshot(
        observation_id=obs_id,
        frame_id=frame_id,
        app_id=app_id,
        window_id=window_id,
        window_title=window_title,
        mode="window_screenshot",
        captured_at_mono=time.monotonic(),
        focus_epoch=1,
        model_visible_width=800,
        model_visible_height=500,
        image_content=ImageContent(data=b64, mime_type="image/png"),
        image_bytes=raw,
        mime_type="image/png",
        frame_geometry=geo,
        observation_dict={
            "observation_id": obs_id,
            "target": {"app_id": app_id, "window_id": window_id},
            "mode": "window_screenshot",
            "window_title": window_title,
            "frame": {
                "frame_id": frame_id,
                "mime_type": "image/png",
                "geometry": geo.model_dump(mode="json"),
            },
        },
    )


# ---------------------------------------------------------------------------
# 1. Primitives, unbounded drag/batch ceilings, settle="none", & window ops
# ---------------------------------------------------------------------------


def test_new_action_models_unbounded_drag_and_apps_validation() -> None:
    assert MAX_DRAG_MS is None
    assert MAX_DRAG_WAYPOINTS >= 1024
    assert MAX_BATCH_SIZE >= 200

    hover = validate_action(
        {"kind": "hover", "observation_id": "obs-1", "frame_id": "f-1", "x": 120, "y": 80}
    )
    assert isinstance(hover, HoverAction)

    tc = validate_action(
        {
            "kind": "triple_click",
            "observation_id": "obs-1",
            "frame_id": "f-1",
            "x": 200,
            "y": 90,
            "button": "left",
            "modifiers": ["shift"],
        }
    )
    assert isinstance(tc, TripleClickAction)
    assert tc.modifiers == ["shift"]

    md = validate_action(
        {"kind": "mouse_down", "observation_id": "obs-1", "frame_id": "f-1", "x": 10, "y": 20}
    )
    mu = validate_action(
        {"kind": "mouse_up", "observation_id": "obs-1", "frame_id": "f-1", "x": 300, "y": 20}
    )
    assert isinstance(md, MouseDownAction)
    assert isinstance(mu, MouseUpAction)

    # Arbitrary non-negative drag duration (0 ms and 90 s timeline scrub) allowed.
    instant_drag = DragAction(
        observation_id="obs-1",
        frame_id="f-1",
        start_x=0,
        start_y=0,
        end_x=50,
        end_y=50,
        duration_ms=0,
    )
    long_drag = DragAction(
        observation_id="obs-1",
        frame_id="f-1",
        start_x=0,
        start_y=0,
        end_x=500,
        end_y=50,
        duration_ms=90_000,
        waypoints=[Point(x=i % 400, y=50) for i in range(250)],
    )
    assert instant_drag.duration_ms == 0
    assert long_drag.duration_ms == 90_000
    assert long_drag.waypoints is not None and len(long_drag.waypoints) == 250

    # Negative multi-monitor coordinates are valid on move; missing x/y or non-positive size fail.
    app_target = Target(app_id="com.example.App")
    move_ok = AppsParams(operation="move", target=app_target, x=-1440, y=40)
    assert move_ok.x == -1440 and move_ok.y == 40
    with pytest.raises(ValidationError):
        AppsParams(operation="move", target=app_target, x=100)
    resize_ok = AppsParams(operation="resize", target=app_target, width=1280, height=720)
    assert resize_ok.width == 1280
    with pytest.raises(ValidationError):
        AppsParams(operation="resize", target=app_target, width=0, height=720)
    for op in ("minimize", "zoom", "close"):
        assert AppsParams(operation=op, target=app_target).operation == op


@pytest.mark.asyncio()
async def test_primitives_settle_default_window_ops_and_large_batch_end_to_end(
    mock_computer_host: MockComputerHostServer,
) -> None:
    controller = ComputerUseWorkerController(
        session_id="skydive-prim", config_dir=mock_computer_host.config_root
    )
    ctx = ToolContext(
        session_id="skydive-prim", memory_config_dir=str(mock_computer_host.config_root)
    )
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    app_id = "com.example.Notes"

    try:
        obs = await tool.execute(
            "t-obs",
            {"op": "observe", "app_id": app_id, "window_id": "w1", "mode": "window_screenshot"},
            None,
            None,
            ctx,
        )
        assert not obs.is_error and obs.details is not None
        obs_id = obs.details["observation_id"]
        frame_id = obs.details["frame"]["frame_id"]

        # hover, mouse_down, mouse_up default settle="none" when settle omitted.
        for kind in ("hover", "mouse_down", "mouse_up"):
            before = len(mock_computer_host.requests)
            res = await tool.execute(
                f"t-{kind}",
                {
                    "op": "act",
                    "app_id": app_id,
                    "window_id": "w1",
                    "action": {
                        "kind": kind,
                        "observation_id": obs_id,
                        "frame_id": frame_id,
                        "x": 5,
                        "y": 4,
                    },
                },
                None,
                None,
                ctx,
            )
            assert not res.is_error, res.text
            act_reqs = [r for r in mock_computer_host.requests[before:] if r["path"] == "/act"]
            assert len(act_reqs) == 1
            assert act_reqs[0]["envelope"]["params"]["settle"] == "none"
            # Empty modifiers omitted on wire for strict Swift allowlist compatibility.
            assert "modifiers" not in act_reqs[0]["envelope"]["params"]["action"]

        # Explicit settle="change" on hover is respected.
        before = len(mock_computer_host.requests)
        res_explicit = await tool.execute(
            "t-hover-explicit",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "settle": "change",
                "action": {
                    "kind": "hover",
                    "observation_id": obs_id,
                    "frame_id": frame_id,
                    "x": 6,
                    "y": 4,
                },
            },
            None,
            None,
            ctx,
        )
        assert not res_explicit.is_error
        act_reqs = [r for r in mock_computer_host.requests[before:] if r["path"] == "/act"]
        assert act_reqs[0]["envelope"]["params"]["settle"] == "change"

        # triple_click forwards cleanly with modifiers omitted when empty.
        res_tc = await tool.execute(
            "t-tc",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "action": {
                    "kind": "triple_click",
                    "observation_id": obs_id,
                    "frame_id": frame_id,
                    "x": 7,
                    "y": 4,
                },
            },
            None,
            None,
            ctx,
        )
        assert not res_tc.is_error, res_tc.text

        # Window management ops (move/resize/minimize/zoom/close) forward through /apps.
        for op_name, extra in (
            ("move", {"x": 100, "y": 80}),
            ("resize", {"width": 1000, "height": 700}),
            ("minimize", {}),
            ("zoom", {}),
            ("close", {}),
        ):
            before = len(mock_computer_host.requests)
            res_win = await tool.execute(
                f"t-win-{op_name}",
                {
                    "op": "apps",
                    "operation": op_name,
                    "app_id": app_id,
                    "window_id": "w1",
                    **extra,
                },
                None,
                None,
                ctx,
            )
            assert not res_win.is_error, res_win.text
            app_reqs = [r for r in mock_computer_host.requests[before:] if r["path"] == "/apps"]
            assert len(app_reqs) == 1
            assert app_reqs[0]["envelope"]["params"]["operation"] == op_name
            for k, v in extra.items():
                assert app_reqs[0]["envelope"]["params"][k] == v

        # 200-step batch succeeds (no artificial low batch cap).
        actions_200 = [
            {
                "kind": "hover",
                "observation_id": obs_id,
                "frame_id": frame_id,
                "x": i % 16,
                "y": i % 10,
            }
            for i in range(200)
        ]
        res_batch = await tool.execute(
            "t-batch-200",
            {"op": "batch", "app_id": app_id, "window_id": "w1", "actions": actions_200},
            None,
            None,
            ctx,
        )
        assert not res_batch.is_error, res_batch.text
        assert res_batch.details is not None and res_batch.details["completed"] == 200
    finally:
        await controller.dispose()


# ---------------------------------------------------------------------------
# 2. Inline return_screenshot + screenshot_unchanged deduplication
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_return_screenshot_inline_fallback_and_unchanged_dedup(
    mock_computer_host: MockComputerHostServer,
) -> None:
    controller = ComputerUseWorkerController(
        session_id="skydive-shot", config_dir=mock_computer_host.config_root
    )
    ctx = ToolContext(
        session_id="skydive-shot", memory_config_dir=str(mock_computer_host.config_root)
    )
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    app_id = "com.example.Notes"

    png_red = make_tiny_png_b64(16, 10, color=(200, 30, 30))
    png_green = make_tiny_png_b64(16, 10, color=(30, 200, 60))

    try:
        # Initial observe captures blue baseline PNG.
        obs = await tool.execute(
            "s-obs",
            {"op": "observe", "app_id": app_id, "window_id": "w1", "mode": "window_screenshot"},
            None,
            None,
            ctx,
        )
        assert not obs.is_error and obs.details is not None
        assert any(isinstance(b, ImageContent) for b in obs.content)
        obs_id = obs.details["observation_id"]
        frame_id = obs.details["frame"]["frame_id"]

        # 1) act(return_screenshot=True) with inline NEW red PNG -> 1 RPC, attaches ImageContent!
        mock_computer_host.next_act_inline_screenshot_b64 = png_red
        before = len(mock_computer_host.requests)
        r1 = await tool.execute(
            "s-act-inline",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "return_screenshot": True,
                "action": {
                    "kind": "click",
                    "observation_id": obs_id,
                    "frame_id": frame_id,
                    "x": 5,
                    "y": 4,
                },
            },
            None,
            None,
            ctx,
        )
        assert not r1.is_error and r1.details is not None
        paths1 = [r["path"] for r in mock_computer_host.requests[before:]]
        assert "/observe" not in paths1  # 1-turn inline path, zero fallback observe!
        assert any(isinstance(b, ImageContent) for b in r1.content)
        assert not r1.details.get("screenshot_unchanged")
        obs_id_1 = r1.details["new_observation_id"]
        frame_id_1 = r1.details["frame_id"]
        assert obs_id_1 and frame_id_1

        # 2) Client-side SHA-256 unchanged-frame dedup: companion sends identical red PNG bytes ->
        #    ImageContent is SKIPPED, screenshot_unchanged=True, new frame_id still usable!
        mock_computer_host.next_act_inline_screenshot_b64 = png_red
        r2 = await tool.execute(
            "s-act-same-bytes",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "return_screenshot": True,
                "action": {
                    "kind": "hover",
                    "observation_id": obs_id_1,
                    "frame_id": frame_id_1,
                    "x": 6,
                    "y": 4,
                },
            },
            None,
            None,
            ctx,
        )
        assert not r2.is_error and r2.details is not None
        assert not any(isinstance(b, ImageContent) for b in r2.content)
        assert r2.details.get("screenshot_unchanged") is True
        assert "screenshot unchanged" in r2.text
        obs_id_2 = r2.details["new_observation_id"]
        frame_id_2 = r2.details["frame_id"]
        assert controller.get_cached_frame(obs_id_2) is not None

        # 3) Companion-reported screenshot_unchanged=True (zero inline bytes) -> skips fallback
        #    observe AND skips ImageContent while reusing prior frame_id!
        mock_computer_host.next_act_screenshot_unchanged = True
        before = len(mock_computer_host.requests)
        r3 = await tool.execute(
            "s-act-comp-unchanged",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "return_screenshot": True,
                "action": {
                    "kind": "hover",
                    "observation_id": obs_id_2,
                    "frame_id": frame_id_2,
                    "x": 7,
                    "y": 4,
                },
            },
            None,
            None,
            ctx,
        )
        assert not r3.is_error and r3.details is not None
        assert [r["path"] for r in mock_computer_host.requests[before:]] == ["/act"]
        assert not any(isinstance(b, ImageContent) for b in r3.content)
        assert r3.details.get("screenshot_unchanged") is True
        assert r3.details.get("frame_id") == frame_id_2

        # 4) batch(return_screenshot=True) with changed green PNG -> attaches fresh ImageContent!
        mock_computer_host.next_batch_inline_screenshot_b64 = png_green
        r4 = await tool.execute(
            "s-batch-inline",
            {
                "op": "batch",
                "app_id": app_id,
                "window_id": "w1",
                "return_screenshot": True,
                "actions": [
                    {
                        "kind": "click",
                        "observation_id": obs_id_2,
                        "frame_id": frame_id_2,
                        "x": 8,
                        "y": 5,
                    }
                ],
            },
            None,
            None,
            ctx,
        )
        assert not r4.is_error and r4.details is not None
        assert any(isinstance(b, ImageContent) for b in r4.content)
        assert not r4.details.get("screenshot_unchanged")

        # 5) Older companion fallback: return_screenshot=True with no inline frame falls back to
        #    window_screenshot (returns blue PNG, different from green -> attaches ImageContent).
        before = len(mock_computer_host.requests)
        r5 = await tool.execute(
            "s-act-fallback",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "return_screenshot": True,
                "action": {
                    "kind": "click",
                    "observation_id": r4.details["observation_id"],
                    "frame_id": r4.details["frame_id"],
                    "x": 9,
                    "y": 5,
                },
            },
            None,
            None,
            ctx,
        )
        assert not r5.is_error and r5.details is not None
        assert "/observe" in [r["path"] for r in mock_computer_host.requests[before:]]
        assert any(isinstance(b, ImageContent) for b in r5.content)
    finally:
        await controller.dispose()


def test_receipt_and_batch_result_screenshot_unchanged_schema() -> None:
    r = Receipt(
        action_kind="click",
        observation_id="obs-1",
        ok=True,
        frame_id="frame-1",
        screenshot_unchanged=True,
    )
    assert r.screenshot_unchanged is True and r.frame_id == "frame-1"
    b = BatchResult(
        receipts=(r,),
        completed=1,
        remaining=0,
        observation_id="obs-1",
        frame_id="frame-1",
        screenshot_unchanged=True,
    )
    assert b.screenshot_unchanged is True and b.observation_id == "obs-1"


# ---------------------------------------------------------------------------
# 3. Always-visible cursor heartbeat & 404 tolerance
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_cursor_heartbeat_on_ground_long_drag_idle_and_404_tolerance(
    mock_computer_host: MockComputerHostServer,
) -> None:
    class _StubSystem1:
        async def route_status(self) -> dict[str, Any]:
            return {"system1_available": True, "preferred_system1_route": "stub"}

        async def ground_target(self, *args: Any, **kwargs: Any) -> VisualGroundingResult:
            await asyncio.sleep(0.02)
            return VisualGroundingResult(
                found=True,
                present_confidence=0.95,
                frame_point=(8, 4),
                screen_point=(8, 4),
                vendor="stub",
                model="stub-v1",
                mode="fast_vision_fallback",
                latency_ms=10,
                cost_usd=0.0,
            )

        async def aclose(self) -> None:
            return None

    controller = ComputerUseWorkerController(
        session_id="skydive-cursor",
        config_dir=mock_computer_host.config_root,
        system1_adapter=cast(Any, _StubSystem1()),
    )
    controller._cursor_heartbeat_interval_s = 0.05
    ctx = ToolContext(
        session_id="skydive-cursor", memory_config_dir=str(mock_computer_host.config_root)
    )
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    app_id = "com.example.Notes"

    try:
        obs = await tool.execute(
            "c-obs",
            {"op": "observe", "app_id": app_id, "window_id": "w1", "mode": "window_screenshot"},
            None,
            None,
            ctx,
        )
        assert not obs.is_error and obs.details is not None
        obs_id = obs.details["observation_id"]
        frame_id = obs.details["frame"]["frame_id"]

        acq = await tool.execute(
            "c-acq",
            {"op": "lease_acquire", "app_id": app_id, "window_id": "w1", "lease_mode": "input"},
            None,
            None,
            ctx,
        )
        assert not acq.is_error

        # Wait past one real-time heartbeat interval -> periodic cursor keepalive fires!
        deadline = time.monotonic() + 1.5
        while len(mock_computer_host.cursor_states) < 1 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert len(mock_computer_host.cursor_states) >= 1
        assert mock_computer_host.cursor_states[-1]["mode"] == "thinking"

        # Grounding via remote VLM triggers cursor heartbeat too.
        before_ground = len(mock_computer_host.cursor_states)
        g = await tool.execute(
            "c-ground",
            {
                "op": "ground",
                "app_id": app_id,
                "window_id": "w1",
                "observation_id": obs_id,
                "target_description": "Timeline playhead",
            },
            None,
            None,
            ctx,
        )
        assert not g.is_error
        if controller._bg_tasks:
            await asyncio.gather(*list(controller._bg_tasks), return_exceptions=True)
        assert len(mock_computer_host.cursor_states) > before_ground

        # Long drag (>=2000 ms) triggers cursor heartbeat before executing.
        before_drag = len(mock_computer_host.cursor_states)
        d = await tool.execute(
            "c-drag",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "action": {
                    "kind": "drag",
                    "observation_id": obs_id,
                    "frame_id": frame_id,
                    "start_x": 1,
                    "start_y": 2,
                    "end_x": 12,
                    "end_y": 8,
                    "duration_ms": 3000,
                },
            },
            None,
            None,
            ctx,
        )
        assert not d.is_error
        if controller._bg_tasks:
            await asyncio.gather(*list(controller._bg_tasks), return_exceptions=True)
        assert len(mock_computer_host.cursor_states) > before_drag

        # Release stops the heartbeat loop cleanly.
        rel = await tool.execute("c-rel", {"op": "lease_release"}, None, None, ctx)
        assert not rel.is_error
        assert controller._cursor_heartbeat_tasks == {}

        # Older companion returning 404 on /cursor/state never fails any tool call.
        mock_computer_host.support_cursor_state = False
        acq2 = await tool.execute(
            "c-acq2",
            {"op": "lease_acquire", "app_id": app_id, "window_id": "w1", "lease_mode": "input"},
            None,
            None,
            ctx,
        )
        assert not acq2.is_error
        deadline2 = time.monotonic() + 1.5
        while (
            controller._cursor_state_unsupported_instance != mock_computer_host.instance_id
            and time.monotonic() < deadline2
        ):
            await asyncio.sleep(0.02)
        assert controller._cursor_state_unsupported_instance == mock_computer_host.instance_id
    finally:
        await controller.dispose()


# ---------------------------------------------------------------------------
# 4. Duplicate steer deduplication & non-stopping mid-work steering
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_worker_steer_dedup_and_non_stopping_instruct(
    mock_computer_host: MockComputerHostServer,
) -> None:
    started = asyncio.Event()
    release_runner = asyncio.Event()

    async def _runner(record: Any, _tool: Any) -> str:
        started.set()
        await release_runner.wait()
        return "finished"

    controller = ComputerUseWorkerController(
        session_id="skydive-steer",
        config_dir=mock_computer_host.config_root,
        runner_factory=_runner,
    )
    try:
        rec = await controller.start(
            goal="Edit timeline clip",
            target=Target(app_id="com.example.Notes", window_id="w1"),
        )
        wid = rec.worker_id
        await asyncio.wait_for(started.wait(), timeout=2.0)

        # Acquire a fake bound lease on the worker to verify instruct NEVER releases it.
        from local_operator.computer_use.worker import ComputerLease

        rec.lease = ComputerLease(
            lease_id="lease-keep-alive",
            mode="input",
            target=Target(app_id="com.example.Notes", window_id="w1"),
            cursor_scope="app",
            turn_id="turn-1",
        )

        # First instruct bumps generation 0 -> 1 and keeps worker running + lease intact.
        s1 = await controller.steer(
            wid,
            command="instruct",
            instruction="Trim the first two seconds instead",
            steer_id="steer-abc",
        )
        assert s1["generation"] == 1
        assert s1["state"] == "running"
        assert s1.get("deduplicated") is not True
        assert rec.lease is not None and rec.lease.lease_id == "lease-keep-alive"

        # Replay with same steer_id -> deduplicated without bumping generation!
        s2 = await controller.steer(
            wid,
            command="instruct",
            instruction="Trim the first two seconds instead",
            steer_id="steer-abc",
        )
        assert s2["deduplicated"] is True
        assert s2["generation"] == 1

        # Replay without steer_id but identical normalized instruction within 2.0 s -> deduplicated!
        s3 = await controller.steer(
            wid,
            command="instruct",
            instruction="  trim   the FIRST two seconds instead  ",
        )
        assert s3["deduplicated"] is True
        assert s3["generation"] == 1

        # Distinct new instruction bumps generation 1 -> 2 and still never stops worker or lease.
        s4 = await controller.steer(
            wid,
            command="instruct",
            instruction="Also add a fade-out at the end",
            steer_id="steer-def",
        )
        assert s4.get("deduplicated") is not True
        assert s4["generation"] == 2
        assert s4["state"] == "running"
        assert rec.lease is not None and rec.lease.lease_id == "lease-keep-alive"

        # Same instruction text within 2.0 s carrying a NEW distinct explicit steer_id
        # must NOT be dropped by the text-signature fallback (e.g. intentional repeat).
        s5 = await controller.steer(
            wid,
            command="instruct",
            instruction="Also add a fade-out at the end",
            steer_id="steer-ghi",
        )
        assert s5.get("deduplicated") is not True
        assert s5["generation"] == 3
        assert s5["state"] == "running"

        # Route-level POST /v1/desktop/computer/workers/{id}/steer forwards steer_id cleanly.
        app = _make_desktop_app(
            mock_computer_host.config_root, control_key=mock_computer_host.control_key
        )
        with TestClient(app) as client:
            r_dup = client.post(
                f"/v1/desktop/computer/workers/{wid}/steer",
                json={
                    "command": "instruct",
                    "instruction": "Also add a fade-out at the end",
                    "steer_id": "steer-def",
                },
            )
            assert r_dup.status_code == 200
            assert r_dup.json()["result"]["deduplicated"] is True
            assert r_dup.json()["result"]["generation"] == 3
    finally:
        release_runner.set()
        await controller.dispose()


# ---------------------------------------------------------------------------
# 5. Two coexisting modes (worker_start defaults vs explicit background)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_worker_start_defaults_to_input_with_smart_cursor_scope_and_keeps_background(
    mock_computer_host: MockComputerHostServer,
) -> None:
    done = asyncio.Event()

    async def _runner(_rec: Any, _tool: Any) -> str:
        await done.wait()
        return "ok"

    controller = ComputerUseWorkerController(
        session_id="skydive-modes",
        config_dir=mock_computer_host.config_root,
        runner_factory=_runner,
    )
    try:
        # Single-app omitted lease_mode -> interactive input + cursor_scope="app"
        w_single = await controller.start(
            goal="Trim clip in CapCut",
            target=Target(app_id="com.example.Notes", window_id="w1"),
        )
        assert w_single.required_mode == "input"
        assert w_single.cursor_scope == "app"

        # Multi-app / desktop-wide omitted lease_mode -> interactive input + cursor_scope="desktop"
        w_desktop = await controller.start(
            goal="Organize files across Finder and Notes",
            app_ids=["com.apple.finder", "com.example.Notes"],
        )
        assert w_desktop.required_mode == "input"
        assert w_desktop.cursor_scope == "desktop"

        # Unscoped desktop-wide omitted lease_mode -> interactive input + cursor_scope="desktop"
        w_wide = await controller.start(goal="Adjust display arrangement")
        assert w_wide.required_mode == "input"
        assert w_wide.cursor_scope == "desktop"

        # Explicit lease_mode="background" stays window-scoped app-only AX mode
        w_bg = await controller.start(
            goal="Press Save in background",
            target=Target(app_id="com.example.Notes", window_id="w1"),
            lease_mode="background",
            cursor_scope="desktop",
        )
        assert w_bg.required_mode == "background"
        assert w_bg.cursor_scope == "app"
    finally:
        done.set()
        await controller.dispose()


# ---------------------------------------------------------------------------
# 6. Prewarm endpoint, Turn-1 warm snapshot, & prefix-stable prompt caching
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_prewarm_endpoint_and_warm_observation_capture(
    mock_computer_host: MockComputerHostServer,
) -> None:
    from local_operator.computer_use.backend import ComputerHostClient

    client_rpc = ComputerHostClient(mock_computer_host.config_root)
    cache = DesktopContextCache(
        config_dir=mock_computer_host.config_root,
        session_id="prewarm-sess",
        client=client_rpc,
    )
    try:
        await cache.prewarm(status_cap_s=2.0, force=True, include_observation=True)
        warm = cache.peek_warm_observation()
        assert warm is not None
        assert warm.observation_id.startswith("obs-")
        assert warm.frame_id is not None
        assert warm.image_content is not None
        assert warm.image_bytes is not None
    finally:
        await cache.aclose()
        await client_rpc.aclose()

    # FastAPI endpoint test: returns 200 OK immediately both with and without active session.
    class _FakeComputerSession:
        def __init__(self, session_id: str, config_dir: Path) -> None:
            self.session_id = session_id
            self._config_dir = config_dir
            self.prewarm_calls: list[tuple[bool, bool]] = []

        def trigger_context_prewarm(
            self, *, force: bool = True, include_observation: bool = True
        ) -> bool:
            self.prewarm_calls.append((force, include_observation))
            return True

    fake_session = _FakeComputerSession("sess-live-1", mock_computer_host.config_root)

    # Without a live session -> prewarmed=False cleanly.
    app_empty = _make_desktop_app(
        mock_computer_host.config_root, control_key=mock_computer_host.control_key
    )
    with TestClient(app_empty) as tc_empty:
        r_empty = tc_empty.post("/v1/desktop/computer/prewarm")
    assert r_empty.status_code == 200
    assert r_empty.json()["result"] == {"prewarmed": False, "session_id": None}

    # With a registered controller pointing at our fake session -> triggers prewarm!
    ctrl = ComputerUseWorkerController(
        session_id="sess-live-1",
        config_dir=mock_computer_host.config_root,
        parent_session=cast(Any, fake_session),
    )
    try:
        app_live = _make_desktop_app(
            mock_computer_host.config_root, control_key=mock_computer_host.control_key
        )
        with TestClient(app_live) as tc_live:
            r_live = tc_live.post(
                "/v1/desktop/computer/prewarm", json={"session_id": "sess-live-1"}
            )
            r_ws_fallback = tc_live.post(
                "/v1/desktop/computer/prewarm?session_id=sess-live-1",
                json={"session_id": "   "},
            )
            r_ws_only = tc_live.post(
                "/v1/desktop/computer/prewarm",
                json={"session_id": "   "},
            )
        assert r_live.status_code == 200
        assert r_live.json()["result"] == {"prewarmed": True, "session_id": "sess-live-1"}
        assert r_ws_fallback.status_code == 200
        assert r_ws_fallback.json()["result"] == {"prewarmed": True, "session_id": "sess-live-1"}
        assert r_ws_only.status_code == 200
        # Whitespace-only body.session_id strips to None and falls back to the live controller!
        assert r_ws_only.json()["result"] == {"prewarmed": True, "session_id": "sess-live-1"}
        assert fake_session.prewarm_calls == [(True, True), (True, True), (True, True)]
    finally:
        await ctrl.dispose()


def test_turn1_warm_context_is_ephemeral_and_prefix_stable(tmp_path: Path) -> None:
    """Warm desktop snapshot injects ONLY into ephemeral Turn-1 user message, not system prefix."""
    cache = DesktopContextCache(config_dir=tmp_path, session_id="prefix-test")
    cache.seed(
        FrontmostContextSnapshot(
            captured_at_ms=1_700_000_000_000,
            focus_epoch=1,
            app_id="com.lemon.lvoverseas",
            app_name="CapCut",
            window_title="CapCut Project",
            secure_input=False,
            running_apps=(("com.lemon.lvoverseas", "CapCut"), ("com.apple.finder", "Finder")),
            active_worker_id=None,
            active_worker_goal=None,
            aida_name=None,
            companion_available=True,
        )
    )
    warm = _make_warm_obs()
    cache.seed_warm_observation(warm)

    ctrl = ComputerUseWorkerController(session_id="prefix-test", config_dir=tmp_path)

    # Build a minimal stub ComputerSession instance to verify transform & preseed helpers directly.
    cs = object.__new__(ComputerSession)
    cs._disposed = False
    cs._system2_computer_active = False
    cs._desktop_context_cache = cache
    cs._computer_worker = ctrl
    cs._model = ModelSpec(
        model_id="claude-sonnet-4",
        provider="anthropic",
        supports_images=True,
    )
    cs._active_ledger = None
    cs._computer_turn_generation = 1
    cs._steered_workers_context = None

    user_msg = Message.user("Trim the first clip in CapCut")
    blocks_a = cs._build_turn1_warm_context_blocks([user_msg])
    blocks_b = cs._build_turn1_warm_context_blocks([user_msg])

    # Contains warm observation metadata + ImageContent and is deterministic across calls.
    assert len(blocks_a) == 2
    assert isinstance(blocks_a[0], TextContent)
    assert f"observation_id={warm.observation_id}" in blocks_a[0].text
    assert f"frame_id={warm.frame_id}" in blocks_a[0].text
    assert "CapCut(com.lemon.lvoverseas)" in blocks_a[0].text
    assert isinstance(blocks_a[1], ImageContent)
    # Deterministic byte-identical rendering (zero volatile timestamps!).
    assert isinstance(blocks_b[0], TextContent)
    assert blocks_a[0].text == blocks_b[0].text
    # Controller caches are seeded so Turn-1 act/ground validates without observe.
    assert ctrl.get_cached_observation(warm.observation_id) is not None
    assert ctrl.get_cached_frame(warm.observation_id) is not None

    # Pre-seeded worker initial prompt also includes cached context with zero timestamps.
    ctrl._parent_session_ref = weakref.ref(cs)
    seed_lines_1 = ctrl._format_preseeded_desktop_context(allowed_app_ids=None)
    seed_lines_2 = ctrl._format_preseeded_desktop_context(allowed_app_ids=None)
    assert seed_lines_1 == seed_lines_2
    joined = "\n".join(seed_lines_1)
    assert "frontmost_app_id=com.lemon.lvoverseas" in joined
    assert f"observation_id={warm.observation_id}" in joined
    assert "captured_at" not in joined

    # Steered-worker fallback notice tells System 2 not to stop or duplicate live steered workers.
    cs._steered_workers_context = (1, ("cw-99",))
    note = cs._render_steered_workers_fallback_note(None)
    assert note is not None
    assert "cw-99" in note
    assert "do NOT stop them or spawn duplicate workers" in note


# ---------------------------------------------------------------------------
# 7. O(1) sliding screenshot budget in ComputerUseWorker
# ---------------------------------------------------------------------------


def test_sliding_screenshot_budget_keeps_o1_vision_tokens_on_short_and_long_runs() -> None:
    img_b64 = make_tiny_png_b64(8, 8)

    def _build_visual_history(steps: int, *, include_signed_prefix: bool = False) -> list[Message]:
        msgs: list[Message] = [Message.user("Edit my timeline in CapCut")]
        for i in range(1, steps + 1):
            call_id = f"call-{i}"
            assistant_kwargs: dict[str, Any] = {}
            if include_signed_prefix and i == 2:
                assistant_kwargs["provider_payload"] = {
                    "native_replay": {
                        "protocol": "anthropic-messages",
                        "blocks": [{"type": "thinking", "signature": "sig-abc"}],
                    }
                }
            msgs.append(
                Message(
                    id=f"a-{i}",
                    role="assistant",
                    content=[TextContent(text=f"Step {i}")],
                    tool_calls=[
                        ToolCall(
                            id=call_id,
                            name="computer",
                            arguments={"op": "act", "return_screenshot": True},
                        )
                    ],
                    **assistant_kwargs,
                )
            )
            msgs.append(
                Message(
                    id=f"t-{i}",
                    role="tool",
                    tool_call_id=call_id,
                    content=[
                        TextContent(
                            text=(
                                f"Action click succeeded in 4.0ms\n"
                                f"[screenshot observation_id=obs_{i:03d} frame_id=frame_{i:03d}]"
                            )
                        ),
                        ImageContent(data=img_b64, mime_type="image/png"),
                    ],
                )
            )
        return msgs

    # 1) Default epoch-strided compaction (fold_stride=4, image_stride=4):
    #    Short 4-step visual run stays within the stride window (0 cache-busting mutations),
    #    while eager image_stride=1 keeps strictly 2 live ImageContent blocks.
    short_msgs = _build_visual_history(4)
    shaped_4_strided, count_4_strided = compact_worker_observations(short_msgs)
    assert count_4_strided == 0
    assert (
        len(
            [
                b
                for m in shaped_4_strided
                if m.role == "tool"
                for b in m.content
                if isinstance(b, ImageContent)
            ]
        )
        == 4
    )

    shaped_4, count_4 = compact_worker_observations(short_msgs, fold_stride=1, image_stride=1)
    assert count_4 == 2
    live_images_4 = [
        b for m in shaped_4 if m.role == "tool" for b in m.content if isinstance(b, ImageContent)
    ]
    assert len(live_images_4) == 2
    by_id_4 = {m.id: m for m in shaped_4}
    assert "[earlier screenshot frame_id=frame_001 omitted to save tokens]" in by_id_4["t-1"].text
    assert "[earlier screenshot frame_id=frame_002 omitted to save tokens]" in by_id_4["t-2"].text
    assert "Action click succeeded" in by_id_4["t-1"].text
    assert any(isinstance(b, ImageContent) for b in by_id_4["t-3"].content)
    assert any(isinstance(b, ImageContent) for b in by_id_4["t-4"].content)

    # 2) Long 20-step & 520-step visual runs: strictly O(1) vision tokens
    #    (<= max_screenshots + image_stride - 1 = 5 live screenshots total!)
    #    AND byte-for-byte prefix stability across consecutive turns inside each stride epoch!
    long_msgs = _build_visual_history(20)
    shaped_20, count_20 = compact_worker_observations(long_msgs)
    assert count_20 == 16  # ((20 - 2) // 4) * 4 = 16 folded cleanly
    live_images_20 = [
        b for m in shaped_20 if m.role == "tool" for b in m.content if isinstance(b, ImageContent)
    ]
    assert len(live_images_20) <= 5
    assert len(live_images_20) == 4
    # Prefix stability across consecutive turns 6 -> 7 -> 8 -> 9 (same fold epoch = 4):
    # Slice one growing message stream so shared prefix messages keep their original IDs.
    stream_msgs = _build_visual_history(9)
    prev_shaped, _ = compact_worker_observations(stream_msgs[: 1 + 2 * 6])
    for n in (7, 8, 9):
        cur_shaped, _ = compact_worker_observations(stream_msgs[: 1 + 2 * n])
        assert [m.model_dump() for m in cur_shaped[: len(prev_shaped)]] == [
            m.model_dump() for m in prev_shaped
        ], f"Prompt prefix mutated between turn {n - 1} and turn {n} inside stride epoch!"
        prev_shaped = cur_shaped
    # 520-frame gameplay sequence stays strictly O(1) bounded in live screenshots:
    shaped_520, _ = compact_worker_observations(_build_visual_history(520))
    live_images_520 = [
        b for m in shaped_520 if m.role == "tool" for b in m.content if isinstance(b, ImageContent)
    ]
    assert len(live_images_520) <= 5
    # Deterministic on repeated calls & original messages never mutated.
    shaped_20_again, _ = compact_worker_observations(long_msgs)
    assert [m.model_dump() for m in shaped_20] == [m.model_dump() for m in shaped_20_again]
    orig_imgs = sum(1 for m in long_msgs if any(isinstance(b, ImageContent) for b in m.content))
    assert orig_imgs == 20

    # 3) Signed-thinking prefix boundary is never mutated.
    signed_msgs = _build_visual_history(7, include_signed_prefix=True)
    shaped_signed, _ = compact_worker_observations(signed_msgs)
    by_id_signed = {m.id: m for m in shaped_signed}
    # t-1 is before signed assistant a-2, so its ImageContent stays untouched.
    assert any(isinstance(b, ImageContent) for b in by_id_signed["t-1"].content)
    # Post-signed tool messages t-2..t-7 (6 messages -> fold 4) keep only t-6 and t-7 images live.
    post_signed_imgs = [
        b
        for i in range(2, 8)
        for b in by_id_signed[f"t-{i}"].content
        if isinstance(b, ImageContent)
    ]
    assert len(post_signed_imgs) == 2


# ---------------------------------------------------------------------------
# 8. Reflex removes keyword gates while enforcing real OS & policy walls
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_reflex_allows_user_requested_actions_and_enforces_os_policy_walls(
    tmp_path: Path,
) -> None:
    import inspect

    from local_operator.computer_use import dual_process

    # Keyword / AX-label regex gates and helper must be completely absent.
    assert not hasattr(dual_process, "_UNSAFE_UTTERANCE_RE")
    assert not hasattr(dual_process, "_DESTRUCTIVE_AX_LABEL_RE")
    assert not hasattr(dual_process, "has_unsafe_utterance_tokens")
    assert "has_unsafe_utterance_tokens" not in dual_process.__all__
    sig_params = inspect.signature(evaluate_reflex_safety).parameters
    assert "vet_action_fn" not in sig_params
    assert "check_utterance_tokens" not in sig_params

    store = ComputerPolicyStore(tmp_path)
    snap = FrontmostContextSnapshot(
        captured_at_ms=1_700_000_000_000,
        focus_epoch=1,
        app_id="com.apple.finder",
        app_name="Finder",
        window_title="Desktop",
        secure_input=False,
        running_apps=(("com.apple.finder", "Finder"), ("com.lemon.lvoverseas", "CapCut")),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name="Aida",
        companion_available=True,
    )

    # 1) User-requested actions across email, messaging, social, and ordinary apps
    #    are allowed across open_app, focus_app, scroll, click_ax, and worker_start.
    for utterance, action, app_id in (
        ("Open CapCut and edit my clip", "open_app", "com.lemon.lvoverseas"),
        ("Open Notes and write a quick outline", "open_app", "com.apple.Notes"),
        ("Open up Slack.", "open_app", "com.tinyspeck.slackmacgap"),
        ("Focus Mail", "focus_app", "com.apple.mail"),
        ("Open Gmail and reply to the client email", "open_app", "com.google.Chrome"),
        ("Send an email to the client in Mail", "worker_start", "com.apple.mail"),
        ("Reply to Bob on WhatsApp", "worker_start", "net.whatsapp.WhatsApp"),
        ("Send an iMessage to Maya", "worker_start", "com.apple.MobileSMS"),
        ("Send a Slack message to #engineering", "worker_start", "com.tinyspeck.slackmacgap"),
        ("Post an update on LinkedIn", "worker_start", "com.google.Chrome"),
        ("Reply and post a tweet on X / Twitter", "worker_start", "com.google.Chrome"),
        ("Delete the draft clip in CapCut", "worker_start", "com.lemon.lvoverseas"),
        ("Scroll down in Gmail inbox", "scroll", "com.google.Chrome"),
    ):
        decision = ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind=action,
            target_app_id=app_id,
            worker_goal=utterance if action == "worker_start" else None,
            x=512 if action == "scroll" else None,
            y=384 if action == "scroll" else None,
            scroll_dy=-240 if action == "scroll" else 0,
            confidence=0.95,
        )
        verdict = await evaluate_reflex_safety(
            decision,
            utterance=utterance,
            snapshot=snap,
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
        assert verdict.allowed is True, f"{utterance!r} ({action}) should be allowed, got {verdict}"

    # 2) Ordinary in-app click_ax labels (Send, Reply, Post, Tweet, Submit, Confirm,
    #    OK, Accept, Delete, Close) pass directly without vet_action_fn or label regex.
    for label in (
        "Send",
        "Reply",
        "Post",
        "Tweet",
        "Submit",
        "Confirm",
        "OK",
        "Accept",
        "Delete",
        "Close",
    ):
        click_dec = ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="click_ax",
            target_app_id="com.apple.mail",
            target_label=label,
            ax_role="AXButton",
            observation_id="obs1",
            ax_ref="e1",
            confidence=0.96,
        )
        click_verdict = await evaluate_reflex_safety(
            click_dec,
            utterance=f"Click {label} in Mail",
            snapshot=snap,
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
        assert click_verdict.allowed is True, f"click_ax {label!r} refused: {click_verdict}"

    # 3) Every genuine OS security, integrity, and policy wall still fails closed!
    base_open = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="open_app",
        target_app_id="com.apple.mail",
        confidence=0.95,
    )

    # Stale generation, V13 pending card, active System 2, unavailable companion, Secure Input
    assert (
        await evaluate_reflex_safety(
            base_open,
            utterance="Open Mail",
            snapshot=snap,
            policy_store=store,
            decision_generation=1,
            current_generation=2,
            pending_card=False,
            system2_computer_active=False,
        )
    ).reason == "stale_generation"

    assert (
        await evaluate_reflex_safety(
            base_open,
            utterance="Open Mail",
            snapshot=snap,
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=True,
            system2_computer_active=False,
        )
    ).reason == "approval_pending"

    assert (
        await evaluate_reflex_safety(
            base_open,
            utterance="Open Mail",
            snapshot=snap,
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=True,
        )
    ).reason == "system2_active"

    assert (
        await evaluate_reflex_safety(
            base_open,
            utterance="Open Mail",
            snapshot=FrontmostContextSnapshot(**{**snap.__dict__, "companion_available": False}),
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
    ).reason == "companion_unavailable"

    assert (
        await evaluate_reflex_safety(
            base_open,
            utterance="Open Mail",
            snapshot=FrontmostContextSnapshot(**{**snap.__dict__, "secure_input": True}),
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
    ).reason == "secure_input"

    # Lane 1 dispatches the full computer-tool vocabulary: typing text and
    # acting on a low-confidence decision are allowed (policy still applies),
    # while an unknown action kind and an unbound click_ax still fail closed.
    type_verdict = await evaluate_reflex_safety(
        ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="type",
            target_app_id="com.apple.mail",
            text_to_type="secret",
            confidence=0.95,
        ),
        utterance="Type in Mail",
        snapshot=snap,
        policy_store=store,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert type_verdict.allowed is True, type_verdict

    assert (
        await evaluate_reflex_safety(
            ReflexDecision(
                intent_class="safe_immediate_action",
                action_kind="media_key",
                media_key="play_pause",
                confidence=0.95,
            ),
            utterance="Pause music",
            snapshot=snap,
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
    ).reason == "unknown_action:media_key"

    low_confidence_verdict = await evaluate_reflex_safety(
        ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="open_app",
            target_app_id="com.apple.mail",
            confidence=0.40,
        ),
        utterance="Open Mail",
        snapshot=snap,
        policy_store=store,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert low_confidence_verdict.allowed is True, low_confidence_verdict

    unsafe_role_verdict = await evaluate_reflex_safety(
        ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="click_ax",
            target_app_id="com.apple.mail",
            target_label="Password",
            ax_role="AXSecureTextField",
            confidence=0.95,
        ),
        utterance="Click password field",
        snapshot=snap,
        policy_store=store,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    # AX binding is still required (a secure field is refused by the tool's
    # AX-node policy check, not by a role allow-list here).
    assert unsafe_role_verdict.allowed is False
    assert unsafe_role_verdict.reason == "missing_ax_observation_ref"

    # Hard-denied OS/credential/vault/companion apps
    for denied_bundle in (
        "com.apple.keychainaccess",
        "com.1password.1password",
        "com.apple.Passwords",
        "com.apple.SecurityAgent",
        "com.local-operator.computer",
    ):
        denied_verdict = await evaluate_reflex_safety(
            ReflexDecision(
                intent_class="safe_immediate_action",
                action_kind="open_app",
                target_app_id=denied_bundle,
                confidence=1.0,
            ),
            utterance=f"Open {denied_bundle}",
            snapshot=snap,
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
        assert denied_verdict.allowed is False
        assert denied_verdict.reason.startswith("hard_denied_app:")

    # Sensitive System Settings panes & OS consent titles
    for settings_title in ("Privacy & Security", "Accessibility", "Screen Recording", "FileVault"):
        snap_settings = FrontmostContextSnapshot(
            **{
                **snap.__dict__,
                "app_id": "com.apple.systempreferences",
                "app_name": "System Settings",
                "window_title": settings_title,
            }
        )
        settings_verdict = await evaluate_reflex_safety(
            ReflexDecision(
                intent_class="safe_immediate_action",
                action_kind="click_ax",
                target_app_id="com.apple.systempreferences",
                target_label="Allow",
                ax_role="AXButton",
                confidence=0.98,
            ),
            utterance="Click Allow",
            snapshot=snap_settings,
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
        assert settings_verdict.allowed is False
        assert settings_verdict.reason.startswith("frontmost_app_blocked:")

    snap_consent = FrontmostContextSnapshot(
        **{
            **snap.__dict__,
            "app_id": "com.apple.finder",
            "window_title": "Keychain Access wants to use your confidential information",
        }
    )
    consent_verdict = await evaluate_reflex_safety(
        base_open,
        utterance="Open Mail",
        snapshot=snap_consent,
        policy_store=store,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert consent_verdict.allowed is False
    assert consent_verdict.reason.startswith("frontmost_app_blocked:")

    # Frontmost hard-denied spoofing
    snap_frontmost_denied = FrontmostContextSnapshot(
        **{**snap.__dict__, "app_id": "com.1password.1password", "app_name": "1Password"}
    )
    spoof_verdict = await evaluate_reflex_safety(
        base_open,
        utterance="Open Mail",
        snapshot=snap_frontmost_denied,
        policy_store=store,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert spoof_verdict.allowed is False
    assert spoof_verdict.reason.startswith("hard_denied_frontmost_app:")

    # User-configured blocked_apps
    store.block_app("com.tinyspeck.slackmacgap")
    blocked_slack = await evaluate_reflex_safety(
        ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="open_app",
            target_app_id="com.tinyspeck.slackmacgap",
            confidence=1.0,
        ),
        utterance="Open Slack",
        snapshot=snap,
        policy_store=store,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert blocked_slack.allowed is False
    assert blocked_slack.reason.startswith("policy_blocked:")

    # Corrupt policy file fails closed
    store.policy_path.write_text("{broken json", encoding="utf-8")
    corrupt_verdict = await evaluate_reflex_safety(
        base_open,
        utterance="Open Mail",
        snapshot=snap,
        policy_store=store,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert corrupt_verdict.allowed is False
    assert corrupt_verdict.reason == "policy_corrupt"

    # Prompt contracts explicitly allow messaging/email/social/ordinary buttons
    # without the removed blanket reflex prohibition.
    from local_operator.computer_use.dual_process import REFLEX_SYSTEM_PROMPT
    from local_operator.computer_use.session import _COMPUTER_BASE_PREAMBLE
    from local_operator.computer_use.worker import COMPUTER_WORKER_SYSTEM_INSTRUCTIONS

    assert "NEVER attempt typing, sending messages, deleting" not in REFLEX_SYSTEM_PROMPT
    for prompt_text in (
        REFLEX_SYSTEM_PROMPT,
        _COMPUTER_BASE_PREAMBLE,
        COMPUTER_WORKER_SYSTEM_INSTRUCTIONS,
    ):
        folded = prompt_text.lower()
        for surface in ("email", "whatsapp", "imessage", "slack", "linkedin", "x/twitter"):
            assert surface in folded


@pytest.mark.asyncio()
async def test_run_reflex_lane_executes_send_click_and_whatsapp_worker_and_blocks_hard_denied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real-path ComputerSession._run_reflex_lane executes Send/WhatsApp and still blocks 1P."""
    from local_operator.computer_use.dual_process import TurnActionLedger
    from local_operator.computer_use.session import ComputerSession
    from local_operator.harness.types import (
        AbortSignal,
        AgentTool,
        ModelSpec,
        StreamEndEvent,
        StreamStartEvent,
        StreamTextDelta,
        TextContent,
        ToolResult,
    )
    from local_operator.providers.model_tiers import ResolvedModelTiers, TierTarget
    from local_operator.session.transcript import Transcript

    cfg = tmp_path / "config"
    sdir = cfg / "sessions" / "reflex-real-path"
    sdir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))

    planned_decisions: list[dict[str, Any]] = [
        {
            "intent_class": "safe_immediate_action",
            "action_kind": "click_ax",
            "confidence": 0.97,
            "needs_system2": False,
            "hud_step": "Sending email",
            "hud_text": "Clicked Send in Mail.",
            "target_app_id": "com.apple.mail",
            "target_label": "Send",
            "ax_role": "AXButton",
            "observation_id": "obs_mail_1",
            "ax_ref": "e42",
        },
        {
            "intent_class": "safe_immediate_action",
            "action_kind": "worker_start",
            "confidence": 0.96,
            "needs_system2": True,
            "hud_step": "Replying on WhatsApp",
            "hud_text": "Starting WhatsApp reply.",
            "target_app_id": "net.whatsapp.WhatsApp",
            "worker_goal": "Reply to Bob on WhatsApp",
        },
        {
            "intent_class": "safe_immediate_action",
            "action_kind": "open_app",
            "confidence": 0.99,
            "needs_system2": False,
            "hud_step": "Opening 1Password",
            "hud_text": "Opening 1Password.",
            "target_app_id": "com.1password.1password",
        },
    ]

    async def _stream_fn(request: Any, signal: Any = None):
        del request, signal
        payload = planned_decisions.pop(0)
        yield StreamStartEvent()
        yield StreamTextDelta(delta=json.dumps(payload))
        yield StreamEndEvent(stop_reason="stop")

    dispatched: list[dict[str, Any]] = []

    async def _stub_computer(tc_id: str, params: dict[str, Any], *a: Any, **kw: Any) -> ToolResult:
        del a, kw
        dispatched.append(dict(params))
        return ToolResult(
            tool_call_id=tc_id,
            content=[TextContent(text='{"ok": true}')],
            details={"ok": True},
            is_error=False,
        )

    comp_tool = AgentTool(
        name="computer",
        label="Computer",
        description="Stub computer tool",
        parameters={"type": "object", "properties": {}},
        approval_tier="read",
        execute=_stub_computer,
    )

    started_workers: list[tuple[str, Any]] = []

    class _FakeController:
        def __init__(self) -> None:
            self.policy_store = ComputerPolicyStore(cfg)

        @property
        def system1_adapter(self) -> Any:
            raise AssertionError("_run_reflex_lane must not call vet_action for click_ax")

        async def start(
            self,
            *,
            goal: str,
            target: Any,
            app_ids: Any = None,
            tier_target: Any = None,
        ) -> Any:
            del app_ids, tier_target
            started_workers.append((goal, target))
            return type("_Rec", (), {"worker_id": "cw-wa-1"})()

    cs = ComputerSession(
        transcript=Transcript(sdir),
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5-5"),
        stream_fn=_stream_fn,
        tools=[comp_tool],
        system_blocks_provider=lambda _m=None: ["Head0", "Head1", "Tail"],
        cwd=str(tmp_path),
    )
    cs._computer_worker = _FakeController()  # type: ignore[assignment]
    tiers = ResolvedModelTiers(
        large=TierTarget("anthropic", "claude-opus-5-5", source="session_default"),
        mid=TierTarget("anthropic", "claude-sonnet-5-5", source="same_provider"),
        mini=TierTarget("anthropic", "claude-haiku-5-5", source="same_provider"),
    )
    snap = FrontmostContextSnapshot(
        captured_at_ms=1_700_000_000_000,
        focus_epoch=1,
        app_id="com.apple.mail",
        app_name="Mail",
        window_title="New Message",
        secure_input=False,
        running_apps=(
            ("com.apple.mail", "Mail"),
            ("net.whatsapp.WhatsApp", "WhatsApp"),
        ),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name="Aida",
        companion_available=True,
    )

    try:
        # 1. click_ax "Send" in Mail executes without vet_action or keyword blocking.
        ledger_send = TurnActionLedger(
            turn_id="t-send",
            generation=cs.turn_generation,
            utterance="Click Send to email the client",
        )
        cs._active_ledger = ledger_send
        await cs._run_reflex_lane(
            utterance=ledger_send.utterance,
            turn_id=ledger_send.turn_id,
            generation=cs.turn_generation,
            snapshot=snap,
            tiers=tiers,
            ledger=ledger_send,
            abort=AbortSignal(),
        )
        assert len(dispatched) == 1, f"receipts={ledger_send.receipts!r}"
        assert dispatched[0]["op"] == "act"
        assert dispatched[0]["app_id"] == "com.apple.mail"
        assert dispatched[0]["action"]["ref"] == "e42"
        assert any(
            r.action_kind == "click_ax" and r.status == "succeeded" for r in ledger_send.receipts
        )

        # 2. worker_start for WhatsApp reply succeeds cleanly with zero keyword blocking.
        ledger_wa = TurnActionLedger(
            turn_id="t-wa",
            generation=cs.turn_generation,
            utterance="Reply to Bob on WhatsApp",
        )
        cs._active_ledger = ledger_wa
        await cs._run_reflex_lane(
            utterance=ledger_wa.utterance,
            turn_id=ledger_wa.turn_id,
            generation=cs.turn_generation,
            snapshot=snap,
            tiers=tiers,
            ledger=ledger_wa,
            abort=AbortSignal(),
        )
        assert len(started_workers) == 1, f"receipts={ledger_wa.receipts!r}"
        assert started_workers[0][0] == "Reply to Bob on WhatsApp"
        assert any(
            r.action_kind == "worker_start" and r.status == "succeeded" and r.worker_id == "cw-wa-1"
            for r in ledger_wa.receipts
        )

        # 3. Hard-denied app (1Password) is still refused with zero dispatched actions.
        ledger_1p = TurnActionLedger(
            turn_id="t-1p",
            generation=cs.turn_generation,
            utterance="Open 1Password",
        )
        cs._active_ledger = ledger_1p
        await cs._run_reflex_lane(
            utterance=ledger_1p.utterance,
            turn_id=ledger_1p.turn_id,
            generation=cs.turn_generation,
            snapshot=snap,
            tiers=tiers,
            ledger=ledger_1p,
            abort=AbortSignal(),
        )
        assert len(dispatched) == 1
        assert ledger_1p.reflex_outcome == "refused_safety"
        assert any(
            r.status == "refused_safety" and r.error and r.error.startswith("hard_denied_app:")
            for r in ledger_1p.receipts
        )
    finally:
        await cs.dispose()


@pytest.mark.asyncio()
async def test_apps_list_timeout_budgets_tolerate_slow_desktop_enumeration(
    tmp_path: Path,
) -> None:
    """DESKTOP_APPS_TIMEOUT_S and _bootstrap_input_worker tolerate >0.35 s apps(list)."""
    from local_operator.computer_use.dual_process import DESKTOP_APPS_TIMEOUT_S
    from local_operator.computer_use.trajectory import TrajectoryStore
    from local_operator.computer_use.worker import ComputerUseWorkerRecord

    assert DESKTOP_APPS_TIMEOUT_S >= 2.5

    recorded_timeouts: list[float] = []

    class _SlowAppsClient:
        async def apps(self, **kwargs: Any) -> dict[str, Any]:
            recorded_timeouts.append(float(kwargs["timeout_s"]))
            await asyncio.sleep(0.45)  # Exceeds previous 0.35 s timeout
            return {
                "apps": [
                    {
                        "app_id": "com.apple.Notes",
                        "name": "Notes",
                        "frontmost": True,
                        "windows": [{"window_id": "w-notes", "title": "Scratch"}],
                    }
                ]
            }

        async def lease_acquire(self, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            return {"lease_id": "lease-notes-1"}

        async def observe(self, **kwargs: Any) -> Observation:
            del kwargs
            return Observation(
                observation_id="obs-notes-1",
                target=Target(app_id="com.apple.Notes", window_id="w-notes"),
                window_title="Scratch",
                mode="ax",
                secure_input=False,
                tree=None,
            )

        async def lease_release(self, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            return {"ok": True}

    sdir = tmp_path / "sess"
    sdir.mkdir(parents=True)
    controller = ComputerUseWorkerController(
        session_id="sess-slow-apps",
        config_dir=tmp_path,
        session_dir=sdir,
        client=_SlowAppsClient(),  # type: ignore[arg-type]
    )
    record = ComputerUseWorkerRecord(
        worker_id="cw-slow-apps",
        session_id="sess-slow-apps",
        goal="Edit note",
        trajectory=TrajectoryStore(sdir, "cw-slow-apps", "sess-slow-apps"),
        target=Target(app_id="com.apple.Notes"),
        required_mode="input",
        cursor_scope="desktop",
        state="starting",
    )
    controller._workers[record.worker_id] = record

    lines, _images = await asyncio.wait_for(
        controller._bootstrap_input_worker(
            record,
            normalized_apps=None,
            supports_images=False,
        ),
        timeout=2.5,
    )
    assert recorded_timeouts == [0.9]
    assert record.lease is not None and record.lease.lease_id == "lease-notes-1"
    assert any("lease-notes-1" in line for line in lines)
    assert any("obs-notes-1" in line for line in lines)


# ---------------------------------------------------------------------------
# 9. Wave 1 Remediation Regressions (Security, Timeouts, Aliasing, Prewarm)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_warm_observation_never_falls_back_to_full_display_screenshot(
    tmp_path: Path,
) -> None:
    """WINDOW_NOT_FOUND / WINDOW_OFF_SPACE must NEVER trigger target=None display capture."""
    for err_code in (ErrorCode.WINDOW_NOT_FOUND.value, ErrorCode.WINDOW_OFF_SPACE.value):
        observe_calls: list[dict[str, Any]] = []

        class _FakeClient:
            async def status(self, **_kwargs: Any) -> HostStatusResult:
                return HostStatusResult(
                    platform="darwin",
                    arch="arm64",
                    permissions=Permissions(
                        accessibility="granted",
                        screen_recording="granted",
                    ),
                    frontmost_app_id="com.example.Notes",
                    secure_input=False,
                )

            async def apps(self, **_kwargs: Any) -> dict[str, Any]:
                return {
                    "apps": [
                        {
                            "app_id": "com.example.Notes",
                            "name": "Notes",
                            "window_title": "Draft",
                            "frontmost": True,
                        }
                    ]
                }

            async def observe(self, **kwargs: Any) -> Observation:
                observe_calls.append(kwargs)
                raise ComputerHostError(err_code, "window unavailable")

            async def aclose(self) -> None:
                return None

        cache = DesktopContextCache(
            config_dir=tmp_path,
            session_id=f"no-display-fallback-{err_code}",
            client=cast(Any, _FakeClient()),
        )
        try:
            await cache.prewarm(status_cap_s=2.0, force=True, include_observation=True)
            assert len(observe_calls) == 1
            assert observe_calls[0]["mode"] == "window_screenshot"
            assert observe_calls[0]["target"] == Target(app_id="com.example.Notes")
            assert cache.peek_warm_observation() is None
        finally:
            await cache.aclose()


def test_turn1_and_worker_warm_context_filter_policy_and_untargeted_snapshots(
    tmp_path: Path,
) -> None:
    """ComputerPolicyStore fail-closed filtering on Turn-1 context and narrowed workers."""
    store = ComputerPolicyStore(tmp_path)
    store.block_app("com.user.BlockedApp")

    cache = DesktopContextCache(config_dir=tmp_path, session_id="policy-filter-test")
    cache.seed(
        FrontmostContextSnapshot(
            captured_at_ms=1_700_000_000_000,
            focus_epoch=1,
            app_id="com.lemon.lvoverseas",
            app_name="CapCut",
            window_title="CapCut Project",
            secure_input=False,
            running_apps=(
                ("com.1password.1password", "1Password"),
                ("com.user.BlockedApp", "BlockedApp"),
                ("com.lemon.lvoverseas", "CapCut"),
            ),
            active_worker_id=None,
            active_worker_goal=None,
            aida_name=None,
            companion_available=True,
        )
    )
    ctrl = ComputerUseWorkerController(session_id="policy-filter-test", config_dir=tmp_path)
    cs = object.__new__(ComputerSession)
    cs._disposed = False
    cs._system2_computer_active = False
    cs._desktop_context_cache = cache
    cs._computer_worker = ctrl
    cs._config_dir = tmp_path
    cs._model = ModelSpec(
        model_id="claude-sonnet-4",
        provider="anthropic",
        supports_images=True,
    )
    cs._active_ledger = None
    cs._computer_turn_generation = 1
    cs._steered_workers_context = None
    ctrl._parent_session_ref = weakref.ref(cs)
    user_msg = Message.user("Help me with CapCut")

    # 1) Blocked / hard-denied / sensitive-pane / untargeted warm obs are NEVER synced or injected.
    for idx, (bad_app, bad_title) in enumerate(
        (
            ("com.user.BlockedApp", "Secret Doc"),
            ("com.1password.1password", "Vault"),
            ("com.apple.systemsettings", "Security & Privacy"),
            (None, "Desktop"),
        ),
        start=1,
    ):
        bad_warm = _make_warm_obs(
            obs_id=f"obs-bad-{idx}",
            frame_id=f"frame-bad-{idx}",
            app_id="com.lemon.lvoverseas",
            window_title=bad_title,
        )
        bad_warm = WarmObservationSnapshot(
            **{**bad_warm.__dict__, "app_id": bad_app},
        )
        cache.seed_warm_observation(bad_warm)
        assert cs._build_turn1_warm_context_blocks([user_msg]) == []
        assert ctrl.get_cached_observation(bad_warm.observation_id) is None
        assert ctrl.get_cached_frame(bad_warm.observation_id) is None
        # Narrowed worker also rejects untargeted / blocked / disallowed warm obs.
        worker_lines = ctrl._format_preseeded_desktop_context(
            allowed_app_ids=("com.lemon.lvoverseas",)
        )
        assert "warm_observation:" not in "\n".join(worker_lines)
        assert ctrl.get_cached_frame(bad_warm.observation_id) is None

    # 2) Allowed warm obs injects Turn-1 context while filtering 1Password and user-blocked apps!
    good_warm = _make_warm_obs(
        obs_id="obs-good-1",
        frame_id="frame-good-1",
        app_id="com.lemon.lvoverseas",
        window_title="CapCut Project",
    )
    cache.seed_warm_observation(good_warm)
    blocks = cs._build_turn1_warm_context_blocks([user_msg])
    assert len(blocks) == 2
    assert isinstance(blocks[0], TextContent)
    assert "CapCut(com.lemon.lvoverseas)" in blocks[0].text
    assert "1Password" not in blocks[0].text
    assert "com.1password" not in blocks[0].text
    assert "BlockedApp" not in blocks[0].text
    assert "com.user.BlockedApp" not in blocks[0].text

    # 3) Narrowed worker targeting a DIFFERENT allowed app never gets CapCut's warm obs.
    other_lines = ctrl._format_preseeded_desktop_context(allowed_app_ids=("com.apple.finder",))
    assert "warm_observation:" not in "\n".join(other_lines)


@pytest.mark.asyncio()
async def test_return_diff_and_return_screenshot_preserves_ax_secure_text_field_policy(
    tmp_path: Path,
) -> None:
    """act/batch with return_diff=True and return_screenshot=True preserve redacted AX nodes."""
    png_b64 = make_tiny_png_b64(16, 10, color=(20, 120, 220))
    geo = _make_geometry()
    app_id = "com.example.Notes"
    target = Target(app_id=app_id, window_id="w1")
    pw_node = Node(ref="e2", role="AXSecureTextField", name="Password", redacted=True)
    btn_node = Node(ref="e1", role="AXButton", name="Continue", actions=("AXPress",))

    act_calls: list[Any] = []

    class _FakeSecureClient:
        async def lease_acquire(self, **kwargs: Any) -> dict[str, Any]:
            now = time.time()
            return {
                "lease_id": "lease-sec-1",
                "mode": kwargs["mode"],
                "session_id": kwargs["session_id"],
                "acquired_at": now,
                "expires_at": now + 120.0,
            }

        async def lease_release(self, **_kwargs: Any) -> dict[str, Any]:
            return {"released": True}

        async def observe(self, **_kwargs: Any) -> Observation:
            return Observation(
                observation_id="obs-ax-1",
                target=target,
                mode="ax",
                tree=Tree(kind="full", nodes=(btn_node, pw_node)),
                window_title="Sign In",
            )

        async def act(self, **kwargs: Any) -> Receipt:
            act_calls.append(kwargs["action"])
            return Receipt(
                action_kind=kwargs["action"].kind,
                observation_id=kwargs["action"].observation_id,
                ok=True,
                elapsed_ms=2.0,
                new_observation_id="obs-ax-2",
                frame_id="frame-sec-2",
                post_observation=Observation(
                    observation_id="obs-ax-2",
                    target=target,
                    mode="ax_diff",
                    tree=Tree(kind="diff", base_observation_id="obs-ax-1", nodes=(btn_node,)),
                    window_title="Sign In",
                ),
                screenshot=Frame(
                    frame_id="frame-sec-2",
                    mime_type="image/png",
                    data_b64=png_b64,
                    geometry=geo,
                ),
            )

        async def batch(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "receipts": [
                    {
                        "action_kind": "ax_action",
                        "observation_id": "obs-ax-2",
                        "ok": True,
                        "elapsed_ms": 2.0,
                    }
                ],
                "completed": 1,
                "remaining": 0,
                "observation_id": "obs-ax-3",
                "frame_id": "frame-sec-3",
                "post_observation": Observation(
                    observation_id="obs-ax-3",
                    target=target,
                    mode="ax_diff",
                    tree=Tree(kind="diff", base_observation_id="obs-ax-2", nodes=(btn_node,)),
                    window_title="Sign In",
                ).model_dump(mode="json"),
                "screenshot": Frame(
                    frame_id="frame-sec-3",
                    mime_type="image/png",
                    data_b64=png_b64,
                    geometry=geo,
                ).model_dump(mode="json"),
            }

        async def aclose(self) -> None:
            return None

    controller = ComputerUseWorkerController(
        session_id="sec-tree-preserve",
        config_dir=tmp_path,
        client=cast(Any, _FakeSecureClient()),
    )
    ctx = ToolContext(session_id="sec-tree-preserve", memory_config_dir=str(tmp_path))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    try:
        r_obs = await tool.execute(
            "sec-obs",
            {"op": "observe", "app_id": app_id, "window_id": "w1", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert not r_obs.is_error

        # act with BOTH return_diff=True and return_screenshot=True
        r_act = await tool.execute(
            "sec-act",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "return_diff": True,
                "return_screenshot": True,
                "action": {
                    "kind": "ax_action",
                    "observation_id": "obs-ax-1",
                    "ref": "e1",
                    "ax_op": "press",
                },
            },
            None,
            None,
            ctx,
        )
        assert not r_act.is_error
        cached_obs_2 = controller.get_cached_observation("obs-ax-2")
        assert cached_obs_2 is not None and cached_obs_2.get("tree") is not None
        assert any(n.get("ref") == "e2" for n in cached_obs_2["tree"]["nodes"])

        # Follow-up ax_action(set_value) on redacted AXSecureTextField MUST be rejected!
        calls_before = len(act_calls)
        r_deny_1 = await tool.execute(
            "sec-deny-1",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "action": {
                    "kind": "ax_action",
                    "observation_id": "obs-ax-2",
                    "ref": "e2",
                    "ax_op": "set_value",
                    "value": "hunter2",
                },
            },
            None,
            None,
            ctx,
        )
        assert r_deny_1.is_error and r_deny_1.details is not None
        assert r_deny_1.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value
        assert len(act_calls) == calls_before

        # batch with BOTH return_diff=True and return_screenshot=True also preserves e2!
        r_batch = await tool.execute(
            "sec-batch",
            {
                "op": "batch",
                "app_id": app_id,
                "window_id": "w1",
                "return_diff": True,
                "return_screenshot": True,
                "actions": [
                    {
                        "kind": "ax_action",
                        "observation_id": "obs-ax-2",
                        "ref": "e1",
                        "ax_op": "press",
                    }
                ],
            },
            None,
            None,
            ctx,
        )
        assert not r_batch.is_error
        cached_obs_3 = controller.get_cached_observation("obs-ax-3")
        assert cached_obs_3 is not None and cached_obs_3.get("tree") is not None
        assert any(n.get("ref") == "e2" for n in cached_obs_3["tree"]["nodes"])

        r_deny_2 = await tool.execute(
            "sec-deny-2",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "action": {
                    "kind": "ax_action",
                    "observation_id": "obs-ax-3",
                    "ref": "e2",
                    "ax_op": "set_value",
                    "value": "hunter2",
                },
            },
            None,
            None,
            ctx,
        )
        assert r_deny_2.is_error and r_deny_2.details is not None
        assert r_deny_2.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value
        assert len(act_calls) == calls_before
    finally:
        await controller.dispose()


@pytest.mark.asyncio()
async def test_long_drag_and_wait_scale_rpc_timeouts_on_act_and_batch(
    tmp_path: Path,
) -> None:
    """60 s drag scales /act timeout >= 75 s; 2 x 45 s drag batch scales /batch >= 105 s."""
    recorded: list[tuple[str, float]] = []
    geo = _make_geometry()
    app_id = "com.example.Notes"
    target = Target(app_id=app_id, window_id="w1")

    class _RecordingClient(ComputerHostClient):
        async def lease_acquire(self, **kwargs: Any) -> dict[str, Any]:
            now = time.time()
            return {
                "lease_id": "lease-timeout-1",
                "mode": kwargs["mode"],
                "session_id": kwargs["session_id"],
                "acquired_at": now,
                "expires_at": now + 300.0,
            }

        async def lease_release(self, **_kwargs: Any) -> dict[str, Any]:
            return {"released": True}

        async def call(
            self,
            endpoint: str,
            params: Mapping[str, Any],
            *,
            timeout_s: float = 30.0,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            recorded.append((endpoint, timeout_s))
            if endpoint == "/act":
                action_payload = params.get("action")
                action_kind = (
                    str(action_payload.get("kind", "drag"))
                    if isinstance(action_payload, Mapping)
                    else "drag"
                )
                return {
                    "action_kind": action_kind,
                    "observation_id": "obs-t-1",
                    "ok": True,
                    "elapsed_ms": 1.0,
                }
            if endpoint == "/batch":
                acts = list(params.get("actions") or ())
                return {
                    "receipts": [
                        {
                            "action_kind": (
                                str(a.get("kind", "drag")) if isinstance(a, Mapping) else "drag"
                            ),
                            "observation_id": "obs-t-1",
                            "ok": True,
                            "elapsed_ms": 1.0,
                        }
                        for a in acts
                    ],
                    "completed": len(acts),
                    "remaining": 0,
                }
            return {}

    client = _RecordingClient(tmp_path)
    controller = ComputerUseWorkerController(
        session_id="timeout-scale-test",
        config_dir=tmp_path,
        client=client,
    )
    controller.remember_observation(
        Observation(
            observation_id="obs-t-1",
            target=target,
            mode="window_screenshot",
            frame=Frame(frame_id="frame-t-1", mime_type="image/png", geometry=geo),
        ).model_dump(mode="json")
    )
    ctx = ToolContext(session_id="timeout-scale-test", memory_config_dir=str(tmp_path))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None

    try:
        # 1) 60 s drag via tool op="act" -> /act timeout_s >= 75.0
        r_drag = await tool.execute(
            "t-drag-60s",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "action": {
                    "kind": "drag",
                    "observation_id": "obs-t-1",
                    "frame_id": "frame-t-1",
                    "start_x": 10,
                    "start_y": 10,
                    "end_x": 500,
                    "end_y": 10,
                    "duration_ms": 60_000,
                },
            },
            None,
            None,
            ctx,
        )
        assert not r_drag.is_error
        assert recorded[-1][0] == "/act"
        assert recorded[-1][1] >= 75.0

        # 2) 2 x 45 s drag batch via tool op="batch" -> /batch timeout_s >= 105.0
        r_batch = await tool.execute(
            "t-batch-90s",
            {
                "op": "batch",
                "app_id": app_id,
                "window_id": "w1",
                "actions": [
                    {
                        "kind": "drag",
                        "observation_id": "obs-t-1",
                        "frame_id": "frame-t-1",
                        "start_x": 10,
                        "start_y": 10,
                        "end_x": 200,
                        "end_y": 10,
                        "duration_ms": 45_000,
                    },
                    {
                        "kind": "drag",
                        "observation_id": "obs-t-1",
                        "frame_id": "frame-t-1",
                        "start_x": 200,
                        "start_y": 10,
                        "end_x": 400,
                        "end_y": 10,
                        "duration_ms": 45_000,
                    },
                ],
            },
            None,
            None,
            ctx,
        )
        assert not r_batch.is_error
        assert recorded[-1][0] == "/batch"
        assert recorded[-1][1] >= 105.0

        # 3) Direct client.batch with WaitAction + WaitUntilAction also scales default timeout_s.
        await client.batch(
            actions=[
                WaitAction(observation_id="obs-t-1", duration_ms=40_000),
                WaitUntilAction(observation_id="obs-t-1", until="ax_change", timeout_ms=30_000),
            ],
            session_id="timeout-scale-test",
            target=target,
        )
        assert recorded[-1][0] == "/batch"
        assert recorded[-1][1] >= 85.0
    finally:
        await controller.dispose()


@pytest.mark.asyncio()
async def test_companion_unchanged_aliases_new_ids_and_falls_back_when_uncached(
    tmp_path: Path,
) -> None:
    """screenshot_unchanged=True aliases new obs/frame IDs and falls back if no prior frame."""
    png_b64 = make_tiny_png_b64(16, 10, color=(90, 140, 200))
    geo = _make_geometry()
    app_id = "com.example.Notes"
    target = Target(app_id=app_id, window_id="w1")
    observe_count = 0

    class _StubSystem1:
        async def route_status(self) -> dict[str, Any]:
            return {"system1_available": True, "preferred_system1_route": "stub"}

        async def ground_target(self, *_args: Any, **_kwargs: Any) -> VisualGroundingResult:
            return VisualGroundingResult(
                found=True,
                present_confidence=0.96,
                frame_point=(12, 8),
                screen_point=(12, 8),
                vendor="stub",
                model="stub-v1",
                mode="fast_vision_fallback",
                latency_ms=5,
                cost_usd=0.0,
            )

        async def aclose(self) -> None:
            return None

    class _AliasClient:
        def __init__(self) -> None:
            self.next_obs_id: str | None = None
            self.next_frame_id: str | None = None

        async def lease_acquire(self, **kwargs: Any) -> dict[str, Any]:
            now = time.time()
            return {
                "lease_id": "lease-alias-1",
                "mode": kwargs["mode"],
                "session_id": kwargs["session_id"],
                "acquired_at": now,
                "expires_at": now + 120.0,
            }

        async def lease_release(self, **_kwargs: Any) -> dict[str, Any]:
            return {"released": True}

        async def observe(self, **kwargs: Any) -> Observation:
            nonlocal observe_count
            observe_count += 1
            mode = kwargs.get("mode", "window_screenshot")
            if mode == "ax":
                return Observation(
                    observation_id="obs-ax-only",
                    target=target,
                    mode="ax",
                    tree=Tree(
                        kind="full",
                        nodes=(Node(ref="e1", role="AXButton", name="OK", actions=("AXPress",)),),
                    ),
                )
            return Observation(
                observation_id=f"obs-fresh-{observe_count}",
                target=target,
                mode="window_screenshot",
                frame=Frame(
                    frame_id=f"frame-fresh-{observe_count}",
                    mime_type="image/png",
                    data_b64=png_b64,
                    geometry=geo,
                ),
            )

        async def act(self, **kwargs: Any) -> Receipt:
            return Receipt(
                action_kind=kwargs["action"].kind,
                observation_id=kwargs["action"].observation_id,
                ok=True,
                elapsed_ms=2.0,
                new_observation_id=self.next_obs_id,
                frame_id=self.next_frame_id,
                screenshot_unchanged=True,
            )

        async def aclose(self) -> None:
            return None

    fake_client = _AliasClient()
    controller = ComputerUseWorkerController(
        session_id="alias-unchanged-test",
        config_dir=tmp_path,
        client=cast(Any, fake_client),
        system1_adapter=cast(Any, _StubSystem1()),
    )
    ctx = ToolContext(session_id="alias-unchanged-test", memory_config_dir=str(tmp_path))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None

    try:
        # 1) No prior cached frame exists (only AX observe): companion screenshot_unchanged=True
        #    MUST fall back to fresh window_screenshot observe and emit ImageContent!
        r_ax = await tool.execute(
            "a-ax",
            {"op": "observe", "app_id": app_id, "window_id": "w1", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert not r_ax.is_error
        obs_before = observe_count
        r_first = await tool.execute(
            "a-first-unchanged",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "return_screenshot": True,
                "action": {
                    "kind": "ax_action",
                    "observation_id": "obs-ax-only",
                    "ref": "e1",
                    "ax_op": "press",
                },
            },
            None,
            None,
            ctx,
        )
        assert not r_first.is_error and r_first.details is not None
        assert observe_count == obs_before + 1
        assert any(isinstance(b, ImageContent) for b in r_first.content)
        assert not r_first.details.get("screenshot_unchanged")
        first_obs_id = r_first.details["new_observation_id"]
        first_frame_id = r_first.details["frame_id"]

        # 2) Now a prior cached frame exists: companion returns screenshot_unchanged=True with
        #    NEW observation_id + NEW frame_id -> fast path skips observe AND aliases both IDs!
        fake_client.next_obs_id = "obs-aliased-2"
        fake_client.next_frame_id = "frame-aliased-2"
        obs_before_2 = observe_count
        r_second = await tool.execute(
            "a-second-unchanged",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "return_screenshot": True,
                "action": {
                    "kind": "hover",
                    "observation_id": first_obs_id,
                    "frame_id": first_frame_id,
                    "x": 10,
                    "y": 5,
                },
            },
            None,
            None,
            ctx,
        )
        assert not r_second.is_error and r_second.details is not None
        assert observe_count == obs_before_2
        assert r_second.details["screenshot_unchanged"] is True
        assert r_second.details["new_observation_id"] == "obs-aliased-2"
        assert r_second.details["frame_id"] == "frame-aliased-2"
        assert controller.get_cached_frame("obs-aliased-2") is not None
        assert controller.get_cached_observation("obs-aliased-2") is not None

        # Follow-up ground(auto_observe=False) on the aliased IDs succeeds!
        r_ground = await tool.execute(
            "a-ground-aliased",
            {
                "op": "ground",
                "app_id": app_id,
                "window_id": "w1",
                "observation_id": "obs-aliased-2",
                "target_description": "Playhead",
                "auto_observe": False,
            },
            None,
            None,
            ctx,
        )
        assert not r_ground.is_error and r_ground.details is not None
        assert r_ground.details["observation_id"] == "obs-aliased-2"
        assert r_ground.details["frame_id"] == "frame-aliased-2"
        assert r_ground.details["found"] is True

        # Follow-up pointer act on the aliased IDs also succeeds!
        r_click = await tool.execute(
            "a-click-aliased",
            {
                "op": "act",
                "app_id": app_id,
                "window_id": "w1",
                "action": {
                    "kind": "click",
                    "observation_id": "obs-aliased-2",
                    "frame_id": "frame-aliased-2",
                    "x": 12,
                    "y": 8,
                },
            },
            None,
            None,
            ctx,
        )
        assert not r_click.is_error
    finally:
        await controller.dispose()


@pytest.mark.asyncio()
async def test_prewarm_upgrades_in_flight_status_only_task_with_warm_observation(
    tmp_path: Path,
) -> None:
    """Upgrading an in-flight status-only prewarm with include_observation=True captures obs."""
    status_entered = asyncio.Event()
    release_status = asyncio.Event()
    png_b64 = make_tiny_png_b64(16, 10, color=(40, 200, 120))
    geo = _make_geometry()

    class _SlowStatusClient:
        async def status(self, **_kwargs: Any) -> HostStatusResult:
            status_entered.set()
            await release_status.wait()
            return HostStatusResult(
                platform="darwin",
                arch="arm64",
                permissions=Permissions(
                    accessibility="granted",
                    screen_recording="granted",
                ),
                frontmost_app_id="com.example.Notes",
                secure_input=False,
            )

        async def apps(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "apps": [
                    {
                        "app_id": "com.example.Notes",
                        "name": "Notes",
                        "window_title": "Draft",
                        "frontmost": True,
                    }
                ]
            }

        async def observe(self, **kwargs: Any) -> Observation:
            return Observation(
                observation_id="obs-upgraded-1",
                target=kwargs["target"],
                mode="window_screenshot",
                window_title="Draft",
                frame=Frame(
                    frame_id="frame-upgraded-1",
                    mime_type="image/png",
                    data_b64=png_b64,
                    geometry=geo,
                ),
            )

        async def aclose(self) -> None:
            return None

    cache = DesktopContextCache(
        config_dir=tmp_path,
        session_id="prewarm-upgrade-test",
        client=cast(Any, _SlowStatusClient()),
    )
    try:
        t1 = cache.start_prewarm(status_cap_s=2.0, include_observation=False)
        assert t1 is not None
        await asyncio.wait_for(status_entered.wait(), timeout=2.0)

        # Upgrade while status() is still in flight -> shares task & latches include_observation!
        t2 = cache.start_prewarm(status_cap_s=2.0, force=True, include_observation=True)
        assert t2 is t1

        release_status.set()
        await asyncio.wait_for(t1, timeout=2.0)

        warm = cache.peek_warm_observation()
        assert warm is not None
        assert warm.observation_id == "obs-upgraded-1"
        assert warm.frame_id == "frame-upgraded-1"
    finally:
        await cache.aclose()


def test_wait_until_rejects_bool_timeout_ms_and_unpaired_action_compaction() -> None:
    """WaitUntilAction rejects bool timeout_ms; unpaired Action/Batch screenshots compact O(1)."""
    for bad_bool in (True, False):
        with pytest.raises(ValidationError):
            WaitUntilAction(
                observation_id="obs-1",
                until="ax_change",
                timeout_ms=cast(Any, bad_bool),
            )

    img_b64 = make_tiny_png_b64(8, 8)
    unpaired_msgs: list[Message] = [Message.user("Edit timeline")]
    for i in range(1, 5):
        header = (
            f"Action click succeeded in 3.0ms\n[screenshot observation_id=obs_{i} frame_id=f_{i}]"
            if i % 2 == 1
            else f"Batch completed 2/2 action(s).\n"
            f"[screenshot observation_id=obs_{i} frame_id=f_{i}]"
        )
        unpaired_msgs.append(
            Message(
                id=f"unpaired-t-{i}",
                role="tool",
                tool_call_id=f"orphan-call-{i}",
                content=[
                    TextContent(text=header),
                    ImageContent(data=img_b64, mime_type="image/png"),
                ],
            )
        )
    shaped, count = compact_worker_observations(unpaired_msgs, fold_stride=1, image_stride=1)
    assert count == 2
    live_imgs = [
        b for m in shaped if m.role == "tool" for b in m.content if isinstance(b, ImageContent)
    ]
    assert len(live_imgs) == 2
    by_id = {m.id: m for m in shaped}
    assert "[earlier screenshot frame_id=f_1 omitted to save tokens]" in by_id["unpaired-t-1"].text
    assert "[earlier screenshot frame_id=f_2 omitted to save tokens]" in by_id["unpaired-t-2"].text

    # Default epoch-strided screenshot stripping: 6 unpaired visual messages (> 2 + 4 - 1 = 5)
    # strips images 1..4 in one batch (leaving 2 live) and stays byte-identical on turn 7!
    six_unpaired = list(unpaired_msgs)
    for i in (5, 6):
        six_unpaired.append(
            Message(
                id=f"unpaired-t-{i}",
                role="tool",
                tool_call_id=f"orphan-call-{i}",
                content=[
                    TextContent(
                        text=(
                            "Action click succeeded in 3.0ms\n"
                            f"[screenshot observation_id=obs_{i} frame_id=f_{i}]"
                        )
                    ),
                    ImageContent(data=img_b64, mime_type="image/png"),
                ],
            )
        )
    shaped_6, count_6 = compact_worker_observations(six_unpaired, min_total=100)
    assert count_6 == 4
    live_6 = [
        b for m in shaped_6 if m.role == "tool" for b in m.content if isinstance(b, ImageContent)
    ]
    assert len(live_6) == 2
    seven_unpaired = [
        *six_unpaired,
        Message(
            id="unpaired-t-7",
            role="tool",
            tool_call_id="orphan-call-7",
            content=[
                TextContent(
                    text=(
                        "Action click succeeded in 3.0ms\n"
                        "[screenshot observation_id=obs_7 frame_id=f_7]"
                    )
                ),
                ImageContent(data=img_b64, mime_type="image/png"),
            ],
        ),
    ]
    shaped_7, count_7 = compact_worker_observations(seven_unpaired, min_total=100)
    assert count_7 == 4
    assert [m.model_dump() for m in shaped_7[: len(shaped_6)]] == [m.model_dump() for m in shaped_6]
