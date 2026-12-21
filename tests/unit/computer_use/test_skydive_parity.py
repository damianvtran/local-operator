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
8. Reflex everyday desktop verbs (`edit`, `write`, `type`, etc.) allowed for
   safe navigation/worker launch while destructive/auth/billing remain refused.
"""

from __future__ import annotations

import asyncio
import base64
import time
import weakref
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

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
    FrameGeometry,
    HoverAction,
    MouseDownAction,
    MouseUpAction,
    Point,
    Receipt,
    Target,
    TripleClickAction,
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
            assert r_dup.json()["result"]["generation"] == 2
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
        await cache.prewarm(force=True, include_observation=True)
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
        assert r_live.status_code == 200
        assert r_live.json()["result"] == {"prewarmed": True, "session_id": "sess-live-1"}
        assert fake_session.prewarm_calls == [(True, True)]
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
    cs._steered_workers_context = (1, ["cw-99"])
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

    # 1) Short 4-step visual run (< min_total=5): text receipts stay intact while images 1 & 2
    #    are replaced with compact frame_id stubs, leaving strictly 2 live ImageContent blocks!
    short_msgs = _build_visual_history(4)
    shaped_4, count_4 = compact_worker_observations(short_msgs)
    assert count_4 == 2
    live_images_4 = [
        b
        for m in shaped_4
        if m.role == "tool"
        for b in m.content
        if isinstance(b, ImageContent)
    ]
    assert len(live_images_4) == 2
    by_id_4 = {m.id: m for m in shaped_4}
    assert "[earlier screenshot frame_id=frame_001 omitted to save tokens]" in by_id_4["t-1"].text
    assert "[earlier screenshot frame_id=frame_002 omitted to save tokens]" in by_id_4["t-2"].text
    assert "Action click succeeded" in by_id_4["t-1"].text
    assert any(isinstance(b, ImageContent) for b in by_id_4["t-3"].content)
    assert any(isinstance(b, ImageContent) for b in by_id_4["t-4"].content)

    # 2) Long 20-step visual run: O(1) vision tokens (<= 2 live screenshots total!).
    long_msgs = _build_visual_history(20)
    shaped_20, count_20 = compact_worker_observations(long_msgs)
    assert count_20 == 18
    live_images_20 = [
        b
        for m in shaped_20
        if m.role == "tool"
        for b in m.content
        if isinstance(b, ImageContent)
    ]
    assert len(live_images_20) == 2
    # Deterministic on repeated calls & original messages never mutated.
    shaped_20_again, _ = compact_worker_observations(long_msgs)
    assert [m.model_dump() for m in shaped_20] == [m.model_dump() for m in shaped_20_again]
    orig_imgs = sum(
        1 for m in long_msgs if any(isinstance(b, ImageContent) for b in m.content)
    )
    assert orig_imgs == 20

    # 3) Signed-thinking prefix boundary is never mutated.
    signed_msgs = _build_visual_history(6, include_signed_prefix=True)
    shaped_signed, _ = compact_worker_observations(signed_msgs)
    by_id_signed = {m.id: m for m in shaped_signed}
    # t-1 is before signed assistant a-2, so its ImageContent stays untouched.
    assert any(isinstance(b, ImageContent) for b in by_id_signed["t-1"].content)
    # Post-signed tool messages t-2..t-6 (5 messages) keep only t-5 and t-6 images live.
    post_signed_imgs = [
        b
        for i in range(2, 7)
        for b in by_id_signed[f"t-{i}"].content
        if isinstance(b, ImageContent)
    ]
    assert len(post_signed_imgs) == 2


# ---------------------------------------------------------------------------
# 8. Reflex everyday desktop verbs allowed while dangerous intents remain refused
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_reflex_allows_everyday_desktop_verbs_and_blocks_destructive_intents(
    tmp_path: Path,
) -> None:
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
        aida_name=None,
        companion_available=True,
    )

    # Everyday creative/editing requests allow safe Lane-1 open_app / worker_start!
    for utterance, action, app_id in (
        ("Open CapCut and edit my video", "open_app", "com.lemon.lvoverseas"),
        ("Open Notes and write a quick outline", "open_app", "com.apple.Notes"),
        ("Open CapCut and edit my timeline", "worker_start", "com.lemon.lvoverseas"),
    ):
        decision = ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind=action,
            target_app_id=app_id,
            worker_goal=utterance if action == "worker_start" else None,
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
        assert verdict.allowed is True, f"{utterance!r} should be allowed, got {verdict}"

    # Destructive / external-send / auth cues remain strictly refused!
    for bad_utterance in (
        "Delete the video project in CapCut",
        "Send an email to the client",
        "Enter my password in Safari",
        "Approve the payment checkout",
    ):
        decision = ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind="open_app",
            target_app_id="com.lemon.lvoverseas",
            confidence=0.95,
        )
        verdict = await evaluate_reflex_safety(
            decision,
            utterance=bad_utterance,
            snapshot=snap,
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
        assert verdict.allowed is False
        assert verdict.reason == "unsafe_utterance_token"
