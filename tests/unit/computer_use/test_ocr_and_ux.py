"""Unit & integration tests for Vision OCR grounding and cold-start UX fixes."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio

from local_operator.computer_use.ocr_grounding import (
    format_ocr_blocks,
    match_ocr_target,
)
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.protocol import (
    CoordinateSpace,
    ErrorCode,
    FrameGeometry,
    OcrBlock,
    Rect,
    Target,
)
from local_operator.computer_use.system1 import System1VisualAdapter
from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.trajectory import TrajectoryStore
from local_operator.computer_use.worker import (
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)
from local_operator.harness.types import AgentTool, ToolContext
from tests.computer_use.conftest import MockComputerHostServer

APP_A = "com.example.Notes"
APP_B = "com.example.Calculator"


def _geo(
    *,
    mv_w: int = 1000,
    mv_h: int = 600,
    nat_w: int = 2000,
    nat_h: int = 1200,
    capture_bounds: Rect | None = None,
) -> FrameGeometry:
    return FrameGeometry(
        native=CoordinateSpace(width=nat_w, height=nat_h),
        model_visible=CoordinateSpace(width=mv_w, height=mv_h),
        capture_bounds=capture_bounds,
    )


def _block(
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    conf: float = 0.96,
    mv_w: float = 1000.0,
    mv_h: float = 600.0,
    desktop_bounds: Rect | None = None,
) -> OcrBlock:
    return OcrBlock(
        text=text,
        confidence=conf,
        bounds=Rect(x=x, y=y, width=w, height=h),
        normalized_bounds=Rect(x=x / mv_w, y=y / mv_h, width=w / mv_w, height=h / mv_h),
        desktop_bounds=desktop_bounds,
    )


# ---------------------------------------------------------------------------
# 1. Pure Vision OCR grounding module tests
# ---------------------------------------------------------------------------


def test_match_ocr_target_exact_wrapper_phrase_and_desktop_projection() -> None:
    geo = _geo(capture_bounds=Rect(x=200.0, y=100.0, width=1000.0, height=600.0))
    blocks = [
        _block(
            "Allow",
            600,
            400,
            80,
            28,
            conf=0.98,
            desktop_bounds=Rect(x=800.0, y=500.0, width=80.0, height=28.0),
        ),
        _block("Select", 100, 120, 60, 22, conf=0.95),
        _block("all", 168, 121, 30, 21, conf=0.93),
        _block("Continue to Checkout", 300, 300, 200, 30, conf=0.94),
        _block("Send", 850, 520, 60, 26, conf=0.97),
    ]

    # Exact match with desktop_bounds
    res_allow = match_ocr_target("Allow", blocks, frame_geometry=geo, ocr_latency_ms=72.4)
    assert res_allow is not None
    assert res_allow.found is True
    assert res_allow.mode == "vision_ocr"
    assert res_allow.vendor == "apple_vision"
    assert res_allow.model == "VNRecognizeTextRequest"
    assert res_allow.cost_usd == 0.0
    assert res_allow.latency_ms == 72
    assert res_allow.frame_point == (640, 414)
    assert res_allow.screen_point == (840, 514)
    assert res_allow.screen_box == Rect(x=800.0, y=500.0, width=80.0, height=28.0)

    # Wrapper stripping ('button "Send"') + capture_bounds fallback when desktop_bounds is None
    res_send = match_ocr_target('button "Send"', blocks, frame_geometry=geo)
    assert res_send is not None
    assert res_send.frame_point == (880, 533)
    assert res_send.screen_point == (200 + 880, 100 + 533)

    # Adjacent same-row multi-block phrase ("Select" + "all" -> union box 100..198, 120..142)
    res_phrase = match_ocr_target("Select all", blocks, frame_geometry=geo)
    assert res_phrase is not None
    assert res_phrase.frame_point == (149, 131)
    assert res_phrase.extra_answers["match_tier"] == "adjacent_row_exact"

    # Word-boundary substring match
    res_sub = match_ocr_target("Continue", blocks, frame_geometry=geo, min_confidence=0.75)
    assert res_sub is not None
    assert res_sub.frame_point == (400, 315)


def test_match_ocr_target_strict_confidence_gate_and_visual_query_passthrough() -> None:
    geo = _geo()
    blocks = [
        _block("Allow", 600, 400, 80, 28, conf=0.60),  # below default 0.75 threshold
        _block("Cancel", 500, 400, 80, 28, conf=0.95),
    ]

    # Low Vision confidence MUST return None (never hallucinate coords!)
    assert match_ocr_target("Allow", blocks, frame_geometry=geo, min_confidence=0.75) is None
    # Absent target returns None
    assert match_ocr_target("Export PDF", blocks, frame_geometry=geo) is None
    # Visual/spatial queries fall through to VLM instead of clicking adjacent text!
    assert match_ocr_target('icon next to "Cancel"', blocks, frame_geometry=geo) is None
    assert match_ocr_target("blue gear icon", blocks, frame_geometry=geo) is None


def test_format_ocr_blocks_compact_and_bounded() -> None:
    blocks = [_block(f"Item {i}", i * 10, 20, 40, 16, conf=0.95) for i in range(5)]
    text = format_ocr_blocks(blocks, max_blocks=2, latency_ms=41.2)
    assert "OCR blocks (5 found, 41.2ms):" in text
    assert '"Item 0"' in text and '"Item 1"' in text
    assert "+3 more OCR blocks" in text


# ---------------------------------------------------------------------------
# 2. End-to-end tool tests: OCR observe/ground, rich apps, multi-app switching,
#    action normalization, and structured error diagnostics
# ---------------------------------------------------------------------------


class _DogfoodHost(MockComputerHostServer):
    """Loopback proto: 1 mock host supporting Vision OCR, rich apps, and errors."""

    def __init__(self, config_root: Path) -> None:
        super().__init__(config_root)
        self.next_act_error: tuple[int, str, str, dict[str, Any]] | None = None
        self.ocr_blocks_for_observe: list[dict[str, Any]] | None = None
        self.custom_apps_list: list[dict[str, Any]] | None = None

    def _dispatch(self, path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req_id = str(env.get("request_id", "req"))
        params = env.get("params") or {}
        if path == "/apps" and params.get("operation", "list") == "list" and self.custom_apps_list:
            return self._ok(req_id, {"apps": self.custom_apps_list, "focused_window_id": "w-main"})
        if path == "/act" and self.next_act_error is not None:
            st, code, msg, det = self.next_act_error
            self.next_act_error = None
            return self._err(st, req_id, code, msg, retryable=True, details=det)
        code, payload = super()._dispatch(path, env)
        if path == "/observe" and code == 200:
            mode = params.get("mode", "ax")
            if mode == "ocr":
                payload["result"]["tree"] = None
                payload["result"]["frame"] = {
                    "frame_id": f"ocr-frame-{self._obs_counter}",
                    "mime_type": "image/png",
                    "sha256": "abcd" * 16,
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
                        "capture_bounds": {
                            "x": 100.0,
                            "y": 50.0,
                            "width": 800.0,
                            "height": 500.0,
                        },
                    },
                }
                payload["result"]["ocr_blocks"] = self.ocr_blocks_for_observe or []
                payload["result"]["ocr_latency_ms"] = 58.2
            elif params.get("include_ocr") and self.ocr_blocks_for_observe is not None:
                payload["result"]["ocr_blocks"] = self.ocr_blocks_for_observe
                payload["result"]["ocr_latency_ms"] = 63.5
        return code, payload


@pytest_asyncio.fixture
async def env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[_DogfoodHost, ComputerUseWorkerController, AgentTool, ToolContext]]:
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    host = _DogfoodHost(root)
    controller = ComputerUseWorkerController(
        session_id="sess-dogfood",
        config_dir=root,
        session_dir=tmp_path / "sess",
    )
    tool = build_computer_tool(None, controller_override=controller)
    assert tool is not None
    ctx = ToolContext(
        cwd=str(tmp_path),
        session_id="sess-dogfood",
        memory_config_dir=str(root),
        computer_worker=controller,
    )
    try:
        yield host, controller, tool, ctx
    finally:
        await controller.dispose()
        host.close()


@pytest.mark.asyncio
async def test_observe_ocr_mode_and_secure_input_fail_closed(env) -> None:
    host, _controller, tool, ctx = env
    host.ocr_blocks_for_observe = [
        {
            "text": "Allow",
            "confidence": 0.99,
            "bounds": {"x": 300.0, "y": 200.0, "width": 80.0, "height": 28.0},
            "normalized_bounds": {"x": 0.375, "y": 0.4, "width": 0.1, "height": 0.056},
            "desktop_bounds": {"x": 400.0, "y": 250.0, "width": 80.0, "height": 28.0},
        }
    ]
    res = await tool.execute(
        "c-ocr",
        {"op": "observe", "app_id": APP_A, "mode": "ocr"},
        None,
        None,
        ctx,
    )
    assert res.is_error is False, res.text
    assert "OCR blocks (1 found, 58.2ms):" in res.text
    assert '"Allow"' in res.text
    assert "[frame frame_id=ocr-frame-1 model_visible=800x500" in res.text
    assert res.details is not None
    obs_id = res.details["observation_id"]

    # Clicking using the cached data_b64=None OCR frame works immediately (and auto-fills frame_id!)
    click_res = await tool.execute(
        "c-click",
        {
            "op": "act",
            "app_id": APP_A,
            "action": {"kind": "click", "observation_id": obs_id, "x": 340, "y": 214},
        },
        None,
        None,
        ctx,
    )
    assert click_res.is_error is False, click_res.text
    act_req = next(r for r in host.requests if r["path"] == "/act")
    assert act_req["envelope"]["params"]["action"]["frame_id"] == "ocr-frame-1"

    # Secure Input + OCR blocks MUST fail closed so password/secure text never leaks!
    host.next_observe_overrides.append({"secure_input": True})
    sec_res = await tool.execute(
        "c-ocr-sec",
        {"op": "observe", "app_id": APP_A, "mode": "ocr"},
        None,
        None,
        ctx,
    )
    assert sec_res.is_error is True
    assert sec_res.details is not None
    assert sec_res.details["code"] == ErrorCode.SECURE_INPUT_ACTIVE.value


@pytest.mark.asyncio
async def test_ground_uses_vision_ocr_first_and_falls_back_to_vlm_on_same_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("RADIENT_API_KEY", "rad-test-ocr-key")

    vlm_calls = 0

    def jev_handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_calls
        vlm_calls += 1
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {
                    "present": {"noul": 0.94},
                    "where": {
                        "box": {"top": 0.1, "bottom": 0.3, "left": 0.1, "right": 0.3},
                        "confidence": 0.91,
                    },
                },
                "cost": {"v": 1, "amount_usd": 0.0002, "basis": "billed"},
            },
        )

    host = _DogfoodHost(root)
    host.ocr_blocks_for_observe = [
        {
            "text": "Continue",
            "confidence": 0.97,
            "bounds": {"x": 500.0, "y": 300.0, "width": 100.0, "height": 30.0},
            "normalized_bounds": {"x": 0.625, "y": 0.6, "width": 0.125, "height": 0.06},
        }
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(jev_handler)) as http:
        adapter = System1VisualAdapter(config_dir=root, client=http)
        controller = ComputerUseWorkerController(
            session_id="sess-ocr-ground",
            config_dir=root,
            session_dir=tmp_path / "sess",
            system1_adapter=adapter,
        )
        tool = build_computer_tool(None, controller_override=controller)
        assert tool is not None
        ctx = ToolContext(
            cwd=str(tmp_path),
            session_id="sess-ocr-ground",
            memory_config_dir=str(root),
            computer_worker=controller,
        )
        try:
            # 1) Grounding labeled button "Continue" captures window_screenshot + include_ocr=True
            #    and hits Vision OCR FIRST -> $0.00, 0 remote VLM calls!
            g_ocr = await tool.execute(
                "c-g-ocr",
                {
                    "op": "ground",
                    "app_id": APP_A,
                    "target_description": 'button "Continue"',
                    "auto_observe": True,
                },
                None,
                None,
                ctx,
            )
            assert g_ocr.is_error is False, g_ocr.text
            assert vlm_calls == 0
            obs_reqs = [r for r in host.requests if r["path"] == "/observe"]
            assert len(obs_reqs) == 1
            assert obs_reqs[0]["envelope"]["params"]["include_ocr"] is True
            assert g_ocr.details is not None
            assert g_ocr.details["mode"] == "vision_ocr"
            assert g_ocr.details["vendor"] == "apple_vision"
            assert g_ocr.details["cost_usd"] == 0.0
            assert g_ocr.details["click_action"] == {
                "kind": "click",
                "observation_id": "obs-1",
                "frame_id": "frame-1",
                "x": 550,
                "y": 315,
            }
            assert "click_action:" in g_ocr.text

            # 2) Grounding an unlabeled icon on the SAME cached observation misses OCR
            #    and seamlessly falls back to System 1 VLM with ZERO extra /observe calls!
            g_vlm = await tool.execute(
                "c-g-vlm",
                {
                    "op": "ground",
                    "app_id": APP_A,
                    "target_description": "unlabeled blue gear icon",
                },
                None,
                None,
                ctx,
            )
            assert g_vlm.is_error is False, g_vlm.text
            assert vlm_calls == 1
            assert len([r for r in host.requests if r["path"] == "/observe"]) == 1
            assert g_vlm.details is not None
            assert g_vlm.details["mode"] == "system1_decision"
            assert g_vlm.details["click_action"]["kind"] == "click"
            assert g_vlm.details["click_action"]["frame_id"] == "frame-1"
        finally:
            await controller.dispose()
            host.close()


@pytest.mark.asyncio
async def test_rich_apps_list_formatting(env) -> None:
    host, _controller, tool, ctx = env
    host.custom_apps_list = [
        {
            "app_id": APP_A,
            "name": "Notes",
            "pid": 4242,
            "frontmost": True,
            "windows": [
                {
                    "window_id": "w-main",
                    "title": "Project Plan",
                    "bounds": {"x": 100.0, "y": 80.0, "width": 900.0, "height": 600.0},
                    "focused": True,
                    "is_main": True,
                    "onscreen": True,
                    "minimized": False,
                },
                {
                    "window_id": "w-other",
                    "title": "Hidden Space Note",
                    "bounds": {"x": 0.0, "y": 0.0, "width": 500.0, "height": 400.0},
                    "focused": False,
                    "is_main": False,
                    "onscreen": False,
                    "minimized": False,
                },
            ],
        }
    ]
    res = await tool.execute("c-list", {"op": "apps", "operation": "list"}, None, None, ctx)
    assert res.is_error is False, res.text
    assert "pid=4242" in res.text
    assert "[frontmost]" in res.text
    assert 'window_id=w-main [focused] [main] (100,80 900x600) "Project Plan"' in res.text
    assert 'window_id=w-other [off-space] (0,0 500x400) "Hidden Space Note"' in res.text


@pytest.mark.asyncio
async def test_auto_lease_and_seamless_desktop_multi_app_switching_with_isolation(env) -> None:
    host, controller, tool, ctx = env
    policy = ComputerPolicyStore(host.config_root)
    policy.block_app("com.example.Blocked", authority="operator_ui")

    # 1. Cold-start focus with cursor_scope="desktop" auto-acquires an input lease!
    f1 = await tool.execute(
        "c-f1",
        {"op": "apps", "operation": "focus", "app_id": APP_A, "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert f1.is_error is False, f1.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.target.app_id == APP_A
    assert controller.direct_lease.cursor_scope == "desktop"
    lease_a_id = controller.direct_lease.lease_id

    # 2. Focusing APP_B seamlessly releases APP_A's lease and acquires APP_B's desktop input lease!
    f2 = await tool.execute(
        "c-f2",
        {"op": "apps", "operation": "focus", "app_id": APP_B},
        None,
        None,
        ctx,
    )
    assert f2.is_error is False, f2.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.target.app_id == APP_B
    assert controller.direct_lease.cursor_scope == "desktop"
    assert controller.direct_lease.lease_id != lease_a_id
    assert lease_a_id in host.released_leases
    lease_b_id = controller.direct_lease.lease_id

    # 3. Attempting to switch to a hard-denied app or user-blocked app or outside app_ids
    #    MUST fail closed WITHOUT releasing APP_B's active lease!
    for forbidden_args in (
        {"op": "apps", "operation": "focus", "app_id": "com.1password.1password"},
        {"op": "apps", "operation": "focus", "app_id": "com.example.Blocked"},
        {"op": "apps", "operation": "focus", "app_id": APP_A, "app_ids": [APP_B]},
    ):
        denied = await tool.execute("c-deny", forbidden_args, None, None, ctx)
        assert denied.is_error is True
        assert controller.direct_lease is not None
        assert controller.direct_lease.lease_id == lease_b_id

    # 4. Same-app window switch (w1 -> w2) under cursor_scope="desktop" switches lease cleanly
    await tool.execute("c-rel", {"op": "lease_release"}, None, None, ctx)
    await tool.execute(
        "c-acq-w1",
        {
            "op": "lease_acquire",
            "app_id": APP_A,
            "window_id": "w1",
            "cursor_scope": "desktop",
        },
        None,
        None,
        ctx,
    )
    w1_lease = controller.direct_lease_id
    f_w2 = await tool.execute(
        "c-f-w2",
        {"op": "apps", "operation": "focus", "app_id": APP_A, "window_id": "w2"},
        None,
        None,
        ctx,
    )
    assert f_w2.is_error is False, f_w2.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.target == Target(app_id=APP_A, window_id="w2")
    assert controller.direct_lease.lease_id != w1_lease

    # 5. cursor_scope="app" lease does NOT auto-switch across apps!
    await tool.execute("c-rel2", {"op": "lease_release"}, None, None, ctx)
    await tool.execute(
        "c-acq-app",
        {"op": "lease_acquire", "app_id": APP_A, "cursor_scope": "app"},
        None,
        None,
        ctx,
    )
    blocked_app_scope = await tool.execute(
        "c-other-app",
        {"op": "apps", "operation": "focus", "app_id": APP_B},
        None,
        None,
        ctx,
    )
    assert blocked_app_scope.is_error is True
    assert blocked_app_scope.details is not None
    assert blocked_app_scope.details["code"] == ErrorCode.POLICY_DENIED.value

    # 6. Worker NEVER auto-acquires leases!
    traj = TrajectoryStore(controller._effective_session_dir(), "w-noauto", "sess-dogfood")
    worker_rec = ComputerUseWorkerRecord(
        worker_id="w-noauto",
        session_id="sess-dogfood",
        goal="test no auto lease",
        target=Target(app_id=APP_A, window_id="w1"),
        app_ids=(APP_A,),
        required_mode="input",
        cursor_scope="desktop",
        trajectory=traj,
    )
    worker_tool = build_computer_tool(
        ctx, worker_mode=True, worker_record=worker_rec, controller_override=controller
    )
    assert worker_tool is not None
    before_leases = len([r for r in host.requests if r["path"] == "/lease"])
    await worker_tool.execute(
        "c-w-focus",
        {"op": "apps", "operation": "focus", "app_id": APP_A, "window_id": "w1"},
        None,
        None,
        ctx,
    )
    assert len([r for r in host.requests if r["path"] == "/lease"]) == before_leases
    assert worker_rec.lease is None


@pytest.mark.asyncio
async def test_action_normalization_autofill_validation_hints_and_host_diagnostics(env) -> None:
    host, _controller, tool, ctx = env

    # Observe window_screenshot so we have a cached observation & single unambiguous frame_id
    obs = await tool.execute(
        "c-obs",
        {"op": "observe", "app_id": APP_A, "mode": "window_screenshot"},
        None,
        None,
        ctx,
    )
    assert obs.is_error is False
    assert obs.details is not None
    obs_id = obs.details["observation_id"]
    frame_id = obs.details["frame"]["frame_id"]

    # 1. key shorthand ("key": "return"), chord string ("keys": "meta+k"), "escape" -> "esc",
    #    and auto-filled observation_id!
    for raw_action, expected_keys in (
        ({"kind": "key", "key": "return"}, ["enter"]),
        ({"kind": "key", "keys": "meta+k"}, ["meta", "k"]),
        ({"kind": "key", "keys": ["Escape"]}, ["esc"]),
    ):
        res = await tool.execute(
            "c-key",
            {"op": "act", "app_id": APP_A, "action": raw_action},
            None,
            None,
            ctx,
        )
        assert res.is_error is False, res.text
        sent = [r for r in host.requests if r["path"] == "/act"][-1]["envelope"]["params"]["action"]
        assert sent["keys"] == expected_keys
        assert sent["observation_id"] == obs_id

    # "cmd" MUST still be rejected!
    bad_cmd = await tool.execute(
        "c-cmd",
        {"op": "act", "app_id": APP_A, "action": {"kind": "key", "keys": "cmd+k"}},
        None,
        None,
        ctx,
    )
    assert bad_cmd.is_error is True
    assert "Hint: key expects:" in bad_cmd.text

    # 2. Float pointer coords rounded to int + auto-filled observation_id from frame_id!
    # (MockComputerHostServer's tiny PNG is 16x10, so synced model_visible is 0..15 x 0..9.)
    res_click = await tool.execute(
        "c-click-float",
        {
            "op": "act",
            "app_id": APP_A,
            "action": {"kind": "click", "frame_id": frame_id, "x": 12.6, "y": 5.2},
        },
        None,
        None,
        ctx,
    )
    assert res_click.is_error is False, res_click.text
    act_reqs = [r for r in host.requests if r["path"] == "/act"]
    sent_click = act_reqs[-1]["envelope"]["params"]["action"]
    assert sent_click["observation_id"] == obs_id
    assert sent_click["x"] == 13
    assert sent_click["y"] == 5

    # Bool coordinate still rejected with click schema hint!
    bad_bool = await tool.execute(
        "c-click-bool",
        {
            "op": "act",
            "app_id": APP_A,
            "action": {
                "kind": "click",
                "observation_id": obs_id,
                "frame_id": frame_id,
                "x": True,
                "y": 10,
            },
        },
        None,
        None,
        ctx,
    )
    assert bad_bool.is_error is True
    assert "Hint: click expects:" in bad_bool.text

    # 3. stale_observation occlusion diagnostics surfaced verbatim + hint
    host.next_act_error = (
        409,
        ErrorCode.STALE_OBSERVATION.value,
        "Click point occluded",
        {
            "reason": "occluded",
            "target_pid": 4242,
            "frontmost_pid": 4242,
            "target_window_id": "w1",
            "occluder_window_id": "w99",
            "occluder_owner": "NotificationCenter",
            "occluder_layer": 25,
            "occluder_alpha": 1.0,
        },
    )
    stale_res = await tool.execute(
        "c-stale",
        {"op": "act", "app_id": APP_A, "action": {"kind": "type", "text": "hi"}},
        None,
        None,
        ctx,
    )
    assert stale_res.is_error is True
    assert "occluder_owner='NotificationCenter'" in stale_res.text
    assert "occluder_layer=25" in stale_res.text
    assert "operation='focus'" in stale_res.text

    # 4. window_off_space diagnostics surfaced + actionable hint
    host.next_observe_error = (
        409,
        ErrorCode.WINDOW_OFF_SPACE.value,
        "Window is on another Space",
        {"app_id": APP_A, "window_id": "w-off", "sc_error_code": -3808, "reason": "off_space"},
    )
    off_res = await tool.execute(
        "c-offspace",
        {"op": "observe", "app_id": APP_A, "mode": "window_screenshot"},
        None,
        None,
        ctx,
    )
    assert off_res.is_error is True
    assert off_res.details is not None
    assert off_res.details["code"] == "window_off_space"
    assert "sc_error_code=-3808" in off_res.text
    assert "record_start(scope='display')" in off_res.text


@pytest.mark.asyncio
async def test_observe_stream_frames_wrapped_items_end_to_end(env) -> None:
    host, _controller, tool, ctx = env
    host.next_observe_overrides.append(
        {
            "tree": None,
            "frame": None,
            "frames": [
                {
                    "seq": 7,
                    "pts_ns": 7000000,
                    "captured_at": 1797350007.0,
                    "frame": {
                        "frame_id": "wrapped-f7",
                        "mime_type": "image/png",
                        "data_b64": host._tiny_png_b64,
                        "geometry": {
                            "native": {
                                "width": 32,
                                "height": 20,
                                "origin": "top_left",
                                "unit": "pixel",
                            },
                            "model_visible": {
                                "width": 16,
                                "height": 10,
                                "origin": "top_left",
                                "unit": "pixel",
                            },
                        },
                    },
                }
            ],
            "stream_telemetry": {
                "delivered_fps": 14.5,
                "target_fps": 15,
                "latest_seq": 7,
                "dropped_ring_overwrite": 1,
                "dropped_secure_input": 0,
                "capture_to_encode_ms": 5.2,
                "ring_bytes": 102400,
                "paused": False,
            },
        }
    )
    res = await tool.execute(
        "c-stream",
        {"op": "observe", "app_id": APP_A, "mode": "stream_frames"},
        None,
        None,
        ctx,
    )
    assert res.is_error is False, res.text
    assert "actual_fps=14.5" in res.text
    assert "dropped=1" in res.text
    assert "seq=7 pts_ns=7000000" in res.text
    assert res.details is not None
    assert "data_b64" not in json.dumps(res.details)

    # Single-frame stream_frames observation auto-fills frame_id and validates bounds!
    obs_id = res.details["observation_id"]
    act = await tool.execute(
        "c-stream-click",
        {
            "op": "act",
            "app_id": APP_A,
            "action": {"kind": "click", "observation_id": obs_id, "x": 8, "y": 5},
        },
        None,
        None,
        ctx,
    )
    assert act.is_error is False, act.text
    sent = [r for r in host.requests if r["path"] == "/act"][-1]["envelope"]["params"]["action"]
    assert sent["frame_id"] == "wrapped-f7"
