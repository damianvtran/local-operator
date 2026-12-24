"""Unit & integration tests for Vision OCR grounding and cold-start UX fixes."""

from __future__ import annotations

import asyncio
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
    rescale_ocr_blocks,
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
from tests.computer_use.conftest import MockComputerHostServer, make_tiny_png_b64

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
        self.next_lease_acquire_errors: list[tuple[int, str, str, dict[str, Any]]] = []
        self.next_lease_release_error: tuple[int, str, str, dict[str, Any]] | None = None
        self.expired_lease_codes: dict[str, str] = {}
        self.ocr_blocks_for_observe: list[dict[str, Any]] | None = None
        self.custom_apps_list: list[dict[str, Any]] | None = None
        self.enforce_lease_observe_target: bool = False

    def expire_active_lease(self, *, code: str = "lease_expired") -> str:
        assert self.active_lease is not None
        lease_id = str(self.active_lease["lease_id"])
        self.expired_lease_codes[lease_id] = code
        self.active_lease = None
        return lease_id

    def _dispatch(self, path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req_id = str(env.get("request_id", "req"))
        params = env.get("params") or {}
        if path == "/lease" and params.get("operation") == "release":
            if self.next_lease_release_error is not None:
                st, code, msg, det = self.next_lease_release_error
                self.next_lease_release_error = None
                return self._err(st, req_id, code, msg, retryable=False, details=det)
        sent_lease_id = env.get("lease_id")
        if isinstance(sent_lease_id, str) and sent_lease_id in self.expired_lease_codes:
            return self._err(
                409,
                req_id,
                self.expired_lease_codes[sent_lease_id],
                "lease expired on host",
            )
        if (
            self.enforce_lease_observe_target
            and path == "/observe"
            and isinstance(sent_lease_id, str)
            and self.active_lease is not None
            and self.active_lease.get("lease_id") == sent_lease_id
        ):
            lease_target = self.active_lease.get("target") or {}
            req_target = params.get("target") or {}
            lease_app = str(lease_target.get("app_id") or "").lower()
            req_app = str(req_target.get("app_id") or "").lower()
            lease_win = lease_target.get("window_id")
            req_win = req_target.get("window_id")
            if req_app != lease_app or (lease_win is not None and req_win != lease_win):
                return self._err(
                    409,
                    req_id,
                    "stale_observation",
                    "Observation must stay within the leased target.",
                )
        if path == "/apps" and params.get("operation", "list") == "list" and self.custom_apps_list:
            return self._ok(req_id, {"apps": self.custom_apps_list, "focused_window_id": "w-main"})
        if path == "/act" and self.next_act_error is not None:
            st, code, msg, det = self.next_act_error
            self.next_act_error = None
            return self._err(st, req_id, code, msg, retryable=True, details=det)
        if (
            path == "/lease"
            and params.get("operation") == "acquire"
            and self.next_lease_acquire_errors
        ):
            st, code, msg, det = self.next_lease_acquire_errors.pop(0)
            return self._err(st, req_id, code, msg, retryable=False, details=det)
        code, payload = super()._dispatch(path, env)
        if path == "/status" and code == 200:
            caps = payload["result"].setdefault("capabilities", [])
            if "background_ax" not in caps:
                caps.append("background_ax")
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
    # Float (12.6, 5.2) rounds to (13, 5) in synced 16x10 space, then remaps to
    # MockComputerHostServer's 800x500 host model_visible: (13*800)//16=650, (5*500)//10=250.
    assert sent_click["x"] == 650
    assert sent_click["y"] == 250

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


# ---------------------------------------------------------------------------
# 3. Wave 1 remediation regression tests (MAJOR-1/M2, M1/MINOR-1, MINOR-2,
#    M3/m2, M4/m1, M5/MINOR-3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ocr_bounds_rescaled_when_python_downscales_model_visible(env) -> None:
    host, _controller, tool, ctx = env

    # Unit check: proportional fallback when normalized_bounds is zero/empty
    zero_norm = OcrBlock(
        text="Fallback",
        confidence=0.95,
        bounds=Rect(x=1000.0, y=500.0, width=200.0, height=100.0),
        normalized_bounds=Rect(x=0.0, y=0.0, width=0.0, height=0.0),
    )
    rescaled_fallback = rescale_ocr_blocks(
        [zero_norm],
        target_geometry=_geo(mv_w=1000, mv_h=500, nat_w=2000, nat_h=1000),
        source_geometry=_geo(mv_w=2000, mv_h=1000, nat_w=2000, nat_h=1000),
    )
    assert rescaled_fallback[0].bounds == Rect(x=500.0, y=250.0, width=100.0, height=50.0)

    # Unit check: match_ocr_target derives frame_point from normalized_bounds * model_visible
    # even when raw block.bounds still sit in pre-resize 2000x1000 pixel space.
    raw_publish = _block("Publish", 1500, 500, 200, 50, mv_w=2000.0, mv_h=1000.0)
    direct_match = match_ocr_target(
        "Publish",
        [raw_publish],
        frame_geometry=_geo(mv_w=1024, mv_h=512, nat_w=2000, nat_h=1000),
    )
    assert direct_match is not None
    assert direct_match.frame_point == (819, 269)

    # End-to-end tool probe: 1600x1000 PNG downscaled to 1024x640 by bound_image_for_model
    big_png_b64 = make_tiny_png_b64(1600, 1000)
    host.next_observe_overrides.append(
        {
            "frame": {
                "frame_id": "big-frame",
                "mime_type": "image/png",
                "data_b64": big_png_b64,
                "geometry": {
                    "native": {
                        "width": 1600,
                        "height": 1000,
                        "origin": "top_left",
                        "unit": "pixel",
                    },
                    "model_visible": {
                        "width": 1600,
                        "height": 1000,
                        "origin": "top_left",
                        "unit": "pixel",
                    },
                },
            },
            "ocr_blocks": [
                {
                    "text": "Continue",
                    "confidence": 0.98,
                    "bounds": {"x": 1400.0, "y": 900.0, "width": 100.0, "height": 30.0},
                    "normalized_bounds": {
                        "x": 0.875,
                        "y": 0.9,
                        "width": 0.0625,
                        "height": 0.03,
                    },
                }
            ],
            "ocr_latency_ms": 48.0,
        }
    )

    obs_res = await tool.execute(
        "c-obs-big",
        {
            "op": "observe",
            "app_id": APP_A,
            "mode": "window_screenshot",
            "include_ocr": True,
            "max_edge": 1600,
        },
        None,
        None,
        ctx,
    )
    assert obs_res.is_error is False, obs_res.text
    assert "model_visible=1024x640" in obs_res.text
    assert "center=(928,586)" in obs_res.text
    assert "center=(1450,915)" not in obs_res.text
    assert obs_res.details is not None
    obs_id = obs_res.details["observation_id"]
    block_bounds = obs_res.details["ocr_blocks"][0]["bounds"]
    assert block_bounds["x"] == pytest.approx(896.0)
    assert block_bounds["y"] == pytest.approx(576.0)
    assert block_bounds["width"] == pytest.approx(64.0)
    assert block_bounds["height"] == pytest.approx(19.2)
    assert obs_res.details["ocr_blocks"][0]["normalized_bounds"] == {
        "x": 0.875,
        "y": 0.9,
        "width": 0.0625,
        "height": 0.03,
    }

    ground_res = await tool.execute(
        "c-ground-big",
        {
            "op": "ground",
            "app_id": APP_A,
            "target_description": 'button "Continue"',
        },
        None,
        None,
        ctx,
    )
    assert ground_res.is_error is False, ground_res.text
    assert ground_res.details is not None
    assert ground_res.details["mode"] == "vision_ocr"
    assert ground_res.details["frame_point"] == [928, 586]
    assert ground_res.details["screen_point"] == [928, 586]
    assert ground_res.details["click_action"] == {
        "kind": "click",
        "observation_id": obs_id,
        "frame_id": "big-frame",
        "x": 928,
        "y": 586,
    }

    # Executing click_action directly through op="act" passes bounds validation
    # and remaps once from 1024x640 model-shown space back to host's 1600x1000 space!
    act_res = await tool.execute(
        "c-act-big",
        {"op": "act", "app_id": APP_A, "action": ground_res.details["click_action"]},
        None,
        None,
        ctx,
    )
    assert act_res.is_error is False, act_res.text
    sent_act = [r for r in host.requests if r["path"] == "/act"][-1]["envelope"]["params"]["action"]
    assert (sent_act["x"], sent_act["y"]) == (1450, 915)


@pytest.mark.asyncio
async def test_ground_omitted_obs_id_recency_cross_window_and_empty_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("RADIENT_API_KEY", "rad-test-recency-key")

    vlm_calls = 0

    def jev_handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_calls
        vlm_calls += 1
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {
                    "present": {"noul": 0.92},
                    "where": {
                        "box": {"top": 0.1, "bottom": 0.2, "left": 0.1, "right": 0.2},
                        "confidence": 0.9,
                    },
                },
            },
        )

    host = _DogfoodHost(root)
    async with httpx.AsyncClient(transport=httpx.MockTransport(jev_handler)) as http:
        adapter = System1VisualAdapter(config_dir=root, client=http)
        controller = ComputerUseWorkerController(
            session_id="sess-recency",
            config_dir=root,
            session_dir=tmp_path / "sess",
            system1_adapter=adapter,
        )
        tool = build_computer_tool(None, controller_override=controller)
        assert tool is not None
        ctx = ToolContext(
            cwd=str(tmp_path),
            session_id="sess-recency",
            memory_config_dir=str(root),
            computer_worker=controller,
        )
        try:
            # 1) Older screenshot on (APP_A, w1) WITHOUT OCR
            obs_ss = await tool.execute(
                "c-ss",
                {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "window_screenshot"},
                None,
                None,
                ctx,
            )
            assert obs_ss.is_error is False

            # 2) Newer mode="ocr" on (APP_A, w1) carrying "Confirm"
            host.ocr_blocks_for_observe = [
                {
                    "text": "Confirm",
                    "confidence": 0.98,
                    "bounds": {"x": 200.0, "y": 150.0, "width": 90.0, "height": 28.0},
                    "normalized_bounds": {"x": 0.25, "y": 0.3, "width": 0.1125, "height": 0.056},
                }
            ]
            obs_ocr_w1 = await tool.execute(
                "c-ocr-w1",
                {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ocr"},
                None,
                None,
                ctx,
            )
            assert obs_ocr_w1.is_error is False
            assert obs_ocr_w1.details is not None
            ocr_w1_id = obs_ocr_w1.details["observation_id"]

            # Omitted observation_id MUST pick newer OCR obs_ocr_w1 (0 VLM calls!), not stale obs_ss
            g_w1 = await tool.execute(
                "c-g-w1",
                {
                    "op": "ground",
                    "app_id": APP_A,
                    "window_id": "w1",
                    "target_description": "Confirm",
                },
                None,
                None,
                ctx,
            )
            assert g_w1.is_error is False, g_w1.text
            assert vlm_calls == 0
            assert g_w1.details is not None
            assert g_w1.details["mode"] == "vision_ocr"
            assert g_w1.details["observation_id"] == ocr_w1_id
            assert g_w1.details["found"] is True

            # 3) Newer mode="ocr" on a SECOND window (APP_A, w2) carrying "Apply"
            host.ocr_blocks_for_observe = [
                {
                    "text": "Apply",
                    "confidence": 0.96,
                    "bounds": {"x": 400.0, "y": 250.0, "width": 80.0, "height": 28.0},
                    "normalized_bounds": {"x": 0.5, "y": 0.5, "width": 0.1, "height": 0.056},
                }
            ]
            obs_ocr_w2 = await tool.execute(
                "c-ocr-w2",
                {"op": "observe", "app_id": APP_A, "window_id": "w2", "mode": "ocr"},
                None,
                None,
                ctx,
            )
            assert obs_ocr_w2.is_error is False
            assert obs_ocr_w2.details is not None
            ocr_w2_id = obs_ocr_w2.details["observation_id"]

            # Grounding w2 MUST succeed against obs_ocr_w2 (never failing policy_denied on w1!)
            g_w2 = await tool.execute(
                "c-g-w2",
                {
                    "op": "ground",
                    "app_id": APP_A,
                    "window_id": "w2",
                    "target_description": "Apply",
                },
                None,
                None,
                ctx,
            )
            assert g_w2.is_error is False, g_w2.text
            assert vlm_calls == 0
            assert g_w2.details is not None
            assert g_w2.details["observation_id"] == ocr_w2_id
            assert g_w2.details["mode"] == "vision_ocr"

            # 4) Unobserved window w3 or different app APP_B MUST NOT reuse w1/w2 cached frames!
            g_w3 = await tool.execute(
                "c-g-w3",
                {
                    "op": "ground",
                    "app_id": APP_A,
                    "window_id": "w3",
                    "target_description": "Confirm",
                    "auto_observe": False,
                },
                None,
                None,
                ctx,
            )
            assert g_w3.is_error is True
            assert g_w3.details is not None
            assert g_w3.details["code"] == ErrorCode.INVALID_REQUEST.value

            g_app_b = await tool.execute(
                "c-g-b",
                {
                    "op": "ground",
                    "app_id": APP_B,
                    "target_description": "Confirm",
                    "auto_observe": False,
                },
                None,
                None,
                ctx,
            )
            assert g_app_b.is_error is True
            assert g_app_b.details is not None
            assert g_app_b.details["code"] == ErrorCode.INVALID_REQUEST.value

            # 5) Explicit ground on mode="ocr" with empty ocr_blocks=[] returns found=False
            host.ocr_blocks_for_observe = []
            obs_empty = await tool.execute(
                "c-ocr-empty",
                {"op": "observe", "app_id": APP_A, "window_id": "w2", "mode": "ocr"},
                None,
                None,
                ctx,
            )
            assert obs_empty.is_error is False
            assert obs_empty.details is not None
            empty_obs_id = obs_empty.details["observation_id"]

            g_empty = await tool.execute(
                "c-g-empty",
                {
                    "op": "ground",
                    "observation_id": empty_obs_id,
                    "app_id": APP_A,
                    "window_id": "w2",
                    "target_description": "Anything",
                },
                None,
                None,
                ctx,
            )
            assert g_empty.is_error is False, g_empty.text
            assert vlm_calls == 0
            assert g_empty.details is not None
            assert g_empty.details["found"] is False
            assert g_empty.details["mode"] == "vision_ocr"
            assert g_empty.details["observation_id"] == empty_obs_id
        finally:
            await controller.dispose()
            host.close()


@pytest.mark.asyncio
async def test_app_scoped_lease_blocks_desktop_override_and_failed_switch_preserves_scope(
    env,
) -> None:
    host, controller, tool, ctx = env

    # 1) M1/MINOR-1: app-scoped lease must not switch apps even with cursor_scope="desktop"
    acq = await tool.execute(
        "c-acq-app",
        {"op": "lease_acquire", "app_id": APP_A, "cursor_scope": "app"},
        None,
        None,
        ctx,
    )
    assert acq.is_error is False, acq.text
    assert controller.direct_lease is not None
    app_lease_id = controller.direct_lease.lease_id

    denied_focus = await tool.execute(
        "c-escalate",
        {"op": "apps", "operation": "focus", "app_id": APP_B, "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert denied_focus.is_error is True
    assert denied_focus.details is not None
    assert denied_focus.details["code"] == ErrorCode.POLICY_DENIED.value
    assert controller.direct_lease is not None
    assert controller.direct_lease.lease_id == app_lease_id
    assert controller.direct_lease.cursor_scope == "app"
    assert app_lease_id not in host.released_leases

    # 2) MINOR-2 (rollback succeeds): failed switch restores APP_A with desktop scope
    await tool.execute("c-rel", {"op": "lease_release"}, None, None, ctx)
    f_a = await tool.execute(
        "c-f-a",
        {"op": "apps", "operation": "focus", "app_id": APP_A, "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert f_a.is_error is False
    assert controller.direct_lease is not None
    assert controller.direct_lease.cursor_scope == "desktop"

    host.next_lease_acquire_errors.append((404, "app_not_found", "Calculator not running", {}))
    failed_switch = await tool.execute(
        "c-f-b-fail",
        {"op": "apps", "operation": "focus", "app_id": APP_B},
        None,
        None,
        ctx,
    )
    assert failed_switch.is_error is True
    assert failed_switch.details is not None
    assert failed_switch.details["code"] == "app_not_found"
    # Rollback restored a desktop-scoped lease on APP_A!
    assert controller.direct_lease is not None
    assert controller.direct_lease.target.app_id == APP_A
    assert controller.direct_lease.cursor_scope == "desktop"

    # Subsequent retry switches cleanly with cursor_scope="desktop" (never downgraded!)
    retry_b = await tool.execute(
        "c-f-b-ok",
        {"op": "apps", "operation": "focus", "app_id": APP_B},
        None,
        None,
        ctx,
    )
    assert retry_b.is_error is False, retry_b.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.target.app_id == APP_B
    assert controller.direct_lease.cursor_scope == "desktop"

    # 3) MINOR-2 (double failure): both acquire & rollback fail -> preserve desktop scope
    host.next_lease_acquire_errors.extend(
        [
            (404, "app_not_found", "Target gone", {}),
            (404, "app_not_found", "Old app also gone", {}),
        ]
    )
    double_fail = await tool.execute(
        "c-f-a-dblfail",
        {"op": "apps", "operation": "focus", "app_id": APP_A},
        None,
        None,
        ctx,
    )
    assert double_fail.is_error is True
    assert controller.direct_lease is None
    assert controller.pending_direct_cursor_scope == "desktop"

    # Next retry (without passing cursor_scope) still acquires with cursor_scope="desktop"!
    recover_a = await tool.execute(
        "c-f-a-recover",
        {"op": "apps", "operation": "focus", "app_id": APP_A},
        None,
        None,
        ctx,
    )
    assert recover_a.is_error is False, recover_a.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.target.app_id == APP_A
    assert controller.direct_lease.cursor_scope == "desktop"
    assert controller.pending_direct_cursor_scope is None


@pytest.mark.asyncio
async def test_observe_stream_frames_with_both_frame_and_frames_and_max_frames_wire(env) -> None:
    host, _controller, tool, ctx = env
    frame_10 = {
        "frame_id": "sf-10",
        "mime_type": "image/png",
        "data_b64": host._tiny_png_b64,
        "geometry": {
            "native": {"width": 32, "height": 20, "origin": "top_left", "unit": "pixel"},
            "model_visible": {"width": 16, "height": 10, "origin": "top_left", "unit": "pixel"},
        },
    }
    frame_11 = {
        "frame_id": "sf-11",
        "mime_type": "image/png",
        "data_b64": host._tiny_png_b64,
        "geometry": {
            "native": {"width": 32, "height": 20, "origin": "top_left", "unit": "pixel"},
            "model_visible": {"width": 16, "height": 10, "origin": "top_left", "unit": "pixel"},
        },
    }
    # Swift handleObserve(.streamFrames) sets BOTH frame (last) AND frames (full burst)!
    host.next_observe_overrides.append(
        {
            "tree": None,
            "frame": frame_11,
            "frames": [
                {"seq": 10, "pts_ns": 10_000_000, "captured_at": 1797350010.0, "frame": frame_10},
                {"seq": 11, "pts_ns": 11_000_000, "captured_at": 1797350011.0, "frame": frame_11},
            ],
            "stream_telemetry": {
                "delivered_fps": 15.0,
                "target_fps": 15,
                "latest_seq": 11,
                "dropped_frames": 0,
                "paused": False,
            },
        }
    )

    res = await tool.execute(
        "c-stream-both",
        {"op": "observe", "app_id": APP_A, "mode": "stream_frames", "count": 2},
        None,
        None,
        ctx,
    )
    assert res.is_error is False, res.text
    # Both burst items decoded with seq/pts_ns captions + two inline ImageContent blocks
    assert "seq=10 pts_ns=10000000" in res.text
    assert "seq=11 pts_ns=11000000" in res.text
    image_blocks = [b for b in res.content if getattr(b, "type", None) == "image"]
    assert len(image_blocks) == 2
    assert res.details is not None
    assert res.details["frame"]["frame_id"] == "sf-11"
    assert len(res.details["frames"]) == 2
    # Wire params mirror count -> max_frames for native Swift ObserveParams parity
    obs_req = [r for r in host.requests if r["path"] == "/observe"][-1]["envelope"]["params"]
    assert obs_req["count"] == 2
    assert obs_req["max_frames"] == 2


@pytest.mark.asyncio
async def test_action_normalization_cross_app_window_leak_autofill_scope_and_malformed_chords(
    env,
) -> None:
    host, controller, tool, ctx = env

    # 1) MINOR-3(i): With no app_id and no lease, never auto-fill from an arbitrary cached app
    obs_a = await tool.execute(
        "c-obs-a",
        {"op": "observe", "app_id": APP_A, "window_id": "winA", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert obs_a.is_error is False

    no_target_act = await tool.execute(
        "c-no-target",
        {"op": "act", "action": {"kind": "type", "text": "hello"}},
        None,
        None,
        ctx,
    )
    assert no_target_act.is_error is True
    assert no_target_act.details is not None
    assert no_target_act.details["code"] == ErrorCode.INVALID_REQUEST.value
    # type without observation_id is valid now; the missing target app_id is the refusal.
    assert "target app_id is required" in no_target_act.text

    # 2) M5: Desktop multi-app switch from (APP_A, winA) to APP_B must not leak winA
    obs_b = await tool.execute(
        "c-obs-b",
        {"op": "observe", "app_id": APP_B, "window_id": "winB", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert obs_b.is_error is False
    assert obs_b.details is not None
    obs_b_id = obs_b.details["observation_id"]

    acq_a = await tool.execute(
        "c-acq-a",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "winA", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert acq_a.is_error is False

    act_b = await tool.execute(
        "c-act-b",
        {"op": "act", "app_id": APP_B, "action": {"kind": "type", "text": "hello"}},
        None,
        None,
        ctx,
    )
    assert act_b.is_error is False, act_b.text
    sent_b = [r for r in host.requests if r["path"] == "/act"][-1]["envelope"]["params"]["action"]
    assert sent_b["observation_id"] == obs_b_id
    assert controller.direct_lease is not None
    assert controller.direct_lease.target.app_id == APP_B

    # 3) MINOR-3(ii): Malformed chord strings rejected; valid chords and aliases preserved
    for bad_chord in ("a+", "+a", "ctrl++a", "++", "ctrl+++", "ctrl+a+"):
        bad_res = await tool.execute(
            f"c-bad-{bad_chord}",
            {"op": "act", "app_id": APP_B, "action": {"kind": "key", "keys": bad_chord}},
            None,
            None,
            ctx,
        )
        assert bad_res.is_error is True, f"expected {bad_chord!r} to be rejected"
        assert bad_res.details is not None
        assert bad_res.details["code"] == ErrorCode.INVALID_REQUEST.value
        assert "Hint: key expects:" in bad_res.text

    for good_chord, expected_keys in (
        ("ctrl++", ["ctrl", "+"]),
        ("meta+shift++", ["meta", "shift", "+"]),
        ("+", ["+"]),
        ("meta+k", ["meta", "k"]),
        ("Return", ["enter"]),
        ("escape", ["esc"]),
    ):
        ok_res = await tool.execute(
            f"c-ok-{good_chord}",
            {"op": "act", "app_id": APP_B, "action": {"kind": "key", "keys": good_chord}},
            None,
            None,
            ctx,
        )
        assert ok_res.is_error is False, f"{good_chord!r} failed: {ok_res.text}"
        sent_keys = [r for r in host.requests if r["path"] == "/act"][-1]["envelope"]["params"][
            "action"
        ]["keys"]
        assert sent_keys == expected_keys


# ---------------------------------------------------------------------------
# 3. Cold-start friction fixes: expired lease auto-reacquire, idempotent
#    lease_release, direct foreground apps(list), and display screenshot observe
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("expiry_code", ["lease_expired", "lease_invalid"])
async def test_expired_direct_input_lease_transparently_reacquires_preserving_scope(
    env, expiry_code: str
) -> None:
    """Expired direct foreground input leases re-acquire ONCE for focus, launch, act, and batch."""
    host, controller, tool, ctx = env

    # Establish cached observation for act & batch on APP_A.
    obs = await tool.execute(
        "c-obs",
        {"op": "observe", "app_id": APP_A, "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert obs.is_error is False and obs.details is not None
    obs_id = obs.details["observation_id"]

    # Auto-acquire a desktop-scoped direct input lease on APP_A.
    init_focus = await tool.execute(
        "c-focus-init",
        {"op": "apps", "operation": "focus", "app_id": APP_A, "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert init_focus.is_error is False, init_focus.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.cursor_scope == "desktop"

    # 1) apps(focus) recovers transparently and preserves cursor_scope="desktop".
    expired_1 = host.expire_active_lease(code=expiry_code)
    before = len(host.requests)
    res_focus = await tool.execute(
        "c-focus-retry",
        {"op": "apps", "operation": "focus", "app_id": APP_A},
        None,
        None,
        ctx,
    )
    assert res_focus.is_error is False, res_focus.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.lease_id != expired_1
    assert controller.direct_lease.cursor_scope == "desktop"
    delta_focus = host.requests[before:]
    assert [r["path"] for r in delta_focus] == ["/apps", "/lease", "/apps"]
    assert delta_focus[1]["headers"].get("X-Lop-Cursor-Scope") == "desktop"
    assert delta_focus[2]["headers"].get("X-Lop-Cursor-Scope") == "desktop"
    assert delta_focus[2]["envelope"]["lease_id"] == controller.direct_lease.lease_id

    # 2) apps(launch) recovers transparently and preserves cursor_scope="desktop".
    expired_2 = host.expire_active_lease(code=expiry_code)
    before = len(host.requests)
    res_launch = await tool.execute(
        "c-launch-retry",
        {"op": "apps", "operation": "launch", "app_id": APP_A},
        None,
        None,
        ctx,
    )
    assert res_launch.is_error is False, res_launch.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.lease_id != expired_2
    assert controller.direct_lease.cursor_scope == "desktop"
    assert [r["path"] for r in host.requests[before:]] == ["/apps", "/lease", "/apps"]

    # 3) act recovers transparently and preserves cursor_scope="desktop".
    expired_3 = host.expire_active_lease(code=expiry_code)
    before = len(host.requests)
    res_act = await tool.execute(
        "c-act-retry",
        {
            "op": "act",
            "app_id": APP_A,
            "action": {
                "kind": "ax_action",
                "observation_id": obs_id,
                "ref": "e2",
                "ax_op": "press",
            },
        },
        None,
        None,
        ctx,
    )
    assert res_act.is_error is False, res_act.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.lease_id != expired_3
    assert controller.direct_lease.cursor_scope == "desktop"
    delta_act = host.requests[before:]
    assert [r["path"] for r in delta_act] == ["/act", "/lease", "/act"]
    assert delta_act[1]["headers"].get("X-Lop-Cursor-Scope") == "desktop"
    assert delta_act[2]["headers"].get("X-Lop-Cursor-Scope") == "desktop"
    assert delta_act[2]["envelope"]["lease_id"] == controller.direct_lease.lease_id

    # 4) batch recovers transparently and preserves cursor_scope="desktop".
    expired_4 = host.expire_active_lease(code=expiry_code)
    before = len(host.requests)
    res_batch = await tool.execute(
        "c-batch-retry",
        {
            "op": "batch",
            "app_id": APP_A,
            "actions": [
                {"kind": "ax_action", "observation_id": obs_id, "ref": "e2", "ax_op": "press"},
                {"kind": "wait", "observation_id": obs_id, "duration_ms": 1},
            ],
        },
        None,
        None,
        ctx,
    )
    assert res_batch.is_error is False, res_batch.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.lease_id != expired_4
    assert controller.direct_lease.cursor_scope == "desktop"
    delta_batch = host.requests[before:]
    assert [r["path"] for r in delta_batch] == ["/batch", "/lease", "/batch"]
    assert delta_batch[2]["headers"].get("X-Lop-Cursor-Scope") == "desktop"

    # 5) Cross-app switch under desktop scope succeeds when old lease returns expiry on release.
    expired_5 = host.expire_active_lease(code=expiry_code)
    res_switch = await tool.execute(
        "c-switch-expired",
        {"op": "apps", "operation": "focus", "app_id": APP_B},
        None,
        None,
        ctx,
    )
    assert res_switch.is_error is False, res_switch.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.target.app_id == APP_B
    assert controller.direct_lease.cursor_scope == "desktop"
    assert controller.direct_lease.lease_id != expired_5

    # 6) App-scoped direct input lease also re-acquires cleanly while keeping cursor_scope="app".
    await tool.execute("c-rel-app", {"op": "lease_release"}, None, None, ctx)
    app_focus = await tool.execute(
        "c-focus-app",
        {"op": "apps", "operation": "focus", "app_id": APP_A, "cursor_scope": "app"},
        None,
        None,
        ctx,
    )
    assert app_focus.is_error is False
    assert controller.direct_lease is not None
    assert controller.direct_lease.cursor_scope == "app"
    expired_app = host.expire_active_lease(code=expiry_code)
    app_retry = await tool.execute(
        "c-focus-app-retry",
        {"op": "apps", "operation": "focus", "app_id": APP_A, "cursor_scope": "app"},
        None,
        None,
        ctx,
    )
    assert app_retry.is_error is False, app_retry.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.lease_id != expired_app
    assert controller.direct_lease.cursor_scope == "app"


@pytest.mark.asyncio
async def test_lease_auto_reacquire_strict_negative_controls(env) -> None:
    """Never auto-reacquire on interrupt, non-expiry errors, workers, background/stream, or id."""
    host, controller, tool, ctx = env

    obs = await tool.execute(
        "c-obs",
        {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert obs.is_error is False and obs.details is not None
    obs_id = obs.details["observation_id"]
    press_action = {"kind": "ax_action", "observation_id": obs_id, "ref": "e2", "ax_op": "press"}

    # Acquire a direct foreground input lease.
    acq = await tool.execute(
        "c-acq",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert acq.is_error is False and controller.direct_lease is not None
    held_id = controller.direct_lease.lease_id

    # 1) Non-expiry errors MUST NEVER trigger re-acquire!
    for code in ("desktop_busy", "stale_observation", "policy_denied", "permission_denied"):
        host.next_act_error = (409, code, f"simulated {code}", {})
        before = len(host.requests)
        res = await tool.execute(
            f"c-err-{code}",
            {"op": "act", "app_id": APP_A, "action": press_action},
            None,
            None,
            ctx,
        )
        assert res.is_error is True
        assert res.details is not None and res.details["code"] == code
        assert [r["path"] for r in host.requests[before:]] == ["/act"]
        assert controller.direct_lease_id == held_id

    # 2) Explicit lease_id MUST NEVER auto-reacquire on expiry!
    expired_explicit = host.expire_active_lease(code="lease_expired")
    before = len(host.requests)
    res_explicit = await tool.execute(
        "c-explicit-lease",
        {"op": "act", "app_id": APP_A, "lease_id": expired_explicit, "action": press_action},
        None,
        None,
        ctx,
    )
    assert res_explicit.is_error is True
    assert res_explicit.details is not None and res_explicit.details["code"] == "lease_expired"
    assert [r["path"] for r in host.requests[before:]] == ["/act"]
    assert controller.direct_lease is None

    # 3) user_interrupted MUST NEVER auto-reacquire and MUST block subsequent foreground ops!
    acq2 = await tool.execute(
        "c-acq2",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert acq2.is_error is False
    host.user_interrupt_next_act = True
    before = len(host.requests)
    res_int = await tool.execute(
        "c-int",
        {"op": "act", "app_id": APP_A, "action": press_action},
        None,
        None,
        ctx,
    )
    assert res_int.is_error is True
    assert res_int.details is not None and res_int.details["code"] == "user_interrupted"
    assert [r["path"] for r in host.requests[before:]] == ["/act"]
    assert controller.direct_interrupted is True
    assert controller.direct_lease is None

    # Reset turn so we can test background, stream, and worker leases cleanly.
    await controller.cleanup_turn()
    assert controller.direct_interrupted is False

    # 4) Background lease MUST NEVER auto-reacquire on expiry!
    bg_acq = await tool.execute(
        "c-bg-acq",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "lease_mode": "background"},
        None,
        None,
        ctx,
    )
    assert bg_acq.is_error is False, bg_acq.text
    host.expire_active_lease(code="lease_expired")
    before = len(host.requests)
    bg_act = await tool.execute(
        "c-bg-act",
        {"op": "act", "app_id": APP_A, "action": press_action},
        None,
        None,
        ctx,
    )
    assert bg_act.is_error is True
    assert bg_act.details is not None and bg_act.details["code"] == "lease_expired"
    assert [r["path"] for r in host.requests[before:]] == ["/act"]
    assert controller.direct_lease is None

    # 5) Stream lease stays strictly read-only and NEVER auto-acquires/reacquires!
    stream_acq = await tool.execute(
        "c-stream-acq",
        {"op": "lease_acquire", "app_id": APP_A, "lease_mode": "stream"},
        None,
        None,
        ctx,
    )
    assert stream_acq.is_error is False, stream_acq.text
    host.expire_active_lease(code="lease_expired")
    before = len(host.requests)
    stream_act = await tool.execute(
        "c-stream-act",
        {"op": "act", "app_id": APP_A, "action": press_action},
        None,
        None,
        ctx,
    )
    assert stream_act.is_error is True
    assert stream_act.details is not None and stream_act.details["code"] == "policy_denied"
    assert len(host.requests) == before
    await tool.execute("c-stream-rel", {"op": "lease_release"}, None, None, ctx)

    # 6) Worker input lease MUST NEVER auto-reacquire on expiry!
    worker_record = ComputerUseWorkerRecord(
        worker_id="wrk-no-reacq",
        session_id=controller.session_id,
        goal="Bounded worker test",
        trajectory=TrajectoryStore(
            host.config_root / "traj", "wrk-no-reacq", controller.session_id
        ),
        target=Target(app_id=APP_A, window_id="w1"),
        app_ids=(APP_A.lower(), APP_B.lower()),
        required_mode="input",
        cursor_scope="desktop",
        state="running",
    )
    worker_tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_record,
        controller_override=controller,
    )
    assert worker_tool is not None
    w_acq = await worker_tool.execute(
        "c-w-acq",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1"},
        None,
        None,
        ctx,
    )
    assert w_acq.is_error is False, w_acq.text
    host.expire_active_lease(code="lease_expired")
    before = len(host.requests)
    w_act = await worker_tool.execute(
        "c-w-act",
        {"op": "act", "app_id": APP_A, "action": press_action},
        None,
        None,
        ctx,
    )
    assert w_act.is_error is True
    assert w_act.details is not None and w_act.details["code"] == "lease_expired"
    assert [r["path"] for r in host.requests[before:]] == ["/act"]
    assert worker_record.lease is None


@pytest.mark.asyncio
async def test_lease_release_idempotent_on_expired_bound_lease_only(env) -> None:
    """lease_release clears expired bound leases idempotently; foreign/interrupt errors surface."""
    host, controller, tool, ctx = env

    # 1) Bound lease expired with lease_expired or lease_invalid -> idempotent ok + local cleanup.
    for code in ("lease_expired", "lease_invalid"):
        acq = await tool.execute(
            f"c-acq-{code}",
            {"op": "lease_acquire", "app_id": APP_A, "cursor_scope": "desktop"},
            None,
            None,
            ctx,
        )
        assert acq.is_error is False
        controller.pending_direct_cursor_scope = "desktop"
        expired_id = host.expire_active_lease(code=code)

        rel = await tool.execute(f"c-rel-{code}", {"op": "lease_release"}, None, None, ctx)
        assert rel.is_error is False, rel.text
        assert "already expired" in rel.text.lower()
        assert rel.details == {
            "released": True,
            "already_expired": True,
            "lease_id": expired_id,
        }
        assert controller.direct_lease is None
        assert controller.pending_direct_cursor_scope is None

    # 2) Explicit foreign/expired lease_id MUST still surface lease_expired error!
    explicit_rel = await tool.execute(
        "c-rel-explicit",
        {"op": "lease_release", "lease_id": expired_id},
        None,
        None,
        ctx,
    )
    assert explicit_rel.is_error is True
    assert explicit_rel.details is not None
    assert explicit_rel.details["code"] == "lease_invalid"

    # 3) lease_owner_mismatch, policy_denied, and user_interrupted MUST NEVER be swallowed!
    for code in ("lease_owner_mismatch", "policy_denied", "user_interrupted"):
        await controller.cleanup_turn()
        acq = await tool.execute(
            f"c-acq-err-{code}",
            {"op": "lease_acquire", "app_id": APP_A},
            None,
            None,
            ctx,
        )
        assert acq.is_error is False
        host.next_lease_release_error = (409, code, f"simulated {code}", {})
        rel = await tool.execute(f"c-rel-err-{code}", {"op": "lease_release"}, None, None, ctx)
        assert rel.is_error is True
        assert rel.details is not None and rel.details["code"] == code
        if code == "user_interrupted":
            assert controller.direct_interrupted is True
            assert controller.direct_lease is None


@pytest.mark.asyncio
async def test_apps_list_does_not_hide_running_apps_under_direct_foreground_lease(env) -> None:
    """apps(list) shows all non-blocked apps under direct input leases, keeping real narrowing."""
    host, controller, tool, ctx = env
    policy = ComputerPolicyStore(host.config_root)
    policy.block_app("com.example.Blocked", authority="operator_ui")

    host.custom_apps_list = [
        {
            "app_id": APP_A,
            "name": "Notes",
            "pid": 1001,
            "frontmost": True,
            "windows": [{"window_id": "w1", "title": "Note 1", "focused": True, "onscreen": True}],
        },
        {
            "app_id": APP_B,
            "name": "Calculator",
            "pid": 1002,
            "frontmost": False,
            "windows": [{"window_id": "w2", "title": "Calc", "focused": False, "onscreen": True}],
        },
        {
            "app_id": "com.example.Blocked",
            "name": "BlockedApp",
            "pid": 1003,
            "frontmost": False,
            "windows": [],
        },
        {
            "app_id": "com.1password.1password",
            "name": "1Password",
            "pid": 1004,
            "frontmost": False,
            "windows": [],
        },
    ]

    # 1) Direct foreground input lease (app OR desktop scope, with window_id):
    #    apps(list) returns APP_A and APP_B while still hiding blocked & hard-denied apps!
    for scope in ("app", "desktop"):
        acq = await tool.execute(
            f"c-acq-{scope}",
            {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": scope},
            None,
            None,
            ctx,
        )
        assert acq.is_error is False, acq.text

        listed = await tool.execute(
            f"c-list-{scope}",
            {"op": "apps", "operation": "list"},
            None,
            None,
            ctx,
        )
        assert listed.is_error is False, listed.text
        assert listed.details is not None
        listed_ids = [a["app_id"] for a in listed.details["apps"]]
        assert listed_ids == [APP_A, APP_B]

        # Even if the bound direct foreground lease expired on the host, apps(list) still works!
        host.expire_active_lease(code="lease_expired")
        listed_exp = await tool.execute(
            f"c-list-exp-{scope}",
            {"op": "apps", "operation": "list"},
            None,
            None,
            ctx,
        )
        assert listed_exp.is_error is False, listed_exp.text
        assert listed_exp.details is not None
        assert [a["app_id"] for a in listed_exp.details["apps"]] == [APP_A, APP_B]

        # Explicit params.app_ids still narrows apps(list)!
        narrowed = await tool.execute(
            f"c-list-narrow-{scope}",
            {"op": "apps", "operation": "list", "app_ids": [APP_B]},
            None,
            None,
            ctx,
        )
        assert narrowed.is_error is False, narrowed.text
        assert narrowed.details is not None
        assert [a["app_id"] for a in narrowed.details["apps"]] == [APP_B]

        await tool.execute(f"c-rel-{scope}", {"op": "lease_release"}, None, None, ctx)

    # 2) Tool-level allowed_app_ids still narrows apps(list)!
    scoped_tool = build_computer_tool(
        ctx,
        allowed_app_ids=[APP_A],
        controller_override=controller,
    )
    assert scoped_tool is not None
    scoped_list = await scoped_tool.execute(
        "c-list-tool-scope",
        {"op": "apps", "operation": "list"},
        None,
        None,
        ctx,
    )
    assert scoped_list.is_error is False and scoped_list.details is not None
    assert [a["app_id"] for a in scoped_list.details["apps"]] == [APP_A]

    # 3) Background lease still narrows apps(list) to the background target!
    bg_acq = await tool.execute(
        "c-bg-acq-list",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "lease_mode": "background"},
        None,
        None,
        ctx,
    )
    assert bg_acq.is_error is False, bg_acq.text
    bg_list = await tool.execute(
        "c-bg-list",
        {"op": "apps", "operation": "list"},
        None,
        None,
        ctx,
    )
    assert bg_list.is_error is False and bg_list.details is not None
    assert [a["app_id"] for a in bg_list.details["apps"]] == [APP_A]
    await tool.execute("c-bg-rel-list", {"op": "lease_release"}, None, None, ctx)

    # 4) Worker lease still narrows apps(list) to worker.app_ids!
    worker_record = ComputerUseWorkerRecord(
        worker_id="wrk-list",
        session_id=controller.session_id,
        goal="List worker apps",
        trajectory=TrajectoryStore(host.config_root / "traj", "wrk-list", controller.session_id),
        target=Target(app_id=APP_A, window_id="w1"),
        app_ids=(APP_A.lower(),),
        required_mode="background",
        state="running",
    )
    worker_tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_record,
        controller_override=controller,
    )
    assert worker_tool is not None
    w_list = await worker_tool.execute(
        "c-wrk-list",
        {"op": "apps", "operation": "list"},
        None,
        None,
        ctx,
    )
    assert w_list.is_error is False and w_list.details is not None
    assert [a["app_id"] for a in w_list.details["apps"]] == [APP_A]


@pytest.mark.asyncio
async def test_observe_display_screenshot_without_app_id_and_fail_closed_policy(env) -> None:
    """observe(mode='screenshot') works without app_id and enforces fail-closed policy guards."""
    host, controller, tool, ctx = env

    # 1) Full-display screenshot without app_id (primary display) succeeds & omits target on wire.
    res_primary = await tool.execute(
        "c-disp-primary",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_primary.is_error is False, res_primary.text
    assert "(display=primary mode=screenshot)" in res_primary.text
    assert any(getattr(b, "type", None) == "image" for b in res_primary.content)
    obs_req_1 = [r for r in host.requests if r["path"] == "/observe"][-1]["envelope"]
    assert "target" not in obs_req_1["params"]
    assert obs_req_1["params"]["mode"] == "screenshot"

    # 2) Explicit display_id without app_id works for both screenshot and ocr!
    res_disp2 = await tool.execute(
        "c-disp-2",
        {"op": "observe", "mode": "screenshot", "display_id": "display-2"},
        None,
        None,
        ctx,
    )
    assert res_disp2.is_error is False, res_disp2.text
    assert "(display=display-2 mode=screenshot)" in res_disp2.text
    obs_req_2 = [r for r in host.requests if r["path"] == "/observe"][-1]["envelope"]["params"]
    assert "target" not in obs_req_2
    assert obs_req_2["display_id"] == "display-2"

    host.ocr_blocks_for_observe = [
        {
            "text": "Desktop",
            "confidence": 0.99,
            "bounds": {"x": 10.0, "y": 10.0, "width": 60.0, "height": 20.0},
            "normalized_bounds": {"x": 0.0125, "y": 0.02, "width": 0.075, "height": 0.04},
        }
    ]
    res_ocr_disp = await tool.execute(
        "c-ocr-disp",
        {"op": "observe", "mode": "ocr", "display_id": "display-2"},
        None,
        None,
        ctx,
    )
    assert res_ocr_disp.is_error is False, res_ocr_disp.text
    assert "(display=display-2 mode=ocr)" in res_ocr_disp.text
    assert '"Desktop"' in res_ocr_disp.text

    # 3) Direct foreground cursor_scope="desktop" input lease allows display screenshot freely
    #    (even with window_id or after expiry), while cursor_scope="app" override refuses.
    acq_desk = await tool.execute(
        "c-acq-desk",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert acq_desk.is_error is False
    res_desk = await tool.execute(
        "c-disp-desk",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_desk.is_error is False, res_desk.text
    assert host.requests[-1]["headers"].get("X-Lop-Cursor-Scope") == "desktop"
    assert host.requests[-1]["envelope"]["lease_id"] is None

    # Downgrading to cursor_scope="app" on a desktop lease still fails closed for display capture!
    before = len(host.requests)
    res_desk_app = await tool.execute(
        "c-disp-desk-app",
        {"op": "observe", "mode": "screenshot", "cursor_scope": "app"},
        None,
        None,
        ctx,
    )
    assert res_desk_app.is_error is True
    assert res_desk_app.details is not None
    assert res_desk_app.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before
    await tool.execute("c-rel-desk", {"op": "lease_release"}, None, None, ctx)

    # 4) Non-display modes and window_id-without-app_id fail closed with invalid_request (0 RPCs).
    before = len(host.requests)
    for bad_args, expected_sub in (
        ({"op": "observe", "mode": "screenshot", "window_id": "w1"}, "window_id requires app_id"),
        ({"op": "observe", "mode": "ax"}, "requires app_id"),
        ({"op": "observe", "mode": "ax_diff"}, "requires app_id"),
        ({"op": "observe", "mode": "window_screenshot"}, "requires app_id"),
        ({"op": "observe", "mode": "stream_frames"}, "requires app_id"),
        ({"op": "observe", "mode": "ocr"}, "requires app_id"),
    ):
        bad = await tool.execute("c-bad-obs", bad_args, None, None, ctx)
        assert bad.is_error is True
        assert bad.details is not None
        assert bad.details["code"] == ErrorCode.INVALID_REQUEST.value
        assert expected_sub in bad.text
    assert len(host.requests) == before

    # 5) Narrowed app_ids, tool allowed_app_ids, app-scoped lease (with/without window_id),
    #    background lease, stream lease, and worker MUST all refuse display screenshot (0 RPCs)!
    before = len(host.requests)
    res_narrow = await tool.execute(
        "c-disp-narrow",
        {"op": "observe", "mode": "screenshot", "app_ids": [APP_A]},
        None,
        None,
        ctx,
    )
    assert res_narrow.is_error is True and res_narrow.details is not None
    assert res_narrow.details["code"] == ErrorCode.POLICY_DENIED.value

    narrow_tool = build_computer_tool(ctx, allowed_app_ids=[APP_A], controller_override=controller)
    assert narrow_tool is not None
    res_tool_narrow = await narrow_tool.execute(
        "c-disp-tool-narrow",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_tool_narrow.is_error is True and res_tool_narrow.details is not None
    assert res_tool_narrow.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before

    # App-scoped lease (with window_id!) refuses with policy_denied (never invalid_request!).
    await tool.execute(
        "c-acq-app",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "app"},
        None,
        None,
        ctx,
    )
    before = len(host.requests)
    res_app_lease = await tool.execute(
        "c-disp-app-lease",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_app_lease.is_error is True and res_app_lease.details is not None
    assert res_app_lease.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before
    await tool.execute("c-rel-app2", {"op": "lease_release"}, None, None, ctx)

    # Background lease refuses display screenshot.
    bg_acq = await tool.execute(
        "c-acq-bg-disp",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "lease_mode": "background"},
        None,
        None,
        ctx,
    )
    assert bg_acq.is_error is False, bg_acq.text
    before = len(host.requests)
    res_bg = await tool.execute(
        "c-disp-bg",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_bg.is_error is True and res_bg.details is not None
    assert res_bg.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before
    await tool.execute("c-rel-bg-disp", {"op": "lease_release"}, None, None, ctx)

    # Stream lease (even desktop-scoped) refuses display screenshot.
    str_acq = await tool.execute(
        "c-acq-str-disp",
        {"op": "lease_acquire", "app_id": APP_A, "lease_mode": "stream", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert str_acq.is_error is False, str_acq.text
    before = len(host.requests)
    res_str = await tool.execute(
        "c-disp-str",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_str.is_error is True and res_str.details is not None
    assert res_str.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before
    await tool.execute("c-rel-str-disp", {"op": "lease_release"}, None, None, ctx)

    # Worker (even desktop-scoped) refuses display screenshot.
    worker_record = ComputerUseWorkerRecord(
        worker_id="wrk-disp",
        session_id=controller.session_id,
        goal="Worker display guard",
        trajectory=TrajectoryStore(host.config_root / "traj", "wrk-disp", controller.session_id),
        target=Target(app_id=APP_A),
        app_ids=(APP_A.lower(), APP_B.lower()),
        required_mode="input",
        cursor_scope="desktop",
        state="running",
    )
    worker_tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_record,
        controller_override=controller,
    )
    assert worker_tool is not None
    before = len(host.requests)
    res_wrk = await worker_tool.execute(
        "c-disp-wrk",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_wrk.is_error is True and res_wrk.details is not None
    assert res_wrk.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before

    # 6) Returned secure_input, hard-denied target, and sensitive window_title fail closed!
    host.next_observe_overrides.append({"secure_input": True})
    res_sec = await tool.execute(
        "c-disp-sec",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_sec.is_error is True and res_sec.details is not None
    assert res_sec.details["code"] == ErrorCode.SECURE_INPUT_ACTIVE.value

    host.next_observe_overrides.append({"target": {"app_id": "com.1password.1password"}})
    res_hard_target = await tool.execute(
        "c-disp-hard-target",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_hard_target.is_error is True and res_hard_target.details is not None
    assert res_hard_target.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value

    host.next_observe_overrides.append({"window_title": "Keychain Access wants to sign"})
    res_hard_title = await tool.execute(
        "c-disp-hard-title",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_hard_title.is_error is True and res_hard_title.details is not None
    assert res_hard_title.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value

    # 7) Corrupt computer-use-policy.json fails closed BEFORE any host RPC!
    policy = ComputerPolicyStore(host.config_root)
    policy.policy_path.write_text("{corrupt-json", encoding="utf-8")
    before = len(host.requests)
    res_corrupt = await tool.execute(
        "c-disp-corrupt",
        {"op": "observe", "mode": "screenshot"},
        None,
        None,
        ctx,
    )
    assert res_corrupt.is_error is True and res_corrupt.details is not None
    assert res_corrupt.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before


# ---------------------------------------------------------------------------
# 4. Multi-app desktop observe/ground, expired direct-lease observe/ground
#    fallback, unleased idempotent lease_release, and auto-acquired input TTL
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auto_acquired_direct_input_lease_default_ttl_and_override(env) -> None:
    """Auto-acquired/switched/rollback direct input leases default to ttl_s=120."""
    from local_operator.computer_use.tool import DEFAULT_AUTO_DIRECT_INPUT_TTL_S

    host, controller, tool, ctx = env
    assert DEFAULT_AUTO_DIRECT_INPUT_TTL_S == 120

    # 1) Auto-acquire without ttl_s sends ttl_s=120.
    focus_a = await tool.execute(
        "c-ttl-auto",
        {"op": "apps", "operation": "focus", "app_id": APP_A, "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert focus_a.is_error is False, focus_a.text
    acq_reqs = [
        r["envelope"]["params"]
        for r in host.requests
        if r["path"] == "/lease" and r["envelope"]["params"].get("operation") == "acquire"
    ]
    assert acq_reqs[-1]["ttl_s"] == 120

    # 2) Auto-switch without ttl_s also sends ttl_s=120.
    focus_b = await tool.execute(
        "c-ttl-switch",
        {"op": "apps", "operation": "focus", "app_id": APP_B},
        None,
        None,
        ctx,
    )
    assert focus_b.is_error is False, focus_b.text
    acq_reqs = [
        r["envelope"]["params"]
        for r in host.requests
        if r["path"] == "/lease" and r["envelope"]["params"].get("operation") == "acquire"
    ]
    assert acq_reqs[-1]["ttl_s"] == 120

    # 3) Rollback-reacquire on failed switch also sends ttl_s=120.
    host.next_lease_acquire_errors.append((404, "app_not_found", "Notes not running", {}))
    failed_switch = await tool.execute(
        "c-ttl-rollback",
        {"op": "apps", "operation": "focus", "app_id": APP_A},
        None,
        None,
        ctx,
    )
    assert failed_switch.is_error is True
    acq_reqs = [
        r["envelope"]["params"]
        for r in host.requests
        if r["path"] == "/lease" and r["envelope"]["params"].get("operation") == "acquire"
    ]
    assert acq_reqs[-1]["target"]["app_id"] == APP_B
    assert acq_reqs[-1]["ttl_s"] == 120

    # 4) Explicit ttl_s override on auto-acquired/switched op is honored verbatim.
    focus_override = await tool.execute(
        "c-ttl-override",
        {"op": "apps", "operation": "focus", "app_id": APP_A, "ttl_s": 240},
        None,
        None,
        ctx,
    )
    assert focus_override.is_error is False, focus_override.text
    acq_reqs = [
        r["envelope"]["params"]
        for r in host.requests
        if r["path"] == "/lease" and r["envelope"]["params"].get("operation") == "acquire"
    ]
    assert acq_reqs[-1]["ttl_s"] == 240

    # 5) Explicit op='lease_acquire' preserves omitted ttl_s (does not force 120).
    await tool.execute("c-ttl-rel", {"op": "lease_release"}, None, None, ctx)
    explicit_acq = await tool.execute(
        "c-ttl-explicit",
        {"op": "lease_acquire", "app_id": APP_A},
        None,
        None,
        ctx,
    )
    assert explicit_acq.is_error is False, explicit_acq.text
    acq_reqs = [
        r["envelope"]["params"]
        for r in host.requests
        if r["path"] == "/lease" and r["envelope"]["params"].get("operation") == "acquire"
    ]
    assert "ttl_s" not in acq_reqs[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("expiry_code", ["lease_expired", "lease_invalid"])
async def test_observe_and_ground_expired_direct_input_lease_recovery_and_negatives(
    env, monkeypatch: pytest.MonkeyPatch, expiry_code: str
) -> None:
    """Expired direct foreground input leases recover unleased on observe & ground auto-observe."""
    host, controller, tool, ctx = env
    host.ocr_blocks_for_observe = [
        {
            "text": "Submit",
            "confidence": 0.98,
            "bounds": {"x": 100.0, "y": 80.0, "width": 70.0, "height": 28.0},
            "normalized_bounds": {"x": 0.125, "y": 0.16, "width": 0.0875, "height": 0.056},
        }
    ]

    # 1) observe recovers across ax, ocr, and window_screenshot modes without re-acquiring a lease.
    for obs_mode in ("ax", "ocr", "window_screenshot"):
        acq = await tool.execute(
            f"c-acq-{obs_mode}",
            {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "desktop"},
            None,
            None,
            ctx,
        )
        assert acq.is_error is False, acq.text
        expired_id = host.expire_active_lease(code=expiry_code)

        before = len(host.requests)
        res = await tool.execute(
            f"c-obs-{obs_mode}",
            {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": obs_mode},
            None,
            None,
            ctx,
        )
        assert res.is_error is False, res.text
        delta = host.requests[before:]
        assert [r["path"] for r in delta] == ["/observe", "/observe"]
        assert delta[0]["envelope"]["lease_id"] == expired_id
        assert delta[1]["envelope"]["lease_id"] is None
        assert controller.direct_lease is None
        assert controller.pending_direct_cursor_scope == "desktop"

        # Subsequent foreground action auto-reacquires keeping cursor_scope="desktop".
        focus = await tool.execute(
            f"c-focus-after-{obs_mode}",
            {"op": "apps", "operation": "focus", "app_id": APP_A, "window_id": "w1"},
            None,
            None,
            ctx,
        )
        assert focus.is_error is False, focus.text
        assert controller.direct_lease is not None
        assert controller.direct_lease.cursor_scope == "desktop"
        assert controller.pending_direct_cursor_scope is None
        await tool.execute(f"c-rel-{obs_mode}", {"op": "lease_release"}, None, None, ctx)

    # 2) ground auto-observe recovers unleased and preserves cursor_scope="desktop".
    acq_g = await tool.execute(
        "c-acq-ground",
        {"op": "lease_acquire", "app_id": APP_B, "window_id": "wb1", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert acq_g.is_error is False, acq_g.text
    expired_g = host.expire_active_lease(code=expiry_code)
    before = len(host.requests)
    g_res = await tool.execute(
        "c-ground-exp",
        {"op": "ground", "app_id": APP_B, "window_id": "wb1", "target_description": "Submit"},
        None,
        None,
        ctx,
    )
    assert g_res.is_error is False, g_res.text
    assert g_res.details is not None and g_res.details["found"] is True
    delta_g = host.requests[before:]
    assert [r["path"] for r in delta_g] == ["/observe", "/observe"]
    assert delta_g[0]["envelope"]["lease_id"] == expired_g
    assert delta_g[1]["envelope"]["lease_id"] is None
    assert controller.direct_lease is None
    assert controller.pending_direct_cursor_scope == "desktop"

    # Next foreground action preserves "desktop" scope!
    next_act = await tool.execute(
        "c-focus-after-ground",
        {"op": "apps", "operation": "focus", "app_id": APP_B, "window_id": "wb1"},
        None,
        None,
        ctx,
    )
    assert next_act.is_error is False, next_act.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.cursor_scope == "desktop"
    await tool.execute("c-rel-after-ground", {"op": "lease_release"}, None, None, ctx)

    # 3) Negative controls: non-expiry errors NEVER retry.
    acq_neg = await tool.execute(
        "c-acq-neg",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert acq_neg.is_error is False
    for err_code in (
        "desktop_busy",
        "policy_denied",
        "permission_denied",
        "stale_observation",
    ):
        host.next_observe_error = (409, err_code, f"simulated {err_code}", {})
        before = len(host.requests)
        neg = await tool.execute(
            f"c-obs-neg-{err_code}",
            {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert neg.is_error is True
        assert neg.details is not None and neg.details["code"] == err_code
        assert [r["path"] for r in host.requests[before:]] == ["/observe"]
        assert controller.direct_lease is not None

    # user_interrupted NEVER retries and marks session interrupted.
    host.next_observe_error = (409, "user_interrupted", "human moved cursor", {})
    before = len(host.requests)
    neg_int = await tool.execute(
        "c-obs-neg-int",
        {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert neg_int.is_error is True
    assert neg_int.details is not None and neg_int.details["code"] == "user_interrupted"
    assert [r["path"] for r in host.requests[before:]] == ["/observe"]
    assert controller.direct_interrupted is True
    assert controller.direct_lease is None
    await controller.cleanup_turn()

    # 4) Explicit params.lease_id NEVER retries on expiry.
    acq_exp_id = await tool.execute(
        "c-acq-exp-id",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1"},
        None,
        None,
        ctx,
    )
    assert acq_exp_id.is_error is False
    exp_explicit = host.expire_active_lease(code=expiry_code)
    before = len(host.requests)
    res_exp_id = await tool.execute(
        "c-obs-exp-id",
        {"op": "observe", "app_id": APP_A, "window_id": "w1", "lease_id": exp_explicit},
        None,
        None,
        ctx,
    )
    assert res_exp_id.is_error is True
    assert res_exp_id.details is not None and res_exp_id.details["code"] == expiry_code
    assert [r["path"] for r in host.requests[before:]] == ["/observe"]

    # 5) background & stream leases NEVER retry on expiry.
    for lease_mode in ("background", "stream"):
        acq_m = await tool.execute(
            f"c-acq-{lease_mode}",
            {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "lease_mode": lease_mode},
            None,
            None,
            ctx,
        )
        assert acq_m.is_error is False, acq_m.text
        host.expire_active_lease(code=expiry_code)
        before = len(host.requests)
        res_m = await tool.execute(
            f"c-obs-{lease_mode}",
            {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert res_m.is_error is True
        assert res_m.details is not None and res_m.details["code"] == expiry_code
        assert [r["path"] for r in host.requests[before:]] == ["/observe"]
        assert controller.direct_lease is None

    # 6) Worker input lease NEVER retries on expiry.
    worker_record = ComputerUseWorkerRecord(
        worker_id=f"wrk-obs-exp-{expiry_code}",
        session_id=controller.session_id,
        goal="Worker observe expiry test",
        trajectory=TrajectoryStore(
            host.config_root / "traj", f"wrk-obs-exp-{expiry_code}", controller.session_id
        ),
        target=Target(app_id=APP_A, window_id="w1"),
        app_ids=(APP_A.lower(),),
        required_mode="input",
        cursor_scope="desktop",
        state="running",
    )
    worker_tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_record,
        controller_override=controller,
    )
    assert worker_tool is not None
    w_acq = await worker_tool.execute(
        "c-w-acq-obs",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1"},
        None,
        None,
        ctx,
    )
    assert w_acq.is_error is False
    host.expire_active_lease(code=expiry_code)
    before = len(host.requests)
    w_obs = await worker_tool.execute(
        "c-w-obs-exp",
        {"op": "observe", "app_id": APP_A, "window_id": "w1"},
        None,
        None,
        ctx,
    )
    assert w_obs.is_error is True
    assert w_obs.details is not None and w_obs.details["code"] == expiry_code
    assert [r["path"] for r in host.requests[before:]] == ["/observe"]
    assert worker_record.lease is None

    # 7) Raced replacement lease MUST NEVER be cleared while read-only observe
    #    recovers cleanly via ONE unleased retry!
    from local_operator.computer_use.backend import ComputerHostError

    acq_race = await tool.execute(
        "c-acq-race",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert acq_race.is_error is False and controller.direct_lease is not None
    old_lease_id = controller.direct_lease.lease_id
    host.expire_active_lease(code=expiry_code)
    real_observe = controller.client.observe
    raced_once = False

    async def raced_observe(**kwargs: Any) -> Any:
        nonlocal raced_once
        try:
            return await real_observe(**kwargs)
        except ComputerHostError:
            if not raced_once:
                raced_once = True
                await tool.execute("c-race-rel", {"op": "lease_release"}, None, None, ctx)
                await tool.execute(
                    "c-race-acq",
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
            raise

    monkeypatch.setattr(controller.client, "observe", raced_observe)
    race_res = await tool.execute(
        "c-obs-race",
        {"op": "observe", "app_id": APP_A, "window_id": "w1"},
        None,
        None,
        ctx,
    )
    assert race_res.is_error is False, race_res.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.lease_id != old_lease_id
    assert controller.pending_direct_cursor_scope is None


@pytest.mark.asyncio
async def test_direct_lease_release_idempotent_when_unleased_preserving_strict_negatives(
    env,
) -> None:
    """Direct unleased lease_release is idempotent; worker & explicit lease_id stay strict."""
    host, controller, tool, ctx = env

    # 1) Direct unleased lease_release succeeds idempotently (0 RPCs, clears pending scope).
    controller.pending_direct_cursor_scope = "desktop"
    before = len(host.requests)
    res = await tool.execute("c-rel-unleased", {"op": "lease_release"}, None, None, ctx)
    assert res.is_error is False, res.text
    assert res.details == {
        "released": True,
        "already_released": True,
        "lease_id": None,
    }
    assert len(host.requests) == before
    assert controller.pending_direct_cursor_scope is None

    # Repeated release after active lease was already released is also idempotent.
    acq = await tool.execute(
        "c-acq-twice", {"op": "lease_acquire", "app_id": APP_A}, None, None, ctx
    )
    assert acq.is_error is False
    rel_1 = await tool.execute("c-rel-1", {"op": "lease_release"}, None, None, ctx)
    assert rel_1.is_error is False
    before = len(host.requests)
    rel_2 = await tool.execute("c-rel-2", {"op": "lease_release"}, None, None, ctx)
    assert rel_2.is_error is False
    assert rel_2.details == {
        "released": True,
        "already_released": True,
        "lease_id": None,
    }
    assert len(host.requests) == before

    # 2) Worker lease_release with no active lease MUST STILL fail with lease_required.
    worker_record = ComputerUseWorkerRecord(
        worker_id="wrk-rel-none",
        session_id=controller.session_id,
        goal="Worker release strictness",
        trajectory=TrajectoryStore(
            host.config_root / "traj", "wrk-rel-none", controller.session_id
        ),
        target=Target(app_id=APP_A, window_id="w1"),
        app_ids=(APP_A.lower(),),
        required_mode="background",
        state="running",
    )
    worker_tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_record,
        controller_override=controller,
    )
    assert worker_tool is not None
    w_rel = await worker_tool.execute("c-w-rel", {"op": "lease_release"}, None, None, ctx)
    assert w_rel.is_error is True
    assert w_rel.details is not None
    assert w_rel.details["code"] == ErrorCode.LEASE_REQUIRED.value

    # 3) Explicit params.lease_id MUST STILL hit host and surface host errors!
    host.next_lease_release_error = (409, "lease_owner_mismatch", "foreign lease", {})
    before = len(host.requests)
    exp_rel = await tool.execute(
        "c-exp-rel",
        {"op": "lease_release", "lease_id": "foreign-lease-123"},
        None,
        None,
        ctx,
    )
    assert exp_rel.is_error is True
    assert exp_rel.details is not None and exp_rel.details["code"] == "lease_owner_mismatch"
    assert len(host.requests) == before + 1


@pytest.mark.asyncio
async def test_desktop_scoped_cross_app_and_cross_window_observe_and_ground_with_negatives(
    env,
) -> None:
    """Desktop-scoped input leases allow unleased cross-app/window reads with strict isolation."""
    host, controller, tool, ctx = env
    host.enforce_lease_observe_target = True
    host.ocr_blocks_for_observe = [
        {
            "text": "Continue",
            "confidence": 0.97,
            "bounds": {"x": 120.0, "y": 90.0, "width": 80.0, "height": 28.0},
            "normalized_bounds": {"x": 0.15, "y": 0.18, "width": 0.10, "height": 0.056},
        }
    ]
    policy = ComputerPolicyStore(host.config_root)
    policy.block_app("com.example.Blocked", authority="operator_ui")

    # 1) Acquire desktop-scoped direct input lease on (APP_A, w1) via apps(focus).
    f_a = await tool.execute(
        "c-ma-focus-a",
        {
            "op": "apps",
            "operation": "focus",
            "app_id": APP_A,
            "window_id": "w1",
            "cursor_scope": "desktop",
        },
        None,
        None,
        ctx,
    )
    assert f_a.is_error is False, f_a.text
    assert controller.direct_lease is not None
    lease_a_id = controller.direct_lease.lease_id

    # 2) Cross-app observe(APP_B) succeeds BOTH with explicit cursor_scope="desktop" AND inherited!
    for call_id, extra in (
        ("c-ma-obs-b-explicit", {"cursor_scope": "desktop"}),
        ("c-ma-obs-b-inherited", {}),
    ):
        obs_b = await tool.execute(
            call_id,
            {
                "op": "observe",
                "app_id": APP_B,
                "window_id": "wb2",
                "mode": "window_screenshot",
                **extra,
            },
            None,
            None,
            ctx,
        )
        assert obs_b.is_error is False, obs_b.text
        last_obs = host.requests[-1]
        assert last_obs["path"] == "/observe"
        assert last_obs["envelope"]["lease_id"] is None
        assert last_obs["envelope"]["params"]["target"] == {"app_id": APP_B, "window_id": "wb2"}
        assert last_obs["headers"].get("X-Lop-Cursor-Scope") == "desktop"
        assert (
            controller.direct_lease is not None and controller.direct_lease.lease_id == lease_a_id
        )

    # 3) Cross-window observe on same app (APP_A, w2 != w1) also succeeds unleased!
    obs_a_w2 = await tool.execute(
        "c-ma-obs-a-w2",
        {"op": "observe", "app_id": APP_A, "window_id": "w2", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert obs_a_w2.is_error is False, obs_a_w2.text
    assert host.requests[-1]["envelope"]["lease_id"] is None
    assert host.requests[-1]["envelope"]["params"]["target"] == {"app_id": APP_A, "window_id": "w2"}

    # Same-target observe (APP_A, w1) still sends the active lease_id.
    obs_a_w1 = await tool.execute(
        "c-ma-obs-a-w1",
        {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert obs_a_w1.is_error is False, obs_a_w1.text
    assert host.requests[-1]["envelope"]["lease_id"] == lease_a_id

    # 4) Cross-app ground(APP_B, wb3) auto-observes unleased without 409 stale_observation!
    g_b = await tool.execute(
        "c-ma-ground-b",
        {"op": "ground", "app_id": APP_B, "window_id": "wb3", "target_description": "Continue"},
        None,
        None,
        ctx,
    )
    assert g_b.is_error is False, g_b.text
    assert g_b.details is not None and g_b.details["found"] is True
    assert host.requests[-1]["path"] == "/observe"
    assert host.requests[-1]["envelope"]["lease_id"] is None
    assert host.requests[-1]["envelope"]["params"]["target"] == {
        "app_id": APP_B,
        "window_id": "wb3",
    }
    g_b_obs_id = g_b.details["observation_id"]

    # Pinned observation_id from APP_B works with omitted app_id under desktop lease on APP_A!
    g_b_pinned = await tool.execute(
        "c-ma-ground-b-pinned",
        {"op": "ground", "observation_id": g_b_obs_id, "target_description": "Continue"},
        None,
        None,
        ctx,
    )
    assert g_b_pinned.is_error is False, g_b_pinned.text
    assert g_b_pinned.details is not None and g_b_pinned.details["found"] is True

    # Bare ground(target_description=...) without app_id still targets leased (APP_A, w1)!
    g_bare = await tool.execute(
        "c-ma-ground-bare",
        {"op": "ground", "target_description": "Continue"},
        None,
        None,
        ctx,
    )
    assert g_bare.is_error is False, g_bare.text
    assert host.requests[-1]["path"] == "/observe"
    assert host.requests[-1]["envelope"]["lease_id"] == lease_a_id
    assert host.requests[-1]["envelope"]["params"]["target"] == {"app_id": APP_A, "window_id": "w1"}

    # 5) Switch lease to APP_B via apps(focus) -> observe(APP_A) succeeds unleased!
    f_b = await tool.execute(
        "c-ma-focus-b",
        {"op": "apps", "operation": "focus", "app_id": APP_B, "window_id": "wb2"},
        None,
        None,
        ctx,
    )
    assert f_b.is_error is False, f_b.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.target.app_id == APP_B

    obs_a_after = await tool.execute(
        "c-ma-obs-a-after",
        {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert obs_a_after.is_error is False, obs_a_after.text
    assert host.requests[-1]["envelope"]["lease_id"] is None

    # 6) Negative controls STILL strictly enforce all policy & narrowing boundaries!
    # 6a. User blocklist & hard-denied apps still denied at the single live policy
    # check (the refused observation is never cached or emitted).
    cached_before = set(controller._recent_observations)
    for denied_app, expected_code in (
        ("com.example.Blocked", ErrorCode.POLICY_DENIED.value),
        ("com.1password.1password", ErrorCode.HARD_DENIED_SURFACE.value),
    ):
        res_d = await tool.execute(
            f"c-ma-deny-{denied_app}",
            {"op": "observe", "app_id": denied_app, "cursor_scope": "desktop"},
            None,
            None,
            ctx,
        )
        assert res_d.is_error is True and res_d.details is not None
        assert res_d.details["code"] == expected_code
        assert "observation_id" not in res_d.details
    # The refused observations cached nothing new: a denied surface is never
    # stored in the controller's observation cache.
    assert set(controller._recent_observations) == cached_before
    denied_apps = {"com.example.Blocked", "com.1password.1password"}
    assert all(
        (obs.get("target") or {}).get("app_id") not in denied_apps
        for obs in controller._recent_observations.values()
    )

    # 6b. Explicit params.app_ids still narrows.
    res_app_ids = await tool.execute(
        "c-ma-narrow-param",
        {"op": "observe", "app_id": APP_A, "app_ids": [APP_B], "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert res_app_ids.is_error is True and res_app_ids.details is not None
    assert res_app_ids.details["code"] == ErrorCode.POLICY_DENIED.value

    # 6c. Tool allowed_app_ids still narrows.
    narrow_tool = build_computer_tool(ctx, allowed_app_ids=[APP_B], controller_override=controller)
    assert narrow_tool is not None
    res_tool_narrow = await narrow_tool.execute(
        "c-ma-narrow-tool",
        {"op": "observe", "app_id": APP_A, "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert res_tool_narrow.is_error is True and res_tool_narrow.details is not None
    assert res_tool_narrow.details["code"] == ErrorCode.POLICY_DENIED.value

    # 6d. Explicit cursor_scope="app" downgrade still denies cross-app read
    # (deterministic lease-scope narrowing refuses before any host RPC).
    before_downgrade = len(host.requests)
    res_downgrade = await tool.execute(
        "c-ma-downgrade",
        {"op": "observe", "app_id": APP_A, "cursor_scope": "app"},
        None,
        None,
        ctx,
    )
    assert res_downgrade.is_error is True and res_downgrade.details is not None
    assert res_downgrade.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before_downgrade

    # 6e. Returned sensitive title & Secure Input still fail closed on cross-app observe.
    host.next_observe_overrides.append({"secure_input": True})
    res_sec = await tool.execute(
        "c-ma-sec",
        {"op": "observe", "app_id": APP_A, "mode": "window_screenshot"},
        None,
        None,
        ctx,
    )
    assert res_sec.is_error is True and res_sec.details is not None
    assert res_sec.details["code"] == ErrorCode.SECURE_INPUT_ACTIVE.value

    host.next_observe_overrides.append({"window_title": "Keychain Access wants to sign"})
    res_title = await tool.execute(
        "c-ma-title",
        {"op": "observe", "app_id": APP_A, "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert res_title.is_error is True and res_title.details is not None
    assert res_title.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value

    # 6f. app-scoped lease MUST STILL deny cross-app/window observe/ground even with desktop scope!
    await tool.execute("c-ma-rel-b", {"op": "lease_release"}, None, None, ctx)
    acq_app = await tool.execute(
        "c-ma-acq-app",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "app"},
        None,
        None,
        ctx,
    )
    assert acq_app.is_error is False
    before = len(host.requests)
    for call_id, args in (
        ("c-app-obs-b", {"op": "observe", "app_id": APP_B, "cursor_scope": "desktop"}),
        (
            "c-app-obs-w2",
            {"op": "observe", "app_id": APP_A, "window_id": "w2", "cursor_scope": "desktop"},
        ),
        (
            "c-app-g-b",
            {
                "op": "ground",
                "app_id": APP_B,
                "target_description": "Continue",
                "cursor_scope": "desktop",
            },
        ),
        (
            "c-app-g-w2",
            {
                "op": "ground",
                "app_id": APP_A,
                "window_id": "w2",
                "target_description": "Continue",
                "cursor_scope": "desktop",
            },
        ),
    ):
        denied = await tool.execute(call_id, args, None, None, ctx)
        assert denied.is_error is True and denied.details is not None
        assert denied.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before
    await tool.execute("c-ma-rel-app", {"op": "lease_release"}, None, None, ctx)

    # 6g. background & stream leases (even desktop-scoped) STILL deny cross-app observe/ground!
    for lmode in ("background", "stream"):
        acq_lm = await tool.execute(
            f"c-ma-acq-{lmode}",
            {
                "op": "lease_acquire",
                "app_id": APP_A,
                "window_id": "w1",
                "lease_mode": lmode,
                "cursor_scope": "desktop",
            },
            None,
            None,
            ctx,
        )
        assert acq_lm.is_error is False, acq_lm.text
        before = len(host.requests)
        denied_obs = await tool.execute(
            f"c-ma-deny-obs-{lmode}",
            {"op": "observe", "app_id": APP_B, "window_id": "w2", "cursor_scope": "desktop"},
            None,
            None,
            ctx,
        )
        denied_g = await tool.execute(
            f"c-ma-deny-g-{lmode}",
            {
                "op": "ground",
                "app_id": APP_B,
                "window_id": "w2",
                "target_description": "Continue",
                "cursor_scope": "desktop",
            },
            None,
            None,
            ctx,
        )
        assert denied_obs.is_error is True and denied_obs.details is not None
        assert denied_obs.details["code"] == ErrorCode.POLICY_DENIED.value
        assert denied_g.is_error is True and denied_g.details is not None
        assert denied_g.details["code"] == ErrorCode.POLICY_DENIED.value
        assert len(host.requests) == before
        await tool.execute(f"c-ma-rel-{lmode}", {"op": "lease_release"}, None, None, ctx)

    # 6h. Worker (even desktop-scoped input lease) STILL denies cross-app observe outside target!
    worker_record = ComputerUseWorkerRecord(
        worker_id="wrk-ma-iso",
        session_id=controller.session_id,
        goal="Worker isolation",
        trajectory=TrajectoryStore(host.config_root / "traj", "wrk-ma-iso", controller.session_id),
        target=Target(app_id=APP_A, window_id="w1"),
        app_ids=(APP_A.lower(), APP_B.lower()),
        required_mode="input",
        cursor_scope="desktop",
        state="running",
    )
    worker_tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_record,
        controller_override=controller,
    )
    assert worker_tool is not None
    w_acq = await worker_tool.execute(
        "c-w-ma-acq",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert w_acq.is_error is False
    before = len(host.requests)
    w_denied = await worker_tool.execute(
        "c-w-ma-obs-b",
        {"op": "observe", "app_id": APP_B, "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert w_denied.is_error is True and w_denied.details is not None
    assert w_denied.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before


@pytest.mark.asyncio
async def test_parallel_batch_and_observe_crossing_expired_lease_both_succeed(
    env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel batch + observe hitting expired L1: batch installs L2, observe succeeds unleased."""
    from local_operator.computer_use.backend import ComputerHostError

    host, controller, tool, ctx = env

    # Seed observation & desktop direct input lease L1.
    obs0 = await tool.execute(
        "c-par-obs0",
        {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert obs0.is_error is False and obs0.details is not None
    obs_id = obs0.details["observation_id"]

    acq = await tool.execute(
        "c-par-acq",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert acq.is_error is False and controller.direct_lease is not None
    l1_id = controller.direct_lease.lease_id
    host.expire_active_lease(code="lease_expired")

    real_batch = controller.client.batch
    real_observe = controller.client.observe
    both_sent_l1 = asyncio.Event()
    l2_installed = asyncio.Event()
    l1_senders = 0

    async def synced_batch(**kwargs: Any) -> Any:
        nonlocal l1_senders
        if kwargs.get("lease_id") == l1_id:
            l1_senders += 1
            if l1_senders >= 2:
                both_sent_l1.set()
            await both_sent_l1.wait()
            return await real_batch(**kwargs)
        # Second call carries fresh L2; release waiting observe sibling now.
        l2_installed.set()
        return await real_batch(**kwargs)

    async def synced_observe(**kwargs: Any) -> Any:
        nonlocal l1_senders
        if kwargs.get("lease_id") == l1_id:
            l1_senders += 1
            if l1_senders >= 2:
                both_sent_l1.set()
            await both_sent_l1.wait()
            try:
                return await real_observe(**kwargs)
            except ComputerHostError:
                # Hold observe's expiry handler until batch has replaced L1 with L2.
                await l2_installed.wait()
                raise
        return await real_observe(**kwargs)

    monkeypatch.setattr(controller.client, "batch", synced_batch)
    monkeypatch.setattr(controller.client, "observe", synced_observe)

    before = len(host.requests)
    batch_res, obs_res = await asyncio.gather(
        tool.execute(
            "c-par-batch",
            {
                "op": "batch",
                "app_id": APP_A,
                "window_id": "w1",
                "actions": [
                    {
                        "kind": "ax_action",
                        "observation_id": obs_id,
                        "ref": "e2",
                        "ax_op": "press",
                    }
                ],
            },
            None,
            None,
            ctx,
        ),
        tool.execute(
            "c-par-obs",
            {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
            None,
            None,
            ctx,
        ),
    )

    assert batch_res.is_error is False, batch_res.text
    assert obs_res.is_error is False, obs_res.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.lease_id != l1_id
    assert controller.direct_lease.cursor_scope == "desktop"
    assert controller.pending_direct_cursor_scope is None

    delta = host.requests[before:]
    observe_reqs = [r for r in delta if r["path"] == "/observe"]
    assert [r["envelope"]["lease_id"] for r in observe_reqs] == [l1_id, None]
    acquire_reqs = [
        r
        for r in delta
        if r["path"] == "/lease" and r["envelope"]["params"]["operation"] == "acquire"
    ]
    assert len(acquire_reqs) == 1


@pytest.mark.asyncio
async def test_observe_never_retries_when_direct_interrupted_during_race(
    env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """observe with direct_interrupted=True or user_interrupted NEVER retries on expiry."""
    from local_operator.computer_use.backend import ComputerHostError

    host, controller, tool, ctx = env
    acq = await tool.execute(
        "c-int-obs-acq",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert acq.is_error is False and controller.direct_lease is not None
    host.expire_active_lease(code="lease_expired")

    real_observe = controller.client.observe

    async def interrupt_during_observe(**kwargs: Any) -> Any:
        try:
            return await real_observe(**kwargs)
        except ComputerHostError:
            # Simulate sibling hitting user_interrupted before observe handles lease_expired.
            controller.direct_interrupted = True
            controller.direct_lease = None
            raise

    monkeypatch.setattr(controller.client, "observe", interrupt_during_observe)
    before = len(host.requests)
    res = await tool.execute(
        "c-int-obs",
        {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert res.is_error is True
    assert res.details is not None and res.details["code"] == "lease_expired"
    assert [r["path"] for r in host.requests[before:]] == ["/observe"]


@pytest.mark.asyncio
async def test_parallel_act_and_batch_adopts_sibling_replacement_lease(
    env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel act + batch on expired L1: second call adopts L2 without redundant acquire."""
    from local_operator.computer_use.backend import ComputerHostError

    host, controller, tool, ctx = env
    obs0 = await tool.execute(
        "c-ab-obs0",
        {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert obs0.is_error is False and obs0.details is not None
    obs_id = obs0.details["observation_id"]
    press = {"kind": "ax_action", "observation_id": obs_id, "ref": "e2", "ax_op": "press"}

    acq = await tool.execute(
        "c-ab-acq",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w1", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert acq.is_error is False and controller.direct_lease is not None
    l1_id = controller.direct_lease.lease_id
    host.expire_active_lease(code="lease_expired")

    real_batch = controller.client.batch
    real_act = controller.client.act
    both_sent_l1 = asyncio.Event()
    l2_installed = asyncio.Event()
    l1_senders = 0

    async def synced_batch(**kwargs: Any) -> Any:
        nonlocal l1_senders
        if kwargs.get("lease_id") == l1_id:
            l1_senders += 1
            if l1_senders >= 2:
                both_sent_l1.set()
            await both_sent_l1.wait()
            return await real_batch(**kwargs)
        l2_installed.set()
        return await real_batch(**kwargs)

    async def synced_act(**kwargs: Any) -> Any:
        nonlocal l1_senders
        if kwargs.get("lease_id") == l1_id:
            l1_senders += 1
            if l1_senders >= 2:
                both_sent_l1.set()
            await both_sent_l1.wait()
            try:
                return await real_act(**kwargs)
            except ComputerHostError:
                await l2_installed.wait()
                raise
        return await real_act(**kwargs)

    monkeypatch.setattr(controller.client, "batch", synced_batch)
    monkeypatch.setattr(controller.client, "act", synced_act)

    before = len(host.requests)
    batch_res, act_res = await asyncio.gather(
        tool.execute(
            "c-ab-batch",
            {"op": "batch", "app_id": APP_A, "window_id": "w1", "actions": [press]},
            None,
            None,
            ctx,
        ),
        tool.execute(
            "c-ab-act",
            {"op": "act", "app_id": APP_A, "window_id": "w1", "action": press},
            None,
            None,
            ctx,
        ),
    )

    assert batch_res.is_error is False, batch_res.text
    assert act_res.is_error is False, act_res.text
    assert controller.direct_lease is not None
    l2_id = controller.direct_lease.lease_id
    assert l2_id != l1_id

    delta = host.requests[before:]
    acquire_reqs = [
        r
        for r in delta
        if r["path"] == "/lease" and r["envelope"]["params"]["operation"] == "acquire"
    ]
    assert len(acquire_reqs) == 1
    act_reqs = [r for r in delta if r["path"] == "/act"]
    assert [r["envelope"]["lease_id"] for r in act_reqs] == [l1_id, l2_id]

    # Negative control: incompatible sibling replacement (different app) is neither
    # adopted nor clobbered.
    host.expire_active_lease(code="lease_expired")
    swapped_once = False

    async def swap_to_other_app_on_act(**kwargs: Any) -> Any:
        nonlocal swapped_once
        try:
            return await real_act(**kwargs)
        except ComputerHostError:
            if not swapped_once:
                swapped_once = True
                await tool.execute(
                    "c-ab-swap-b",
                    {
                        "op": "apps",
                        "operation": "focus",
                        "app_id": APP_B,
                        "cursor_scope": "desktop",
                    },
                    None,
                    None,
                    ctx,
                )
            raise

    monkeypatch.setattr(controller.client, "act", swap_to_other_app_on_act)
    bad_res = await tool.execute(
        "c-ab-incompat",
        {"op": "act", "app_id": APP_A, "window_id": "w1", "action": press},
        None,
        None,
        ctx,
    )
    assert bad_res.is_error is True
    assert bad_res.details is not None and bad_res.details["code"] == "lease_expired"
    assert controller.direct_lease is not None
    assert controller.direct_lease.target.app_id == APP_B


@pytest.mark.asyncio
async def test_sliding_ttl_renewal_on_active_direct_input_leases(
    env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct foreground input leases renew past >=2/3 TTL and fall through on expiry."""
    import local_operator.computer_use.tool as tool_mod

    host, controller, tool, ctx = env
    clock = [1000.0]
    monkeypatch.setattr(tool_mod.time, "monotonic", lambda: clock[0])

    obs0 = await tool.execute(
        "c-sl-obs",
        {"op": "observe", "app_id": APP_A, "window_id": "w1", "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert obs0.is_error is False and obs0.details is not None
    obs_id = obs0.details["observation_id"]
    press = {"kind": "ax_action", "observation_id": obs_id, "ref": "e2", "ax_op": "press"}

    # 1) Auto-acquire desktop direct input lease (120s TTL -> expires_at_mono = 1120.0).
    res1 = await tool.execute(
        "c-sl-act1",
        {
            "op": "act",
            "app_id": APP_A,
            "window_id": "w1",
            "cursor_scope": "desktop",
            "action": press,
        },
        None,
        None,
        ctx,
    )
    assert res1.is_error is False, res1.text
    assert controller.direct_lease is not None
    lease1_id = controller.direct_lease.lease_id
    assert controller.direct_lease.ttl_s == 120
    assert controller.direct_lease.expires_at_mono == pytest.approx(1120.0)

    # 2) Short burst (+30s, 90s remaining > 40s threshold) -> ZERO lease_renew RPCs!
    clock[0] = 1030.0
    before = len(host.requests)
    res2 = await tool.execute(
        "c-sl-act2",
        {"op": "act", "app_id": APP_A, "window_id": "w1", "action": press},
        None,
        None,
        ctx,
    )
    assert res2.is_error is False, res2.text
    assert [r["path"] for r in host.requests[before:]] == ["/act"]
    assert controller.direct_lease.expires_at_mono == pytest.approx(1120.0)

    # 3) Advance past 2/3 TTL (+81s -> 39s remaining <= min(45, 120/3)=40s) -> triggers lease_renew!
    clock[0] = 1081.0
    before = len(host.requests)
    res3 = await tool.execute(
        "c-sl-act3",
        {"op": "act", "app_id": APP_A, "window_id": "w1", "action": press},
        None,
        None,
        ctx,
    )
    assert res3.is_error is False, res3.text
    delta = host.requests[before:]
    assert [r["path"] for r in delta] == ["/lease", "/act"]
    assert delta[0]["envelope"]["lease_id"] == lease1_id
    assert delta[0]["envelope"]["params"] == {"operation": "renew", "ttl_s": 120}
    assert delta[1]["envelope"]["lease_id"] == lease1_id
    assert controller.direct_lease is not None
    assert controller.direct_lease.lease_id == lease1_id
    assert controller.direct_lease.ttl_s == 120
    assert controller.direct_lease.expires_at_mono == pytest.approx(1081.0 + 120.0)

    # 4) Subsequent immediate call (+10s, 110s remaining) does NOT re-renew.
    clock[0] = 1091.0
    before = len(host.requests)
    res4 = await tool.execute(
        "c-sl-act4",
        {"op": "act", "app_id": APP_A, "window_id": "w1", "action": press},
        None,
        None,
        ctx,
    )
    assert res4.is_error is False, res4.text
    assert [r["path"] for r in host.requests[before:]] == ["/act"]

    # 5) Lease crossed TTL on host right before renew -> cleanly falls through to fresh acquire
    #    with ZERO wasted /act round-trip, preserving cursor_scope="desktop"!
    clock[0] = 1170.0  # 31s remaining <= 40s
    host.expire_active_lease(code="lease_expired")
    before = len(host.requests)
    res5 = await tool.execute(
        "c-sl-act5",
        {"op": "act", "app_id": APP_A, "window_id": "w1", "action": press},
        None,
        None,
        ctx,
    )
    assert res5.is_error is False, res5.text
    delta5 = host.requests[before:]
    assert [r["path"] for r in delta5] == ["/lease", "/lease", "/act"]
    assert delta5[0]["envelope"]["params"] == {"operation": "renew", "ttl_s": 120}
    assert delta5[1]["envelope"]["params"]["operation"] == "acquire"
    assert controller.direct_lease is not None
    assert controller.direct_lease.lease_id != lease1_id
    assert controller.direct_lease.cursor_scope == "desktop"
    assert delta5[2]["envelope"]["lease_id"] == controller.direct_lease.lease_id

    # 6) App-scoped direct input lease also gets sliding TTL renewal!
    await tool.execute("c-sl-rel", {"op": "lease_release"}, None, None, ctx)
    clock[0] = 2000.0
    res_app1 = await tool.execute(
        "c-sl-app1",
        {"op": "act", "app_id": APP_A, "window_id": "w1", "action": press, "cursor_scope": "app"},
        None,
        None,
        ctx,
    )
    assert res_app1.is_error is False and controller.direct_lease is not None
    assert controller.direct_lease.cursor_scope == "app"
    app_lease_id = controller.direct_lease.lease_id
    clock[0] = 2085.0  # 35s remaining <= 40s
    before = len(host.requests)
    res_app2 = await tool.execute(
        "c-sl-app2",
        {"op": "act", "app_id": APP_A, "window_id": "w1", "action": press, "cursor_scope": "app"},
        None,
        None,
        ctx,
    )
    assert res_app2.is_error is False, res_app2.text
    delta_app = host.requests[before:]
    assert [r["path"] for r in delta_app] == ["/lease", "/act"]
    assert delta_app[0]["envelope"]["params"] == {"operation": "renew", "ttl_s": 120}
    assert delta_app[0]["envelope"]["lease_id"] == app_lease_id

    # 7) Non-expiry error on lease_renew (e.g. user_interrupted) propagates and marks interrupted!
    from local_operator.computer_use.backend import ComputerHostError

    async def fail_renew_interrupted(**_kwargs: Any) -> Any:
        raise ComputerHostError("user_interrupted", "human moved cursor", http_status=409)

    monkeypatch.setattr(controller.client, "lease_renew", fail_renew_interrupted)
    clock[0] = 2170.0
    res_int = await tool.execute(
        "c-sl-int",
        {"op": "act", "app_id": APP_A, "window_id": "w1", "action": press},
        None,
        None,
        ctx,
    )
    assert res_int.is_error is True
    assert res_int.details is not None and res_int.details["code"] == "user_interrupted"
    assert controller.direct_interrupted is True
    assert controller.direct_lease is None


@pytest.mark.asyncio
async def test_lease_acquire_resolves_app_id_from_window_id_with_full_policy_checks(env) -> None:
    """Fix 4: lease_acquire(window_id=...) resolves app_id cleanly and enforces full policy."""
    host, controller, tool, ctx = env
    host.custom_apps_list = [
        {
            "app_id": "com.valvesoftware.steam.helper",
            "name": "Steam Helper",
            "pid": 777,
            "active": True,
            "frontmost": True,
            "windows": [
                {
                    "window_id": "121",
                    "app_id": "com.valvesoftware.steam.helper",
                    "title": "Steam",
                    "bounds": {"x": 100, "y": 100, "width": 1200, "height": 800},
                    "focused": True,
                    "onscreen": True,
                }
            ],
        },
        {
            "app_id": "com.1password.1password",
            "name": "1Password",
            "pid": 888,
            "active": False,
            "windows": [
                {
                    "window_id": "w-1p",
                    "app_id": "com.1password.1password",
                    "title": "1Password Vault",
                    "bounds": {"x": 0, "y": 0, "width": 800, "height": 600},
                    "onscreen": True,
                }
            ],
        },
        {
            "app_id": APP_A,
            "name": "Alpha",
            "pid": 999,
            "active": False,
            "windows": [
                {
                    "window_id": "w-dup",
                    "app_id": APP_A,
                    "title": "Alpha",
                    "onscreen": True,
                },
                {
                    "window_id": "w-keychain",
                    "app_id": APP_A,
                    "title": "Keychain Access wants to sign",
                    "onscreen": True,
                },
            ],
        },
        {
            "app_id": APP_B,
            "name": "Beta",
            "pid": 1000,
            "active": False,
            "windows": [
                {
                    "window_id": "w-dup",
                    "app_id": APP_B,
                    "title": "Beta",
                    "onscreen": True,
                }
            ],
        },
    ]

    # 1) Allowed window_id without app_id resolves app_id cleanly and acquires lease.
    res_ok = await tool.execute(
        "c-la-win-ok",
        {"op": "lease_acquire", "window_id": "121", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert res_ok.is_error is False, res_ok.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.target == Target(
        app_id="com.valvesoftware.steam.helper", window_id="121"
    )
    await tool.execute("c-la-win-rel", {"op": "lease_release"}, None, None, ctx)

    # 2) Hard-denied app window_id refuses with hard_denied_surface and zero /lease RPCs!
    before_leases = [r for r in host.requests if r["path"] == "/lease"]
    res_1p = await tool.execute(
        "c-la-win-1p",
        {"op": "lease_acquire", "window_id": "w-1p"},
        None,
        None,
        ctx,
    )
    assert res_1p.is_error is True and res_1p.details is not None
    assert res_1p.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value
    assert len([r for r in host.requests if r["path"] == "/lease"]) == len(before_leases)

    # 3) Sensitive window title refuses with hard_denied_surface and zero /lease RPCs!
    res_kc = await tool.execute(
        "c-la-win-kc",
        {"op": "lease_acquire", "window_id": "w-keychain"},
        None,
        None,
        ctx,
    )
    assert res_kc.is_error is True and res_kc.details is not None
    assert res_kc.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value
    assert len([r for r in host.requests if r["path"] == "/lease"]) == len(before_leases)

    # 4) Narrowed app_ids refuses out-of-scope resolved app_id with policy_denied!
    res_out = await tool.execute(
        "c-la-win-out",
        {"op": "lease_acquire", "window_id": "121", "app_ids": [APP_A]},
        None,
        None,
        ctx,
    )
    assert res_out.is_error is True and res_out.details is not None
    assert res_out.details["code"] == ErrorCode.POLICY_DENIED.value

    # 5) Unknown window_id -> window_not_found; ambiguous window_id -> invalid_request.
    res_miss = await tool.execute(
        "c-la-win-miss",
        {"op": "lease_acquire", "window_id": "no-such-win"},
        None,
        None,
        ctx,
    )
    assert res_miss.is_error is True and res_miss.details is not None
    assert res_miss.details["code"] == ErrorCode.WINDOW_NOT_FOUND.value

    res_amb = await tool.execute(
        "c-la-win-amb",
        {"op": "lease_acquire", "window_id": "w-dup"},
        None,
        None,
        ctx,
    )
    assert res_amb.is_error is True and res_amb.details is not None
    assert res_amb.details["code"] == ErrorCode.INVALID_REQUEST.value


@pytest.mark.asyncio
async def test_observe_scope_display_without_app_id_and_un_narrowed_desktop_worker(env) -> None:
    """Fix 4: observe(scope='display') without app_id captures full display and fails closed."""
    host, controller, tool, ctx = env

    # 1) Direct desktop-scope call with scope='display' (omitting mode and app_id) succeeds!
    res_direct = await tool.execute(
        "c-obs-scope-disp",
        {"op": "observe", "scope": "display", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert res_direct.is_error is False, res_direct.text
    assert "(display=primary mode=screenshot)" in res_direct.text
    assert any(getattr(b, "type", None) == "image" for b in res_direct.content)

    # 2) Un-narrowed cursor_scope='desktop' worker holding a pre-acquired desktop lease
    #    can call observe(scope='display') cleanly (lease_id omitted on wire).
    from local_operator.computer_use.worker import ComputerLease

    worker_open = ComputerUseWorkerRecord(
        worker_id="wrk-disp-open",
        session_id=controller.session_id,
        goal="Desktop display observe",
        trajectory=TrajectoryStore(
            host.config_root / "traj", "wrk-disp-open", controller.session_id
        ),
        target=None,
        app_ids=None,
        required_mode="input",
        cursor_scope="desktop",
        state="running",
    )
    worker_open.lease = ComputerLease(
        lease_id="lease-pre-1",
        mode="input",
        target=Target(app_id=APP_A, window_id=None),
        cursor_scope="desktop",
        turn_id=None,
        preacquired=True,
    )
    worker_open_tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_open,
        controller_override=controller,
    )
    assert worker_open_tool is not None
    res_wrk_open = await worker_open_tool.execute(
        "c-wrk-scope-disp",
        {"op": "observe", "scope": "display"},
        None,
        None,
        ctx,
    )
    assert res_wrk_open.is_error is False, res_wrk_open.text
    obs_req = [r for r in host.requests if r["path"] == "/observe"][-1]
    assert obs_req["envelope"]["lease_id"] is None
    assert obs_req["envelope"]["params"]["mode"] == "screenshot"

    # 3) Narrowed worker STILL refuses scope='display' with policy_denied (0 RPCs).
    worker_narrow = ComputerUseWorkerRecord(
        worker_id="wrk-disp-narrow",
        session_id=controller.session_id,
        goal="Narrowed worker display guard",
        trajectory=TrajectoryStore(
            host.config_root / "traj", "wrk-disp-narrow", controller.session_id
        ),
        target=None,
        app_ids=(APP_A.lower(), APP_B.lower()),
        required_mode="input",
        cursor_scope="desktop",
        state="running",
    )
    worker_narrow_tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_narrow,
        controller_override=controller,
    )
    assert worker_narrow_tool is not None
    before = len(host.requests)
    res_wrk_narrow = await worker_narrow_tool.execute(
        "c-wrk-scope-narrow",
        {"op": "observe", "scope": "display"},
        None,
        None,
        ctx,
    )
    assert res_wrk_narrow.is_error is True and res_wrk_narrow.details is not None
    assert res_wrk_narrow.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before

    # 4) Returned hard-denied target on scope='display' still fails closed!
    host.next_observe_overrides.append({"target": {"app_id": "com.1password.1password"}})
    res_denied = await worker_open_tool.execute(
        "c-wrk-scope-1p",
        {"op": "observe", "scope": "display"},
        None,
        None,
        ctx,
    )
    assert res_denied.is_error is True and res_denied.details is not None
    assert res_denied.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value


@pytest.mark.asyncio
async def test_pinned_desktop_worker_cannot_escape_target_via_lease_acquire(env) -> None:
    """Wave 1 MAJOR #1: target-pinned desktop workers cannot escape window/app via lease_acquire."""
    from local_operator.computer_use.worker import ComputerLease

    host, controller, _tool, ctx = env

    # 1) Pinned desktop worker with a t=0 pre-acquired lease on (APP_A, w1):
    #    MUST NOT switch to (APP_A, w2) or APP_B via lease_acquire!
    pinned = ComputerUseWorkerRecord(
        worker_id="wrk-pinned-desk",
        session_id=controller.session_id,
        goal="Pinned desktop worker",
        trajectory=TrajectoryStore(
            host.config_root / "traj", "wrk-pinned-desk", controller.session_id
        ),
        target=Target(app_id=APP_A, window_id="w1"),
        app_ids=(APP_A.lower(), APP_B.lower()),
        required_mode="input",
        cursor_scope="desktop",
        state="running",
    )
    pre_lease = ComputerLease(
        lease_id="lease-pinned-pre-1",
        mode="input",
        target=Target(app_id=APP_A, window_id="w1"),
        cursor_scope="desktop",
        turn_id=None,
        preacquired=True,
    )
    pinned.lease = pre_lease
    pinned_tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=pinned,
        controller_override=controller,
    )
    assert pinned_tool is not None

    before = len(host.requests)
    res_w2 = await pinned_tool.execute(
        "c-pin-la-w2",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w2", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert res_w2.is_error is True and res_w2.details is not None
    assert res_w2.details["code"] in (ErrorCode.DESKTOP_BUSY.value, ErrorCode.POLICY_DENIED.value)
    assert pinned.lease is pre_lease

    res_b = await pinned_tool.execute(
        "c-pin-la-b",
        {"op": "lease_acquire", "app_id": APP_B, "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert res_b.is_error is True and res_b.details is not None
    assert res_b.details["code"] in (ErrorCode.DESKTOP_BUSY.value, ErrorCode.POLICY_DENIED.value)
    assert pinned.lease is pre_lease
    assert len(host.requests) == before

    # Even with lease cleared (post-release), pinned window_id="w1" still blocks w2!
    pinned.lease = None
    res_w2_no_lease = await pinned_tool.execute(
        "c-pin-la-w2-nolease",
        {"op": "lease_acquire", "app_id": APP_A, "window_id": "w2", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert res_w2_no_lease.is_error is True and res_w2_no_lease.details is not None
    assert res_w2_no_lease.details["code"] == ErrorCode.POLICY_DENIED.value
    assert len(host.requests) == before

    # 2) Contrast: an UNPINNED desktop worker (target=None) with a pre-acquired lease
    #    on APP_A CAN switch cleanly to allowed APP_B via lease_acquire.
    unpinned = ComputerUseWorkerRecord(
        worker_id="wrk-unpinned-desk",
        session_id=controller.session_id,
        goal="Unpinned desktop worker",
        trajectory=TrajectoryStore(
            host.config_root / "traj", "wrk-unpinned-desk", controller.session_id
        ),
        target=None,
        app_ids=(APP_A.lower(), APP_B.lower()),
        required_mode="input",
        cursor_scope="desktop",
        state="running",
    )
    unpinned.lease = ComputerLease(
        lease_id="lease-unpinned-pre-1",
        mode="input",
        target=Target(app_id=APP_A, window_id=None),
        cursor_scope="desktop",
        turn_id=None,
        preacquired=True,
    )
    unpinned_tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=unpinned,
        controller_override=controller,
    )
    assert unpinned_tool is not None
    res_switch = await unpinned_tool.execute(
        "c-unpin-la-b",
        {"op": "lease_acquire", "app_id": APP_B, "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert res_switch.is_error is False, res_switch.text
    assert unpinned.lease is not None
    assert unpinned.lease.target.app_id == APP_B


@pytest.mark.asyncio
async def test_observe_mode_ocr_scope_display_requires_display_id_and_real_client_validation(
    env,
) -> None:
    """Wave 1 MAJOR #4: observe(mode='ocr', scope='display') without display_id returns
    structured invalid_request (never raw Pydantic ValidationError in ObserveParams)."""
    host, _controller, tool, ctx = env
    before = len(host.requests)

    # 1) mode="ocr" + scope="display" WITHOUT display_id -> structured invalid_request, 0 RPCs!
    res_no_disp = await tool.execute(
        "c-ocr-scope-no-disp",
        {"op": "observe", "mode": "ocr", "scope": "display", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert res_no_disp.is_error is True and res_no_disp.details is not None
    assert res_no_disp.details["code"] == ErrorCode.INVALID_REQUEST.value
    assert len(host.requests) == before

    # 2) mode="ocr" + scope="display" WITH display_id="primary" -> succeeds via real client!
    res_with_disp = await tool.execute(
        "c-ocr-scope-with-disp",
        {
            "op": "observe",
            "mode": "ocr",
            "scope": "display",
            "display_id": "primary",
            "cursor_scope": "desktop",
        },
        None,
        None,
        ctx,
    )
    assert res_with_disp.is_error is False, res_with_disp.text

    # 3) scope="display" (mode omitted -> screenshot) -> succeeds cleanly via real client!
    res_disp_shot = await tool.execute(
        "c-shot-scope-disp",
        {"op": "observe", "scope": "display", "cursor_scope": "desktop"},
        None,
        None,
        ctx,
    )
    assert res_disp_shot.is_error is False, res_disp_shot.text


def test_extract_missing_permissions_for_scope_display_observe() -> None:
    """Wave 1 MINOR #5: observe(scope='display') maps to screen_recording permission handoff."""
    from local_operator.computer_use.tool import (
        ComputerParams,
        _extract_missing_permissions,
    )

    assert _extract_missing_permissions({}, ComputerParams(op="observe", scope="display")) == [
        "screen_recording"
    ]
    assert _extract_missing_permissions(
        {}, ComputerParams(op="observe", app_id="com.apple.Notes")
    ) == ["accessibility"]
