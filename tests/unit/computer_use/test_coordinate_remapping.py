"""Regression tests for host-space pointer coordinate remapping after image downscaling.

Covers the live bug from session ``67d8e56bb8eb`` where Core downscaled a
companion screenshot (e.g. ``1280x827`` -> ``1024x662``) and updated Python's
``synced_geometry.model_visible``, but forwarded model-space pointer actions
unscaled to the companion (which still projected against ``1280x827``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio

from local_operator.computer_use.protocol import (
    AxAction,
    ClickAction,
    CoordinateSpace,
    DoubleClickAction,
    DragAction,
    FrameGeometry,
    HoverAction,
    KeyAction,
    MouseDownAction,
    MouseUpAction,
    PasteTextAction,
    Point,
    ScrollAction,
    TripleClickAction,
    TypeAction,
    WaitAction,
    WaitUntilAction,
    map_model_visible_axis,
    remap_action_for_host_space,
)
from local_operator.computer_use.system1 import System1VisualAdapter
from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.worker import ComputerUseWorkerController
from local_operator.harness.types import ToolContext
from tests.computer_use.conftest import MockComputerHostServer, make_tiny_png_b64

APP_ID = "com.example.ElectronApp"


def _frame_geometry_dict(
    *,
    mv_w: int,
    mv_h: int,
    nat_w: int,
    nat_h: int,
) -> dict[str, Any]:
    return {
        "native": {"width": nat_w, "height": nat_h, "origin": "top_left", "unit": "pixel"},
        "model_visible": {"width": mv_w, "height": mv_h, "origin": "top_left", "unit": "pixel"},
    }


def _make_frame_dict(
    *,
    frame_id: str,
    mv_w: int,
    mv_h: int,
    nat_w: int,
    nat_h: int,
    color: tuple[int, int, int] = (32, 96, 180),
    data_b64: str | None = None,
) -> dict[str, Any]:
    return {
        "frame_id": frame_id,
        "mime_type": "image/png",
        "data_b64": (
            data_b64 if data_b64 is not None else make_tiny_png_b64(mv_w, mv_h, color=color)
        ),
        "geometry": _frame_geometry_dict(mv_w=mv_w, mv_h=mv_h, nat_w=nat_w, nat_h=nat_h),
    }


@pytest.fixture()
def isolated_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "config"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for var in (
        "RADIENT_API_KEY",
        "TYPESAFE_API_KEY",
        "JEV_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENROUTER_API_KEY_DEV",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    return root


@pytest_asyncio.fixture()
async def host_and_tool(
    isolated_root: Path, tmp_path: Path
) -> AsyncIterator[tuple[MockComputerHostServer, ComputerUseWorkerController, Any, ToolContext]]:
    host = MockComputerHostServer(isolated_root)
    controller = ComputerUseWorkerController(
        session_id="coord-remap",
        config_dir=isolated_root,
        session_dir=tmp_path / "sess",
    )
    ctx = ToolContext(session_id="coord-remap", memory_config_dir=str(isolated_root))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    try:
        yield host, controller, tool, ctx
    finally:
        await controller.dispose()
        host.close()


# ---------------------------------------------------------------------------
# 1. Pure helper unit tests: remap_action_for_host_space
# ---------------------------------------------------------------------------


def test_remap_action_identity_is_exact_noop() -> None:
    click = ClickAction(observation_id="obs-1", frame_id="f-1", x=405, y=427)
    drag = DragAction(
        observation_id="obs-1",
        frame_id="f-1",
        start_x=10,
        start_y=20,
        end_x=400,
        end_y=300,
        waypoints=[Point(x=150, y=120), Point(x=280, y=210)],
    )
    assert (
        remap_action_for_host_space(click, model_size=(1024, 662), host_size=(1024, 662)) is click
    )
    assert remap_action_for_host_space(drag, model_size=(1024, 662), host_size=(1024, 662)) is drag


def test_remap_action_covers_all_pointer_and_non_pointer_kinds() -> None:
    model_size = (1024, 662)
    host_size = (1280, 827)

    # Exact 67d8e56bb8eb point: (405, 427) -> (506, 533)
    expected_xy = (
        map_model_visible_axis(405, 1024, 1280, axis="x"),
        map_model_visible_axis(427, 662, 827, axis="y"),
    )
    assert expected_xy == (506, 533)

    pointer_xy_actions = [
        ClickAction(
            observation_id="obs-1",
            frame_id="f-1",
            x=405,
            y=427,
            button="right",
            modifiers=("meta",),
        ),
        DoubleClickAction(
            observation_id="obs-1",
            frame_id="f-1",
            x=405,
            y=427,
            modifiers=("shift",),
        ),
        TripleClickAction(
            observation_id="obs-1",
            frame_id="f-1",
            x=405,
            y=427,
            button="left",
            modifiers=["alt"],
        ),
        HoverAction(observation_id="obs-1", frame_id="f-1", x=405, y=427),
        MouseDownAction(
            observation_id="obs-1",
            frame_id="f-1",
            x=405,
            y=427,
            button="left",
            modifiers=["ctrl"],
        ),
        MouseUpAction(observation_id="obs-1", frame_id="f-1", x=405, y=427, button="left"),
        ScrollAction(
            observation_id="obs-1",
            frame_id="f-1",
            x=405,
            y=427,
            delta_x=-3,
            delta_y=5,
            modifiers=("shift",),
        ),
    ]
    for action in pointer_xy_actions:
        remapped = remap_action_for_host_space(action, model_size=model_size, host_size=host_size)
        assert type(remapped) is type(action)
        assert (remapped.x, remapped.y) == (506, 533)  # type: ignore[union-attr]
        if isinstance(remapped, ScrollAction):
            assert (remapped.delta_x, remapped.delta_y) == (-3, 5)

    # DragAction: start, end, AND every waypoint + endpoint clamping (0 and mv-1)
    drag = DragAction(
        observation_id="obs-1",
        frame_id="f-1",
        start_x=0,
        start_y=0,
        end_x=1023,
        end_y=661,
        waypoints=[Point(x=405, y=427), Point(x=512, y=331)],
        duration_ms=420,
        cancel=True,
    )
    remapped_drag = remap_action_for_host_space(drag, model_size=model_size, host_size=host_size)
    assert isinstance(remapped_drag, DragAction)
    assert (remapped_drag.start_x, remapped_drag.start_y) == (0, 0)
    assert (remapped_drag.end_x, remapped_drag.end_y) == (1279, 826)
    assert remapped_drag.waypoints == [
        Point(x=506, y=533),
        Point(
            x=map_model_visible_axis(512, 1024, 1280, axis="x"),
            y=map_model_visible_axis(331, 662, 827, axis="y"),
        ),
    ]
    assert remapped_drag.duration_ms == 420
    assert remapped_drag.cancel is True

    # Non-pointer actions pass through untouched (exact object identity)
    non_pointer_actions = [
        KeyAction(observation_id="obs-1", keys=("meta", "k")),
        TypeAction(observation_id="obs-1", text="hello"),
        PasteTextAction(
            observation_id="obs-1",
            text="pasted",
            keys=("meta", "v"),
            clipboard_policy="overwrite",
        ),
        WaitAction(observation_id="obs-1", duration_ms=100),
        WaitUntilAction(observation_id="obs-1", until="window_title", match="Done"),
        AxAction(observation_id="obs-1", ref="e1", ax_op="press"),
    ]
    for action in non_pointer_actions:
        assert (
            remap_action_for_host_space(action, model_size=model_size, host_size=host_size)
            is action
        )


# ---------------------------------------------------------------------------
# 2. Exact 67d8e56bb8eb repro: inline post-action 1280x827 screenshot -> act
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inline_post_screenshot_repro_67d8e56bb8eb_remaps_to_host_space(
    host_and_tool,
) -> None:
    """Host returns 1280x827 (native 3456x2234) inline screenshot -> Core shows 1024x662.

    Clicking (405, 427) in model-shown 1024x662 space must send (506, 533) to the
    host so native projection hits (1366, 1439) (within <=1px of true (1366, 1440),
    rather than the broken unscaled (1093, 1153)).
    """
    host, _controller, tool, ctx = host_and_tool

    # Initial AX observe so the first act has a valid observation_id.
    obs_ax = await tool.execute(
        "t-obs-ax",
        {"op": "observe", "app_id": APP_ID, "mode": "ax"},
        None,
        None,
        ctx,
    )
    assert not obs_ax.is_error and obs_ax.details is not None
    ax_obs_id = obs_ax.details["observation_id"]

    # Intercept the first /act to return an inline 1280x827 (native 3456x2234) screenshot.
    inline_frame = _make_frame_dict(
        frame_id="frame-inline-1280",
        mv_w=1280,
        mv_h=827,
        nat_w=3456,
        nat_h=2234,
    )
    orig_dispatch = host._dispatch
    injected = {"done": False}

    def _dispatch_inline(path: str, env: dict[str, Any]):
        if path == "/act" and not injected["done"]:
            injected["done"] = True
            req_id = str(env.get("request_id", "req"))
            return host._ok(
                req_id,
                {
                    "action_kind": "key",
                    "observation_id": ax_obs_id,
                    "ok": True,
                    "elapsed_ms": 4.0,
                    "settled": True,
                    "new_observation_id": "obs_52be_repro",
                    "frame_id": "frame-inline-1280",
                    "screenshot": inline_frame,
                },
            )
        return orig_dispatch(path, env)

    host._dispatch = _dispatch_inline  # type: ignore[method-assign]

    res1 = await tool.execute(
        "t-act-1",
        {
            "op": "act",
            "app_id": APP_ID,
            "return_screenshot": True,
            "action": {"kind": "key", "observation_id": ax_obs_id, "keys": ["tab"]},
        },
        None,
        None,
        ctx,
    )
    assert not res1.is_error and res1.details is not None
    assert "model_visible=1024x662" in res1.text
    assert res1.details["new_observation_id"] == "obs_52be_repro"
    assert res1.details["frame_id"] == "frame-inline-1280"

    # Model clicks (405, 427) in the 1024x662 image it was shown.
    before = len(host.requests)
    res2 = await tool.execute(
        "t-act-click",
        {
            "op": "act",
            "app_id": APP_ID,
            "action": {
                "kind": "click",
                "observation_id": "obs_52be_repro",
                "frame_id": "frame-inline-1280",
                "x": 405,
                "y": 427,
            },
        },
        None,
        None,
        ctx,
    )
    assert not res2.is_error, res2.text
    act_reqs = [r for r in host.requests[before:] if r["path"] == "/act"]
    assert len(act_reqs) == 1
    sent_action = act_reqs[0]["envelope"]["params"]["action"]
    assert (sent_action["x"], sent_action["y"]) == (506, 533)

    # Verify host-side projection onto 3456x2234 native screen lands within <=1px of (1366, 1440).
    host_geo = FrameGeometry(
        native=CoordinateSpace(width=3456, height=2234),
        model_visible=CoordinateSpace(width=1280, height=827),
    )
    native_x, native_y = host_geo.map_point(sent_action["x"], sent_action["y"])
    assert abs(native_x - 1366) <= 1
    assert abs(native_y - 1440) <= 1


# ---------------------------------------------------------------------------
# 3. All pointer kinds through BOTH _op_act and _op_batch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_all_pointer_kinds_remap_in_both_act_and_batch(host_and_tool) -> None:
    host, _controller, tool, ctx = host_and_tool

    host.next_observe_overrides.append(
        {
            "observation_id": "obs-all-kinds",
            "frame": _make_frame_dict(
                frame_id="f-all-kinds",
                mv_w=1280,
                mv_h=827,
                nat_w=3456,
                nat_h=2234,
            ),
        }
    )
    obs = await tool.execute(
        "t-obs",
        {"op": "observe", "app_id": APP_ID, "mode": "window_screenshot"},
        None,
        None,
        ctx,
    )
    assert not obs.is_error and "model_visible=1024x662" in obs.text

    pointer_cases: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (
            {
                "kind": "click",
                "observation_id": "obs-all-kinds",
                "frame_id": "f-all-kinds",
                "x": 405,
                "y": 427,
            },
            {"x": 506, "y": 533},
        ),
        (
            {
                "kind": "double_click",
                "observation_id": "obs-all-kinds",
                "frame_id": "f-all-kinds",
                "x": 405,
                "y": 427,
            },
            {"x": 506, "y": 533},
        ),
        (
            {
                "kind": "triple_click",
                "observation_id": "obs-all-kinds",
                "frame_id": "f-all-kinds",
                "x": 405,
                "y": 427,
            },
            {"x": 506, "y": 533},
        ),
        (
            {
                "kind": "hover",
                "observation_id": "obs-all-kinds",
                "frame_id": "f-all-kinds",
                "x": 405,
                "y": 427,
            },
            {"x": 506, "y": 533},
        ),
        (
            {
                "kind": "mouse_down",
                "observation_id": "obs-all-kinds",
                "frame_id": "f-all-kinds",
                "x": 405,
                "y": 427,
            },
            {"x": 506, "y": 533},
        ),
        (
            {
                "kind": "mouse_up",
                "observation_id": "obs-all-kinds",
                "frame_id": "f-all-kinds",
                "x": 405,
                "y": 427,
            },
            {"x": 506, "y": 533},
        ),
        (
            {
                "kind": "scroll",
                "observation_id": "obs-all-kinds",
                "frame_id": "f-all-kinds",
                "x": 405,
                "y": 427,
                "delta_x": 0,
                "delta_y": -4,
            },
            {"x": 506, "y": 533, "delta_y": -4},
        ),
        (
            {
                "kind": "drag",
                "observation_id": "obs-all-kinds",
                "frame_id": "f-all-kinds",
                "start_x": 100,
                "start_y": 200,
                "end_x": 1023,
                "end_y": 661,
                "waypoints": [{"x": 405, "y": 427}, {"x": 512, "y": 331}],
            },
            {
                "start_x": (100 * 1280) // 1024,
                "start_y": (200 * 827) // 662,
                "end_x": 1279,
                "end_y": 826,
                "waypoints": [
                    {"x": 506, "y": 533},
                    {"x": (512 * 1280) // 1024, "y": (331 * 827) // 662},
                ],
            },
        ),
    ]

    # A. Exercise every pointer kind individually via op="act"
    for idx, (action_dict, expected_fields) in enumerate(pointer_cases):
        before = len(host.requests)
        res = await tool.execute(
            f"t-act-{idx}",
            {"op": "act", "app_id": APP_ID, "action": action_dict},
            None,
            None,
            ctx,
        )
        assert not res.is_error, f"{action_dict['kind']} failed: {res.text}"
        sent = [r for r in host.requests[before:] if r["path"] == "/act"][-1]["envelope"]["params"][
            "action"
        ]
        for key, expected_val in expected_fields.items():
            assert sent[key] == expected_val, (
                f"act kind={action_dict['kind']} field={key}: got {sent[key]!r}, "
                f"expected {expected_val!r}"
            )

    # B. Exercise ALL pointer kinds + non-pointer actions together via op="batch"
    batch_actions = [
        *[a for a, _ in pointer_cases],
        {"kind": "type", "observation_id": "obs-all-kinds", "text": "ok"},
        {"kind": "wait", "observation_id": "obs-all-kinds", "duration_ms": 10},
    ]
    before = len(host.requests)
    batch_res = await tool.execute(
        "t-batch-all",
        {"op": "batch", "app_id": APP_ID, "actions": batch_actions},
        None,
        None,
        ctx,
    )
    assert not batch_res.is_error, batch_res.text
    sent_batch = [r for r in host.requests[before:] if r["path"] == "/batch"][-1]["envelope"][
        "params"
    ]["actions"]
    assert len(sent_batch) == len(batch_actions)
    for idx, (_, expected_fields) in enumerate(pointer_cases):
        for key, expected_val in expected_fields.items():
            assert sent_batch[idx][key] == expected_val, (
                f"batch[{idx}] kind={sent_batch[idx]['kind']} field={key}: "
                f"got {sent_batch[idx][key]!r}, expected {expected_val!r}"
            )
    assert sent_batch[-2]["kind"] == "type" and sent_batch[-2]["text"] == "ok"
    assert sent_batch[-1]["kind"] == "wait" and sent_batch[-1]["duration_ms"] == 10


# ---------------------------------------------------------------------------
# 4. Unchanged-frame dedup aliasing (both companion_unchanged and digest match)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unchanged_frame_aliasing_preserves_host_model_visible(host_and_tool) -> None:
    host, _controller, tool, ctx = host_and_tool

    # Step 1: Observe 1280x827 frame -> Core downscales to 1024x662.
    same_png_b64 = make_tiny_png_b64(1280, 827, color=(40, 80, 120))
    host.next_observe_overrides.append(
        {
            "observation_id": "obs-orig",
            "frame": _make_frame_dict(
                frame_id="frame-orig",
                mv_w=1280,
                mv_h=827,
                nat_w=3456,
                nat_h=2234,
                data_b64=same_png_b64,
            ),
        }
    )
    obs = await tool.execute(
        "t-obs-orig",
        {"op": "observe", "app_id": APP_ID, "mode": "window_screenshot"},
        None,
        None,
        ctx,
    )
    assert not obs.is_error and "model_visible=1024x662" in obs.text

    # Step 2A: Companion returns screenshot_unchanged=True with NEW observation_id & frame_id
    # and NO screenshot bytes (fast aliasing path in _resolve_post_screenshot).
    orig_dispatch = host._dispatch
    step = {"mode": "alias_no_bytes"}

    def _dispatch_unchanged(path: str, env: dict[str, Any]):
        if path == "/act" and step["mode"] == "alias_no_bytes":
            step["mode"] = "passthrough"
            req_id = str(env.get("request_id", "req"))
            return host._ok(
                req_id,
                {
                    "action_kind": "wait",
                    "observation_id": "obs-orig",
                    "ok": True,
                    "elapsed_ms": 2.0,
                    "settled": True,
                    "new_observation_id": "obs-aliased-1",
                    "frame_id": "frame-aliased-1",
                    "screenshot_unchanged": True,
                },
            )
        if path == "/act" and step["mode"] == "digest_match_with_bytes":
            step["mode"] = "passthrough"
            req_id = str(env.get("request_id", "req"))
            return host._ok(
                req_id,
                {
                    "action_kind": "wait",
                    "observation_id": "obs-aliased-1",
                    "ok": True,
                    "elapsed_ms": 2.0,
                    "settled": True,
                    "new_observation_id": "obs-digest-2",
                    "frame_id": "frame-digest-2",
                    "screenshot": _make_frame_dict(
                        frame_id="frame-digest-2",
                        mv_w=1280,
                        mv_h=827,
                        nat_w=3456,
                        nat_h=2234,
                        data_b64=same_png_b64,
                    ),
                },
            )
        return orig_dispatch(path, env)

    host._dispatch = _dispatch_unchanged  # type: ignore[method-assign]

    act_alias = await tool.execute(
        "t-act-alias",
        {
            "op": "act",
            "app_id": APP_ID,
            "return_screenshot": True,
            "action": {"kind": "wait", "observation_id": "obs-orig", "duration_ms": 10},
        },
        None,
        None,
        ctx,
    )
    assert not act_alias.is_error
    assert act_alias.details is not None
    assert act_alias.details.get("screenshot_unchanged") is True
    assert act_alias.details["new_observation_id"] == "obs-aliased-1"
    assert act_alias.details["frame_id"] == "frame-aliased-1"

    # Clicking (405, 427) against the aliased observation MUST still remap to (506, 533)!
    before = len(host.requests)
    click_aliased = await tool.execute(
        "t-click-aliased",
        {
            "op": "act",
            "app_id": APP_ID,
            "action": {
                "kind": "click",
                "observation_id": "obs-aliased-1",
                "frame_id": "frame-aliased-1",
                "x": 405,
                "y": 427,
            },
        },
        None,
        None,
        ctx,
    )
    assert not click_aliased.is_error, click_aliased.text
    sent1 = [r for r in host.requests[before:] if r["path"] == "/act"][-1]["envelope"]["params"][
        "action"
    ]
    assert (sent1["x"], sent1["y"]) == (506, 533)

    # Step 2B: Companion sends identical 1280x827 bytes -> client-side SHA-256 digest match.
    step["mode"] = "digest_match_with_bytes"
    act_digest = await tool.execute(
        "t-act-digest",
        {
            "op": "act",
            "app_id": APP_ID,
            "return_screenshot": True,
            "action": {"kind": "wait", "observation_id": "obs-aliased-1", "duration_ms": 10},
        },
        None,
        None,
        ctx,
    )
    assert not act_digest.is_error
    assert act_digest.details is not None
    assert act_digest.details.get("screenshot_unchanged") is True
    assert act_digest.details["new_observation_id"] == "obs-digest-2"

    # Clicking (405, 427) against the digest-matched observation MUST also remap to (506, 533)!
    before = len(host.requests)
    click_digest = await tool.execute(
        "t-click-digest",
        {
            "op": "act",
            "app_id": APP_ID,
            "action": {
                "kind": "click",
                "observation_id": "obs-digest-2",
                "frame_id": "frame-digest-2",
                "x": 405,
                "y": 427,
            },
        },
        None,
        None,
        ctx,
    )
    assert not click_digest.is_error, click_digest.text
    sent2 = [r for r in host.requests[before:] if r["path"] == "/act"][-1]["envelope"]["params"][
        "action"
    ]
    assert (sent2["x"], sent2["y"]) == (506, 533)


# ---------------------------------------------------------------------------
# 5. observe(max_edge=1400) caps to 1024 + host ignoring max_edge still remaps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_observe_caps_max_edge_and_remaps_if_host_ignores_cap(host_and_tool) -> None:
    host, _controller, tool, ctx = host_and_tool

    # Host ignores max_edge=1024 and returns a 1400x905 (native 2800x1810) frame anyway!
    host.next_observe_overrides.append(
        {
            "observation_id": "obs-1400",
            "frame": _make_frame_dict(
                frame_id="f-1400",
                mv_w=1400,
                mv_h=905,
                nat_w=2800,
                nat_h=1810,
            ),
        }
    )
    before = len(host.requests)
    obs = await tool.execute(
        "t-obs-1400",
        {
            "op": "observe",
            "app_id": APP_ID,
            "mode": "window_screenshot",
            "max_edge": 1400,
        },
        None,
        None,
        ctx,
    )
    assert not obs.is_error, obs.text
    obs_reqs = [r for r in host.requests[before:] if r["path"] == "/observe"]
    assert len(obs_reqs) == 1
    assert obs_reqs[0]["envelope"]["params"]["max_edge"] == 1024
    assert "model_visible=1024x662" in obs.text

    # Smaller caller max_edge (< 1024) is preserved rather than raised.
    host.next_observe_overrides.append(
        {
            "observation_id": "obs-800",
            "frame": _make_frame_dict(
                frame_id="f-800",
                mv_w=800,
                mv_h=500,
                nat_w=1600,
                nat_h=1000,
            ),
        }
    )
    before_small = len(host.requests)
    obs_small = await tool.execute(
        "t-obs-800",
        {
            "op": "observe",
            "app_id": APP_ID,
            "mode": "window_screenshot",
            "max_edge": 800,
        },
        None,
        None,
        ctx,
    )
    assert not obs_small.is_error
    obs_small_reqs = [r for r in host.requests[before_small:] if r["path"] == "/observe"]
    assert obs_small_reqs[0]["envelope"]["params"]["max_edge"] == 800

    # Display-level mode="screenshot" ALSO caps max_edge=1400 -> 1024.
    host.next_observe_overrides.append(
        {
            "observation_id": "obs-disp-1400",
            "target": None,
            "mode": "screenshot",
            "frame": _make_frame_dict(
                frame_id="f-disp-1400",
                mv_w=1024,
                mv_h=640,
                nat_w=2048,
                nat_h=1280,
            ),
        }
    )
    before_disp = len(host.requests)
    obs_disp = await tool.execute(
        "t-obs-disp",
        {"op": "observe", "mode": "screenshot", "max_edge": 1400},
        None,
        None,
        ctx,
    )
    assert not obs_disp.is_error, obs_disp.text
    obs_disp_reqs = [r for r in host.requests[before_disp:] if r["path"] == "/observe"]
    assert obs_disp_reqs[0]["envelope"]["params"]["max_edge"] == 1024

    # Clicking (512, 331) on obs-1400 (center of 1024x662) remaps accurately to 1400x905 host space.
    before_click = len(host.requests)
    click_res = await tool.execute(
        "t-click-1400",
        {
            "op": "act",
            "app_id": APP_ID,
            "action": {
                "kind": "click",
                "observation_id": "obs-1400",
                "frame_id": "f-1400",
                "x": 512,
                "y": 331,
            },
        },
        None,
        None,
        ctx,
    )
    assert not click_res.is_error, click_res.text
    sent = [r for r in host.requests[before_click:] if r["path"] == "/act"][-1]["envelope"][
        "params"
    ]["action"]
    assert (sent["x"], sent["y"]) == (
        map_model_visible_axis(512, 1024, 1400, axis="x"),
        map_model_visible_axis(331, 662, 905, axis="y"),
    )
    assert (sent["x"], sent["y"]) == (700, 452)

    # Identity case: clicking (400, 250) on obs-800 (exact 800x500 match) is an exact no-op.
    before_id = len(host.requests)
    click_id = await tool.execute(
        "t-click-800",
        {
            "op": "act",
            "app_id": APP_ID,
            "action": {
                "kind": "click",
                "observation_id": "obs-800",
                "frame_id": "f-800",
                "x": 400,
                "y": 250,
            },
        },
        None,
        None,
        ctx,
    )
    assert not click_id.is_error, click_id.text
    sent_id = [r for r in host.requests[before_id:] if r["path"] == "/act"][-1]["envelope"][
        "params"
    ]["action"]
    assert (sent_id["x"], sent_id["y"]) == (400, 250)


# ---------------------------------------------------------------------------
# 6. Multi-frame stream_frames burst preserves per-(obs_id, frame_id) host size
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_frames_burst_remaps_each_frame_id_independently(host_and_tool) -> None:
    host, _controller, tool, ctx = host_and_tool

    frame_a = _make_frame_dict(frame_id="burst-f1", mv_w=1280, mv_h=827, nat_w=3456, nat_h=2234)
    frame_b = _make_frame_dict(
        frame_id="burst-f2",
        mv_w=1400,
        mv_h=905,
        nat_w=2800,
        nat_h=1810,
        color=(90, 40, 160),
    )
    host.next_observe_overrides.append(
        {
            "observation_id": "obs-burst",
            "mode": "stream_frames",
            "frame": frame_b,
            "frames": [
                {"seq": 1, "pts_ns": 1_000_000, "captured_at": 1797350001.0, "frame": frame_a},
                {"seq": 2, "pts_ns": 2_000_000, "captured_at": 1797350002.0, "frame": frame_b},
            ],
        }
    )
    obs = await tool.execute(
        "t-obs-burst",
        {"op": "observe", "app_id": APP_ID, "mode": "stream_frames"},
        None,
        None,
        ctx,
    )
    assert not obs.is_error, obs.text

    # Click on the FIRST burst frame (1280x827 -> 1024x662) even though frame_b was last in burst!
    before = len(host.requests)
    res_a = await tool.execute(
        "t-click-burst-a",
        {
            "op": "act",
            "app_id": APP_ID,
            "action": {
                "kind": "click",
                "observation_id": "obs-burst",
                "frame_id": "burst-f1",
                "x": 405,
                "y": 427,
            },
        },
        None,
        None,
        ctx,
    )
    assert not res_a.is_error, res_a.text
    sent_a = [r for r in host.requests[before:] if r["path"] == "/act"][-1]["envelope"]["params"][
        "action"
    ]
    assert (sent_a["x"], sent_a["y"]) == (506, 533)

    # Click on the SECOND burst frame (1400x905 -> 1024x662)
    before = len(host.requests)
    res_b = await tool.execute(
        "t-click-burst-b",
        {
            "op": "act",
            "app_id": APP_ID,
            "action": {
                "kind": "click",
                "observation_id": "obs-burst",
                "frame_id": "burst-f2",
                "x": 512,
                "y": 331,
            },
        },
        None,
        None,
        ctx,
    )
    assert not res_b.is_error, res_b.text
    sent_b = [r for r in host.requests[before:] if r["path"] == "/act"][-1]["envelope"]["params"][
        "action"
    ]
    assert (sent_b["x"], sent_b["y"]) == (700, 452)


# ---------------------------------------------------------------------------
# 7. OCR & VLM grounding stay in model-shown space and map ONCE (never double-scaled)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ocr_and_vlm_ground_roundtrip_maps_once_without_double_scaling(
    isolated_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RADIENT_API_KEY", "rad-test-ground-key")
    host = MockComputerHostServer(isolated_root)

    # Target button centered at (506, 533) in host's 1280x827 frame
    # -> normalized center (506/1280, 533/827) = (0.3953125, 0.644498186)
    # -> model-shown 1024x662 center = (405, 427)
    norm_left, norm_right = 456.0 / 1280.0, 556.0 / 1280.0
    norm_top, norm_bottom = 518.0 / 827.0, 548.0 / 827.0

    def _jev_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {
                    "present": {"noul": 0.95},
                    "where": {
                        "box": {
                            "left": norm_left,
                            "right": norm_right,
                            "top": norm_top,
                            "bottom": norm_bottom,
                        },
                        "confidence": 0.94,
                    },
                },
            },
        )

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_jev_handler)) as http_client:
            adapter = System1VisualAdapter(
                config_dir=isolated_root,
                client=http_client,
                session_id="ground-once",
            )
            controller = ComputerUseWorkerController(
                session_id="ground-once",
                config_dir=isolated_root,
                session_dir=tmp_path / "sess",
                system1_adapter=adapter,
            )
            ctx = ToolContext(session_id="ground-once", memory_config_dir=str(isolated_root))
            tool = build_computer_tool(ctx, controller_override=controller)
            assert tool is not None
            try:
                host.next_observe_overrides.append(
                    {
                        "observation_id": "obs-ground",
                        "frame": _make_frame_dict(
                            frame_id="f-ground",
                            mv_w=1280,
                            mv_h=827,
                            nat_w=3456,
                            nat_h=2234,
                        ),
                        "ocr_blocks": [
                            {
                                "text": "Send",
                                "confidence": 0.99,
                                "bounds": {"x": 456.0, "y": 518.0, "width": 100.0, "height": 30.0},
                                "normalized_bounds": {
                                    "x": norm_left,
                                    "y": norm_top,
                                    "width": norm_right - norm_left,
                                    "height": norm_bottom - norm_top,
                                },
                            }
                        ],
                        "ocr_latency_ms": 20.0,
                    }
                )
                obs = await tool.execute(
                    "t-obs-ground",
                    {
                        "op": "observe",
                        "app_id": APP_ID,
                        "mode": "window_screenshot",
                        "include_ocr": True,
                    },
                    None,
                    None,
                    ctx,
                )
                assert not obs.is_error and "model_visible=1024x662" in obs.text

                # A. OCR ground emits model-shown (405, 427), then act remaps ONCE to (506, 533).
                ocr_ground = await tool.execute(
                    "t-ground-ocr",
                    {
                        "op": "ground",
                        "app_id": APP_ID,
                        "observation_id": "obs-ground",
                        "target_description": 'button "Send"',
                    },
                    None,
                    None,
                    ctx,
                )
                assert not ocr_ground.is_error and ocr_ground.details is not None
                assert ocr_ground.details["mode"] == "vision_ocr"
                assert ocr_ground.details["frame_point"] == [405, 427]
                ocr_click = ocr_ground.details["click_action"]
                assert (ocr_click["x"], ocr_click["y"]) == (405, 427)

                before = len(host.requests)
                act_ocr = await tool.execute(
                    "t-act-ocr",
                    {"op": "act", "app_id": APP_ID, "action": ocr_click},
                    None,
                    None,
                    ctx,
                )
                assert not act_ocr.is_error, act_ocr.text
                sent_ocr = [r for r in host.requests[before:] if r["path"] == "/act"][-1][
                    "envelope"
                ]["params"]["action"]
                assert (sent_ocr["x"], sent_ocr["y"]) == (506, 533)

                # B. VLM fallback ground (unlabeled icon) ALSO emits (405, 427) and remaps ONCE.
                vlm_ground = await tool.execute(
                    "t-ground-vlm",
                    {
                        "op": "ground",
                        "app_id": APP_ID,
                        "observation_id": "obs-ground",
                        "target_description": "blue paper airplane icon",
                    },
                    None,
                    None,
                    ctx,
                )
                assert not vlm_ground.is_error and vlm_ground.details is not None
                assert vlm_ground.details["mode"] != "vision_ocr"
                assert vlm_ground.details["frame_point"] == [405, 427]
                vlm_click = vlm_ground.details["click_action"]

                before = len(host.requests)
                act_vlm = await tool.execute(
                    "t-act-vlm",
                    {"op": "act", "app_id": APP_ID, "action": vlm_click},
                    None,
                    None,
                    ctx,
                )
                assert not act_vlm.is_error, act_vlm.text
                sent_vlm = [r for r in host.requests[before:] if r["path"] == "/act"][-1][
                    "envelope"
                ]["params"]["action"]
                assert (sent_vlm["x"], sent_vlm["y"]) == (506, 533)
            finally:
                await controller.dispose()
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 9. Wave-1 remediation regressions: stream_frames / dual eviction / fallback / dispose
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_digest_match_after_stream_frames_and_eviction_preserves_remap(
    host_and_tool,
) -> None:
    """Digest match must keep 1024x662 -> 1280x827 remapping even when caches evict."""
    host, controller, tool, ctx = host_and_tool
    same_png_b64 = make_tiny_png_b64(1280, 827, color=(20, 60, 140))

    # Establish an active direct input lease first so `observe` and `act` share the
    # same `lease:<id>:<app>:<win>` dedup scope key.
    bootstrap_obs = await tool.execute(
        "t-obs-boot",
        {"op": "observe", "app_id": APP_ID, "mode": "window_screenshot"},
        None,
        None,
        ctx,
    )
    assert not bootstrap_obs.is_error
    boot_obs_id = bootstrap_obs.details["observation_id"]
    boot_act = await tool.execute(
        "t-act-boot",
        {
            "op": "act",
            "app_id": APP_ID,
            "return_screenshot": False,
            "action": {"kind": "wait", "observation_id": boot_obs_id, "duration_ms": 5},
        },
        None,
        None,
        ctx,
    )
    assert not boot_act.is_error
    assert controller.direct_lease is not None

    # Path A: stream_frames burst leaves observation.frame=None and puts frames in `frames`.
    host.next_observe_overrides.append(
        {
            "observation_id": "obs-stream-1",
            "frame": None,
            "frames": [
                {
                    "seq": 1,
                    "pts_ns": 1000,
                    "captured_at": 1700000001.0,
                    "frame": _make_frame_dict(
                        frame_id="frame-stream-0",
                        mv_w=1280,
                        mv_h=827,
                        nat_w=3456,
                        nat_h=2234,
                        data_b64=make_tiny_png_b64(1280, 827, color=(10, 10, 10)),
                    ),
                },
                {
                    "seq": 2,
                    "pts_ns": 2000,
                    "captured_at": 1700000002.0,
                    "frame": _make_frame_dict(
                        frame_id="frame-stream-1",
                        mv_w=1280,
                        mv_h=827,
                        nat_w=3456,
                        nat_h=2234,
                        data_b64=same_png_b64,
                    ),
                },
            ],
        }
    )
    obs = await tool.execute(
        "t-obs-stream",
        {"op": "observe", "app_id": APP_ID, "mode": "stream_frames"},
        None,
        None,
        ctx,
    )
    assert not obs.is_error and "model_visible=1024x662" in obs.text

    # Evict _recent_frames AND strip stored model_visible from the digest map so resolution
    # MUST come from `ref_obs.frames` when `ref_obs.frame is None`.
    controller._recent_frames.clear()
    for sk, (dig, oid, fid, _mv) in list(controller._last_emitted_frame_digests.items()):
        controller._last_emitted_frame_digests[sk] = (dig, oid, fid, None)

    orig_dispatch = host._dispatch
    step = {"mode": "stream_evicted"}

    def _dispatch(path: str, env: dict[str, Any]):
        if path == "/act" and step["mode"] == "stream_evicted":
            step["mode"] = "passthrough"
            req_id = str(env.get("request_id", "req"))
            return host._ok(
                req_id,
                {
                    "action_kind": "wait",
                    "observation_id": "obs-stream-1",
                    "ok": True,
                    "elapsed_ms": 2.0,
                    "settled": True,
                    "new_observation_id": "obs-after-stream",
                    "frame_id": "frame-after-stream",
                    "screenshot": _make_frame_dict(
                        frame_id="frame-after-stream",
                        mv_w=1280,
                        mv_h=827,
                        nat_w=3456,
                        nat_h=2234,
                        data_b64=same_png_b64,
                    ),
                },
            )
        if path == "/act" and step["mode"] == "dual_evicted":
            step["mode"] = "passthrough"
            req_id = str(env.get("request_id", "req"))
            return host._ok(
                req_id,
                {
                    "action_kind": "wait",
                    "observation_id": "obs-after-stream",
                    "ok": True,
                    "elapsed_ms": 2.0,
                    "settled": True,
                    "new_observation_id": "obs-after-dual-evict",
                    "frame_id": "frame-after-dual-evict",
                    "screenshot": _make_frame_dict(
                        frame_id="frame-after-dual-evict",
                        mv_w=1280,
                        mv_h=827,
                        nat_w=3456,
                        nat_h=2234,
                        data_b64=same_png_b64,
                    ),
                },
            )
        return orig_dispatch(path, env)

    host._dispatch = _dispatch  # type: ignore[method-assign]

    res_a = await tool.execute(
        "t-act-stream-evicted",
        {
            "op": "act",
            "app_id": APP_ID,
            "return_screenshot": True,
            "action": {"kind": "wait", "observation_id": "obs-stream-1", "duration_ms": 10},
        },
        None,
        None,
        ctx,
    )
    assert not res_a.is_error and res_a.details is not None
    assert res_a.details.get("screenshot_unchanged") is True

    before = len(host.requests)
    click_a = await tool.execute(
        "t-click-stream-evicted",
        {
            "op": "act",
            "app_id": APP_ID,
            "action": {
                "kind": "click",
                "observation_id": "obs-after-stream",
                "frame_id": "frame-after-stream",
                "x": 405,
                "y": 427,
            },
        },
        None,
        None,
        ctx,
    )
    assert not click_a.is_error, click_a.text
    sent_a = [r for r in host.requests[before:] if r["path"] == "/act"][-1]["envelope"]["params"][
        "action"
    ]
    assert (sent_a["x"], sent_a["y"]) == (506, 533)

    # Path B: Now evict BOTH _recent_frames AND _recent_observations (simulating a >32 obs
    # multi-window session). The digest entry saved (1024, 662) and MUST still omit + remap.
    controller._recent_frames.clear()
    controller._recent_observations.clear()
    step["mode"] = "dual_evicted"

    res_b = await tool.execute(
        "t-act-dual-evicted",
        {
            "op": "act",
            "app_id": APP_ID,
            "return_screenshot": True,
            "action": {"kind": "wait", "observation_id": "obs-after-stream", "duration_ms": 10},
        },
        None,
        None,
        ctx,
    )
    assert not res_b.is_error and res_b.details is not None
    assert res_b.details.get("screenshot_unchanged") is True

    before = len(host.requests)
    click_b = await tool.execute(
        "t-click-dual-evicted",
        {
            "op": "act",
            "app_id": APP_ID,
            "action": {
                "kind": "click",
                "observation_id": "obs-after-dual-evict",
                "frame_id": "frame-after-dual-evict",
                "x": 405,
                "y": 427,
            },
        },
        None,
        None,
        ctx,
    )
    assert not click_b.is_error, click_b.text
    sent_b = [r for r in host.requests[before:] if r["path"] == "/act"][-1]["envelope"]["params"][
        "action"
    ]
    assert (sent_b["x"], sent_b["y"]) == (506, 533)


@pytest.mark.asyncio
async def test_digest_match_without_resolvable_prior_geometry_emits_fresh_frame(
    host_and_tool,
) -> None:
    """When digest matches but prior model_visible is unknown, emit fresh downscaled frame."""
    import base64

    host, controller, tool, ctx = host_and_tool
    same_png_b64 = make_tiny_png_b64(1280, 827, color=(90, 40, 20))
    same_png_bytes = base64.b64decode(same_png_b64)

    # Establish an active lease first, then observe under that lease so the digest key matches.
    boot_obs = await tool.execute(
        "t-obs-boot-2",
        {"op": "observe", "app_id": APP_ID, "mode": "window_screenshot"},
        None,
        None,
        ctx,
    )
    assert not boot_obs.is_error
    boot_act = await tool.execute(
        "t-act-boot-2",
        {
            "op": "act",
            "app_id": APP_ID,
            "return_screenshot": False,
            "action": {
                "kind": "wait",
                "observation_id": boot_obs.details["observation_id"],
                "duration_ms": 5,
            },
        },
        None,
        None,
        ctx,
    )
    assert not boot_act.is_error
    assert controller.direct_lease is not None

    host.next_observe_overrides.append(
        {
            "observation_id": "obs-seed",
            "frame": _make_frame_dict(
                frame_id="frame-seed",
                mv_w=1280,
                mv_h=827,
                nat_w=3456,
                nat_h=2234,
                data_b64=same_png_b64,
            ),
        }
    )
    obs = await tool.execute(
        "t-obs-seed",
        {"op": "observe", "app_id": APP_ID, "mode": "window_screenshot"},
        None,
        None,
        ctx,
    )
    assert not obs.is_error

    # Wipe all geometry sources while verifying the digest key DOES match under the active lease.
    controller._recent_frames.clear()
    controller._recent_observations.clear()
    lease_scope_key = f"lease:{controller.direct_lease.lease_id}:{APP_ID.lower()}:"
    assert lease_scope_key in controller._last_emitted_frame_digests
    for sk, (dig, oid, fid, _mv) in list(controller._last_emitted_frame_digests.items()):
        controller._last_emitted_frame_digests[sk] = (dig, oid, fid, None)
    matched, _, _, prev_mv = controller.match_emitted_frame_digest(
        lease_scope_key,
        image_bytes=same_png_bytes,
    )
    assert matched is True and prev_mv is None

    orig_dispatch = host._dispatch
    fired = {"done": False}

    def _dispatch(path: str, env: dict[str, Any]):
        if path == "/act" and not fired["done"]:
            fired["done"] = True
            req_id = str(env.get("request_id", "req"))
            return host._ok(
                req_id,
                {
                    "action_kind": "wait",
                    "observation_id": "obs-seed",
                    "ok": True,
                    "elapsed_ms": 2.0,
                    "settled": True,
                    "new_observation_id": "obs-fallback-emit",
                    "frame_id": "frame-fallback-emit",
                    "screenshot": _make_frame_dict(
                        frame_id="frame-fallback-emit",
                        mv_w=1280,
                        mv_h=827,
                        nat_w=3456,
                        nat_h=2234,
                        data_b64=same_png_b64,
                    ),
                },
            )
        return orig_dispatch(path, env)

    host._dispatch = _dispatch  # type: ignore[method-assign]

    res = await tool.execute(
        "t-act-fallback",
        {
            "op": "act",
            "app_id": APP_ID,
            "return_screenshot": True,
            "action": {"kind": "wait", "observation_id": "obs-seed", "duration_ms": 10},
        },
        None,
        None,
        ctx,
    )
    assert not res.is_error and res.details is not None
    # Must NOT omit the image when prior model_visible is unresolvable.
    assert res.details.get("screenshot_unchanged") is False
    assert "model_visible=1024x662" in res.text

    # Clicking (405, 427) on the newly emitted frame MUST remap to (506, 533).
    before = len(host.requests)
    click = await tool.execute(
        "t-click-fallback",
        {
            "op": "act",
            "app_id": APP_ID,
            "action": {
                "kind": "click",
                "observation_id": "obs-fallback-emit",
                "frame_id": "frame-fallback-emit",
                "x": 405,
                "y": 427,
            },
        },
        None,
        None,
        ctx,
    )
    assert not click.is_error, click.text
    sent = [r for r in host.requests[before:] if r["path"] == "/act"][-1]["envelope"]["params"][
        "action"
    ]
    assert (sent["x"], sent["y"]) == (506, 533)


@pytest.mark.asyncio
async def test_dispose_clears_host_model_visible_and_emitted_digests(host_and_tool) -> None:
    """ComputerUseWorkerController.dispose() must clear host geometry and digest caches."""
    _host, controller, _tool, _ctx = host_and_tool
    controller.remember_host_model_visible("obs-dispose", "frame-dispose", (1280, 827))
    controller.record_emitted_frame_digest(
        "lease:l1:app:com.example.test",
        image_bytes=b"png-bytes",
        observation_id="obs-dispose",
        frame_id="frame-dispose",
        model_visible=(1024, 662),
    )
    assert controller.get_host_model_visible("obs-dispose", "frame-dispose") == (1280, 827)
    assert controller.get_last_emitted_frame("lease:l1:app:com.example.test") == (
        "obs-dispose",
        "frame-dispose",
    )

    await controller.dispose()

    assert controller._host_model_visible == {}
    assert controller._last_emitted_frame_digests == {}
