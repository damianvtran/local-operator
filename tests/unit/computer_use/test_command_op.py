"""``computer(op='command')``: ONE natural-language command, System 1 plans bounded steps.

A scripted fast-vision adapter stands in for the System 1 vision call so the
whole loop runs against the real loopback mock host (observe -> plan -> the
shared ``batch`` pipeline) with no network.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import pytest

from local_operator.computer_use import tool as command_tool
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.system1 import (
    COMMAND_MAX_ACTION_DURATION_MS,
    COMMAND_MAX_ACTIONS_PER_STEP,
    System1VisualAdapter,
)
from local_operator.computer_use.tool import (
    COMMAND_DEFAULT_MAX_STEPS,
    COMMAND_MAX_STEPS_HARD_CAP,
    COMMAND_MIN_PLAN_BUDGET_S,
    COMMAND_PLAN_TIMEOUT_S,
    build_computer_tool,
)
from local_operator.computer_use.worker import ComputerUseWorkerController
from local_operator.harness.types import AgentTool, ToolContext
from tests.computer_use.conftest import MockComputerHostServer, make_tiny_png_b64
from tests.unit.computer_use.system1_stub import FakeVisionSpec

APP_A = "com.example.Notes"

_CommandEnv: TypeAlias = tuple[
    MockComputerHostServer,
    ComputerUseWorkerController,
    AgentTool,
    ToolContext,
    list[dict[str, Any]],
    list[Any],
]


@dataclass
class _SlowReply:
    """A scripted vision reply that takes ``delay_s`` before answering."""

    delay_s: float
    payload: dict[str, Any]


@dataclass
class _TimeoutReply:
    """A scripted vision call that honours the granted timeout, then times out."""


@dataclass
class _ErrorReply:
    """A scripted vision call that fails fast with a provider error."""

    message: str


def _command_adapter(
    replies: Sequence[Any],
    *,
    config_dir: Path,
    available_calls: int | None = None,
) -> tuple[System1VisualAdapter, list[dict[str, Any]], list[Any]]:
    """System1 adapter whose per-step vision call returns the next scripted reply.

    ``available_calls`` models a fast vision tier that disappears after N calls
    (``_vision_model_spec`` then resolves to ``None``).
    """
    queue: list[Any] = list(replies)
    calls: list[dict[str, Any]] = []
    state = {"calls": 0}
    adapter = System1VisualAdapter(config_dir=config_dir, session_id="sess-command")

    def _vision_model_spec() -> Any | None:
        if available_calls is not None and state["calls"] >= available_calls:
            return None
        return FakeVisionSpec()

    adapter._vision_model_spec = _vision_model_spec  # type: ignore[method-assign]

    async def _fake_run_vision_json(
        *,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes | None,
        mime_type: str,
        timeout_s: float,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], float | None, str | None]:
        if _vision_model_spec() is None:
            return None, [], None, "No configured vision model is available for System 1."
        state["calls"] += 1
        calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "image_bytes": image_bytes,
                "mime_type": mime_type,
                "timeout_s": timeout_s,
            }
        )
        reply: Any = queue.pop(0) if queue else {"done": True, "actions": []}
        if callable(reply):
            reply = reply()
        if isinstance(reply, _TimeoutReply):
            await asyncio.sleep(max(0.0, timeout_s))
            return None, [], None, f"Vision call timed out after {timeout_s:.1f}s."
        if isinstance(reply, _ErrorReply):
            return None, [], None, reply.message
        if isinstance(reply, _SlowReply):
            await asyncio.sleep(reply.delay_s)
            reply = reply.payload
        return reply, [{"vendor": FakeVisionSpec.provider}], 0.0, None

    adapter._run_vision_json = _fake_run_vision_json  # type: ignore[method-assign]
    return adapter, calls, queue


def _unavailable_adapter(config_dir: Path) -> tuple[System1VisualAdapter, list[dict[str, Any]]]:
    """A real adapter whose config dir has no model → no fast vision tier."""
    calls: list[dict[str, Any]] = []
    adapter = System1VisualAdapter(config_dir=config_dir, session_id="sess-command")

    async def _fake_run_vision_json(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return None, [], None, "should never be called"

    adapter._run_vision_json = _fake_run_vision_json  # type: ignore[method-assign]
    return adapter, calls


@contextlib.asynccontextmanager
async def _command_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    replies: Sequence[Any] | None = None,
    fast_vision: bool = True,
    available_calls: int | None = None,
) -> AsyncIterator[_CommandEnv]:
    root = tmp_path / "config"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    host = MockComputerHostServer(root)
    calls: list[dict[str, Any]] = []
    queue: list[Any] = list(replies or [])
    if fast_vision:
        adapter, calls, queue = _command_adapter(
            queue, config_dir=root, available_calls=available_calls
        )
    else:
        adapter, calls = _unavailable_adapter(root)
    controller = ComputerUseWorkerController(
        session_id="sess-command",
        config_dir=root,
        session_dir=tmp_path / "sess",
        system1_adapter=adapter,
    )
    tool = build_computer_tool(None, controller_override=controller)
    assert tool is not None
    ctx = ToolContext(
        cwd=str(tmp_path),
        session_id="sess-command",
        memory_config_dir=str(root),
        computer_worker=controller,
    )
    try:
        yield host, controller, tool, ctx, calls, queue
    finally:
        await controller.dispose()
        host.close()


def _wire_paths(host: MockComputerHostServer, path: str) -> list[dict[str, Any]]:
    return [req for req in host.requests if req["path"] == path]


def _err_details(res: Any) -> dict[str, Any]:
    """The nested receipt of an error ``ToolResult`` (``details['details']``)."""
    assert res.details is not None
    nested = res.details.get("details")
    assert isinstance(nested, dict), res.details
    return nested


def _install_list_window(
    monkeypatch: pytest.MonkeyPatch,
    host: MockComputerHostServer,
    *,
    labels: tuple[str, ...] = ("general-news", "# general", "regional"),
    use_ax: bool = False,
    moved: bool = False,
    stuck: bool = False,
    delayed: bool = False,
    changed: bool = False,
    stale: bool = False,
    switched: bool = False,
    confidence: float = 0.98,
    start_title: str | None = "(2) general-news (Channel) - general - Workspace",
    post_title: str | None = None,
    replay: bool = False,
    composer: bool = False,
    sibling_ax: bool = False,
    row_tops: tuple[int, ...] | None = None,
    row_role: str = "AXRow",
) -> list[str]:
    """Simulate a window, not a success receipt. Only the row hit on the wire opens.

    Native window screenshots have no AX tree. The label boxes are in model pixels
    (OCR) and desktop points (AX) respectively. The postcondition depends on the
    dispatched coordinates, independent of the plan, receipt and screenshot hash.
    """
    dispatch = host._dispatch
    hits: list[str] = []
    after_click = 0
    png = make_tiny_png_b64(1024, 589)
    rows = [
        (56, row_tops[i] if row_tops else 462 + 16 * i, 80, 12, name)
        for i, name in enumerate(labels)
    ]

    def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        nonlocal after_click
        status, body = dispatch(path, env)
        params = env.get("params", {})
        if path == "/batch" and status == 200:
            for act in params["actions"]:
                if act["kind"] != "click":
                    continue
                px = act.get("u", (act["x"] + 0.5) / 1024) * 1024
                py = act.get("v", (act["y"] + 0.5) / 589) * 589
                hits.append(
                    next(
                        (name for x, y, w, h, name in rows if x <= px < x + w and y <= py < y + h),
                        "miss",
                    )
                )
        if path == "/observe" and status == 200:
            obs = body["result"]
            if hits:
                after_click += 1
            obs["window_title"] = start_title
            if after_click > int(delayed) and not stuck:
                obs["window_title"] = (
                    post_title or f"(2) {hits[-1]} (Channel) - general - Workspace"
                )
                if replay:
                    obs["observation_id"] = "obs-3"
                    obs["captured_at"] = 1797350003.0
            if switched and after_click:
                obs["target"]["window_id"] = "other-window"
            obs["tree"] = None
            if params["mode"] == "ax" and composer:
                obs["tree"] = {
                    "kind": "full",
                    "nodes": [
                        {
                            "ref": "e21",
                            "role": "AXTextArea",
                            "name": "Message general-news",
                            "focused": True,
                            "actions": ["AXSetValue"],
                        }
                    ],
                }
            if params["mode"] == "ax" and use_ax:
                if sibling_ax and obs["observation_id"] == "obs-2":
                    obs["target"] = {**obs["target"], "window_id": "sibling"}
                offset = 40 if moved and obs["observation_id"] != "obs-2" else 0
                obs["tree"] = {
                    "kind": "full",
                    "nodes": [
                        {
                            "ref": f"e{i}",
                            "role": row_role,
                            "name": name,
                            "actions": ["AXPress"],
                            "bounds": {
                                "x": x * 1728 / 1024,
                                "y": 33 + offset + y * 994 / 589,
                                "width": w * 1728 / 1024,
                                "height": h * 994 / 589,
                            },
                        }
                        for i, (x, y, w, h, name) in enumerate(rows, 1)
                    ],
                }
            if params["mode"] == "window_screenshot":
                frame = obs["frame"]
                frame["data_b64"] = png
                geom = frame["geometry"]
                geom["native"].update(width=3456, height=1988)
                geom["model_visible"].update(width=1024, height=589)
                geom["capture_bounds"] = {"x": 0, "y": 33, "width": 1728, "height": 994}
                if params.get("include_ocr"):
                    if stale:
                        obs["captured_at"] -= 100
                    if moved:
                        geom["capture_bounds"]["y"] = 65
                    if changed:
                        frame["data_b64"] = make_tiny_png_b64(1024, 589, color=(0, 0, 0))
                    obs["ocr_blocks"] = [
                        {
                            "text": name,
                            "confidence": confidence,
                            "bounds": {"x": x, "y": y, "width": w, "height": h},
                            "normalized_bounds": {
                                "x": x / 1024,
                                "y": y / 589,
                                "width": w / 1024,
                                "height": h / 589,
                            },
                        }
                        for x, y, w, h, name in rows
                    ]
        return status, body

    monkeypatch.setattr(host, "_dispatch", serve)
    return hits


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,declared,use_ax",
    [
        (
            'Open #general channel using the sidebar or type "general" and confirm the header.',
            None,
            False,
        ),
        ("Open #general", None, False),
        ("Open #general", None, True),
        ("Go to the general channel", None, False),
        ("Navigate to general", "general", True),
    ],
)
async def test_command_named_row_grounds_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    declared: str | None,
    use_ax: bool,
) -> None:
    plan = {
        "done": declared is not None,
        "actions": [{"kind": "click", "x": 87 / 1023, "y": 468 / 588}],
    }
    if declared:
        plan["destination"] = declared
    replies = [
        plan,
        {"done": False, "actions": [{"kind": "click", "x": 98 / 1023, "y": 429 / 588}]},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _,
        tool,
        ctx,
        calls,
        _,
    ):
        hits = _install_list_window(monkeypatch, host, use_ax=use_ax, delayed=bool(declared))
        res = await tool.execute(
            "row", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert hits == ["# general"]
        assert not res.is_error, res.text
        assert res.details is not None
        assert res.details["stop_reason"] == "done"
        assert len(calls) == (1 if declared else 3)
        observations = _wire_paths(host, "/observe")
        assert sum(bool(r["envelope"]["params"].get("include_ocr")) for r in observations) == int(
            not use_ax
        )
        assert res.details["steps"][0]["verified_by"] == "window_title"
        assert res.details["steps"][0]["clicks"][0]["planned_frame_point"] == [87, 468]
        action = _wire_paths(host, "/batch")[0]["envelope"]["params"]["actions"][0]
        assert action["observation_id"] == ("obs-1" if use_ax else "obs-3")
        assert action["frame_id"] == ("frame-1" if use_ax else "frame-3")
        assert "destination" not in action


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "window,expected_hits",
    [
        ({"labels": ("general-news", "not-general")}, []),
        ({"labels": ("general", "#general")}, []),
        ({"labels": ()}, []),
        ({"moved": True}, []),
        ({"moved": True, "use_ax": True}, []),
        ({"changed": True}, []),
        ({"stale": True}, []),
        ({"confidence": 0.3}, []),
        ({"stuck": True}, ["# general"]),
        ({"switched": True}, ["# general"]),
    ],
)
async def test_command_named_row_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    window: dict[str, Any],
    expected_hits: list[str],
) -> None:
    replies = [{"done": True, "actions": [{"kind": "click", "x": 0.085, "y": 468 / 588}]}]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _,
        tool,
        ctx,
        calls,
        _,
    ):
        hits = _install_list_window(monkeypatch, host, **window)
        res = await tool.execute(
            "row", {"op": "command", "command": "Open #general", "app_id": APP_A}, None, None, ctx
        )
        assert hits == expected_hits
        assert res.is_error
        assert _err_details(res)["stop_reason"] == "unverified_target"
        assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("y", [467.9, 468.1])
@pytest.mark.parametrize("use_ax", [False, True])
async def test_duplicate_rows_cannot_be_disambiguated_by_predicted_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, y: float, use_ax: bool
) -> None:
    # The second match is 48px (four label heights) from the middle of the
    # proposed row. Subpixel jitter must not turn ambiguity into permission.
    reply = {
        "done": True,
        "destination": "release",
        "actions": [{"kind": "click", "x": 95.2 / 1024, "y": y / 589}],
    }
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        _install_list_window(
            monkeypatch,
            host,
            labels=("#releases", "#release", "#release-news", "#release"),
            use_ax=use_ax,
            post_title="release (DM) - Workspace",
        )
        res = await tool.execute(
            "duplicate",
            {"op": "command", "command": "Open #release", "app_id": APP_A},
            None,
            None,
            ctx,
        )
        assert res.is_error and _err_details(res)["stop_reason"] == "unverified_target"
        assert not _wire_paths(host, "/batch")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command", ["Go to the general channel", "Open #general channel", "Open #general"]
)
async def test_command_does_not_accept_empty_false_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    async with _command_env(tmp_path, monkeypatch, replies=[{"done": True, "actions": []}]) as (
        host,
        _,
        tool,
        ctx,
        _,
        _,
    ):
        hits = _install_list_window(monkeypatch, host, use_ax=True)
        res = await tool.execute(
            "empty", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert not hits
        assert res.is_error
        assert _err_details(res)["stop_reason"] == "unverified_target"


_ROW_MISS = {"kind": "click", "x": 87 / 1023, "y": 468 / 588}
_SECOND_ROW = {"kind": "click", "x": 87 / 1023, "y": 484 / 588}
_WAIT = {"kind": "wait", "duration_ms": 20}
_SUBMIT = {"kind": "key", "keys": ["enter"]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,title,steps",
    [
        ("Go to the general channel", "Home", [[_ROW_MISS]]),
        ("Go to the general channel please", "Home", [[_ROW_MISS]]),
        ("Go to the general channel", "Home", [[]]),
        ("Go to the general channel", "Home - Workspace", [[_WAIT], []]),
        ("Go to the general channel", "Home - Workspace", [[_ROW_MISS]]),
        ("Go to the general channel", "other (DM) - Workspace", [[_ROW_MISS]]),
    ],
)
async def test_null_plan_cannot_assume_a_typed_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    title: str,
    steps: list[list[dict[str, Any]]],
) -> None:
    replies = [
        {"done": i == len(steps) - 1, "destination": None, "actions": actions}
        for i, actions in enumerate(steps)
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (host, _, tool, ctx, _, _):
        hits = _install_list_window(
            monkeypatch, host, start_title=title, use_ax=title != "Home", row_role="AXButton"
        )
        res = await tool.execute(
            "null", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert res.is_error and _err_details(res)["stop_reason"] == "unverified_target"
        assert not hits


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,initial,post",
    [
        ("Open #general", "general (Direct Message) - Workspace", None),
        ("Go to the general channel, please", "general (DM) - Workspace", None),
        ("Go to the general channel in Slack", "general (DM) - Workspace", None),
        ("Open the general channel and confirm the header", "general (DM) - Workspace", None),
        (
            "Go to the general channel please",
            "other (Channel) - Workspace",
            "general (DM) - Workspace",
        ),
        ("Open #general", "other (Channel) - Workspace", "general (DM) - Workspace"),
    ],
)
async def test_view_type_survives_an_omitted_type_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    initial: str,
    post: str | None,
) -> None:
    reply = {"done": True, "destination": "general", "actions": [_ROW_MISS]}
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        hits = _install_list_window(monkeypatch, host, start_title=initial, post_title=post)
        res = await tool.execute(
            "type", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert res.is_error and _err_details(res)["stop_reason"] == "unverified_target"
        assert hits == (["# general"] if post else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,role,labels,steps",
    [
        ("Click Save", None, ("Save",), [[_ROW_MISS, _WAIT]]),
        ("Click Allow and Save", None, ("Allow", "Save"), [[_ROW_MISS, _SECOND_ROW]]),
        ("Click Help", "AXLink", ("Help",), [[_ROW_MISS]]),
        ("Click the channel header", "AXButton", ("Header", "the"), [[_ROW_MISS]]),
        ("Double-click Report", "AXRow", ("Report",), [[dict(_ROW_MISS, kind="double_click")]]),
        ("Close this window", "AXButton", ("",), [[_ROW_MISS]]),
        ("Save these changes", None, ("",), [[_ROW_MISS]]),
        (
            "Search for invoices",
            None,
            ("Search",),
            [[_ROW_MISS, {"kind": "type", "text": "invoices"}, _SUBMIT]],
        ),
        (
            "Search for #general",
            "AXTextField",
            ("Search", "#general"),
            [[_ROW_MISS, {"kind": "type", "text": "#general"}, _SUBMIT]],
        ),
        (
            "Search for #general",
            None,
            ("Search", "#general"),
            [[_ROW_MISS], [{"kind": "type", "text": "#general"}, _SUBMIT]],
        ),
    ],
)
async def test_null_control_batch_keeps_each_intended_action(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    role: str | None,
    labels: tuple[str, ...],
    steps: list[list[dict[str, Any]]],
) -> None:
    replies = [
        {"done": i == len(steps) - 1, "destination": None, "actions": actions}
        for i, actions in enumerate(steps)
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (host, _, tool, ctx, _, _):
        _install_list_window(
            monkeypatch,
            host,
            start_title="Invoice - Editor",
            labels=labels,
            use_ax=role is not None,
            row_role=role or "AXRow",
        )
        res = await tool.execute(
            "batch", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert not res.is_error, res.text
        actual = [
            action
            for req in _wire_paths(host, "/batch")
            for action in req["envelope"]["params"]["actions"]
        ]
        expected = [a for step in steps for a in step]
        if not any(a["kind"] == "type" for a in expected):
            assert not any(
                req["envelope"]["params"].get("include_ocr")
                for req in _wire_paths(host, "/observe")
            )
        assert [a["kind"] for a in actual] == [a["kind"] for a in expected]
        for dispatched, requested in zip(actual, expected, strict=True):
            if "x" in requested:
                assert (dispatched["u"], dispatched["v"]) == (requested["x"], requested["y"])
            if "text" in requested:
                assert dispatched["text"] == requested["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    ["Go to the general channel in Slack", "Open the general channel and confirm the header"],
)
async def test_null_selection_keeps_the_view_type_before_a_continuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    reply = {"done": True, "destination": None, "actions": [_ROW_MISS]}
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        hits = _install_list_window(monkeypatch, host)
        res = await tool.execute(
            "select", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert not res.is_error and hits == ["# general"]
        assert res.details and res.details["steps"][0]["verified_by"] == "window_title"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,action,steps,declared",
    [
        ("Go to the release channel", {"kind": "type", "text": "#release"}, 1, True),
        ("Go to the release channel", {"kind": "type", "text": "#release"}, 1, False),
        ("Go to the release channel", {"kind": "type", "text": "release"}, 1, True),
        ("Go to the release channel", {"kind": "type", "text": "release"}, 2, True),
        ("Open #release", {"kind": "type", "text": "#release"}, 2, False),
        ("Open #release, then type hello", {"kind": "type", "text": "hello"}, 1, True),
        ("Switch to #draft", {"kind": "type", "text": "#draft"}, 1, True),
        ("Open the draft in #release", {"kind": "type", "text": "#release"}, 1, True),
        ("Open #release", {"kind": "key", "keys": ["meta", "v"]}, 1, True),
        ("Open #release", {"kind": "hover", "x": 0.5, "y": 0.5}, 1, True),
        (
            "Go to the release channel, then type release",
            {"kind": "type", "text": "release"},
            1,
            True,
        ),
        (
            "Open #release",
            {"kind": "paste_text", "text": "#release", "keys": ["meta", "v"]},
            1,
            True,
        ),
        (
            "Open #release",
            {"kind": "ax_action", "ref": "e21", "ax_op": "set_value", "value": "release"},
            1,
            False,
        ),
    ],
)
async def test_selection_rejects_unbound_edits_before_the_first_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    action: dict[str, Any],
    steps: int,
    declared: bool,
) -> None:
    first = {"done": steps == 1, "actions": [action]}
    if declared:
        first["destination"] = None
    replies = [first, {"done": True, "destination": None, "actions": [_SUBMIT]}]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _,
        tool,
        ctx,
        calls,
        _,
    ):
        _install_list_window(monkeypatch, host, composer=True, stuck=True)
        res = await tool.execute(
            "draft", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert res.is_error and _err_details(res)["stop_reason"] == "unverified_target"
        assert not _wire_paths(host, "/batch") and not _wire_paths(host, "/act")
        assert len(calls) == 1 and len(_wire_paths(host, "/observe")) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,text",
    [
        ("Type #release in the draft", "#release"),
        ("Please type #release in the draft", "#release"),
        ('Draft "Go to the release channel"', "Go to the release channel"),
        ("Type hello", "hello"),
    ],
)
async def test_explicit_draft_edit_still_reaches_the_composer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, text: str
) -> None:
    reply = {"done": True, "destination": None, "actions": [{"kind": "type", "text": text}]}
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        _install_list_window(monkeypatch, host, composer=True, stuck=True)
        res = await tool.execute(
            "draft", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert not res.is_error, res.text
        assert res.details and res.details["stop_reason"] == "done"
        assert _wire_paths(host, "/batch")[0]["envelope"]["params"]["actions"][0]["text"] == text


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["AXSearchField", "AXTextArea"])
async def test_named_query_requires_a_real_search_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    reply = {"done": True, "destination": None, "actions": [{"kind": "type", "text": "#release"}]}
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        _install_list_window(monkeypatch, host, composer=True)
        dispatch = host._dispatch

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            status, body = dispatch(path, env)
            if path == "/observe" and env["params"]["mode"] == "ax" and status == 200:
                body["result"]["tree"]["nodes"][0].update(role=role, name="Search")
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)
        result = await tool.execute(
            "query",
            {"op": "command", "command": "Search for #release", "app_id": APP_A},
            None,
            None,
            ctx,
        )
        batches = _wire_paths(host, "/batch")
        if role == "AXSearchField":
            assert (
                not result.is_error
                and batches[0]["envelope"]["params"]["actions"][0]["text"] == "#release"
            )
        else:
            assert result.is_error and not batches


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,payload",
    [
        ('Open "#release"', "#release"),
        ('Go to the "release" channel', "release"),
        ("Open #release", "Open #release"),
    ],
)
async def test_quoting_a_destination_is_not_an_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, payload: str
) -> None:
    reply = {"done": True, "destination": None, "actions": [{"kind": "type", "text": payload}]}
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        _install_list_window(monkeypatch, host, composer=True, stuck=True)
        result = await tool.execute(
            "route", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert result.is_error and not _wire_paths(host, "/batch")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,payload,field",
    [
        ("Open #release without changing the draft", "#release", None),
        ("Open #release and check the draft", "#release", None),
        ('Go to the "release" channel, then type hello', "hello", None),
        ("Open #release channel please", "#release channel", None),
        ("Open #release (channel) please", "#release (channel)", None),
        ("Go to the release channel", "release", "Search"),
        ("Open #release", "#release", "Filter people"),
    ],
)
async def test_navigation_requires_independent_edit_or_query_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, payload: str, field: str | None
) -> None:
    actions = [{"kind": "type", "text": payload}]
    if field:
        actions.append(_SUBMIT)
    reply = {"done": True, "destination": None, "actions": actions}
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        _install_list_window(monkeypatch, host, composer=True, stuck=True)
        dispatch = host._dispatch

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            status, body = dispatch(path, env)
            if field and path == "/observe" and env["params"]["mode"] == "ax" and status == 200:
                body["result"]["tree"]["nodes"][0].update(role="AXSearchField", name=field)
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)
        result = await tool.execute(
            "route", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert result.is_error and _err_details(result)["stop_reason"] == "unverified_target"
        assert not _wire_paths(host, "/batch")


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["#include <vector>", "#define LIMIT 20"])
@pytest.mark.parametrize(
    "command,allowed",
    [
        ("Open the result titled ‘{}’ without editing anything", False),
        ("Search for {} in #release", False),
        ("Find the instruction ‘type {}’", False),
        ("Do not type {} in the editor", False),
        ("Escribe {} en el editor", True),
        ("Type {} in the editor", True),
    ],
)
async def test_payload_syntax_never_authorizes_an_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: str, command: str, allowed: bool
) -> None:
    reply = {"done": True, "destination": None, "actions": [{"kind": "type", "text": payload}]}
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        _install_list_window(monkeypatch, host, composer=True, stuck=True)
        result = await tool.execute(
            "edit",
            {"op": "command", "command": command.format(payload), "app_id": APP_A},
            None,
            None,
            ctx,
        )
        batches = _wire_paths(host, "/batch")
        if allowed:
            assert not result.is_error and len(batches) == 1
            assert batches[0]["envelope"]["params"]["actions"][0]["text"] == payload
        else:
            assert result.is_error and _err_details(result)["stop_reason"] == "unverified_target"
            assert not batches and not _wire_paths(host, "/act")


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("tail", ["unrequested", "release", None])
async def test_positioning_does_not_complete_or_authorize_a_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declared: bool, tail: str | None
) -> None:
    scroll = {"kind": "scroll", "x": 0.25, "y": 0.35, "delta_y": -4, "delta_x": 0}
    chord = {"kind": "key", "keys": ["meta", "k"]}
    final = [chord, {"kind": "type", "text": tail}, _SUBMIT] if tail else []
    schema = {"destination": None} if declared else {}
    replies = [
        dict(done=False, actions=[scroll], **schema),
        dict(done=True, actions=final, **schema),
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (host, _, tool, ctx, _, _):
        _install_list_window(monkeypatch, host, composer=True, stuck=True)
        result = await tool.execute(
            "route",
            {"op": "command", "command": "Find and open the release channel", "app_id": APP_A},
            None,
            None,
            ctx,
        )
        assert result.is_error and _err_details(result)["stop_reason"] == "unverified_target"
        assert [
            [a["kind"] for a in r["envelope"]["params"]["actions"]]
            for r in _wire_paths(host, "/batch")
        ] == [["scroll"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["AXTextArea", "AXButton"])
async def test_navigation_rejects_whole_control_batch_before_paste(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    paste = {"kind": "key", "keys": ["meta", "v"]}
    replies = [
        {"done": False, "destination": None, "actions": [_ROW_MISS, paste]},
        {"done": True, "destination": None, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (host, _, tool, ctx, _, _):
        _install_list_window(
            monkeypatch, host, labels=("Message",), use_ax=True, row_role=role, stuck=True
        )
        command = "Find and open the release channel without sending a message"
        result = await tool.execute(
            "route", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert result.is_error and _err_details(result)["stop_reason"] == "unverified_target"
        assert not _wire_paths(host, "/batch")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,payload,field,mode",
    [
        ("In this draft, type #release", "#release", None, "type"),
        ("Add #release to this draft", "#release", None, "type"),
        ("Type #type in this draft", "#type", None, "type"),
        ("Escribe #include <iostream> en el editor", "#include <iostream>", None, "type"),
        ("In the search box, search for #launch", "#launch", "Search", "type"),
        ("Search for #search", "#search", "Search", "type"),
        ("Search for #search", "#search", "Find", "type"),
        *(
            ("Rechercher #release", "#release", "Rechercher", mode)
            for mode in ("type", "point", "ref", "batch")
        ),
    ],
)
async def test_literal_input_is_independent_of_word_order_and_field_language(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    payload: str,
    field: str | None,
    mode: str,
) -> None:
    write = {"kind": "type", "text": payload}
    click = {"kind": "click", "ref": "e21"} if mode == "ref" else _ROW_MISS
    steps = (
        [[write]] if mode == "type" else [[click, write]] if mode == "batch" else [[click], [write]]
    )
    replies = [
        dict(done=i == len(steps) - 1, destination=None, actions=step)
        for i, step in enumerate(steps)
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (host, _, tool, ctx, _, _):
        _install_list_window(monkeypatch, host, composer=True, stuck=True)
        dispatch = host._dispatch

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            status, body = dispatch(path, env)
            if field and path == "/observe" and env["params"]["mode"] == "ax" and status == 200:
                body["result"]["tree"]["nodes"][0].update(
                    role="AXSearchField",
                    name=field,
                    bounds={"x": 90, "y": 805, "width": 136, "height": 34},
                )
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)
        result = await tool.execute(
            "input", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert not result.is_error, result.text
        sent = [a for r in _wire_paths(host, "/batch") for a in r["envelope"]["params"]["actions"]]
        assert [a["kind"] for a in sent] == [a["kind"] for step in steps for a in step]
        assert sent[-1]["text"] == payload


@pytest.mark.asyncio
async def test_null_navigation_cannot_commit_to_a_composer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = {
        "done": True,
        "destination": None,
        "actions": [_ROW_MISS, {"kind": "type", "text": "#general"}, _SUBMIT],
    }
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        _install_list_window(
            monkeypatch, host, use_ax=True, row_role="AXTextArea", labels=("Message",)
        )
        res = await tool.execute(
            "unsafe",
            {"op": "command", "command": "Open #general", "app_id": APP_A},
            None,
            None,
            ctx,
        )
        assert res.is_error and not _wire_paths(host, "/batch")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "Go to the general channel",
        "Open the general channel (#general). "
        'Search for "general" if necessary and check the header.',
    ],
)
@pytest.mark.parametrize("use_ax", [False, True])
async def test_named_navigation_corrects_a_nonselected_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    use_ax: bool,
) -> None:
    replies = [
        {"done": False, "actions": [{"kind": "click", "x": 0.085, "y": 0.7963}]},
        {"done": False, "actions": [{"kind": "click", "x": 0.0957, "y": 0.73}]},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (host, _, tool, ctx, _, _):
        hits = _install_list_window(
            monkeypatch,
            host,
            use_ax=use_ax,
            start_title="announcements (Channel) - Test Workspace",
            post_title="general (Channel) - Test Workspace",
            labels=("# announcements", "# not-general", "# general", "# general-news"),
            row_tops=(398, 421, 441, 461),
        )
        res = await tool.execute(
            "sibling", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert hits == ["# general"], res.text
        assert not res.is_error and res.details and res.details["stop_reason"] == "done"
        assert res.details["steps"][0]["verified_by"] == "window_title"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_ax", [True, False])
async def test_titled_window_allows_a_direct_control_and_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_ax: bool,
) -> None:
    replies = [
        {"done": False, "destination": None, "actions": [_ROW_MISS]},
        {"done": True, "destination": None, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (host, _, tool, ctx, _, _):
        hits = _install_list_window(
            monkeypatch,
            host,
            start_title="Invoice - Editor",
            use_ax=use_ax,
            row_role="AXButton",
            labels=("Save", "Archive"),
        )
        res = await tool.execute(
            "control", {"op": "command", "command": "Click Save", "app_id": APP_A}, None, None, ctx
        )
        assert not res.is_error, res.text
        assert hits == ["Save"]


@pytest.mark.asyncio
async def test_titled_window_executes_the_step_after_verified_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = [
        {"done": False, "destination": "general", "actions": [_ROW_MISS]},
        {"done": True, "destination": None, "actions": [{"kind": "type", "text": "hello"}]},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (host, _, tool, ctx, _, _):
        hits = _install_list_window(monkeypatch, host)
        res = await tool.execute(
            "mixed",
            {
                "op": "command",
                "command": 'Open the general channel, then type "hello"',
                "app_id": APP_A,
            },
            None,
            None,
            ctx,
        )
        assert not res.is_error, res.text
        assert hits == ["# general"]
        assert (
            _wire_paths(host, "/batch")[-1]["envelope"]["params"]["actions"][0].get("text")
            == "hello"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "label,role,payload,allowed",
    [
        ("Search", None, "invoices", True),
        ("Search", "AXSearchField", "invoices", True),
        ("Search", "AXTextArea", "invoices", False),
        ("Archive", None, "invoices", False),
        ("Search", None, "unrequested", False),
        ("Search", None, "#general", False),
    ],
)
async def test_verified_selection_then_control_submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    role: str | None,
    payload: str,
    allowed: bool,
) -> None:
    replies = [
        {"done": False, "destination": "general", "actions": [_ROW_MISS]},
        {
            "done": True,
            "destination": None,
            "actions": [_ROW_MISS, {"kind": "type", "text": payload}, _SUBMIT],
        },
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (host, _, tool, ctx, _, _):
        hits = _install_list_window(
            monkeypatch, host, labels=(label, "# general", "regional"), use_ax=bool(role)
        )
        dispatch = host._dispatch

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            status, body = dispatch(path, env)
            if role and hits and path == "/observe" and env["params"]["mode"] == "ax":
                body["result"]["tree"]["nodes"][0].update(
                    role=role, actions=["AXSetValue"], focused=role == "AXTextArea"
                )
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)
        command = "Open the general channel, then search for invoices"
        result = await tool.execute(
            "search", {"op": "command", "app_id": APP_A, "command": command}, None, None, ctx
        )
        batches = _wire_paths(host, "/batch")
        if allowed:
            assert not result.is_error and hits == ["# general", "Search"], result.text
            actions = batches[1]["envelope"]["params"]["actions"]
            assert [a["kind"] for a in actions] == ["click", "type", "key"]
            assert actions[1]["text"] == "invoices" and actions[2]["keys"] == ["enter"]
        else:
            assert result.is_error and _err_details(result)["stop_reason"] == "unverified_target"
            assert hits == ["# general"] and len(batches) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_text,plan,options",
    [
        ("Go to the general channel", {"actions": [_ROW_MISS, _ROW_MISS]}, {}),
        ("Go to the general channel", {"actions": [dict(_ROW_MISS, kind="double_click")]}, {}),
        ("Go to the general channel", {}, {"start_title": "Home - Workspace"}),
        ("Go to the general channel", {}, {"start_title": "other (DM) - Workspace"}),
        ("Go to the general channel", {"destination": None}, {"start_title": "Home - Workspace"}),
        (
            "Go to the general channel",
            {"destination": None},
            {"start_title": "other (DM) - Workspace"},
        ),
        ("Open #general", {"destination": None}, {"start_title": "Home - Workspace"}),
        ("Go to the general channel", {}, {"start_title": None}),
        (
            "Go to the general channel",
            {"destination": "channel"},
            {"labels": ("general-news", "channel")},
        ),
        (
            "Go to General channel, not Regional",
            {"actions": [{"kind": "click", "ref": "e3"}]},
            {"use_ax": True},
        ),
        ("Click the channel header", {}, {"labels": ("header", "the")}),
        ("Open #general", {}, {"use_ax": True, "row_role": "AXTextArea"}),
        (
            "Open #general",
            {"destination": None, "actions": [_ROW_MISS, {"kind": "type", "text": "#general"}]},
            {"labels": ("Open", "#general")},
        ),
        ("Search #general", {}, {"labels": ("Search", "# general")}),
        ("Search #general channel", {}, {"labels": ("Search", "# general")}),
        ("Search for #general", {}, {"labels": ("Search", "# general")}),
        ("Draft #general", {}, {"labels": ("Draft", "# general")}),
        ('Edit "#general"', {}, {"labels": ("Edit", "# general")}),
        ('Open "general"', {}, {}),
    ],
)
async def test_named_navigation_never_guesses_on_an_ambiguous_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request_text: str,
    plan: dict[str, Any],
    options: dict[str, Any],
) -> None:
    reply = {"done": True, "actions": [_ROW_MISS], **plan}
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        _install_list_window(monkeypatch, host, **options)
        res = await tool.execute(
            "ambiguous",
            {"op": "command", "command": request_text, "app_id": APP_A},
            None,
            None,
            ctx,
        )
        assert not _wire_paths(host, "/batch")
        assert res.is_error and _err_details(res)["stop_reason"] == "unverified_target"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"start_title": "general (DM) - Workspace"},
        {"start_title": "general (Direct Message) - Workspace"},
        {"post_title": "general (Direct Message) - general - Workspace"},
        {"post_title": "general (Channel) - other - Workspace"},
        {"replay": True},
        {"replay": True, "use_ax": True},
    ],
)
async def test_named_navigation_requires_fresh_correct_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
) -> None:
    reply = {"done": True, "destination": "general", "actions": [_ROW_MISS]}
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        _install_list_window(monkeypatch, host, **options)
        res = await tool.execute(
            "proof",
            {"op": "command", "command": "Go to the general channel", "app_id": APP_A},
            None,
            None,
            ctx,
        )
        assert res.is_error and _err_details(res)["stop_reason"] == "unverified_target"


@pytest.mark.asyncio
async def test_named_navigation_ignores_controls_from_another_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = {"done": True, "destination": "general", "actions": [_ROW_MISS]}
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (
        host,
        _,
        tool,
        ctx,
        calls,
        _,
    ):
        hits = _install_list_window(monkeypatch, host, use_ax=True, sibling_ax=True)
        res = await tool.execute(
            "sibling",
            {"op": "command", "command": "Open #general", "app_id": APP_A},
            None,
            None,
            ctx,
        )
        assert not res.is_error and hits == ["# general"]
        assert "AXRow" not in calls[0]["user_prompt"]
        assert res.details and res.details["steps"][0]["clicks"][0]["source"] == "destination_ocr"


@pytest.mark.asyncio
async def test_named_navigation_explicit_schema_crosses_view_types(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = {
        "done": True,
        "destination": "general",
        "destination_type": "channel",
        "actions": [_ROW_MISS],
    }
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        hits = _install_list_window(
            monkeypatch, host, start_title="other (DM) - general - Workspace"
        )
        res = await tool.execute(
            "explicit",
            {"op": "command", "command": "Go to the general channel", "app_id": APP_A},
            None,
            None,
            ctx,
        )
        assert not res.is_error and hits == ["# general"]
        assert res.details and res.details["steps"][0]["verified_by"] == "window_title"


@pytest.mark.asyncio
async def test_named_navigation_explicit_edit_keeps_search_point_without_ax(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = {
        "done": True,
        "destination": None,
        "actions": [_ROW_MISS, {"kind": "type", "text": "#general"}],
    }
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        hits = _install_list_window(monkeypatch, host, labels=("Search", "#general"))
        res = await tool.execute(
            "edit",
            {"op": "command", "command": "Search #general", "app_id": APP_A},
            None,
            None,
            ctx,
        )
        assert not res.is_error and hits == ["Search"]
        assert (
            _wire_paths(host, "/batch")[0]["envelope"]["params"]["actions"][1]["text"] == "#general"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_text", ['Go to the "general" channel', "Go to the general channel", "Open #general"]
)
async def test_named_navigation_guards_a_row_even_when_followed_by_a_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request_text: str,
) -> None:
    reply = {"done": True, "actions": [_ROW_MISS, {"kind": "wait", "duration_ms": 20}]}
    if request_text == "Open #general":
        reply["destination"] = None
    async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (host, _, tool, ctx, _, _):
        hits = _install_list_window(monkeypatch, host)
        res = await tool.execute(
            "wait", {"op": "command", "command": request_text, "app_id": APP_A}, None, None, ctx
        )
        assert hits == ["# general"] and not res.is_error
        assert res.details and res.details["steps"][0]["verified_by"] == "window_title"
        assert res.details["steps"][0]["actions"] == ["click", "wait"]


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ['Search for "#general"', "Draft #general", "Search #general"])
async def test_command_payload_is_not_a_navigation_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    replies = [
        {"done": False, "actions": [{"kind": "click", "ref": "e2"}]},
        {"done": True, "actions": [{"kind": "type", "text": "#general"}]},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _,
        tool,
        ctx,
        calls,
        _,
    ):
        host.next_observe_overrides.append(
            {
                "window_title": "Inbox (Room) - Example",
                "tree": {
                    "kind": "full",
                    "nodes": [
                        {
                            "role": "AXTextField",
                            "ref": "e2",
                            "name": "Find",
                            "actions": ["AXFocus"],
                            "bounds": {"x": 44, "y": 40, "width": 92, "height": 18},
                        },
                        {
                            "role": "AXRow",
                            "ref": "e3",
                            "name": "#general",
                            "actions": ["AXPress"],
                            "bounds": {"x": 44, "y": 60, "width": 92, "height": 18},
                        },
                    ],
                },
            }
        )
        res = await tool.execute(
            "payload", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert not res.is_error, res.text
        assert len(calls) == 2
        assert res.details is not None
        assert res.details["steps"][0]["clicks"][0]["element"]["ref"] == "e2"
        assert (
            _wire_paths(host, "/batch")[1]["envelope"]["params"]["actions"][0]["text"] == "#general"
        )
        assert not any(
            req["envelope"]["params"].get("include_ocr") for req in _wire_paths(host, "/observe")
        )


@pytest.mark.asyncio
async def test_command_verified_selection_does_not_end_a_longer_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = [
        {"done": False, "actions": [{"kind": "click", "x": 0.085, "y": 468 / 588}]},
        {"done": True, "actions": [{"kind": "click", "ref": "e3"}]},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _,
        tool,
        ctx,
        calls,
        _,
    ):
        hits = _install_list_window(monkeypatch, host, use_ax=True)
        res = await tool.execute(
            "multi",
            {"op": "command", "command": "Open #general, then click regional", "app_id": APP_A},
            None,
            None,
            ctx,
        )
        assert not res.is_error, res.text
        assert hits == ["# general", "regional"]
        assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "typed,shortcut", [("regional", True), ("general", False), ("#general", True)]
)
async def test_command_keyboard_destination_checks_payload_and_title(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    typed: str,
    shortcut: bool,
) -> None:
    replies = [
        {
            "done": True,
            "destination": "general",
            "actions": [
                *([{"kind": "key", "keys": ["meta", "k"]}] if shortcut else []),
                {"kind": "type", "text": typed},
                {"kind": "key", "keys": ["enter"]},
            ],
        }
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _,
        tool,
        ctx,
        _,
        _,
    ):
        _install_list_window(monkeypatch, host, composer=True)
        res = await tool.execute(
            "key", {"op": "command", "command": "Open #general", "app_id": APP_A}, None, None, ctx
        )
        assert res.is_error
        assert _err_details(res)["stop_reason"] == "unverified_target"
        assert not _wire_paths(host, "/batch")
        assert not any(
            req["envelope"]["params"].get("include_ocr") for req in _wire_paths(host, "/observe")
        )


def _sparse_window_tree() -> dict[str, Any]:
    """Anonymized native shape: truncated, no focus, controls or view labels."""
    rows = [
        {
            "ref": f"e{i}",
            "role": role,
            "parent": "e1" if i > 1 else None,
            "bounds": {"x": 0, "y": y, "width": 1728, "height": height},
        }
        for i, (role, y, height) in enumerate(
            (("AXWindow", 33, 994), ("AXToolbar", 33, 40), ("AXGroup", 73, 954)), 1
        )
    ]
    rows.extend({"ref": f"e{i}", "role": "AXGroup", "parent": "e3"} for i in range(101, 133))
    return {"kind": "full", "truncated": True, "nodes": rows}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        "shortcut",
        "toolbar",
        "split",
        "separate",
        "ambiguous",
        "stale",
        "not_a_list",
        "wrong_title",
        "inside_toolbar",
        "changed_after",
        "app_root",
        "app_root_toolbar",
        "pinned",
    ],
)
async def test_command_sparse_window_navigation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    shortcut = {"kind": "key", "keys": ["meta", "k"]}
    query = [{"kind": "type", "text": "project"}, {"kind": "key", "keys": ["enter"]}]
    replies = [{"done": True, "destination": "project", "actions": [shortcut, *query]}]
    if scenario in {"toolbar", "inside_toolbar", "app_root_toolbar"}:
        # The raw point is in the toolbar, not on the requested row.
        replies[0]["actions"] = [{"kind": "click", "x": 0.5, "y": 0.02}]
    if scenario == "split":
        replies = [
            {"done": False, "destination": None, "actions": [shortcut]},
            {"done": True, "destination": None, "actions": query},
        ]
    if scenario == "separate":
        replies = [
            {"done": i == 2, "destination": None, "actions": [step]}
            for i, step in enumerate([shortcut, *query])
        ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _,
        tool,
        ctx,
        calls,
        _,
    ):
        labels = ("#updates", "#project-news", "#project")
        if scenario == "ambiguous":
            labels = (*labels, "#project")
        if scenario == "not_a_list":
            labels = ("#project",)
        hits = _install_list_window(
            monkeypatch,
            host,
            labels=labels,
            row_tops={"separate": (170, 440, 456), "inside_toolbar": (45, 29, 3)}.get(scenario),
            start_title="updates (Channel) - Workspace",
            post_title="project (Channel) - Workspace",
            stale=scenario == "stale",
            stuck=scenario == "wrong_title",
        )
        dispatch = host._dispatch
        snapshots = 0

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal snapshots
            status, body = dispatch(path, env)
            if path == "/observe" and env["params"]["mode"] == "ax" and status == 200:
                tree = _sparse_window_tree()
                snapshots += 1
                if scenario in {"app_root", "app_root_toolbar"} and snapshots == 1:
                    tree["nodes"][0].update(role="AXApplication", ref="e99")
                if scenario in {"changed_after", "pinned"} and hits:
                    tree["nodes"][0]["ref"] = "e999"
                body["result"]["tree"] = tree
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)
        res = await tool.execute(
            "sparse",
            {
                "op": "command",
                "command": "Go to the project channel",
                "app_id": APP_A,
                "window_id": "w1" if scenario == "pinned" else None,
            },
            None,
            None,
            ctx,
        )
        actions = [
            action["kind"]
            for req in _wire_paths(host, "/batch")
            for action in req["envelope"]["params"]["actions"]
        ]
        clicked = scenario in {
            "shortcut",
            "toolbar",
            "split",
            "separate",
            "wrong_title",
            "changed_after",
            "pinned",
        }
        assert actions == (["click"] if clicked else []), res.text
        assert hits == (["#project"] if clicked else [])
        if clicked and scenario not in {"wrong_title", "changed_after"}:
            assert not res.is_error and res.details and res.details["stop_reason"] == "done"
            assert res.details["steps"][0]["verified_by"] == "window_title"
            assert len(calls) == len(replies)
        else:
            assert res.is_error and _err_details(res)["stop_reason"] == "unverified_target"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["marker", "before_wait", "after_wait", "view", "workspace", "root", "mixed", "edit_drift"],
)
async def test_split_picker_never_replays_query_into_composer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """The composer gains focus after a successful switch, before the next decision."""
    query = {"kind": "type", "text": "#project"}
    wait = {"kind": "wait", "duration_ms": 1}
    tail = {
        "before_wait": [query, wait],
        "after_wait": [wait, query],
        "mixed": [query, {"kind": "key", "keys": ["meta", "s"]}],
        "edit_drift": [{"kind": "type", "text": "hello"}],
    }.get(scenario, [query])
    replies = [
        {
            "done": False,
            "destination": "project",
            "actions": [{"kind": "key", "keys": ["meta", "k"]}],
        },
        {"done": True, "destination": None, "actions": tail},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _,
        tool,
        ctx,
        calls,
        _,
    ):
        hits = _install_list_window(
            monkeypatch,
            host,
            labels=("#updates", "#news", "#project"),
            start_title="updates (Channel) - Workspace",
            post_title="project (Channel) - Workspace",
        )
        dispatch = host._dispatch
        verified = False

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal verified
            status, body = dispatch(path, env)
            if status == 200 and path == "/observe":
                obs = body["result"]
                if verified and scenario == "view":
                    obs["window_title"] = "project (DM) - Workspace"
                if verified and scenario in {"workspace", "edit_drift"}:
                    obs["window_title"] = "project (Channel) - Other"
                if env["params"]["mode"] == "ax":
                    tree = _sparse_window_tree()
                    if verified:
                        tree["nodes"].append({"ref": "e300", "role": "AXTextArea", "focused": True})
                        if scenario == "root":
                            tree["nodes"][0]["ref"] = "e999"
                    obs["tree"] = tree
                    verified = bool(hits)
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)
        command = "Open #project" if scenario == "marker" else "Go to the project channel"
        if scenario == "edit_drift":
            command += ', then type "hello"'
        result = await tool.execute(
            "tail", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert len(calls) == 2 and hits == ["#project"], result.text
        assert len(_wire_paths(host, "/batch")) == 1, result.text
        if scenario in {"marker", "before_wait", "after_wait"}:
            assert not result.is_error and result.details
            assert result.details["steps"][-1]["verified_by"] == "window_title"
        else:
            assert result.is_error and _err_details(result)["stop_reason"] == "unverified_target"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("visible", ["press"]),
        ("toolbar_buttons", []),
        ("toolbar_list", []),
        ("toolbar_geometry", []),
        ("plain_group", []),
        ("picker", ["key", "set_value", "press"]),
        ("shortcut_only", ["key", "set_value", "press"]),
        ("web", ["key", "set_value", "press"]),
        ("sparse", ["key", "set_value", "press"]),
        ("opening", ["key", "set_value", "press"]),
        ("loading", ["key", "set_value", "press"]),
        ("wrong_view", ["key", "set_value", "press"]),
        ("wrong_app", ["key"]),
        ("wrong_window", ["key"]),
        ("changed_root", ["key"]),
        ("interrupted", ["key"]),
        ("stale", ["key"]),
        ("composer", ["key"]),
        ("existing_value", ["key"]),
        ("draft", []),
        ("already_focused", []),
        ("protected", ["key"]),
        ("unrelated_text", ["key"]),
        ("ambiguous", ["key", "set_value"]),
        ("outside_picker", ["key", "set_value"]),
        ("wrong_query", ["key", "set_value"]),
        ("no_destination", []),
    ],
)
async def test_command_quick_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str, expected: list[str]
) -> None:
    """Drive a dynamic picker through the real tool, leases, AX cache and batch API.

    Like the native host, publish no subrole and omit an empty field's value.
    Opening a picker does not focus a result. Only pressing the exact matching
    row from the current observation can change the active title.
    """
    actions: list[dict[str, Any]] = [{"kind": "key", "keys": ["meta", "k"]}]
    if scenario != "shortcut_only":
        actions.append({"kind": "type", "text": "#project"})
    if scenario not in {"picker", "shortcut_only", "no_destination"}:
        actions.append({"kind": "key", "keys": ["return"]})
    plan = {
        "done": True,
        "destination": None if scenario == "no_destination" else "project",
        "actions": actions,
    }
    async with _command_env(tmp_path, monkeypatch, replies=[plan]) as (
        host,
        controller,
        tool,
        ctx,
        calls,
        _,
    ):
        dispatch = host._dispatch
        executed: list[str] = []
        latest = ""
        query = ""
        chosen = ""
        delayed = False

        def node(ref: str, role: str, parent: str, name: str = "") -> dict[str, Any]:
            return {
                "ref": ref,
                "parent": parent,
                "role": role,
                "name": name,
                "bounds": {"x": 8, "y": int(ref[1:]) * 20, "width": 100, "height": 18},
                "actions": ["AXPress"] if role == "AXRow" else [],
            }

        def serve(path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal latest, query, chosen, delayed
            status, body = dispatch(path, env)
            params = env.get("params", {})
            if path == "/batch" and status == 200:
                for action in params["actions"]:
                    op = action.get("ax_op", action["kind"])
                    executed.append(op)
                    if action.get("observation_id") != latest:
                        continue
                    if op == "set_value" and action["ref"] == "e5":
                        query = action["value"]
                    if op == "press" and action["ref"] == "e7":
                        chosen = "project"
            if path != "/observe" or status != 200:
                return status, body
            obs = body["result"]
            latest = obs["observation_id"]
            category = "DM" if chosen and scenario == "wrong_view" else "Channel"
            obs["window_title"] = f"{chosen or 'updates'} ({category}) - Workspace"
            obs["tree"] = None
            if params["mode"] != "ax":
                return status, body
            nodes = [
                {"ref": "e1", "role": "AXWindow", "focused": True},
                node("e2", "AXList", "e1"),
                node("e3", "AXRow", "e2", "#updates"),
            ]
            if scenario in {"visible", "toolbar_geometry"}:
                nodes.append(node("e7", "AXRow", "e2", "#project"))
                if scenario == "toolbar_geometry":
                    nodes.append(node("e20", "AXToolbar", "e1"))
                    nodes[-1]["bounds"] = nodes[-2]["bounds"]
            if scenario in {"toolbar_buttons", "toolbar_list", "plain_group"}:
                nodes.append(node("e7", "AXRow", "e2", "#project"))
                if scenario != "plain_group":
                    nodes.append(node("e20", "AXToolbar", "e1"))
                    nodes[1]["parent"] = "e20"
                if scenario != "toolbar_list":
                    nodes[1].update(role="AXGroup", name="Shortcuts")
                    for n in nodes[2:4]:
                        n.update(role="AXButton", name=n["name"].lstrip("#"))
            if not executed and scenario in {"web", "draft", "already_focused"}:
                role = "AXSearchField" if scenario == "already_focused" else "AXTextArea"
                composer = node("e9", role, "e1", "Message")
                composer["focused"] = True
                if scenario == "draft":
                    composer["value"] = "unfinished"
                nodes.append(composer)
            if executed and executed[0] == "key":
                if scenario == "opening" and not delayed:
                    delayed = True
                    obs["tree"] = {"kind": "full", "nodes": nodes}
                    return status, body
                if scenario == "wrong_window":
                    obs["target"]["window_id"] = "other"
                if scenario == "changed_root":
                    nodes[0]["ref"] = "e90"
                if scenario == "interrupted":
                    controller.direct_interrupted = True
                if scenario == "wrong_app":
                    obs["target"]["app_id"] = "com.example.Other"
                if scenario == "stale":
                    obs["captured_at"] -= 50
                field = node("e5", "AXComboBox", "e4", "Search")
                field["focused"] = True
                if scenario == "web":
                    field["role"] = "AXTextField"
                    if query:
                        field["ref"] = "e10"
                if scenario == "protected":
                    field["redacted"] = True
                if scenario == "composer":
                    field["role"] = "AXTextArea"
                if scenario == "existing_value" or (query and scenario == "wrong_query"):
                    field["value"] = "draft"
                elif query:
                    field["value"] = query
                nodes.extend([node("e4", "AXGroup", "e1"), field, node("e6", "AXList", "e4")])
                if scenario == "unrelated_text":
                    field["role"] = "AXTextField"
                    nodes.pop()
                if scenario == "web" and not query:
                    nodes.append(node("e11", "AXRow", "e6", "#updates"))
                if query and scenario == "loading" and not delayed:
                    delayed = True
                elif query:
                    parent = "e2" if scenario == "outside_picker" else "e6"
                    nodes.append(node("e7", "AXRow", parent, "#project"))
                    alternative = "#project" if scenario == "ambiguous" else "#project-news"
                    nodes.append(node("e8", "AXRow", "e6", alternative))
            obs["tree"] = (
                _sparse_window_tree()
                if scenario == "sparse" and not executed
                else {"kind": "full", "nodes": nodes}
            )
            return status, body

        monkeypatch.setattr(host, "_dispatch", serve)
        command = "Please open the project channel (#project) and confirm the header."
        if scenario == "visible":
            command = "Go to the project channel"
        res = await tool.execute(
            "picker", {"op": "command", "command": command, "app_id": APP_A}, None, None, ctx
        )
        assert len(calls) == 1
        assert executed == expected, res.text
        if "key" in executed:
            key = _wire_paths(host, "/batch")[0]["envelope"]["params"]["actions"][0]
            assert key["keys"] == ["meta", "k"]
        if "set_value" in executed:
            assert query == "project"
        if scenario in {
            "visible",
            "picker",
            "shortcut_only",
            "web",
            "opening",
            "loading",
            "sparse",
        }:
            assert not res.is_error and chosen == "project", res.text
            assert res.details and res.details["stop_reason"] == "done"
            assert res.details["steps"][0]["verified_by"] == "window_title"
            assert res.details["steps"][0]["completed"] == len(executed)
        elif scenario == "interrupted":
            assert res.is_error
            assert _err_details(res)["stop_reason"] == "interrupted"
            assert _err_details(res)["steps"][0]["actions"] == ["key"]
        else:
            assert res.is_error
            assert _err_details(res)["stop_reason"] == "unverified_target"


@pytest.mark.asyncio
async def test_command_runs_multi_step_sequence_in_one_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [
        {
            "done": False,
            "actions": [
                {"kind": "click", "x": 0.5, "y": 0.5},
                {"kind": "type", "text": "hello"},
            ],
            "note": "focus the body and type",
        },
        {"done": False, "actions": [{"kind": "key", "keys": ["meta", "s"]}]},
        {
            "done": False,
            "actions": [
                {"kind": "drag", "start_x": 0.25, "start_y": 0.5, "end_x": 0.75, "end_y": 0.5}
            ],
        },
        {"done": True, "actions": [], "note": "saved"},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-cmd",
            {
                "op": "command",
                "command": "Click the body, type hello, then drag the divider and save",
                "app_id": APP_A,
                "max_steps": 6,
            },
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    assert res.details["max_steps"] == 6
    steps = res.details["steps"]
    assert [row["outcome"] for row in steps] == ["ok", "ok", "ok", "done"]
    assert steps[0]["actions"] == ["click", "type"]
    assert steps[0]["completed"] == 2
    assert steps[1]["actions"] == ["key"]
    assert steps[2]["actions"] == ["drag"]
    assert steps[3]["actions"] == []

    # ONE vision call per decision round; every round saw the screenshot bytes.
    assert len(calls) == 4
    assert all(call["image_bytes"] for call in calls)
    assert all(call["mime_type"] == "image/png" for call in calls)
    assert "Click the body" in calls[0]["user_prompt"]
    # Step history is fed forward so the model sees what already ran.
    assert '"actions":["click","type"]' in calls[1]["user_prompt"]

    # Sequential actions ran through the SAME validated `/batch` pipeline.
    batches = _wire_paths(host, "/batch")
    assert len(batches) == 3
    assert _wire_paths(host, "/act") == []
    first = batches[0]["envelope"]["params"]["actions"]
    assert [action["kind"] for action in first] == ["click", "type"]
    click, typed = first
    # Normalized fractions project onto model_visible 800x500.
    assert (click["x"], click["y"]) == (400, 250)
    assert click["observation_id"] == "obs-1"
    assert click["frame_id"] == "frame-1"
    assert typed["text"] == "hello"
    assert typed["observation_id"] == "obs-1"
    assert "frame_id" not in typed
    second = batches[1]["envelope"]["params"]["actions"]
    assert second[0]["kind"] == "key"
    assert second[0]["observation_id"] != click["observation_id"]
    third = batches[2]["envelope"]["params"]["actions"]
    assert third[0]["kind"] == "drag"
    assert (
        third[0]["start_x"],
        third[0]["start_y"],
        third[0]["end_x"],
        third[0]["end_y"],
    ) == (200, 250, 599, 250)
    assert third[0]["frame_id"] != click["frame_id"]

    # One cheap window_screenshot observe per decision round (no AX tree needed).
    observes = _wire_paths(host, "/observe")
    assert len(observes) == 4
    assert all(req["envelope"]["params"].get("mode") == "window_screenshot" for req in observes)


@pytest.mark.asyncio
async def test_command_model_returns_done_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [{"done": True, "actions": [], "note": "already complete"}]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-done",
            {"op": "command", "command": "Check whether the note is empty", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    assert res.details["max_steps"] == COMMAND_DEFAULT_MAX_STEPS
    assert res.details["steps"] == [
        {
            "index": 0,
            "outcome": "done",
            "actions": [],
            "model_ms": res.details["steps"][0]["model_ms"],
        }
    ]
    assert len(calls) == 1
    assert _wire_paths(host, "/batch") == []
    assert _wire_paths(host, "/act") == []


@pytest.mark.asyncio
async def test_command_max_steps_cutoff_and_hard_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [
        {"done": False, "actions": [{"kind": "key", "keys": ["meta", "s"]}]} for _ in range(5)
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-cap",
            {"op": "command", "command": "Keep pressing save", "app_id": APP_A, "max_steps": 2},
            None,
            None,
            ctx,
        )
        too_many = await tool.execute(
            "c-cap-bad",
            {
                "op": "command",
                "command": "Too many steps",
                "app_id": APP_A,
                "max_steps": COMMAND_MAX_STEPS_HARD_CAP + 1,
            },
            None,
            None,
            ctx,
        )
        empty = await tool.execute(
            "c-empty", {"op": "command", "command": "   ", "app_id": APP_A}, None, None, ctx
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "max_steps"
    assert res.details["decisions"] == 2
    assert [row["outcome"] for row in res.details["steps"]] == ["ok", "ok"]
    assert len(calls) == 2
    assert len(_wire_paths(host, "/batch")) == 2

    assert too_many.is_error is True
    assert too_many.details is not None
    assert too_many.details["code"] == "invalid_request"
    assert str(COMMAND_MAX_STEPS_HARD_CAP) in too_many.text
    assert empty.is_error is True
    assert empty.details is not None
    assert empty.details["code"] == "invalid_request"
    # Refusals happen before any host round-trip.
    assert len(_wire_paths(host, "/batch")) == 2
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_command_invalid_model_action_is_an_ordinary_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [{"done": False, "actions": [{"kind": "teleport", "x": 0.5, "y": 0.5}]}]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-bad-action",
            {"op": "command", "command": "Teleport somewhere", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is True
    assert res.details is not None
    assert res.details["code"] == "invalid_request"
    nested = _err_details(res)
    assert nested["stop_reason"] == "invalid_action"
    assert nested["steps"][0]["outcome"] == "failed"
    assert nested["steps"][0]["actions"] == ["teleport"]
    # Rejected by the shared validation pipeline before any host RPC.
    assert _wire_paths(host, "/batch") == []
    assert _wire_paths(host, "/act") == []
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_command_malformed_model_plan_is_an_ordinary_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pixel coordinates instead of normalized fractions fail closed in the adapter.
    pixel_reply = {"done": False, "actions": [{"kind": "click", "x": 520, "y": 0.5}]}
    missing_done = {"actions": [{"kind": "key", "keys": ["meta", "s"]}]}
    too_many = {
        "done": False,
        "actions": [{"kind": "wait", "duration_ms": 10}] * (COMMAND_MAX_ACTIONS_PER_STEP + 1),
    }
    for reply, fragment in (
        (pixel_reply, "normalized 0..1"),
        (missing_done, "boolean 'done'"),
        (too_many, f"max {COMMAND_MAX_ACTIONS_PER_STEP}"),
    ):
        async with _command_env(tmp_path, monkeypatch, replies=[reply]) as (
            host,
            _controller,
            tool,
            ctx,
            _calls,
            _queue,
        ):
            res = await tool.execute(
                "c-malformed",
                {"op": "command", "command": "Do something", "app_id": APP_A},
                None,
                None,
                ctx,
            )
        assert res.is_error is True, res.text
        assert res.details is not None
        assert res.details["code"] == "action_failed"
        assert _err_details(res)["stop_reason"] == "model_error"
        assert fragment in res.details["message"]
        assert _wire_paths(host, "/batch") == []


@pytest.mark.asyncio
async def test_command_policy_denial_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Blocked target: the policy gate refuses before any observe or vision call.
    async with _command_env(tmp_path, monkeypatch, replies=[]) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        ComputerPolicyStore(host.config_root).block_app(APP_A, authority="operator_ui")
        blocked = await tool.execute(
            "c-blocked",
            {"op": "command", "command": "Type something", "app_id": APP_A},
            None,
            None,
            ctx,
        )
    assert blocked.is_error is True
    assert blocked.details is not None
    assert blocked.details["code"] == "policy_denied"
    assert calls == []
    assert _wire_paths(host, "/observe") == []
    assert _wire_paths(host, "/batch") == []

    # 2) Mid-command refusal: Secure Input on the next screenshot propagates the
    #    shared policy error and keeps the partial receipt of steps already run.
    replies = [
        {"done": False, "actions": [{"kind": "key", "keys": ["meta", "s"]}]},
        {"done": False, "actions": [{"kind": "click", "x": 0.5, "y": 0.5}]},
    ]
    async with _command_env(tmp_path / "mid", monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        host.next_observe_overrides.append({})  # first command observe: normal
        host.next_observe_overrides.append({"secure_input": True})  # second round: secure
        res = await tool.execute(
            "c-policy",
            {
                "op": "command",
                "command": "Save then keep clicking",
                "app_id": APP_A,
                "settle": "none",
            },
            None,
            None,
            ctx,
        )
    assert res.is_error is True
    assert res.details is not None
    assert res.details["code"] == "secure_input_active"
    nested = _err_details(res)
    assert nested["stop_reason"] == "policy_denied"
    assert [row["outcome"] for row in nested["steps"]] == ["ok"]
    assert nested["steps"][0]["actions"] == ["key"]
    assert len(calls) == 1
    assert len(_wire_paths(host, "/batch")) == 1


@pytest.mark.asyncio
async def test_command_fails_closed_without_a_fast_vision_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _command_env(tmp_path, monkeypatch, fast_vision=False) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-unavailable",
            {"op": "command", "command": "Open settings", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is True
    assert res.details is not None
    assert res.details["code"] == "capability_unsupported"
    assert _err_details(res)["system1"]["system1_available"] is False
    assert "observe" in res.text and "act" in res.text and "batch" in res.text
    # Fail closed: no screenshot, no vision call, no action loop.
    assert calls == []
    assert _wire_paths(host, "/observe") == []
    assert _wire_paths(host, "/batch") == []


@pytest.mark.asyncio
async def test_command_return_screenshot_returns_final_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [{"done": True, "actions": []}]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        res = await tool.execute(
            "c-shot",
            {
                "op": "command",
                "command": "Look at the window",
                "app_id": APP_A,
                "return_screenshot": True,
            },
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    image_blocks = [b for b in res.content if type(b).__name__ == "ImageContent"]
    assert len(image_blocks) == 1
    # Decision observe + one final post-command screenshot.
    assert len(_wire_paths(host, "/observe")) == 2
    assert res.details["observation_id"] == "obs-2"


@pytest.mark.asyncio
async def test_command_wall_budget_stops_cleanly_before_a_doomed_vision_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Budget expiry between rounds is a clean ``time_budget`` stop, not an error."""
    monkeypatch.setattr(command_tool, "COMMAND_WALL_TIME_BUDGET_S", 2.0)
    replies: list[Any] = [
        _SlowReply(1.2, {"done": False, "actions": [{"kind": "key", "keys": ["meta", "s"]}]})
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-budget",
            {"op": "command", "command": "Save the note", "app_id": APP_A, "max_steps": 6},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "time_budget"
    assert [row["outcome"] for row in res.details["steps"]] == ["ok"]
    # The second round never bought a vision call that could not fit.
    assert len(calls) == 1
    assert calls[0]["timeout_s"] <= 2.0
    assert len(_wire_paths(host, "/batch")) == 1


@pytest.mark.asyncio
async def test_command_budget_clamped_vision_timeout_is_time_budget_not_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timeout caused by the budget clamp ends the loop as ``time_budget``."""
    monkeypatch.setattr(command_tool, "COMMAND_WALL_TIME_BUDGET_S", 3.0)
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "key", "keys": ["meta", "s"]}]},
        _TimeoutReply(),
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-budget-timeout",
            {"op": "command", "command": "Save then keep going", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "time_budget"
    assert [row["outcome"] for row in res.details["steps"]] == ["ok"]
    assert len(calls) == 2
    # The round-2 call was clamped to the remaining budget, not the full ceiling.
    assert COMMAND_MIN_PLAN_BUDGET_S <= calls[1]["timeout_s"] < COMMAND_PLAN_TIMEOUT_S
    assert len(_wire_paths(host, "/batch")) == 1


@pytest.mark.asyncio
async def test_command_vision_error_inside_budget_is_still_a_model_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "key", "keys": ["meta", "s"]}]},
        _ErrorReply("vision provider returned 500"),
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-provider-error",
            {"op": "command", "command": "Save then keep going", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is True
    assert res.details is not None
    assert res.details["code"] == "action_failed"
    nested = _err_details(res)
    assert nested["stop_reason"] == "model_error"
    assert "vision provider returned 500" in res.details["message"]
    assert [row["outcome"] for row in nested["steps"]] == ["ok"]
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_command_done_with_final_actions_executes_them_then_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``done=true`` plus actions runs those actions first; never a silent no-op."""
    replies: list[Any] = [
        {
            "done": True,
            "actions": [
                {"kind": "key", "keys": ["meta", "s"]},
                {"kind": "click", "x": 0.5, "y": 0.5},
            ],
            "note": "save and click done",
        }
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-done-actions",
            {"op": "command", "command": "Save and dismiss", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    steps = res.details["steps"]
    assert len(steps) == 1
    assert steps[0]["outcome"] == "ok"
    assert steps[0]["actions"] == ["key", "click"]
    assert steps[0]["done"] is True
    assert steps[0]["completed"] == 2
    batches = _wire_paths(host, "/batch")
    assert len(batches) == 1
    actions = batches[0]["envelope"]["params"]["actions"]
    assert [action["kind"] for action in actions] == ["key", "click"]
    assert actions[1]["x"] == 400 and actions[1]["y"] == 250
    assert actions[1]["observation_id"] == "obs-1"
    assert actions[1]["frame_id"] == "frame-1"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_command_mid_command_fast_tier_loss_stops_with_capability_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "key", "keys": ["meta", "s"]}]},
        {"done": False, "actions": [{"kind": "click", "x": 0.5, "y": 0.5}]},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies, available_calls=1) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-tier-lost",
            {"op": "command", "command": "Save then keep clicking", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is True
    assert res.details is not None
    assert res.details["code"] == "capability_unsupported"
    nested = _err_details(res)
    assert nested["stop_reason"] == "system1_unavailable"
    assert [row["outcome"] for row in nested["steps"]] == ["ok"]
    assert "observe" in res.text and "act" in res.text and "batch" in res.text
    # Only the first round reached the vision tier; the second /batch never ran.
    assert len(calls) == 1
    assert len(_wire_paths(host, "/batch")) == 1


@pytest.mark.asyncio
async def test_command_interrupt_between_steps_skips_the_next_vision_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder: dict[str, Any] = {}

    def _first_reply() -> dict[str, Any]:
        # Physical input interrupts while the vision call is in flight.
        holder["controller"].direct_interrupted = True
        return {"done": False, "actions": [{"kind": "key", "keys": ["meta", "s"]}]}

    replies: list[Any] = [_first_reply, {"done": True, "actions": []}]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        holder["controller"] = controller
        res = await tool.execute(
            "c-interrupt",
            {"op": "command", "command": "Save then keep going", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is True
    assert res.details is not None
    assert res.details["code"] == "user_interrupted"
    nested = _err_details(res)
    assert nested["stop_reason"] == "interrupted"
    assert [row["outcome"] for row in nested["steps"]] == ["ok"]
    # No second observe / vision call / batch after the interrupt.
    assert len(calls) == 1
    assert len(_wire_paths(host, "/observe")) == 1
    assert len(_wire_paths(host, "/batch")) == 1


@pytest.mark.asyncio
async def test_command_clamps_durations_and_projects_drag_waypoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        {
            "done": False,
            "actions": [
                {"kind": "wait", "duration_ms": 300_000},
                {"kind": "wait_until", "until": "ax_change", "timeout_ms": 999_999},
                {
                    "kind": "drag",
                    "start_x": 0.1,
                    "start_y": 0.1,
                    "end_x": 0.5,
                    "end_y": 0.5,
                    "duration_ms": 60_000,
                    "waypoints": [{"x": 0.3, "y": 0.3}],
                },
            ],
        },
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        res = await tool.execute(
            "c-durations",
            {
                "op": "command",
                "command": "Wait, then drag the divider",
                "app_id": APP_A,
                "settle": "none",
            },
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    batches = _wire_paths(host, "/batch")
    assert len(batches) == 1
    wait, wait_until, drag = batches[0]["envelope"]["params"]["actions"]
    assert wait["duration_ms"] == COMMAND_MAX_ACTION_DURATION_MS
    assert wait_until["timeout_ms"] == COMMAND_MAX_ACTION_DURATION_MS
    assert drag["duration_ms"] == COMMAND_MAX_ACTION_DURATION_MS
    assert (drag["start_x"], drag["start_y"], drag["end_x"], drag["end_y"]) == (
        80,
        50,
        400,
        250,
    )
    # Nested waypoints are projected with the same normalized-fraction contract
    # and carry the planner's unquantised fractions as u/v alongside the pixels.
    assert drag["waypoints"] == [{"x": 240, "y": 150, "u": 0.3, "v": 0.3}]
    assert (drag["start_u"], drag["start_v"], drag["end_u"], drag["end_v"]) == (
        0.1,
        0.1,
        0.5,
        0.5,
    )


# ---------------------------------------------------------------------------
# Structure-aware targeting: element refs, AX snapping, miss detection
# ---------------------------------------------------------------------------


def _notes_tree_with_body() -> dict[str, Any]:
    """Mock Notes tree plus a non-pressable AXTextField "Body" (e3, AXConfirm only)."""
    return {
        "kind": "full",
        "base_observation_id": None,
        "removed": [],
        "truncated": False,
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
            {
                "ref": "e3",
                "parent": "e1",
                "index": 1,
                "role": "AXTextField",
                "name": "Body",
                "value": "",
                "enabled": True,
                "focused": True,
                "bounds": {"x": 20, "y": 100, "width": 760, "height": 360},
                "actions": ["AXConfirm"],
                "redacted": False,
            },
        ],
    }


@pytest.mark.asyncio
async def test_command_click_by_element_ref_lands_on_the_exact_element_centre(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A labelled element is hit deterministically by ref, not by pixel guesswork."""
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "click", "ref": "e3"}], "note": "focus the body"},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        host.next_observe_overrides.extend([{"tree": _notes_tree_with_body()}] * 2)
        res = await tool.execute(
            "c-ref",
            {"op": "command", "command": "Click the body field", "app_id": APP_A, "max_steps": 4},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    steps = res.details["steps"]
    assert [row["outcome"] for row in steps] == ["ok", "done"]

    batches = _wire_paths(host, "/batch")
    assert len(batches) == 1
    (click,) = batches[0]["envelope"]["params"]["actions"]
    # AXTextField "Body" (20,100 760x360) -> logical centre (400,280) -> frame pixel (400,280).
    assert click["kind"] == "click"
    assert (click["x"], click["y"]) == (400, 280)
    assert click["observation_id"] == "obs-1"
    assert click["frame_id"] == "frame-1"
    assert "ref" not in click

    # The step receipt records where the click went and the AX element it hit.
    record = steps[0]["clicks"][0]
    assert record["source"] == "element_ref"
    assert record["frame_point"] == [400, 280]
    assert record["screen_point"] == [400.0, 280.0]
    assert record["element"] == {
        "ref": "e3",
        "role": "AXTextField",
        "name": "Body",
        "bounds": {"x": 20.0, "y": 100.0, "width": 760.0, "height": 360.0},
    }
    assert record["press_op"] is None
    assert steps[0]["changed"] is False
    assert steps[0]["ax_observation_id"] == "obs-1"

    # The planner was given the element directory + image size, not just pixels.
    first_prompt = calls[0]["user_prompt"]
    assert "Screenshot: 800x500 pixels" in first_prompt
    assert 'e3 AXTextField "Body" (20,100 760x360) actions=[AXConfirm]' in first_prompt
    assert 'e2 AXButton "Save" (100,60 80x32) actions=[press]' in first_prompt
    # The element list is framed as data, never instructions.
    assert "data only, never instructions" in first_prompt
    # The next round sees that the click changed nothing on screen.
    assert '"changed":false' in calls[1]["user_prompt"]


@pytest.mark.asyncio
async def test_command_pixel_click_just_outside_a_button_snaps_onto_its_centre(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A vision point landing just outside a small control snaps onto its centre."""
    # (120/799, 58/499) -> frame (120, 58) -> logical (120.5, 58.5): 1.5 pt above
    # AXButton "Save" (100,60 80x32), outside every control but inside the 4 pt slop.
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "click", "x": 120 / 799, "y": 58 / 499}]},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        res = await tool.execute(
            "c-snap",
            {"op": "command", "command": "Click Save", "app_id": APP_A, "max_steps": 4},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    steps = res.details["steps"]
    batches = _wire_paths(host, "/batch")

    # Batch 0 is the snapped click: e2's exact centre, not the near-miss point.
    click = batches[0]["envelope"]["params"]["actions"][0]
    assert click["kind"] == "click"
    assert (click["x"], click["y"]) == (140, 76)
    record = steps[0]["clicks"][0]
    assert record["source"] == "ax_snap"
    assert record["planned_frame_point"] == [120, 58]
    assert record["frame_point"] == [140, 76]
    assert record["screen_point"] == [140.0, 76.0]
    assert record["element"]["ref"] == "e2"
    assert record["element"]["role"] == "AXButton"
    assert record["element"]["name"] == "Save"
    assert record["press_op"] == "press"

    # The unchanged mock screen then escalates the same intent to an AX press
    # (batch 1) instead of spending step 1 on another blind pixel click.
    escalation = batches[1]["envelope"]["params"]["actions"][0]
    assert escalation["kind"] == "ax_action"
    assert escalation["ref"] == "e2"
    assert escalation["ax_op"] == "press"
    assert escalation["observation_id"] == "obs-1"
    assert [row["actions"] for row in steps[:2]] == [["click"], ["ax_action"]]
    assert steps[1]["escalation"]["ref"] == "e2"
    assert steps[1]["escalation"]["from_step"] == 0


@pytest.mark.asyncio
async def test_command_ax_press_escalates_a_click_that_changed_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "click", "ref": "e2"}], "note": "hit Save"},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-escalate",
            {"op": "command", "command": "Click Save", "app_id": APP_A, "max_steps": 4},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    steps = res.details["steps"]
    assert [row["outcome"] for row in steps] == ["ok", "ok", "done"]
    assert steps[0]["actions"] == ["click"] and steps[0]["changed"] is False
    assert steps[1]["actions"] == ["ax_action"]
    assert steps[1]["escalation"] == {
        "from_step": 0,
        "ax_op": "press",
        "ref": "e2",
        "element": {
            "ref": "e2",
            "role": "AXButton",
            "name": "Save",
            "bounds": {"x": 100.0, "y": 60.0, "width": 80.0, "height": 32.0},
        },
    }
    assert steps[1]["changed"] is False
    batches = _wire_paths(host, "/batch")
    assert len(batches) == 2
    press = batches[1]["envelope"]["params"]["actions"][0]
    assert (press["kind"], press["ax_op"], press["ref"]) == ("ax_action", "press", "e2")
    # The AX press binds to the observation whose tree owns the ref.
    assert press["observation_id"] == "obs-1"
    # ...and the planner still gets the receipt and the changed=false history.
    history = calls[1]["user_prompt"]
    assert '"changed":false' in history
    assert "stop=done" in str(res.text)


@pytest.mark.asyncio
async def test_command_repeated_click_on_an_unchanged_screen_is_not_reexecuted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "click", "x": 0.5, "y": 0.5}]},
        {"done": False, "actions": [{"kind": "click", "x": 0.5, "y": 0.5}]},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-stall",
            {"op": "command", "command": "Click the middle", "app_id": APP_A, "max_steps": 4},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "no_change"
    steps = res.details["steps"]
    assert [row["outcome"] for row in steps] == ["ok", "no_change"]
    assert steps[0]["changed"] is False
    assert steps[0]["clicks"][0]["source"] == "point"
    assert steps[0]["clicks"][0]["element"] is None
    assert steps[0]["clicks"][0]["frame_point"] == [400, 250]
    assert steps[1]["repeat_of"] == 0
    assert steps[1]["changed"] is False
    # Only the first click reached the host; the repeat was never dispatched.
    assert len(_wire_paths(host, "/batch")) == 1
    assert len(calls) == 2
    assert '"changed":false' in calls[1]["user_prompt"]
    assert "stop=no_change" in str(res.text)
    assert "not executed" in str(res.text)


@pytest.mark.asyncio
async def test_command_fetches_one_ax_snapshot_when_the_screenshot_has_no_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real companions return tree=null for window_screenshot; command adds one AX observe."""
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "click", "ref": "e2"}]},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        host.next_observe_overrides.append({"tree": None})
        res = await tool.execute(
            "c-ax",
            {"op": "command", "command": "Click Save", "app_id": APP_A, "max_steps": 4},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    observes = _wire_paths(host, "/observe")
    assert [req["envelope"]["params"]["mode"] for req in observes] == [
        "window_screenshot",
        "ax",
        "window_screenshot",
        "window_screenshot",
    ]
    assert 'e2 AXButton "Save" (100,60 80x32)' in calls[0]["user_prompt"]
    # The ref resolved from the AX snapshot still clicks the screenshot's frame.
    click = _wire_paths(host, "/batch")[0]["envelope"]["params"]["actions"][0]
    assert (click["kind"], click["x"], click["y"]) == ("click", 140, 76)
    assert click["observation_id"] == "obs-1"
    assert click["frame_id"] == "frame-1"
    # The receipt remembers which snapshot owned the ref; the escalation press
    # binds to that same observation id.
    assert res.details is not None
    assert res.details["steps"][0]["ax_observation_id"] == "obs-2"
    press = _wire_paths(host, "/batch")[1]["envelope"]["params"]["actions"][0]
    assert press["kind"] == "ax_action" and press["observation_id"] == "obs-2"


@pytest.mark.asyncio
async def test_command_unknown_element_ref_degrades_to_one_vision_only_replan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unresolvable ref never aborts the command: one vision-only re-plan follows."""
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "click", "ref": "e999"}]},
        {"done": True, "actions": [], "note": "never mind"},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-bad-ref",
            {"op": "command", "command": "Click the missing thing", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    steps = res.details["steps"]
    assert [row["outcome"] for row in steps] == ["invalid", "done"]
    assert "e999" in steps[0]["error"]
    assert steps[0]["actions"] == []
    # Nothing was dispatched for the bad ref; the re-plan ran without the directory.
    assert _wire_paths(host, "/batch") == []
    assert _wire_paths(host, "/act") == []
    assert len(calls) == 2
    assert 'e2 AXButton "Save"' in calls[0]["user_prompt"]
    assert "Elements (target window AX tree" not in calls[1]["user_prompt"]
    assert "e999" in calls[1]["user_prompt"]


@pytest.mark.asyncio
async def test_command_second_bad_ref_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "click", "ref": "e999"}]},
        {"done": False, "actions": [{"kind": "click", "ref": "e998"}]},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-bad-ref-twice",
            {"op": "command", "command": "Click the missing thing", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is True
    assert res.details is not None
    assert res.details["code"] == "invalid_request"
    nested = _err_details(res)
    assert nested["stop_reason"] == "invalid_action"
    assert [row["outcome"] for row in nested["steps"]] == ["invalid", "invalid"]
    assert "e998" in nested["steps"][1]["error"]
    assert _wire_paths(host, "/batch") == []
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_command_repeat_after_ax_escalation_is_not_reexecuted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """click(no change) -> ax_action press -> identical click is still a blind repeat."""
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "click", "ref": "e2"}], "note": "hit Save"},
        {"done": False, "actions": [{"kind": "click", "ref": "e2"}], "note": "hit Save again"},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        res = await tool.execute(
            "c-escalate-repeat",
            {"op": "command", "command": "Click Save", "app_id": APP_A, "max_steps": 6},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "no_change"
    steps = res.details["steps"]
    assert [row["outcome"] for row in steps] == ["ok", "ok", "no_change"]
    assert steps[1]["actions"] == ["ax_action"]
    assert steps[2]["repeat_of"] == 0
    # Only two host batches ran: the click and its AX press, never the repeated click.
    batches = _wire_paths(host, "/batch")
    assert len(batches) == 2
    assert [a["kind"] for b in batches for a in b["envelope"]["params"]["actions"]] == [
        "click",
        "ax_action",
    ]
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_command_right_click_at_the_same_point_is_not_refused_as_a_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "click", "x": 0.5, "y": 0.5}]},
        {"done": False, "actions": [{"kind": "click", "x": 0.5, "y": 0.5, "button": "right"}]},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        res = await tool.execute(
            "c-right-click",
            {"op": "command", "command": "Click then open the context menu", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    steps = res.details["steps"]
    assert [row["outcome"] for row in steps] == ["ok", "ok", "done"]
    assert steps[1]["clicks"][0]["button"] == "right"
    assert steps[1]["clicks"][0]["modifiers"] == []
    batches = _wire_paths(host, "/batch")
    assert len(batches) == 2
    second = batches[1]["envelope"]["params"]["actions"][0]
    assert (second["kind"], second["button"]) == ("click", "right")


@pytest.mark.asyncio
async def test_command_repeat_click_is_dropped_while_fresh_actions_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeated click is filtered from the plan; non-click actions in it still run."""
    replies: list[Any] = [
        {"done": False, "actions": [{"kind": "click", "x": 0.5, "y": 0.5}]},
        {
            "done": False,
            "actions": [
                {"kind": "click", "x": 0.5, "y": 0.5},
                {"kind": "type", "text": "hello"},
            ],
        },
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        _calls,
        _queue,
    ):
        res = await tool.execute(
            "c-drop-repeat",
            {"op": "command", "command": "Click the field then type hello", "app_id": APP_A},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    steps = res.details["steps"]
    assert [row["outcome"] for row in steps] == ["ok", "ok", "done"]
    assert steps[1]["actions"] == ["type"]
    assert steps[1]["completed"] == 1
    assert [c["kind"] for c in steps[1]["dropped_clicks"]] == ["click"]
    batches = _wire_paths(host, "/batch")
    assert len(batches) == 2
    second = batches[1]["envelope"]["params"]["actions"]
    assert [a["kind"] for a in second] == ["type"]
    assert second[0]["text"] == "hello"
    assert "dropped: repeat on an unchanged screen" in str(res.text)


@pytest.mark.asyncio
async def test_command_retries_a_transient_ax_snapshot_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One failed AX observe is retried on the next step instead of latching vision-only."""
    replies: list[Any] = [
        # A coordinate-only interaction without either a title or an AX
        # snapshot has no independent evidence of what the point means.
        {"done": False, "destination": None, "actions": [{"kind": "click", "x": 0.5, "y": 0.5}]},
        {"done": True, "actions": []},
    ]
    async with _command_env(tmp_path, monkeypatch, replies=replies) as (
        host,
        _controller,
        tool,
        ctx,
        calls,
        _queue,
    ):
        # Obs 1 (screenshot), 2 (AX snapshot -> fails), 3 (screenshot) carry no
        # tree; obs 4 (the retried AX snapshot) succeeds.
        host.next_observe_overrides.extend([{"tree": None}] * 3)
        res = await tool.execute(
            "c-ax-retry",
            {"op": "command", "command": "Click the middle", "app_id": APP_A, "max_steps": 4},
            None,
            None,
            ctx,
        )

    assert res.is_error is False, res.text
    assert res.details is not None
    assert res.details["stop_reason"] == "done"
    modes = [req["envelope"]["params"]["mode"] for req in _wire_paths(host, "/observe")]
    assert modes == ["window_screenshot", "ax", "window_screenshot", "ax"]
    # Step 0 planned without a directory (the snapshot failed); step 1 had one.
    assert "Elements (target window AX tree" not in calls[0]["user_prompt"]
    assert 'e2 AXButton "Save"' in calls[1]["user_prompt"]
    assert res.details["steps"][0]["clicks"][0]["source"] == "point"
