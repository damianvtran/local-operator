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
from tests.computer_use.conftest import MockComputerHostServer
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
    # Nested waypoints are projected with the same normalized-fraction contract.
    assert drag["waypoints"] == [{"x": 240, "y": 150}]
