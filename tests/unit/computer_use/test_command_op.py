"""``computer(op='command')``: ONE natural-language command, System 1 plans bounded steps.

A scripted fast-vision adapter stands in for the System 1 vision call so the
whole loop runs against the real loopback mock host (observe -> plan -> the
shared ``batch`` pipeline) with no network.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Sequence
from typing import TypeAlias
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.system1 import COMMAND_MAX_ACTIONS_PER_STEP, System1VisualAdapter
from local_operator.computer_use.tool import (
    COMMAND_DEFAULT_MAX_STEPS,
    COMMAND_MAX_STEPS_HARD_CAP,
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
    list[dict[str, Any]],
]


def _command_adapter(
    replies: Sequence[Any],
    *,
    config_dir: Path,
) -> tuple[System1VisualAdapter, list[dict[str, Any]], list[dict[str, Any]]]:
    """System1 adapter whose per-step vision call returns the next scripted reply."""
    queue = list(replies)
    calls: list[dict[str, Any]] = []
    adapter = System1VisualAdapter(config_dir=config_dir, session_id="sess-command")
    adapter._vision_model_spec = lambda: FakeVisionSpec()  # type: ignore[method-assign]

    async def _fake_run_vision_json(
        *,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes | None,
        mime_type: str,
        timeout_s: float,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], float | None, str | None]:
        calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "image_bytes": image_bytes,
                "mime_type": mime_type,
                "timeout_s": timeout_s,
            }
        )
        payload = queue.pop(0) if queue else {"done": True, "actions": []}
        return payload, [{"vendor": FakeVisionSpec.provider}], 0.0, None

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
) -> AsyncIterator[_CommandEnv]:
    root = tmp_path / "config"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    host = MockComputerHostServer(root)
    calls: list[dict[str, Any]] = []
    queue: list[dict[str, Any]] = list(replies or [])
    if fast_vision:
        adapter, calls, queue = _command_adapter(queue, config_dir=root)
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
