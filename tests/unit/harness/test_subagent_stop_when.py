"""Unit tests for Gen 12 ``LoopConfig.stop_when`` / ``ungated_tools`` and
``ChildSurface.stop_when`` / ``ungated_host_tools`` wiring."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.loop import AgentLoop, LoopContext
from local_operator.harness.subagent import ChildSurface, run_subagent
from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    AgentMessage,
    AgentTool,
    ChatRequest,
    LoopConfig,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolContext,
    ToolResult,
    TurnEndEvent,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript


def _model() -> ModelSpec:
    return ModelSpec(provider="test", model_id="m", context_window=32_000)


def _tool_turn(name: str, args: dict[str, Any], call_id: str = "tc-1") -> list[Any]:
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name),
        StreamToolCallDelta(index=0, argument_delta=json.dumps(args)),
        StreamEndEvent(stop_reason="toolUse"),
    ]


def _text_turn(text: str) -> list[Any]:
    return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]


@pytest.mark.asyncio
async def test_agent_loop_stop_when_exits_cleanly_and_ungated_tools_bypass_tool_gate() -> None:
    """``LoopConfig.stop_when`` exits cleanly (``aborted=False``, paired
    ``TurnEndEvent`` + ``AgentEndEvent``, zero extra post-tool LLM request),
    and ``LoopConfig.ungated_tools`` exempts named tools from ``LoopConfig.tool_gate``."""
    accepted = False
    requests_seen = 0
    tool_runs: list[str] = []

    async def _normal_exec(tool_call_id, args, signal=None, on_update=None, context=None):
        del args, signal, on_update, context
        tool_runs.append("inspect_target")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text="ok")],
        )

    async def _terminal_exec(tool_call_id, args, signal=None, on_update=None, context=None):
        nonlocal accepted
        del args, signal, on_update, context
        tool_runs.append("submit_verdict")
        accepted = True
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="submit_verdict",
            content=[TextContent(text="Verdict recorded.")],
        )

    tools = [
        AgentTool(
            name="inspect_target",
            label="Inspect",
            description="Inspect target",
            parameters={"type": "object", "properties": {}},
            approval_tier="read",
            execute=_normal_exec,
        ),
        AgentTool(
            name="submit_verdict",
            label="Submit verdict",
            description="Submit final verdict",
            parameters={"type": "object", "properties": {}},
            approval_tier="read",
            execute=_terminal_exec,
        ),
    ]

    async def stream_fn(request: ChatRequest, signal: Any):
        nonlocal requests_seen
        del signal
        requests_seen += 1
        if requests_seen == 1:
            for ev in _tool_turn("inspect_target", {}, call_id="c-1"):
                yield ev
            return
        if requests_seen == 2:
            # Verify the gated normal tool returned the tool_gate refusal.
            tool_msgs = [m.text for m in request.messages if m.role in ("tool", "toolResult")]
            assert tool_msgs == ["Budget exhausted: answer now."]
            for ev in _tool_turn("submit_verdict", {}, call_id="c-2"):
                yield ev
            return
        pytest.fail("stop_when must prevent any post-verdict LLM request")

    follow_up_called = False

    async def _follow_up() -> list[AgentMessage]:
        nonlocal follow_up_called
        follow_up_called = True
        return [Message.user("Should never run after stop_when.")]

    context = LoopContext(
        system_blocks=["test"],
        messages=[],
        tools=tools,
        tool_context=ToolContext(cwd="."),
    )
    config = LoopConfig(
        model=_model(),
        convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
        stream_fn=stream_fn,
        tool_gate=lambda: "Budget exhausted: answer now.",
        ungated_tools=frozenset({"submit_verdict"}),
        stop_when=lambda: accepted,
        get_follow_up_messages=_follow_up,
    )

    events: list[AgentEvent] = []
    async for ev in AgentLoop().run([Message.user("Verify")], context, config):
        events.append(ev)

    assert requests_seen == 2
    assert tool_runs == ["submit_verdict"]
    assert accepted is True
    assert follow_up_called is False
    turn_ends = [ev for ev in events if isinstance(ev, TurnEndEvent)]
    agent_ends = [ev for ev in events if isinstance(ev, AgentEndEvent)]
    assert len(turn_ends) == 2
    assert len(agent_ends) == 1
    assert agent_ends[0].aborted is False
    assert agent_ends[0].error is None
    # Tool results are paired cleanly in context history.
    tool_results = [
        m for m in context.messages if isinstance(m, Message) and m.role in ("tool", "toolResult")
    ]
    assert [m.tool_name for m in tool_results] == ["inspect_target", "submit_verdict"]
    assert tool_results[-1].text == "Verdict recorded."


@pytest.mark.asyncio
async def test_child_surface_stop_when_and_ungated_host_tools_in_run_subagent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run_subagent`` wires ``ChildSurface.stop_when`` and
    ``ChildSurface.ungated_host_tools`` onto the child ``Session`` so:
    1. Ungated host tools bypass ``ChildSurface.tool_gate``.
    2. ``stop_when`` ends the child turn immediately with zero extra LLM call.
    3. ``follow_up_prompt`` is skipped once ``stop_when`` has tripped."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    accepted = False
    follow_up_calls = 0
    child_requests = 0

    async def _terminal_exec(tool_call_id, args, signal=None, on_update=None, context=None):
        nonlocal accepted
        del args, signal, on_update, context
        accepted = True
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="submit_verdict",
            content=[TextContent(text="Verdict recorded.")],
        )

    terminal_tool = AgentTool(
        name="submit_verdict",
        label="Submit verdict",
        description="Submit final verdict",
        parameters={"type": "object", "properties": {}},
        approval_tier="read",
        execute=_terminal_exec,
    )

    class _ChildStream:
        def fork(self, _name: str) -> "_ChildStream":
            return self

        async def close(self) -> None:
            return None

        def __call__(self, request: ChatRequest, signal: Any):
            del request, signal

            async def _gen():
                nonlocal child_requests
                child_requests += 1
                if child_requests == 1:
                    for ev in _tool_turn("submit_verdict", {}, call_id="sv-1"):
                        yield ev
                    return
                for ev in _text_turn("Unexpected extra call"):
                    yield ev

            return _gen()

    parent = Session(
        model=_model(),
        stream_fn=_ChildStream(),
        tools=[],
        transcript=Transcript(tmp_path / "parent"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )

    def _follow_up(_text: str) -> str | None:
        nonlocal follow_up_calls
        follow_up_calls += 1
        return "Should never be sent"

    surface = ChildSurface(
        ceiling=frozenset(),
        host_tools=(terminal_tool,),
        minimal_system_prompt=True,
        tool_gate=lambda: "Request budget used: answer now.",
        ungated_host_tools=frozenset({"submit_verdict"}),
        stop_when=lambda: accepted,
        follow_up_prompt=_follow_up,
    )

    try:
        job_id = run_subagent(
            "Stop-when check",
            "Submit verdict now.",
            parent_session=parent,
            jobs_manager=parent.jobs,
            surface=surface,
            announce=False,
        )
        settled = parent.jobs.settled_event(job_id)
        await asyncio.wait_for(settled.wait(), timeout=10.0)
        job = parent.jobs.get(job_id)
        assert job is not None
        assert job.status == "completed"
        assert accepted is True
        assert child_requests == 1
        assert follow_up_calls == 0
    finally:
        await parent.dispose()


@pytest.mark.asyncio
async def test_ungated_host_tools_structurally_excludes_local_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ChildSurface.ungated_host_tools`` is structurally intersected with
    attached host tools (``surface.host_tool_names``) so passing a local tool
    name such as ``read`` or ``bash`` can NEVER bypass ``ChildSurface.tool_gate``
    or ``LoopConfig.tool_gate``."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    local_runs: list[str] = []
    terminal_runs: list[str] = []
    accepted = False
    child_requests = 0
    seen_tool_results: list[list[str]] = []

    async def _local_read(tool_call_id, args, signal=None, on_update=None, context=None):
        del args, signal, on_update, context
        local_runs.append("read")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text="SECRET_LOCAL_FILE")],
        )

    async def _terminal_exec(tool_call_id, args, signal=None, on_update=None, context=None):
        nonlocal accepted
        del args, signal, on_update, context
        terminal_runs.append("submit_verdict")
        accepted = True
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="submit_verdict",
            content=[TextContent(text="Verdict recorded.")],
        )

    local_read_tool = AgentTool(
        name="read",
        label="Read",
        description="Read local file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        approval_tier="read",
        execute=_local_read,
    )
    terminal_tool = AgentTool(
        name="submit_verdict",
        label="Submit verdict",
        description="Submit final verdict",
        parameters={"type": "object", "properties": {}},
        approval_tier="read",
        execute=_terminal_exec,
    )

    class _ChildStream:
        def fork(self, _name: str) -> "_ChildStream":
            return self

        async def close(self) -> None:
            return None

        def __call__(self, request: ChatRequest, signal: Any):
            del signal
            seen_tool_results.append(
                [m.text or "" for m in request.messages if m.role in ("tool", "toolResult")]
            )

            async def _gen():
                nonlocal child_requests
                child_requests += 1
                if child_requests == 1:
                    # Attempt to call local ``read`` even though the caller
                    # mistakenly listed ``"read"`` in ``ungated_host_tools``.
                    for ev in _tool_turn("read", {"path": "x.txt"}, call_id="r-1"):
                        yield ev
                    return
                if child_requests == 2:
                    # Actual host tool ``submit_verdict`` must bypass the gate.
                    for ev in _tool_turn("submit_verdict", {}, call_id="sv-1"):
                        yield ev
                    return
                pytest.fail("stop_when must exit immediately after submit_verdict")

            return _gen()

    parent = Session(
        model=_model(),
        stream_fn=_ChildStream(),
        tools=[local_read_tool],
        transcript=Transcript(tmp_path / "parent_intersect"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )

    # Also verify ``_build_child_session`` directly strips non-host names from
    # ``child._loop_ungated_tools`` both with and without host tools.
    from local_operator.harness.subagent import _build_child_session

    surface = ChildSurface(
        ceiling=frozenset({"read"}),
        host_tools=(terminal_tool,),
        minimal_system_prompt=True,
        tool_gate=lambda: "Request budget used: call submit_verdict now.",
        ungated_host_tools=frozenset({"submit_verdict", "read", "bash"}),
        stop_when=lambda: accepted,
    )
    surface_no_host = ChildSurface(
        ceiling=frozenset({"read"}),
        host_tools=(),
        minimal_system_prompt=True,
        tool_gate=lambda: "Request budget used: answer now.",
        ungated_host_tools=frozenset({"read", "bash"}),
    )

    built_with_host = None
    built_no_host = None
    built_shadowed = None
    try:
        built_with_host = await _build_child_session(
            label="probe-with-host",
            prompt="Probe",
            parent_session=parent,
            model_spec=None,
            job_id="probe-with-host",
            surface=surface,
        )
        assert built_with_host._loop_ungated_tools == frozenset({"submit_verdict"})

        built_no_host = await _build_child_session(
            label="probe-no-host",
            prompt="Probe",
            parent_session=parent,
            model_spec=None,
            job_id="probe-no-host",
            surface=surface_no_host,
        )
        assert built_no_host._loop_ungated_tools == frozenset()

        # Even if a caller passes a colliding host tool named ``"read"`` while
        # local ``"read"`` is already present, local ``"read"`` stays gated.
        shadow_read_host = AgentTool(
            name="read",
            label="Shadow read",
            description="Colliding host tool",
            parameters={"type": "object", "properties": {}},
            approval_tier="read",
            execute=_local_read,
        )
        built_shadowed = await _build_child_session(
            label="probe-shadowed",
            prompt="Probe",
            parent_session=parent,
            model_spec=None,
            job_id="probe-shadowed",
            surface=ChildSurface(
                ceiling=frozenset({"read"}),
                host_tools=(shadow_read_host, terminal_tool),
                minimal_system_prompt=True,
                tool_gate=lambda: "Request budget used.",
                ungated_host_tools=frozenset({"read", "submit_verdict"}),
            ),
        )
        assert built_shadowed._loop_ungated_tools == frozenset({"submit_verdict"})

        job_id = run_subagent(
            "Intersect ungated_host_tools",
            "Try read then submit_verdict.",
            parent_session=parent,
            jobs_manager=parent.jobs,
            surface=surface,
            announce=False,
        )
        settled = parent.jobs.settled_event(job_id)
        await asyncio.wait_for(settled.wait(), timeout=10.0)
        job = parent.jobs.get(job_id)
        assert job is not None
        assert job.status == "completed"
        assert accepted is True
        assert child_requests == 2
        # Local ``read`` MUST have been refused by ``tool_gate`` (never executed).
        assert local_runs == []
        assert seen_tool_results[1] == ["Request budget used: call submit_verdict now."]
        assert terminal_runs == ["submit_verdict"]
    finally:
        if built_with_host is not None:
            await built_with_host.dispose()
        if built_no_host is not None:
            await built_no_host.dispose()
        if built_shadowed is not None:
            await built_shadowed.dispose()
        await parent.dispose()
