"""Turn-boundary tool-surface refresh on install-generation changes.

Incident (2026-12-16, 0.126.5 -> 0.127.1):
    A long-lived session started on generation ``0.126.5`` kept its
    construction-time ``AgentTool`` surface after ``~/.local/share/lop/current``
    moved to ``20261217T043230Z-0.127.1``, which added ``scan_before: str | None``
    to ``sessions(op='peek')``. On subsequent turns the session still validated
    against the pre-update schema and refused:

        sessions(op='peek', session='59b1f39ac5ee', peer='lop-remote-node-2',
                 query='scan_before', steps=4, scan_before='1147228:bbe3bc70739b')
        -> {"__fault": "invalid_arguments"},
           "`scan_before` is not a sessions parameter. `peek` takes: ..."

These tests pin :meth:`Session._reconcile_generation_tools` at the turn
boundary:
1. A resolved generation or version move rebuilds the session's builtin
   ``AgentTool`` schemas/descriptions/executors for the NEXT turn (new
   parameters appear, removed parameters disappear) without disturbing session
   state, in-flight approvals, running jobs, MCP tools, pruned tools, or
   declared op-scopes.
2. Negative control: with no generation change (or a transient ``readlink``
   miss during symlink rename), ``create_tools`` is not called and the cached
   ``AgentTool`` instances are reused verbatim (zero per-turn model churn).
"""

from __future__ import annotations

import asyncio
import json
import os
from collections import deque
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field, create_model

from local_operator import update as update_mod
from local_operator.harness.types import (
    FAULT_INVALID_ARGUMENTS,
    FAULT_KEY,
    AbortSignal,
    AgentTool,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolContext,
    ToolExecutionEndEvent,
    ToolResult,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools import registry as tool_registry
from local_operator.variables import VariableStore

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)


class RecordingStream:
    """Records every provider request and plays scripted tool calls."""

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []
        self.calls: deque[tuple[str, dict[str, Any]]] = deque()

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)

        async def gen():
            if self.calls:
                name, args = self.calls.popleft()
                yield StreamToolCallDelta(
                    index=0,
                    id=f"c{len(self.requests)}",
                    name=name,
                    argument_delta=json.dumps(args),
                )
                yield StreamEndEvent(stop_reason="toolUse")
                return
            yield StreamTextDelta(delta="ok")
            yield StreamEndEvent(stop_reason="stop")

        return gen()


def _make_generation(root: Path, name: str, version: str) -> Path:
    """Create a minimal generation tree whose dist-info reports ``version``."""
    gen = root / "generations" / name
    dist_info = (
        gen
        / "tools"
        / "local-operator"
        / "lib"
        / "python3.14"
        / "site-packages"
        / f"local_operator-{version}.dist-info"
    )
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n",
        encoding="utf-8",
    )
    return gen


def _flip_pointer(pointer: Path, target: Path) -> None:
    """Atomically switch the ``current`` symlink to ``target``."""
    tmp_link = pointer.with_name(f".{pointer.name}.tmp")
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    os.symlink(str(target), str(tmp_link))
    os.replace(tmp_link, pointer)


def _make_pre_update_sessions_params() -> type[BaseModel]:
    """Synthetic 0.126.5 SessionsParams: has ``legacy_cursor``, lacks ``scan_before``."""
    fields: dict[str, Any] = {}
    for name, info in builtin.SessionsParams.model_fields.items():
        if name == "scan_before":
            continue
        fields[name] = (info.annotation, info)
    fields["legacy_cursor"] = (
        str | None,
        Field(default=None, description="peek: pre-0.127.1 cursor (removed in 0.127.1)."),
    )
    return create_model(
        "SessionsParams",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def _tool_by_name(tools: list[AgentTool], name: str) -> AgentTool:
    for tool in tools:
        if tool.name == name:
            return tool
    raise AssertionError(f"tool {name!r} not found in {[t.name for t in tools]}")


@pytest.mark.asyncio
async def test_generation_change_rebuilds_tool_surface_on_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-12-16 0.126.5 -> 0.127.1 incident: flipping ``current`` rebuilds ``sessions``.

    Starts a session under generation ``20261216T203313Z-0.126.5`` whose
    ``SessionsParams`` accepts ``legacy_cursor`` and lacks ``scan_before``.
    After flipping the ``current`` symlink to ``20261217T043230Z-0.127.1``
    (with ``scan_before`` added and ``legacy_cursor`` removed), the NEXT turn
    advertises and validates against the new schema while refusing the old
    parameter.
    """
    gen_old = _make_generation(tmp_path, "20261216T203313Z-0.126.5", "0.126.5")
    gen_new = _make_generation(tmp_path, "20261217T043230Z-0.127.1", "0.127.1")
    pointer = tmp_path / "current"
    _flip_pointer(pointer, gen_old)
    monkeypatch.setattr(update_mod, "pointer_path", lambda: pointer)

    real_params = builtin.SessionsParams
    real_op_fields = builtin._SESSIONS_OP_FIELDS
    pre_params = _make_pre_update_sessions_params()
    pre_op_fields = {
        **real_op_fields,
        "peek": (real_op_fields["peek"] - {"scan_before"}) | {"legacy_cursor"},
    }
    monkeypatch.setattr(builtin, "SessionsParams", pre_params)
    monkeypatch.setattr(builtin, "_SESSIONS_OP_FIELDS", pre_op_fields)

    stream = RecordingStream()
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        cwd=str(tmp_path),
    )
    events: list[ToolExecutionEndEvent] = []
    session.subscribe(
        lambda ev: events.append(ev) if isinstance(ev, ToolExecutionEndEvent) else None
    )

    try:
        # Turn 1 (0.126.5): reproduces the exact pre-update refusal for scan_before.
        stream.calls.append(
            (
                "sessions",
                {
                    "op": "peek",
                    "session": "59b1f39ac5ee",
                    "peer": "lop-remote-node-2",
                    "query": "scan_before",
                    "steps": 4,
                    "scan_before": "1147228:bbe3bc70739b",
                },
            )
        )
        await session.prompt("turn 1 on 0.126.5")

        turn1_sessions = _tool_by_name(list(stream.requests[0].tools), "sessions")
        turn1_props = turn1_sessions.parameters["properties"]
        assert "legacy_cursor" in turn1_props
        assert "scan_before" not in turn1_props
        assert "legacy_cursor" in turn1_sessions.description
        assert "scan_before" not in turn1_sessions.description

        assert len(events) == 1
        assert events[0].result.details.get(FAULT_KEY) == FAULT_INVALID_ARGUMENTS
        assert "`scan_before` is not a sessions parameter." in events[0].result.text

        # Simulate mid-session lop-update to 0.127.1: flip current symlink and
        # expose the updated SessionsParams / _SESSIONS_OP_FIELDS.
        _flip_pointer(pointer, gen_new)
        monkeypatch.setattr(builtin, "SessionsParams", real_params)
        monkeypatch.setattr(builtin, "_SESSIONS_OP_FIELDS", real_op_fields)

        # Stub _sessions_peek so Turn 2 proves scan_before passes parameter
        # validation and reaches execution without touching live mesh peers.
        seen_scan_before: list[str | None] = []

        async def _fake_peek(tool_call_id, params, context):
            seen_scan_before.append(params.scan_before)
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="sessions",
                content=[TextContent(text=f"peeked cursor={params.scan_before}")],
            )

        monkeypatch.setattr(builtin, "_sessions_peek", _fake_peek)

        # Turn 2 (0.127.1): first call uses scan_before (must succeed), second
        # call uses removed legacy_cursor (must be refused as invalid_arguments).
        req_before_turn2 = len(stream.requests)
        stream.calls.append(
            (
                "sessions",
                {
                    "op": "peek",
                    "session": "59b1f39ac5ee",
                    "peer": "lop-remote-node-2",
                    "query": "scan_before",
                    "steps": 4,
                    "scan_before": "1147228:bbe3bc70739b",
                },
            )
        )
        stream.calls.append(
            (
                "sessions",
                {
                    "op": "peek",
                    "session": "59b1f39ac5ee",
                    "legacy_cursor": "old-token",
                },
            )
        )
        await session.prompt("turn 2 on 0.127.1")

        turn2_sessions = _tool_by_name(list(stream.requests[req_before_turn2].tools), "sessions")
        turn2_props = turn2_sessions.parameters["properties"]
        assert "scan_before" in turn2_props
        assert "legacy_cursor" not in turn2_props
        assert "scan_before" in turn2_sessions.description
        assert "legacy_cursor" not in turn2_sessions.description
        assert turn2_sessions is not turn1_sessions

        # tool://sessions docs also reflect the refreshed surface.
        doc = session._skill_resolver("tool://sessions")
        assert doc is not None
        assert "scan_before" in doc
        assert "legacy_cursor" not in doc

        # Call 1 in Turn 2 passed validation and executed with scan_before.
        assert seen_scan_before == ["1147228:bbe3bc70739b"]
        assert events[1].result.is_error is False
        assert "peeked cursor=1147228:bbe3bc70739b" in events[1].result.text

        # Call 2 in Turn 2 rejected the removed legacy_cursor parameter.
        assert events[2].result.is_error is True
        assert events[2].result.details.get(FAULT_KEY) == FAULT_INVALID_ARGUMENTS
        assert "`legacy_cursor` is not a sessions parameter." in events[2].result.text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_no_generation_change_does_not_rebuild_tool_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: unchanged generation reuses the exact tool objects without churn."""
    gen = _make_generation(tmp_path, "20261217T043230Z-0.127.1", "0.127.1")
    pointer = tmp_path / "current"
    _flip_pointer(pointer, gen)
    monkeypatch.setattr(update_mod, "pointer_path", lambda: pointer)

    stream = RecordingStream()
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        cwd=str(tmp_path),
    )

    rebuild_calls = 0
    original_create_tools = tool_registry.create_tools

    def _counting_create_tools(*args: Any, **kwargs: Any) -> list[AgentTool]:
        nonlocal rebuild_calls
        rebuild_calls += 1
        return original_create_tools(*args, **kwargs)

    monkeypatch.setattr(tool_registry, "create_tools", _counting_create_tools)

    try:
        await session.prompt("turn 1")
        turn1_inventory = list(session._tools)
        turn1_wire = list(stream.requests[0].tools)
        turn1_serialized = json.dumps(
            [(t.name, t.description, t.parameters) for t in turn1_wire], sort_keys=True
        )

        await session.prompt("turn 2")
        turn2_inventory = list(session._tools)
        turn2_wire = list(stream.requests[1].tools)
        turn2_serialized = json.dumps(
            [(t.name, t.description, t.parameters) for t in turn2_wire], sort_keys=True
        )

        assert rebuild_calls == 0
        assert len(turn2_inventory) == len(turn1_inventory)
        assert all(a is b for a, b in zip(turn1_inventory, turn2_inventory, strict=True))
        assert all(a is b for a, b in zip(turn1_wire, turn2_wire, strict=True))
        assert turn2_serialized == turn1_serialized
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_transient_unreadable_pointer_does_not_churn_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient ``readlink`` miss during symlink rename must not churn models."""
    gen_old = _make_generation(tmp_path, "20261216T203313Z-0.126.5", "0.126.5")
    gen_new = _make_generation(tmp_path, "20261217T043230Z-0.127.1", "0.127.1")
    active: dict[str, Path | None] = {"gen": gen_old}
    monkeypatch.setattr(update_mod, "current_generation", lambda: active["gen"])
    monkeypatch.setattr(update_mod, "installed_version", lambda: "0.126.5")

    stream = RecordingStream()
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        cwd=str(tmp_path),
    )

    rebuild_calls = 0
    original_create_tools = tool_registry.create_tools

    def _counting_create_tools(*args: Any, **kwargs: Any) -> list[AgentTool]:
        nonlocal rebuild_calls
        rebuild_calls += 1
        return original_create_tools(*args, **kwargs)

    monkeypatch.setattr(tool_registry, "create_tools", _counting_create_tools)

    try:
        await session.prompt("turn 1")
        turn1_sessions = _tool_by_name(list(stream.requests[0].tools), "sessions")

        # Transient unreadable pointer (macOS os.readlink EINVAL during rename).
        active["gen"] = None
        await session.prompt("turn 2 transient miss")
        assert rebuild_calls == 0
        assert _tool_by_name(list(stream.requests[1].tools), "sessions") is turn1_sessions

        # Pointer resolves to the new generation on the following turn.
        active["gen"] = gen_new
        await session.prompt("turn 3 settled new gen")
        assert rebuild_calls == 1
        assert _tool_by_name(list(stream.requests[2].tools), "sessions") is not turn1_sessions
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_generation_refresh_preserves_state_jobs_approvals_mcp_and_scopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refresh preserves running jobs, approvals, variables, MCP tools, pruning and op scopes."""
    gen_old = _make_generation(tmp_path, "20261216T203313Z-0.126.5", "0.126.5")
    gen_new = _make_generation(tmp_path, "20261217T043230Z-0.127.1", "0.127.1")
    pointer = tmp_path / "current"
    _flip_pointer(pointer, gen_old)
    monkeypatch.setattr(update_mod, "pointer_path", lambda: pointer)

    async def _approval_handler(_req: Any) -> bool:
        return True

    async def _mcp_execute(tool_call_id, args, signal, on_update, context):
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__srv__ping",
            content=[TextContent(text="pong")],
        )

    mcp_tool = AgentTool(
        name="mcp__srv__ping",
        description="Custom MCP ping tool.",
        parameters={"type": "object", "properties": {}},
        execute=_mcp_execute,
    )

    agent_registry = object()
    initial_agent = tool_registry.create_tools(
        ToolContext(cwd=str(tmp_path), agent_registry=agent_registry),
        enabled=["agent"],
    )
    variable_store = VariableStore(cwd=str(tmp_path), config_values={"KEPT_VAR": "kept_value"})
    stream = RecordingStream()
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[*initial_agent, mcp_tool],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        cwd=str(tmp_path),
        request_approval=_approval_handler,
        agent_registry=agent_registry,
        variables=variable_store,
    )

    # Declare an inventory that excludes ``task`` and scopes ``agent`` to op='list'.
    session.set_tool_inventory(
        ["sessions", "agent", "mcp__srv__ping"],
        ops={"agent": ["list"]},
    )

    release_job = asyncio.Event()

    async def _long_running_job(_job_id: str, _signal: Any, _progress: Any) -> str:
        await release_job.wait()
        return "done"

    job_id = session.jobs.register("task", "in-flight-worker", _long_running_job)

    try:
        await session.prompt("turn 1")
        turn1_sessions = _tool_by_name(list(stream.requests[0].tools), "sessions")
        assert _tool_by_name(list(stream.requests[0].tools), "mcp__srv__ping") is mcp_tool
        assert "task" not in {t.name for t in session._tools}

        # Flip generation between turns while the background job is still running.
        _flip_pointer(pointer, gen_new)
        await session.prompt("turn 2")

        turn2_tools = list(stream.requests[1].tools)
        turn2_sessions = _tool_by_name(turn2_tools, "sessions")
        turn2_agent = _tool_by_name(turn2_tools, "agent")

        # Builtin rebuilt, MCP preserved verbatim, pruned tool not resurrected,
        # declared op scope still enforced.
        assert turn2_sessions is not turn1_sessions
        assert _tool_by_name(turn2_tools, "mcp__srv__ping") is mcp_tool
        assert "task" not in {t.name for t in session._tools}
        assert turn2_agent.parameters["properties"]["op"]["enum"] == ["list"]

        # Running job, approval callback, variables, and history are intact.
        job = session.jobs.get(job_id)
        assert job is not None
        assert job.status == "running"
        assert session._request_approval is _approval_handler
        assert session._variables is variable_store
        assert session._variables.get("KEPT_VAR") == "kept_value"
        assert len(session._context.messages) >= 4
    finally:
        release_job.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_version_only_change_without_generation_pointer_rebuilds_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no generation symlink exists, an ``installed_version`` bump triggers one rebuild."""
    version_box = {"v": "0.126.5"}
    monkeypatch.setattr(update_mod, "current_generation", lambda: None)
    monkeypatch.setattr(update_mod, "installed_version", lambda: version_box["v"])

    stream = RecordingStream()
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        cwd=str(tmp_path),
    )

    rebuild_calls = 0
    original_create_tools = tool_registry.create_tools

    def _counting_create_tools(*args: Any, **kwargs: Any) -> list[AgentTool]:
        nonlocal rebuild_calls
        rebuild_calls += 1
        return original_create_tools(*args, **kwargs)

    monkeypatch.setattr(tool_registry, "create_tools", _counting_create_tools)

    try:
        await session.prompt("turn 1")
        assert rebuild_calls == 0

        version_box["v"] = "0.127.1"
        await session.prompt("turn 2")
        assert rebuild_calls == 1

        # Steady on 0.127.1 -> no further rebuilds.
        await session.prompt("turn 3")
        assert rebuild_calls == 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_failed_generation_rebuild_retries_on_following_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient error in ``create_tools`` must not break the turn or latch the new generation."""
    gen_old = _make_generation(tmp_path, "20261216T203313Z-0.126.5", "0.126.5")
    gen_new = _make_generation(tmp_path, "20261217T043230Z-0.127.1", "0.127.1")
    pointer = tmp_path / "current"
    _flip_pointer(pointer, gen_old)
    monkeypatch.setattr(update_mod, "pointer_path", lambda: pointer)

    stream = RecordingStream()
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        cwd=str(tmp_path),
    )

    original_create_tools = tool_registry.create_tools
    attempts = {"count": 0}

    def _flaky_create_tools(*args: Any, **kwargs: Any) -> list[AgentTool]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient rebuild failure")
        return original_create_tools(*args, **kwargs)

    monkeypatch.setattr(tool_registry, "create_tools", _flaky_create_tools)

    try:
        await session.prompt("turn 1")
        turn1_sessions = _tool_by_name(list(stream.requests[0].tools), "sessions")

        _flip_pointer(pointer, gen_new)
        await session.prompt("turn 2 flaky")
        assert attempts["count"] == 1
        assert _tool_by_name(list(stream.requests[1].tools), "sessions") is turn1_sessions

        # Turn 3 retries because Turn 2 did not latch gen_new on failure.
        await session.prompt("turn 3 retry")
        assert attempts["count"] == 2
        assert _tool_by_name(list(stream.requests[2].tools), "sessions") is not turn1_sessions
    finally:
        await session.dispose()
