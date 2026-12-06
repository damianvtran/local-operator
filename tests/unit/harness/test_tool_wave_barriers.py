"""Unit and async integration tests for intra-batch read/write/exec wave barriers.

Covers both the pure ``_partition_tool_waves`` helper and real ``AgentLoop``
multi-tool batches (including real builtin ``write``/``bash``/``read`` tools
against a temporary directory) so every barrier rule, concurrency guarantee,
abort path, and immediate-steering path is exercised end to end.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from local_operator.harness.loop import (
    AgentLoop,
    LoopContext,
    _partition_tool_waves,
    _PlannedCall,
)
from local_operator.harness.types import (
    FAULT_ABORTED,
    FAULT_KEY,
    FAULT_SKIPPED,
    AbortSignal,
    AgentMessage,
    AgentTool,
    LoopConfig,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
    ToolCallComposeEvent,
    ToolContext,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolResult,
)
from local_operator.tools.builtin import (
    build_bash_tool,
    build_edit_tool,
    build_read_tool,
    build_write_tool,
)
from tests.unit.harness.test_loop import ScriptedStream

MODEL = ModelSpec(provider="test", model_id="wave-barriers")


async def _noop_execute(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None,
    on_update: Any,
    context: ToolContext | None,
) -> ToolResult:
    return ToolResult(tool_call_id=tool_call_id, content=[TextContent(text="ok")])


def _planned(
    slot: int,
    name: str,
    *,
    args: dict[str, Any] | None = None,
    label: str = "",
    mcp_annotations: dict[str, Any] | None = None,
    resources: tuple[str, ...] | None = None,
    read_only_attr: bool = False,
) -> tuple[int, _PlannedCall]:
    call_args = dict(args or {})
    tool: Any = AgentTool(
        name=name,
        label=label,
        parameters={"type": "object"},
        mcp_annotations=mcp_annotations,
        execute=_noop_execute,
    )
    if read_only_attr:

        class _DuckReadOnlyTool:
            def __init__(self, inner: AgentTool) -> None:
                self._inner = inner
                self.read_only = True

            def __getattr__(self, attr: str) -> Any:
                return getattr(self._inner, attr)

        tool = _DuckReadOnlyTool(tool)

    return (
        slot,
        _PlannedCall(
            call=ToolCall(id=f"c{slot}", name=name, arguments=call_args),
            tool=tool,
            args=call_args,
            resources=resources,
        ),
    )


def _wave_slots(waves: list[list[tuple[int, _PlannedCall]]]) -> list[list[int]]:
    return [[slot for slot, _ in wave] for wave in waves]


def _calls(names_args: list[tuple[str, dict[str, Any]]], turn: int = 0) -> list[Any]:
    return [
        *[
            StreamToolCallDelta(
                index=i, id=f"{turn}:{i}", name=name, argument_delta=json.dumps(args)
            )
            for i, (name, args) in enumerate(names_args)
        ],
        StreamEndEvent(stop_reason="toolUse"),
    ]


def _done(text: str = "done") -> list[Any]:
    return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]


async def _run_loop(
    tools: list[AgentTool],
    turns: list[list[Any]],
    *,
    tool_context: ToolContext | None = None,
    signal: AbortSignal | None = None,
    config_overrides: dict[str, Any] | None = None,
) -> tuple[LoopContext, ScriptedStream, list[Any]]:
    stream = ScriptedStream(turns)
    context = LoopContext(tools=tools, tool_context=tool_context or ToolContext())
    kwargs: dict[str, Any] = {
        "model": MODEL,
        "stream_fn": stream,
        "convert_to_llm": lambda messages: [m for m in messages if isinstance(m, Message)],
    }
    if config_overrides:
        kwargs.update(config_overrides)
    config = LoopConfig(**kwargs)
    events = [
        event async for event in AgentLoop().run([Message.user("go")], context, config, signal)
    ]
    return context, stream, events


# ---------------------------------------------------------------------------
# Pure unit tests for _partition_tool_waves
# ---------------------------------------------------------------------------


def test_partition_empty_and_single() -> None:
    assert _partition_tool_waves([]) == []
    single = [_planned(0, "read", args={"path": "a.txt"})]
    assert _wave_slots(_partition_tool_waves(single)) == [[0]]


def test_partition_pure_read_only_stays_in_one_wave() -> None:
    runnable = [
        _planned(0, "read", args={"path": "a.py"}),
        _planned(1, "glob", args={"pattern": "*.py"}),
        _planned(2, "grep", args={"pattern": "def "}),
        _planned(3, "read_variable", args={"name": "x"}),
        _planned(4, "list_variables"),
        _planned(5, "jobs"),
        _planned(
            6,
            "mcp__github_get_issue",
            label="github/get_issue",
            mcp_annotations={"readOnlyHint": True},
        ),
        _planned(7, "custom_inspector", read_only_attr=True),
    ]
    assert _wave_slots(_partition_tool_waves(runnable)) == [[0, 1, 2, 3, 4, 5, 6, 7]]


def test_partition_raw_and_war_barriers() -> None:
    assert _wave_slots(
        _partition_tool_waves(
            [_planned(0, "bash", args={"command": "echo hi > a"}), _planned(1, "read")]
        )
    ) == [[0], [1]]

    assert _wave_slots(
        _partition_tool_waves([_planned(0, "read"), _planned(1, "bash", args={"command": "rm a"})])
    ) == [[0], [1]]

    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "read", args={"path": "a.txt"}),
                _planned(1, "write", args={"path": "a.txt"}),
                _planned(2, "read", args={"path": "a.txt"}),
            ]
        )
    ) == [[0], [1], [2]]

    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "mcp__desktop_click", label="desktop/click"),
                _planned(
                    1,
                    "mcp__desktop_screenshot",
                    label="desktop/screenshot",
                    mcp_annotations={"readOnlyHint": True},
                ),
                _planned(2, "mcp__desktop_type", label="desktop/type"),
            ]
        )
    ) == [[0], [1], [2]]


def test_partition_write_exec_read_pipeline_splits_into_three_waves() -> None:
    runnable = [
        _planned(0, "write", args={"path": "script.py"}),
        _planned(1, "bash", args={"command": "python3 script.py > out.txt"}),
        _planned(2, "read", args={"path": "out.txt"}),
    ]
    assert _wave_slots(_partition_tool_waves(runnable)) == [[0], [1], [2]]

    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "bash", args={"command": "touch a.txt"}),
                _planned(1, "edit", args={"path": "a.txt"}),
                _planned(2, "eval", args={"code": "1 + 1"}),
            ]
        )
    ) == [[0], [1], [2]]


def test_partition_write_distinct_vs_conflicting_or_missing_paths() -> None:
    # Distinct paths run in one wave.
    distinct = [
        _planned(0, "write", args={"path": "a.txt"}),
        _planned(1, "write", args={"path": "b.txt"}),
        _planned(2, "edit", args={"path": "dir/c.txt"}),
    ]
    assert _wave_slots(_partition_tool_waves(distinct)) == [[0, 1, 2]]

    # Same normalized path splits (WAW barrier).
    normalized_collision = [
        _planned(0, "write", args={"path": "same.txt"}),
        _planned(1, "edit", args={"path": "./same.txt"}),
        _planned(2, "edit", args={"path": "sub/../same.txt"}),
    ]
    assert _wave_slots(_partition_tool_waves(normalized_collision)) == [[0], [1], [2]]

    # Scratchpad URIs normalize too.
    uri_collision = [
        _planned(0, "write", args={"path": "scratchpad://out.png"}),
        _planned(1, "edit", args={"path": "SCRATCHPAD://./out.png"}),
    ]
    assert _wave_slots(_partition_tool_waves(uri_collision)) == [[0], [1]]

    # Partial overlap starts a new wave while preserving original slot order.
    interleaved = [
        _planned(0, "write", args={"path": "a.txt"}),
        _planned(1, "write", args={"path": "b.txt"}),
        _planned(2, "edit", args={"path": "a.txt"}),
        _planned(3, "edit", args={"path": "c.txt"}),
    ]
    assert _wave_slots(_partition_tool_waves(interleaved)) == [[0, 1], [2, 3]]

    # Missing or empty path conservatively splits in both directions.
    assert _wave_slots(
        _partition_tool_waves(
            [_planned(0, "write", args={}), _planned(1, "write", args={"path": "a.txt"})]
        )
    ) == [[0], [1]]
    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "write", args={"path": "a.txt"}),
                _planned(1, "edit", args={"path": "   "}),
            ]
        )
    ) == [[0], [1]]

    # Shared off-thread canonical/inode resources split even when spelling differs.
    inode_collision = [
        _planned(0, "write", args={"path": "a.txt"}, resources=("file:inode:1:99",)),
        _planned(1, "edit", args={"path": "hardlink.txt"}, resources=("file:inode:1:99",)),
    ]
    assert _wave_slots(_partition_tool_waves(inode_collision)) == [[0], [1]]


def test_partition_exec_and_orchestration_parallelism() -> None:
    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "bash", args={"command": "echo 1"}),
                _planned(1, "bash", args={"command": "echo 2"}),
                _planned(2, "eval", args={"code": "3"}),
            ]
        )
    ) == [[0, 1, 2]]

    assert _wave_slots(
        _partition_tool_waves([_planned(0, "task"), _planned(1, "task"), _planned(2, "task")])
    ) == [[0, 1, 2]]

    # Mutations finish before orchestration spawns children that may observe them.
    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "write", args={"path": "spec.md"}),
                _planned(1, "task"),
                _planned(2, "task"),
            ]
        )
    ) == [[0], [1, 2]]


def test_partition_mcp_same_server_serializes_while_distinct_and_readonly_fan_out() -> None:
    # Same server (via slash label with underscore server name) serializes.
    same_label_server = [
        _planned(0, "mcp__desktop_actions_click", label="desktop_actions/click"),
        _planned(1, "mcp__desktop_actions_type", label="desktop_actions/type"),
    ]
    assert _wave_slots(_partition_tool_waves(same_label_server)) == [[0], [1]]

    # Distinct underscore-containing servers (via slash label) share one wave.
    distinct_label_servers = [
        _planned(0, "mcp__desktop_actions_click", label="desktop_actions/click"),
        _planned(1, "mcp__desktop_files_write", label="desktop_files/write"),
    ]
    assert _wave_slots(_partition_tool_waves(distinct_label_servers)) == [[0, 1]]

    # Same server without label falls back to mcp__<server>_<tool> parsing.
    same_name_server = [
        _planned(0, "mcp__desktop_actions"),
        _planned(1, "mcp__desktop_actions"),
    ]
    assert _wave_slots(_partition_tool_waves(same_name_server)) == [[0], [1]]

    # Distinct servers without label share one wave.
    distinct_name_servers = [
        _planned(0, "mcp__linear_create_issue"),
        _planned(1, "mcp__slack_post_message"),
    ]
    assert _wave_slots(_partition_tool_waves(distinct_name_servers)) == [[0, 1]]

    # Read-only MCP calls on the SAME server run concurrently.
    readonly_same_server = [
        _planned(
            0,
            "mcp__github_get_pr",
            label="github/get_pr",
            mcp_annotations={"readOnlyHint": True},
        ),
        _planned(
            1,
            "mcp__github_list_files",
            label="github/list_files",
            mcp_annotations={"readOnlyHint": True},
        ),
    ]
    assert _wave_slots(_partition_tool_waves(readonly_same_server)) == [[0, 1]]

    # Explicit readOnlyHint=False does NOT bypass same-server serialization.
    non_readonly_same_server = [
        _planned(
            0,
            "mcp__github_create_pr",
            label="github/create_pr",
            mcp_annotations={"readOnlyHint": False},
        ),
        _planned(
            1,
            "mcp__github_merge_pr",
            label="github/merge_pr",
            mcp_annotations={"readOnlyHint": False},
        ),
    ]
    assert _wave_slots(_partition_tool_waves(non_readonly_same_server)) == [[0], [1]]

    # MCP vs local bash/write always enforces a barrier.
    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "write", args={"path": "a.txt"}),
                _planned(1, "mcp__desktop_click", label="desktop/click"),
                _planned(2, "bash", args={"command": "echo ok"}),
                _planned(3, "mcp__desktop_type", label="desktop/type"),
            ]
        )
    ) == [[0], [1], [2], [3]]


# ---------------------------------------------------------------------------
# Real-async AgentLoop integration tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bash_then_read_succeeds_in_one_turn_with_real_tools(tmp_path) -> None:
    """Reproduces the real [bash(create file), read(file)] race in ONE turn.

    Without wave barriers, ``read`` runs concurrently with the sleeping ``bash``
    command and fails immediately with file-not-found. With the RAW wave
    barrier, ``bash`` finishes before ``read`` starts and both succeed in turn 1.
    """
    target = tmp_path / "rendered.txt"
    tools = [build_bash_tool(), build_read_tool()]
    context, stream, events = await _run_loop(
        tools,
        [
            _calls(
                [
                    (
                        "bash",
                        {"command": f"sleep 0.05 && printf 'rendered-ok' > {target!s}"},
                    ),
                    ("read", {"path": str(target)}),
                ]
            ),
            _done("all good"),
        ],
        tool_context=ToolContext(cwd=str(tmp_path)),
    )

    assert len(stream.requests) == 2
    tool_msgs = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["0:0", "0:1"]
    assert all(not m.is_error for m in tool_msgs), [m.text for m in tool_msgs]
    assert "rendered-ok" in tool_msgs[1].text

    lifecycle = [
        (type(e).__name__, e.tool_call_id)
        for e in events
        if isinstance(e, (ToolExecutionStartEvent, ToolExecutionEndEvent))
    ]
    assert lifecycle == [
        ("ToolExecutionStartEvent", "0:0"),
        ("ToolExecutionEndEvent", "0:0"),
        ("ToolExecutionStartEvent", "0:1"),
        ("ToolExecutionEndEvent", "0:1"),
    ]


@pytest.mark.asyncio
async def test_write_bash_read_executes_in_three_ordered_waves_with_real_tools(tmp_path) -> None:
    """Real [write(script.py), bash(python3 script.py), read(out.txt)] in ONE turn."""
    script_path = tmp_path / "script.py"
    out_path = tmp_path / "out.txt"
    script_body = (
        "from pathlib import Path\n"
        f"Path({str(out_path)!r}).write_text('three-waves-ok', encoding='utf-8')\n"
    )
    tools = [build_write_tool(), build_bash_tool(), build_read_tool()]
    context, stream, events = await _run_loop(
        tools,
        [
            _calls(
                [
                    ("write", {"path": str(script_path), "content": script_body}),
                    ("bash", {"command": f"python3 {script_path!s}"}),
                    ("read", {"path": str(out_path)}),
                ]
            ),
            _done(),
        ],
        tool_context=ToolContext(cwd=str(tmp_path)),
    )

    assert len(stream.requests) == 2
    tool_msgs = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["0:0", "0:1", "0:2"]
    assert all(not m.is_error for m in tool_msgs), [m.text for m in tool_msgs]
    assert "three-waves-ok" in tool_msgs[2].text

    lifecycle = [
        (type(e).__name__, e.tool_call_id)
        for e in events
        if isinstance(e, (ToolExecutionStartEvent, ToolExecutionEndEvent))
    ]
    assert lifecycle == [
        ("ToolExecutionStartEvent", "0:0"),
        ("ToolExecutionEndEvent", "0:0"),
        ("ToolExecutionStartEvent", "0:1"),
        ("ToolExecutionEndEvent", "0:1"),
        ("ToolExecutionStartEvent", "0:2"),
        ("ToolExecutionEndEvent", "0:2"),
    ]


@pytest.mark.asyncio
async def test_write_bash_read_three_waves_inside_single_shared_batch() -> None:
    """Even when write/bash/read all enter one shared _execute_batch, 3 waves execute strictly."""
    trace: list[str] = []

    def _make_tool(name: str, delay: float) -> AgentTool:
        async def execute(call_id, args, signal, update, context):
            trace.append(f"{name}:start")
            await asyncio.sleep(delay)
            trace.append(f"{name}:end")
            return ToolResult(
                tool_call_id=call_id, tool_name=name, content=[TextContent(text=name)]
            )

        return AgentTool(name=name, parameters={"type": "object"}, execute=execute)

    tools = [
        _make_tool("write", 0.03),
        _make_tool("bash", 0.02),
        _make_tool("read", 0.0),
    ]
    await _run_loop(
        tools,
        [
            _calls(
                [
                    ("write", {"path": "script.py"}),
                    ("bash", {"command": "python3 script.py"}),
                    ("read", {"path": "out.txt"}),
                ]
            ),
            _done(),
        ],
    )
    assert trace == [
        "write:start",
        "write:end",
        "bash:start",
        "bash:end",
        "read:start",
        "read:end",
    ]


@pytest.mark.asyncio
async def test_pure_reads_execute_concurrently_with_rendezvous_proof() -> None:
    """[read(a), read(b), read(c)] must overlap simultaneously (barrier rendezvous)."""
    entered: set[str] = set()
    all_entered = asyncio.Event()

    async def execute(call_id, args, signal, update, context):
        entered.add(args["path"])
        if len(entered) == 3:
            all_entered.set()
        await asyncio.wait_for(all_entered.wait(), timeout=5.0)
        return ToolResult(
            tool_call_id=call_id, tool_name="read", content=[TextContent(text=args["path"])]
        )

    read_tool = AgentTool(name="read", parameters={"type": "object"}, execute=execute)
    context, _, _ = await _run_loop(
        [read_tool],
        [
            _calls([("read", {"path": "a"}), ("read", {"path": "b"}), ("read", {"path": "c"})]),
            _done(),
        ],
    )
    assert entered == {"a", "b", "c"}
    tool_msgs = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [m.text for m in tool_msgs] == ["a", "b", "c"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["task", "bash"])
async def test_contiguous_task_and_bash_calls_execute_concurrently(tool_name: str) -> None:
    """[task_1, task_2] and [bash_1, bash_2] both stay concurrent in a single wave."""
    entered: set[str] = set()
    both_entered = asyncio.Event()

    async def execute(call_id, args, signal, update, context):
        entered.add(args["tag"])
        if len(entered) == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=5.0)
        return ToolResult(
            tool_call_id=call_id, tool_name=tool_name, content=[TextContent(text=args["tag"])]
        )

    tool = AgentTool(name=tool_name, parameters={"type": "object"}, execute=execute)
    await _run_loop(
        [tool],
        [
            _calls([(tool_name, {"tag": "first"}), (tool_name, {"tag": "second"})]),
            _done(),
        ],
    )
    assert entered == {"first", "second"}


@pytest.mark.asyncio
async def test_same_path_writes_serialize_while_distinct_path_writes_overlap() -> None:
    """[write(same), edit(./same)] serializes; [write(a), write(b)] overlaps concurrently."""
    active = peak = 0
    order: list[str] = []

    async def serial_execute(call_id, args, signal, update, context):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        order.append(f"{call_id}:{args['path']}")
        active -= 1
        return ToolResult(tool_call_id=call_id, tool_name="write", content=[TextContent(text="ok")])

    write_tool = AgentTool(name="write", parameters={"type": "object"}, execute=serial_execute)
    edit_tool = AgentTool(name="edit", parameters={"type": "object"}, execute=serial_execute)
    await _run_loop(
        [write_tool, edit_tool],
        [
            _calls([("write", {"path": "same.txt"}), ("edit", {"path": "./same.txt"})]),
            _done(),
        ],
    )
    assert peak == 1
    assert order == ["0:0:same.txt", "0:1:./same.txt"]

    entered: set[str] = set()
    both_entered = asyncio.Event()

    async def parallel_execute(call_id, args, signal, update, context):
        entered.add(args["path"])
        if len(entered) == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=5.0)
        return ToolResult(tool_call_id=call_id, tool_name="write", content=[TextContent(text="ok")])

    parallel_write = AgentTool(
        name="write", parameters={"type": "object"}, execute=parallel_execute
    )
    await _run_loop(
        [parallel_write],
        [
            _calls([("write", {"path": "a.txt"}), ("write", {"path": "b.txt"})]),
            _done(),
        ],
    )
    assert entered == {"a.txt", "b.txt"}


@pytest.mark.asyncio
async def test_mcp_same_server_serializes_while_readonly_and_distinct_servers_overlap() -> None:
    """Same-server stateful MCP calls serialize; read-only or distinct-server calls overlap."""
    active = peak = 0
    order: list[str] = []

    def make_serial_mcp(name: str, label: str) -> AgentTool:
        async def execute(call_id, args, signal, update, context):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            order.append(name)
            active -= 1
            return ToolResult(
                tool_call_id=call_id, tool_name=name, content=[TextContent(text="ok")]
            )

        return AgentTool(name=name, label=label, parameters={"type": "object"}, execute=execute)

    click_tool = make_serial_mcp("mcp__desktop_actions_click", "desktop_actions/click")
    type_tool = make_serial_mcp("mcp__desktop_actions_type", "desktop_actions/type")
    await _run_loop(
        [click_tool, type_tool],
        [
            _calls([("mcp__desktop_actions_click", {}), ("mcp__desktop_actions_type", {})]),
            _done(),
        ],
    )
    assert peak == 1
    assert order == ["mcp__desktop_actions_click", "mcp__desktop_actions_type"]

    # Two read-only MCP calls on the SAME server run concurrently.
    ro_entered: set[str] = set()
    ro_both = asyncio.Event()

    def make_parallel_mcp(
        name: str,
        label: str,
        *,
        entered_set: set[str],
        gate: asyncio.Event,
        annotations: dict[str, Any] | None = None,
    ) -> AgentTool:
        async def execute(call_id, args, signal, update, context):
            entered_set.add(name)
            if len(entered_set) == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), timeout=5.0)
            return ToolResult(
                tool_call_id=call_id, tool_name=name, content=[TextContent(text="ok")]
            )

        return AgentTool(
            name=name,
            label=label,
            parameters={"type": "object"},
            mcp_annotations=annotations,
            execute=execute,
        )

    ro_a = make_parallel_mcp(
        "mcp__github_get_pr",
        "github/get_pr",
        entered_set=ro_entered,
        gate=ro_both,
        annotations={"readOnlyHint": True},
    )
    ro_b = make_parallel_mcp(
        "mcp__github_list_files",
        "github/list_files",
        entered_set=ro_entered,
        gate=ro_both,
        annotations={"readOnlyHint": True},
    )
    await _run_loop(
        [ro_a, ro_b],
        [_calls([("mcp__github_get_pr", {}), ("mcp__github_list_files", {})]), _done()],
    )
    assert ro_entered == {"mcp__github_get_pr", "mcp__github_list_files"}

    # Two stateful MCP calls on DISTINCT servers also run concurrently.
    dist_entered: set[str] = set()
    dist_both = asyncio.Event()
    linear = make_parallel_mcp(
        "mcp__linear_create_issue",
        "linear/create_issue",
        entered_set=dist_entered,
        gate=dist_both,
    )
    slack = make_parallel_mcp(
        "mcp__slack_post_message",
        "slack/post_message",
        entered_set=dist_entered,
        gate=dist_both,
    )
    await _run_loop(
        [linear, slack],
        [_calls([("mcp__linear_create_issue", {}), ("mcp__slack_post_message", {})]), _done()],
    )
    assert dist_entered == {"mcp__linear_create_issue", "mcp__slack_post_message"}


@pytest.mark.asyncio
async def test_abort_mid_wave_parks_subsequent_waves_without_hanging() -> None:
    """Abort during wave 0 cancels wave 0, never starts waves 1/2, and keeps wire paired."""
    wave0_started = asyncio.Event()
    never_release = asyncio.Event()
    executed: list[str] = []

    async def slow_bash(call_id, args, signal, update, context):
        executed.append("bash")
        wave0_started.set()
        await never_release.wait()
        raise AssertionError("abort must cancel wave 0")

    async def should_not_run(call_id, args, signal, update, context):
        executed.append(call_id)
        return ToolResult(tool_call_id=call_id, content=[TextContent(text="unexpected")])

    tools = [
        AgentTool(
            name="bash", parameters={"type": "object"}, interruptible=True, execute=slow_bash
        ),
        AgentTool(name="write", parameters={"type": "object"}, execute=should_not_run),
        AgentTool(name="read", parameters={"type": "object"}, execute=should_not_run),
    ]
    signal = AbortSignal()

    async def _driver() -> tuple[LoopContext, list[Any]]:
        stream = ScriptedStream(
            [
                _calls(
                    [
                        ("bash", {"command": "sleep 60"}),
                        ("write", {"path": "out.txt"}),
                        ("read", {"path": "out.txt"}),
                    ]
                ),
                _done(),
            ]
        )
        context = LoopContext(tools=tools, tool_context=ToolContext())
        config = LoopConfig(
            model=MODEL,
            stream_fn=stream,
            convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
        )
        collected = [
            e async for e in AgentLoop().run([Message.user("go")], context, config, signal)
        ]
        return context, collected

    task = asyncio.ensure_future(_driver())
    await asyncio.wait_for(wave0_started.wait(), timeout=5.0)
    signal.abort("user stopped")
    context, events = await asyncio.wait_for(task, timeout=5.0)

    assert executed == ["bash"]
    starts = [e.tool_call_id for e in events if isinstance(e, ToolExecutionStartEvent)]
    ends = [e.tool_call_id for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert starts == ["0:0"]
    assert ends == ["0:0"]

    tool_msgs = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["0:0", "0:1", "0:2"]
    assert all(m.is_error for m in tool_msgs)
    for msg in tool_msgs:
        details = (msg.provider_payload or {}).get("details") or {}
        assert details.get(FAULT_KEY) == FAULT_ABORTED


@pytest.mark.asyncio
async def test_immediate_steering_mid_wave_skips_remaining_waves_with_legal_results() -> None:
    """Immediate steering arriving during wave 0 skips waves 1+ cleanly with legal results."""
    executed: list[str] = []
    steering = {"queued": False, "drained": False}
    wave0_started = asyncio.Event()
    never_release = asyncio.Event()

    async def interruptible_bash(call_id, args, signal, update, context):
        executed.append("bash")
        wave0_started.set()
        await never_release.wait()
        raise AssertionError("steering must cancel interruptible wave 0")

    async def should_not_run(call_id, args, signal, update, context):
        executed.append(call_id)
        return ToolResult(tool_call_id=call_id, content=[TextContent(text="unexpected")])

    async def get_steering() -> list[AgentMessage]:
        if steering["queued"] and not steering["drained"]:
            steering["drained"] = True
            return [Message.user("change plan")]
        return []

    tools = [
        AgentTool(
            name="bash",
            parameters={"type": "object"},
            interruptible=True,
            execute=interruptible_bash,
        ),
        AgentTool(name="write", parameters={"type": "object"}, execute=should_not_run),
        AgentTool(name="read", parameters={"type": "object"}, execute=should_not_run),
    ]

    stream = ScriptedStream(
        [
            _calls(
                [
                    ("bash", {"command": "sleep 60"}),
                    ("write", {"path": "out.txt"}),
                    ("read", {"path": "out.txt"}),
                ]
            ),
            _done("redirected"),
        ]
    )
    context = LoopContext(tools=tools, tool_context=ToolContext())
    config = LoopConfig(
        model=MODEL,
        stream_fn=stream,
        interrupt_mode="immediate",
        get_steering_messages=get_steering,
        has_steering_messages=lambda: steering["queued"] and not steering["drained"],
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
    )

    events: list[Any] = []

    async def _collect() -> None:
        async for event in AgentLoop().run([Message.user("go")], context, config, None):
            events.append(event)

    task = asyncio.ensure_future(_collect())
    await asyncio.wait_for(wave0_started.wait(), timeout=5.0)
    steering["queued"] = True
    await asyncio.wait_for(task, timeout=5.0)

    assert executed == ["bash"]
    starts = [e.tool_call_id for e in events if isinstance(e, ToolExecutionStartEvent)]
    ends = [e.tool_call_id for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert starts == ["0:0"]
    assert ends == ["0:0"]

    tool_msgs = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["0:0", "0:1", "0:2"]
    for msg in tool_msgs:
        assert msg.is_error
        details = (msg.provider_payload or {}).get("details") or {}
        assert details.get(FAULT_KEY) == FAULT_SKIPPED

    skipped_frames = [
        e for e in events if isinstance(e, ToolCallComposeEvent) and e.not_run_kind == FAULT_SKIPPED
    ]
    assert {f.tool_call_id for f in skipped_frames} == {"0:1", "0:2"}
    assert any(
        isinstance(m, Message) and m.text == "change plan" for m in stream.requests[1].messages
    )


@pytest.mark.asyncio
async def test_steering_after_non_interruptible_wave0_respects_interrupt_mode() -> None:
    """Non-interruptible wave 0 finishes; immediate steering skips wave 1, 'wait' mode runs it."""
    for interrupt_mode, expect_wave1 in (("immediate", False), ("wait", True)):
        executed: list[str] = []
        steering = {"queued": False, "drained": False}

        async def bash_exec(call_id, args, signal, update, context):
            executed.append("bash")
            steering["queued"] = True
            return ToolResult(
                tool_call_id=call_id, tool_name="bash", content=[TextContent(text="ran")]
            )

        async def read_exec(call_id, args, signal, update, context):
            executed.append("read")
            return ToolResult(
                tool_call_id=call_id, tool_name="read", content=[TextContent(text="content")]
            )

        async def get_steering() -> list[AgentMessage]:
            if steering["queued"] and not steering["drained"]:
                steering["drained"] = True
                return [Message.user("steer")]
            return []

        tools = [
            AgentTool(
                name="bash", parameters={"type": "object"}, interruptible=False, execute=bash_exec
            ),
            AgentTool(
                name="read", parameters={"type": "object"}, interruptible=False, execute=read_exec
            ),
        ]
        context, _, _ = await _run_loop(
            tools,
            [
                _calls([("bash", {"command": "echo hi"}), ("read", {"path": "out.txt"})]),
                _done(),
            ],
            config_overrides={
                "interrupt_mode": interrupt_mode,
                "get_steering_messages": get_steering,
                "has_steering_messages": lambda: steering["queued"] and not steering["drained"],
            },
        )
        tool_msgs = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
        assert [m.tool_call_id for m in tool_msgs] == ["0:0", "0:1"]
        assert not tool_msgs[0].is_error
        if expect_wave1:
            assert executed == ["bash", "read"]
            assert not tool_msgs[1].is_error
        else:
            assert executed == ["bash"]
            assert tool_msgs[1].is_error
            details = (tool_msgs[1].provider_payload or {}).get("details") or {}
            assert details.get(FAULT_KEY) == FAULT_SKIPPED


@pytest.mark.asyncio
async def test_courtesy_steering_and_pending_fork_do_not_skip_subsequent_waves() -> None:
    """Only urgent user steering skips later waves; courtesy messages and forks run all waves."""
    executed: list[str] = []
    steering = {"queued": False, "drained": False}

    async def bash_exec(call_id, args, signal, update, context):
        executed.append("bash")
        steering["queued"] = True
        return ToolResult(tool_call_id=call_id, tool_name="bash", content=[TextContent(text="ok")])

    async def read_exec(call_id, args, signal, update, context):
        executed.append("read")
        return ToolResult(tool_call_id=call_id, tool_name="read", content=[TextContent(text="ok")])

    async def get_steering() -> list[AgentMessage]:
        if steering["queued"] and not steering["drained"]:
            steering["drained"] = True
            return [Message.user("scheduled wake")]
        return []

    tools = [
        AgentTool(name="bash", parameters={"type": "object"}, execute=bash_exec),
        AgentTool(name="read", parameters={"type": "object"}, execute=read_exec),
    ]
    context, _, _ = await _run_loop(
        tools,
        [_calls([("bash", {"command": "echo hi"}), ("read", {"path": "out.txt"})]), _done()],
        config_overrides={
            "interrupt_mode": "immediate",
            "get_steering_messages": get_steering,
            "has_steering_messages": lambda: steering["queued"] and not steering["drained"],
            "has_urgent_steering_messages": lambda: False,
            "has_pending_fork": lambda: True,
        },
    )
    assert executed == ["bash", "read"]
    tool_msgs = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert len(tool_msgs) == 2 and all(not m.is_error for m in tool_msgs)


@pytest.mark.asyncio
async def test_planning_failure_between_waves_keeps_slot_order_and_verdict() -> None:
    """An unknown tool between wave 0 and wave 1 keeps its slot order and planning verdict."""
    trace: list[str] = []

    def _make(name: str) -> AgentTool:
        async def execute(call_id, args, signal, update, context):
            trace.append(name)
            return ToolResult(
                tool_call_id=call_id, tool_name=name, content=[TextContent(text=name)]
            )

        return AgentTool(name=name, parameters={"type": "object"}, execute=execute)

    context, _, _ = await _run_loop(
        [_make("bash"), _make("read")],
        [
            _calls(
                [
                    ("bash", {"command": "echo ok"}),
                    ("no_such_tool", {}),
                    ("read", {"path": "out.txt"}),
                ]
            ),
            _done(),
        ],
    )
    assert trace == ["bash", "read"]
    tool_msgs = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["0:0", "0:1", "0:2"]
    assert not tool_msgs[0].is_error
    assert tool_msgs[1].is_error and "Tool not found" in tool_msgs[1].text
    assert not tool_msgs[2].is_error


# ---------------------------------------------------------------------------
# Wave 1 review regressions (MAJOR-1, MAJOR-2, MINOR-1, MINOR-2)
# ---------------------------------------------------------------------------


def test_partition_shared_readonly_builtins_and_mutating_other_raw_barrier() -> None:
    """All pure read-only shared builtins fan out together and barrier against mutating 'other'."""
    mixed_reads = [
        _planned(0, "read", args={"path": "a.py"}),
        _planned(1, "lsp", args={"operation": "hover"}),
        _planned(2, "web_search", args={"query": "python"}),
        _planned(3, "web_fetch", args={"url": "https://example.com"}),
        _planned(4, "web_read", args={"url": "https://example.com"}),
        _planned(5, "read_public_copy", args={"key": "k"}),
        _planned(6, "public_copy", args={"key": "k"}),
        _planned(7, "video_status", args={"id": "v1"}),
        _planned(8, "music_status", args={"id": "m1"}),
        _planned(9, "read", args={"path": "b.py"}),
    ]
    assert _wave_slots(_partition_tool_waves(mixed_reads)) == [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]

    # Mutating 'other' tool followed by read-only builtin enforces RAW barrier (and WAR reverse).
    assert _wave_slots(
        _partition_tool_waves([_planned(0, "generate_image"), _planned(1, "lsp")])
    ) == [[0], [1]]
    assert _wave_slots(
        _partition_tool_waves([_planned(0, "lsp"), _planned(1, "generate_image")])
    ) == [[0], [1]]


@pytest.mark.asyncio
async def test_mixed_readonly_builtins_execute_concurrently_in_loop() -> None:
    """[read, lsp, web_search, web_fetch] overlap in a single wave inside AgentLoop."""
    entered: set[str] = set()
    all_entered = asyncio.Event()

    def _make_ro(name: str) -> AgentTool:
        async def execute(call_id, args, signal, update, context):
            entered.add(name)
            if len(entered) == 4:
                all_entered.set()
            await asyncio.wait_for(all_entered.wait(), timeout=5.0)
            return ToolResult(
                tool_call_id=call_id, tool_name=name, content=[TextContent(text=name)]
            )

        return AgentTool(name=name, parameters={"type": "object"}, execute=execute)

    tools = [_make_ro(n) for n in ("read", "lsp", "web_search", "web_fetch")]
    await _run_loop(
        tools,
        [_calls([("read", {}), ("lsp", {}), ("web_search", {}), ("web_fetch", {})]), _done()],
    )
    assert entered == {"read", "lsp", "web_search", "web_fetch"}


def test_partition_cwd_and_scratchpad_normalization_catches_mixed_spellings() -> None:
    """Relative-vs-absolute and scratchpad://-vs-literal paths collide when cwd/pad are given."""
    # scratchpad:// URI collides with literal <scratchpad_dir>/<rel>.
    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "write", args={"path": "scratchpad://x.txt"}),
                _planned(1, "edit", args={"path": "/tmp/pad/x.txt"}),
            ],
            scratchpad_dir="/tmp/pad",
        )
    ) == [[0], [1]]

    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "write", args={"path": "scratchpad://sub/x.txt"}),
                _planned(1, "edit", args={"path": "/tmp/pad/sub/./x.txt"}),
            ],
            scratchpad_dir="/tmp/pad",
        )
    ) == [[0], [1]]

    # Distinct scratchpad files still share a wave.
    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "write", args={"path": "scratchpad://a.txt"}),
                _planned(1, "write", args={"path": "/tmp/pad/b.txt"}),
            ],
            scratchpad_dir="/tmp/pad",
        )
    ) == [[0, 1]]

    # Relative scratchpad_dir joined against cwd also collides cleanly.
    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "write", args={"path": "scratchpad://x.txt"}),
                _planned(1, "edit", args={"path": "/work/proj/pad/x.txt"}),
            ],
            cwd="/work/proj",
            scratchpad_dir="pad",
        )
    ) == [[0], [1]]

    # Relative path collides with absolute <cwd>/<rel>; distinct paths stay concurrent.
    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "write", args={"path": "foo.txt"}),
                _planned(1, "edit", args={"path": "/work/proj/foo.txt"}),
            ],
            cwd="/work/proj",
        )
    ) == [[0], [1]]

    assert _wave_slots(
        _partition_tool_waves(
            [
                _planned(0, "write", args={"path": "foo.txt"}),
                _planned(1, "write", args={"path": "/work/proj/bar.txt"}),
            ],
            cwd="/work/proj",
        )
    ) == [[0, 1]]


@pytest.mark.asyncio
async def test_write_scratchpad_uri_then_edit_literal_path_serializes_with_real_tools(
    tmp_path,
) -> None:
    """Real [write('scratchpad://x.txt'), edit('<pad>/x.txt')] runs sequentially in ONE turn."""
    pad = tmp_path / "pad"
    pad.mkdir()
    literal_target = pad / "x.txt"
    tools = [build_write_tool(), build_edit_tool()]
    context, stream, events = await _run_loop(
        tools,
        [
            _calls(
                [
                    ("write", {"path": "scratchpad://x.txt", "content": "hello world"}),
                    (
                        "edit",
                        {
                            "path": str(literal_target),
                            "old_text": "world",
                            "new_text": "waves",
                        },
                    ),
                ]
            ),
            _done(),
        ],
        tool_context=ToolContext(cwd=str(tmp_path), scratchpad_dir=str(pad)),
    )

    assert len(stream.requests) == 2
    tool_msgs = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["0:0", "0:1"]
    assert all(not m.is_error for m in tool_msgs), [m.text for m in tool_msgs]
    assert literal_target.read_text(encoding="utf-8") == "hello waves"

    lifecycle = [
        (type(e).__name__, e.tool_call_id)
        for e in events
        if isinstance(e, (ToolExecutionStartEvent, ToolExecutionEndEvent))
    ]
    assert lifecycle == [
        ("ToolExecutionStartEvent", "0:0"),
        ("ToolExecutionEndEvent", "0:0"),
        ("ToolExecutionStartEvent", "0:1"),
        ("ToolExecutionEndEvent", "0:1"),
    ]


@pytest.mark.asyncio
async def test_relative_and_absolute_writes_serialize_via_tool_context_cwd(tmp_path) -> None:
    """Unkeyed/shared [write('foo.txt'), edit('<cwd>/foo.txt')] serializes via ToolContext.cwd."""
    active = peak = 0
    order: list[str] = []

    async def execute(call_id, args, signal, update, context):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        order.append(call_id)
        active -= 1
        return ToolResult(tool_call_id=call_id, tool_name="write", content=[TextContent(text="ok")])

    write_tool = AgentTool(name="write", parameters={"type": "object"}, execute=execute)
    edit_tool = AgentTool(name="edit", parameters={"type": "object"}, execute=execute)
    await _run_loop(
        [write_tool, edit_tool],
        [
            _calls(
                [
                    ("write", {"path": "foo.txt"}),
                    ("edit", {"path": str(tmp_path / "foo.txt")}),
                ]
            ),
            _done(),
        ],
        tool_context=ToolContext(cwd=str(tmp_path)),
    )
    assert peak == 1
    assert order == ["0:0", "0:1"]


def test_partition_write_keys_falls_through_null_or_whitespace_path() -> None:
    """Null or whitespace 'path' falls through to 'file_path' / 'target_path'."""
    distinct = [
        _planned(0, "write", args={"path": None, "file_path": "a.txt"}),
        _planned(1, "write", args={"path": "   ", "file_path": "b.txt"}),
    ]
    assert _wave_slots(_partition_tool_waves(distinct)) == [[0, 1]]

    colliding = [
        _planned(0, "write", args={"path": None, "file_path": "a.txt"}),
        _planned(1, "edit", args={"path": "   ", "target_path": "./a.txt"}),
    ]
    assert _wave_slots(_partition_tool_waves(colliding)) == [[0], [1]]


def test_partition_unlabelled_mcp_with_double_underscore_serializes_same_server() -> None:
    """Unlabelled mcp__foo_a__b and mcp__foo_c share server prefix 'foo' and serialize."""
    runnable = [
        _planned(0, "mcp__foo_a__b"),
        _planned(1, "mcp__foo_c"),
    ]
    assert _wave_slots(_partition_tool_waves(runnable)) == [[0], [1]]
