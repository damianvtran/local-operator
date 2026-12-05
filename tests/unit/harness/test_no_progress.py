"""Exercise the real loop/executor boundary, not the detector's private state."""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence

import pytest

from local_operator.harness.chrome_prompts import UNCHANGED_BATCH_OBSERVATION
from local_operator.harness.intent import apply_intent_schema
from local_operator.harness.loop import (
    MAX_NO_PROGRESS_RECOVERIES,
    NO_PROGRESS_LIMIT,
    NO_PROGRESS_RECOVERY_PROMPT,
    NO_PROGRESS_WARNING,
    REPEATED_TOOL_ERROR_LIMIT,
    AgentLoop,
    LoopContext,
)
from local_operator.harness.rows import is_harness_chrome
from local_operator.harness.types import (
    FAULT_KEY,
    AgentEndEvent,
    AgentTool,
    CapturedFrame,
    Content,
    ImageContent,
    Message,
    MessageEndEvent,
    StreamEndEvent,
    StreamTextDelta,
    TextContent,
    ToolResult,
)
from local_operator.output_contract import OutputContract
from tests.unit.harness.test_loop import ScriptedStream, make_config, tool_call_delta


async def run_calls(
    calls,
    *,
    results: Sequence[Sequence[Content]] | None = None,
    errors=False,
    batch_size=1,
    parameters=None,
    contract=False,
    details=None,
    **config_options,
):
    """Distinct wire IDs and timings must not disguise identical observations.

    ``results`` is a Sequence, not a list, so a case may pass homogeneous
    lists (``list[list[ImageContent]]``) without the invariance error a
    ``list[list[Content]]`` parameter raises.
    """
    executed = []

    async def execute(tool_call_id, args, signal, on_update, context):
        index = len(executed)
        executed.append((tool_call_id, args))
        content: list[Content] = (
            list(results[index]) if results is not None else [TextContent(text="unchanged")]
        )
        return ToolResult(
            tool_call_id=tool_call_id,
            content=content,
            is_error=errors,
            details=details[index] if details else None,
            duration_s=index / 1000,
        )

    tools = [
        AgentTool(
            name=name,
            parameters=parameters if parameters is not None else {"type": "object"},
            execute=execute,
        )
        for name in dict.fromkeys(name for name, _ in calls)
    ]
    turns = []
    for start in range(0, len(calls), batch_size):
        turns.append(
            [
                tool_call_delta(
                    index,
                    id=f"call-{start + index}",
                    name=name,
                    args=args if isinstance(args, str) else json.dumps(args),
                )
                for index, (name, args) in enumerate(calls[start : start + batch_size])
            ]
            + [StreamEndEvent(stop_reason="tool_calls")]
        )
    turns.append(
        [
            StreamTextDelta(delta='{"status":"ready"}' if contract else "Finished."),
            StreamEndEvent(stop_reason="stop"),
        ]
    )
    stream = ScriptedStream(turns)
    context = LoopContext(system_blocks=["Test repetition recovery"], tools=tools)
    events = [
        event
        async for event in AgentLoop().run(
            [Message.user("Exercise the tools")],
            context,
            make_config(
                stream,
                final_response_gate=OutputContract(format="json") if contract else None,
                **config_options,
            ),
        )
    ]
    nudges = [
        event.message
        for event in events
        if isinstance(event, MessageEndEvent)
        and isinstance(event.message, Message)
        and event.message.text == NO_PROGRESS_RECOVERY_PROMPT
    ]
    end = next(event for event in reversed(events) if isinstance(event, AgentEndEvent))
    return stream, executed, nudges, end


def cycle(period, repetitions, *, marker=0):
    actions = [
        ("wait", {"duration_ms": 120, "marker": marker}),
        ("key", {"keys": ["ESC"], "marker": marker}),
        ("read", {"path": "state", "marker": marker}),
    ][:period]
    return actions * repetitions


@pytest.mark.asyncio
@pytest.mark.parametrize("period", [1, 2, 3])
async def test_warning_boundary_and_single_nudge(period):
    # The below-boundary half alone would pass with a dead guard. The second
    # half is its positive control, so deleting the guard fails this test too.
    stream, executed, nudges, end = await run_calls(cycle(period, NO_PROGRESS_WARNING - 1))
    assert nudges == []
    assert end.error is None
    assert len(stream.requests) == len(executed) + 1

    stream, executed, nudges, end = await run_calls(cycle(period, NO_PROGRESS_WARNING + 2))
    assert len(nudges) == 1
    assert end.error is None
    assert len(stream.requests) == len(executed) + 1
    recovery_requests = [
        index
        for index, request in enumerate(stream.requests)
        if any(message.text == NO_PROGRESS_RECOVERY_PROMPT for message in request.messages)
    ]
    assert recovery_requests[0] == period * NO_PROGRESS_WARNING
    assert nudges[0] in end.messages
    assert is_harness_chrome(nudges[0].text)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["narration", "declared-i", "nested-i"])
async def test_only_injected_intent_is_cosmetic(kind):
    properties = {"i": {"type": "string"}} if kind == "declared-i" else {}
    schema = apply_intent_schema({"type": "object", "properties": properties})
    count = NO_PROGRESS_LIMIT + 2
    calls = [
        ("probe", {"i": f"Inspecting row {n}", "meta": {"i": n if kind == "nested-i" else 0}})
        for n in range(count)
    ]
    stream, executed, nudges, end = await run_calls(calls, parameters=schema)
    if kind == "narration":
        assert len(nudges) == 1
        recovery_turn = next(
            index
            for index, request in enumerate(stream.requests)
            if any(m.text == NO_PROGRESS_RECOVERY_PROMPT for m in request.messages)
        )
        assert recovery_turn == NO_PROGRESS_WARNING
        assert len(executed) == NO_PROGRESS_LIMIT
        assert end.error and "No progress" in end.error
    else:
        assert not nudges
        assert len(executed) == count
        assert end.error is None


@pytest.mark.asyncio
async def test_argument_key_order_is_not_progress():
    calls = [
        (
            ("wait", {"duration_ms": 120, "nested": {"a": 1, "b": 2}})
            if index % 2
            else ("wait", {"nested": {"b": 2, "a": 1}, "duration_ms": 120})
        )
        for index in range(NO_PROGRESS_WARNING)
    ]
    _, _, nudges, end = await run_calls(calls)
    assert len(nudges) == 1
    assert end.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("media", [False, True])
async def test_changing_results_are_progress_with_live_guard_control(media):
    count = NO_PROGRESS_LIMIT * 3
    changing = [
        (
            [ImageContent(data=f"image-{index}", mime_type="image/png")]
            if media
            else [TextContent(text=f"progress-{index}")]
        )
        for index in range(count)
    ]
    stream, _, nudges, end = await run_calls(cycle(1, count), results=changing)
    assert len(stream.requests) == count + 1
    assert nudges == []
    assert end.error is None
    # Appending an unchanged tail verifies the same detector was actually live,
    # rather than a disconnected guard satisfying the polling assertion.
    _, _, nudges, end = await run_calls(
        cycle(1, count + NO_PROGRESS_WARNING),
        results=changing + [[TextContent(text="settled")]] * NO_PROGRESS_WARNING,
    )
    assert len(nudges) == 1
    assert end.error is None


def captured_image(*, revision=0, data=b"same image", mime_type="image/png"):
    return [
        ImageContent(
            data=base64.b64encode(data).decode("ascii"),
            mime_type=mime_type,
            captured_frame=CapturedFrame(
                stream_id="synthetic-stream",
                revision_id=str(revision),
                producer_scope="synthetic-producer",
            ),
        )
    ]


async def assert_unchanged_capture_stops(*, advancing_revision):
    count = NO_PROGRESS_LIMIT * 3
    stream, executed, nudges, end = await run_calls(
        cycle(1, count),
        results=[
            captured_image(revision=index if advancing_revision else 0) for index in range(count)
        ],
    )
    assert len(executed) == NO_PROGRESS_LIMIT
    assert len(stream.requests) == NO_PROGRESS_LIMIT
    assert len(nudges) == 1
    assert end.error is not None
    assert "No progress: repeated tool action or short cycle" in end.error
    recovery_requests = [
        index
        for index, request in enumerate(stream.requests)
        if any(message.text == NO_PROGRESS_RECOVERY_PROMPT for message in request.messages)
    ]
    assert recovery_requests[0] == NO_PROGRESS_WARNING


@pytest.mark.asyncio
@pytest.mark.parametrize("advancing_revision", [True, False], ids=["advancing", "fixed"])
async def test_identical_image_content_stops_despite_capture_metadata(advancing_revision):
    await assert_unchanged_capture_stops(advancing_revision=advancing_revision)
    if not advancing_revision:
        # A fixed-metadata case alone also passes the old, provenance-sensitive
        # implementation. Pair it with the measured defect as a live control.
        await assert_unchanged_capture_stops(advancing_revision=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_field", ["bytes", "media_type"])
async def test_changed_image_content_is_progress_with_identical_metadata(changed_field):
    count = NO_PROGRESS_LIMIT * 3
    if changed_field == "bytes":
        results = [captured_image(data=f"image-{index}".encode()) for index in range(count)]
    else:
        # One type transition immediately before the warning boundary must
        # reset the streak. Alternating two types forever would legitimately
        # form a period-2 cycle, not demonstrate forward progress.
        count = 2 * (NO_PROGRESS_WARNING - 1)
        results = [
            captured_image(mime_type="image/png" if index < count // 2 else "image/jpeg")
            for index in range(count)
        ]
    stream, executed, nudges, end = await run_calls(cycle(1, count), results=results)
    assert len(executed) == count
    assert len(stream.requests) == count + 1
    assert nudges == []
    assert end.error is None
    # The no-stop assertions alone would pass with a dead detector (or the old
    # composition). This control must fail if capture revisions mask stasis.
    await assert_unchanged_capture_stops(advancing_revision=True)


@pytest.mark.asyncio
async def test_recovery_budget_is_per_run_not_per_streak():
    calls = []
    for marker in range(MAX_NO_PROGRESS_RECOVERIES + 2):
        calls.extend(cycle(1, NO_PROGRESS_WARNING, marker=marker))
    stream, _, nudges, end = await run_calls(calls)
    assert len(nudges) == MAX_NO_PROGRESS_RECOVERIES
    assert end.error is None
    assert len(stream.requests) == len(calls) + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("period,batch_size", [(1, 1), (2, 1), (3, 1), (2, 2), (3, 3)])
async def test_limit_ends_run_with_diagnosable_repetition_error(period, batch_size):
    stream, executed, nudges, end = await run_calls(
        cycle(period, NO_PROGRESS_LIMIT + 2), batch_size=batch_size
    )
    assert len(nudges) == 1
    assert end.error is not None
    assert "No progress: repeated tool action or short cycle" in end.error
    assert f"period {period}" in end.error
    assert f"{NO_PROGRESS_LIMIT} repetitions" in end.error
    assert len(executed) == period * NO_PROGRESS_LIMIT
    assert len(stream.requests) == len(executed) // batch_size


@pytest.mark.asyncio
async def test_existing_all_error_limit_wins_before_success_guard():
    _, executed, nudges, end = await run_calls(cycle(1, NO_PROGRESS_LIMIT), errors=True)
    assert len(executed) == REPEATED_TOOL_ERROR_LIMIT
    assert nudges == []
    assert end.error is not None
    assert "returned the same errors" in end.error
    # Positive control also makes this regression case fail if the new guard
    # is removed, without modifying the existing failure-guard tests.
    _, _, nudges, end = await run_calls(cycle(1, NO_PROGRESS_WARNING))
    assert len(nudges) == 1
    assert end.error is None


def advisories(messages):
    return [m for m in messages if isinstance(m, Message) and m.text == UNCHANGED_BATCH_OBSERVATION]


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [True, False])
async def test_error_guard_uses_execution_schema(declared):
    count = NO_PROGRESS_LIMIT + 1
    schema = apply_intent_schema(
        {"type": "object", "properties": {"i": {"type": "string"}} if declared else {}}
    )
    calls = [("probe", {"i": str(i), **({"fixed": 1} if declared else {})}) for i in range(count)]
    _, executed, _, end = await run_calls(calls, errors=True, parameters=schema)
    assert len(executed) == (count if declared else REPEATED_TOOL_ERROR_LIMIT)
    assert (end.error is None) == declared


@pytest.mark.asyncio
@pytest.mark.parametrize("pattern", ["[{}]", "!{}"])
async def test_distinct_unparsed_arguments_break_error_streak(pattern):
    _, executed, _, end = await run_calls(
        [("probe", pattern.format(i)) for i in range(NO_PROGRESS_LIMIT + 1)]
    )
    assert not executed and end.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "actions,states,batch,contract,note_at",
    [
        ("aaa", ["pending", "pending", "ready"], 1, True, 2),
        ("aaa", ["pending", "running", "pending"], 1, True, None),
        ("ababab", ["x"] * 6, 2, True, 2),
        ("abac", ["x"] * 4, 2, True, None),
        ("abab", ["x", "x", "x", "y"], 2, True, None),
        ("aa", ["x"] * 2, 2, True, None),
        ("abcda", ["x"] * 5, 1, True, 5),
        # A different URL is a different action even with byte-identical output.
        # Only the final fetch matches the first, across four intervening calls.
        (
            [
                ("fetch", {"url": "https://example.org/"}),
                ("fetch", {"url": "https://example.org/#releases"}),
                "search",
                "read",
                "list",
                ("fetch", {"url": "https://example.org/"}),
            ],
            ["x"] * 6,
            1,
            True,
            6,
        ),
        (
            ["first", *(f"probe{i}" for i in range(NO_PROGRESS_LIMIT)), "first"],
            ["x"] * (NO_PROGRESS_LIMIT + 2),
            1,
            True,
            None,
        ),
        ("aaa", ["x"] * 3, 1, False, None),
        ("aa", ["aborted"] * 2, 1, True, None),
    ],
)
async def test_contract_advisory_at_continuation(actions, states, batch, contract, note_at):
    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY

    stream, executed, _, end = await run_calls(
        [(action, {}) if isinstance(action, str) else action for action in actions],
        results=[[TextContent(text=s)] for s in states],
        batch_size=batch,
        contract=contract,
    )
    assert len(executed) == len(actions) and end.error is None
    assert len(stream.requests) == 1 + len(actions) // batch
    notes = advisories(end.messages)
    assert len(notes) == int(note_at is not None)
    if note_at is not None:
        (note,) = notes
        assert (
            is_harness_chrome(note.text) and (note.provider_payload or {})[RENDERED_INJECTION_KEY]
        )
        assert [i for i, r in enumerate(stream.requests) if note in r.messages] == list(
            range(note_at, len(stream.requests))
        )
        rows = stream.requests[note_at].messages
        assert rows[rows.index(note) - 1].role == "tool"
        assert stream.requests[note_at].tools
    if states[-1] == "ready":
        result, answer = end.messages[-2:]
        assert isinstance(result, Message) and result.text == "ready"
        assert isinstance(answer, Message) and answer.text == '{"status":"ready"}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first,second",
    [({"partial_result": True}, {}), ({}, {"__synthetic": True}), ({}, {FAULT_KEY: "aborted"})],
)
async def test_incomplete_receipt_is_not_contract_evidence(first, second):
    _, _, _, end = await run_calls(cycle(1, 2), contract=True, details=[first, second])
    assert end.error is None
    assert not advisories(end.messages)


@pytest.mark.asyncio
async def test_contract_keeps_error_and_global_recovery_budgets():
    _, executed, _, end = await run_calls(
        cycle(1, REPEATED_TOOL_ERROR_LIMIT), contract=True, errors=True
    )
    assert len(executed) == REPEATED_TOOL_ERROR_LIMIT and end.error
    assert not advisories(end.messages)
    _, _, nudges, end = await run_calls(cycle(1, NO_PROGRESS_LIMIT), contract=True)
    assert len(nudges) == 1 and end.error and str(NO_PROGRESS_LIMIT) in end.error
    assert len(advisories(end.messages)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [False, True])
async def test_early_advisory_ignores_capture_provenance_only(changed):
    stream, _, _, end = await run_calls(
        cycle(1, 2),
        contract=True,
        results=[
            captured_image(),
            captured_image(revision=2, data=b"different" if changed else b"same image"),
        ],
    )
    assert end.error is None
    assert bool(advisories(stream.requests[2].messages)) != changed


@pytest.mark.asyncio
async def test_steering_resets_advisory_comparison():
    steering = []

    def after_batch(messages):
        if sum(m.role == "tool" for m in messages) == 1:
            steering.append(Message.user("Please check the next state"))

    async def drain():
        pending = steering[:]
        steering.clear()
        return pending

    stream, _, _, end = await run_calls(
        cycle(1, 3), contract=True, on_turn_end=after_batch, get_steering_messages=drain
    )
    assert end.error is None
    assert any(m.text == "Please check the next state" for m in stream.requests[1].messages)
    assert not advisories(stream.requests[2].messages)
    assert advisories(stream.requests[3].messages)
