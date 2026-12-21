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


def _clock_ticked_screen_image(*, clock_shade: int, dialog: bool = False) -> list[ImageContent]:
    """Real 640x360 desktop PNG where ``clock_shade`` varies the top 4% bar."""
    import io

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 360), (242, 244, 248))
    draw = ImageDraw.Draw(img)
    # Top 4% (0..14px) OS clock region and bottom 5% (342..360px) taskbar.
    draw.rectangle((0, 0, 640, 12), fill=(32, 36, 44))
    draw.rectangle((560, 2, 632, 10), fill=(clock_shade, clock_shade, clock_shade))
    draw.rectangle((0, 344, 640, 360), fill=(28, 32, 40))
    draw.rectangle((40, 36, 600, 320), fill=(255, 255, 255), outline=(180, 186, 196))
    if dialog:
        draw.rectangle((180, 100, 460, 250), fill=(48, 56, 72), outline=(10, 14, 22))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return [
        ImageContent(data=base64.b64encode(buf.getvalue()).decode("ascii"), mime_type="image/png")
    ]


@pytest.mark.asyncio
async def test_clock_masked_visual_stagnation_nudges_cleanly_and_masks_clock_in_cycle_guard():
    """Perceptual visual stagnation fires at 6 stagnant image turns (spaced at
    6, 12, and 18, capped at 3, escalating on nudges #2/#3) even when click
    coordinates vary and the top-bar clock ticks every turn; resets when the
    screen genuinely changes; and clock ticks no longer disguise an
    identical-action loop in _result_digest."""
    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
    from local_operator.harness.loop import (
        MAX_VISUAL_STAGNATION_NUDGES,
        SLEEP_POLL_PIVOT_PROMPT,
        VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT,
        VISUAL_STAGNATION_PIVOT_PROMPT,
        VISUAL_STAGNATION_WARNING,
    )

    stagnation_prompts = {
        VISUAL_STAGNATION_PIVOT_PROMPT,
        VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT,
    }

    # 1. Below boundary (5 stagnant turns with varying coords + ticking clock) -> 0 nudges.
    calls_5 = [("click", {"x": 100 + i, "y": 200}) for i in range(VISUAL_STAGNATION_WARNING - 1)]
    imgs_5 = [_clock_ticked_screen_image(clock_shade=120 + i * 20) for i in range(len(calls_5))]
    _, _, _, end_5 = await run_calls(calls_5, results=imgs_5)
    assert end_5.error is None
    assert not any(isinstance(m, Message) and m.text in stagnation_prompts for m in end_5.messages)

    # 2. 18 stagnant turns with varying click coords and ticking clock -> 3 nudges
    #    (at turns 6, 12, and 18, with escalation copy on nudges #2/#3),
    #    conservative abort does NOT fire.
    calls_18 = [("click", {"x": 100 + i, "y": 200}) for i in range(18)]
    imgs_18 = [_clock_ticked_screen_image(clock_shade=50 + i * 10) for i in range(18)]
    stream_18, _, _, end_18 = await run_calls(calls_18, results=imgs_18)
    assert end_18.error is None
    pivot_msgs = [
        m for m in end_18.messages if isinstance(m, Message) and m.text in stagnation_prompts
    ]
    assert len(pivot_msgs) == MAX_VISUAL_STAGNATION_NUDGES
    assert pivot_msgs[0].text == VISUAL_STAGNATION_PIVOT_PROMPT
    assert all(m.text == VISUAL_STAGNATION_ESCALATION_PIVOT_PROMPT for m in pivot_msgs[1:])
    assert all((m.provider_payload or {}).get(RENDERED_INJECTION_KEY) is True for m in pivot_msgs)
    assert not any(
        isinstance(m, Message) and m.text == SLEEP_POLL_PIVOT_PROMPT for m in end_18.messages
    )
    first_seen = next(
        idx
        for idx, req in enumerate(stream_18.requests)
        if any(m.text == VISUAL_STAGNATION_PIVOT_PROMPT for m in req.messages)
    )
    assert first_seen == VISUAL_STAGNATION_WARNING

    # 3. Positive progress control: screen changes on turn 4 -> resets streak -> 0 nudges!
    calls_prog = [("click", {"x": 100 + i, "y": 200}) for i in range(8)]
    imgs_prog = [
        _clock_ticked_screen_image(clock_shade=60 + i * 15, dialog=(i >= 4)) for i in range(8)
    ]
    _, _, _, end_prog = await run_calls(calls_prog, results=imgs_prog)
    assert end_prog.error is None
    assert not any(
        isinstance(m, Message) and m.text in stagnation_prompts for m in end_prog.messages
    )

    # 4. Identical action + ticking clock PNGs: perceptual digest masks the clock
    #    so the existing NO_PROGRESS_WARNING (12) still triggers!
    same_calls = [("wait", {"duration_ms": 100})] * NO_PROGRESS_WARNING
    ticked_imgs = [
        _clock_ticked_screen_image(clock_shade=30 + i * 18) for i in range(NO_PROGRESS_WARNING)
    ]
    _, _, nudges_cycle, end_cycle = await run_calls(same_calls, results=ticked_imgs)
    assert end_cycle.error is None
    assert len(nudges_cycle) == 1


@pytest.mark.asyncio
async def test_sleep_poll_streak_injects_strategy_pivot_and_ignores_non_polling():
    """4 consecutive structurally similar ``bash`` sleep-polling turns inject
    ``SLEEP_POLL_PIVOT_PROMPT`` (capped at 2 nudges, zero prefix wipe), while
    3 turns, distinct commands, or non-sleep commands containing the word
    ``sleep`` in grep/echo arguments never trigger."""
    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
    from local_operator.harness.loop import (
        MAX_SLEEP_POLL_NUDGES,
        SLEEP_POLL_PIVOT_PROMPT,
        SLEEP_POLL_WARNING,
    )

    # 1. 3 consecutive sleep polls (below boundary) -> 0 nudges.
    calls_3 = [("bash", {"command": f"sleep {d} && ps aux | grep render"}) for d in (2, 5, 3)]
    _, _, _, end_3 = await run_calls(
        calls_3, results=[[TextContent(text=f"tick-{i}")] for i in range(3)]
    )
    assert end_3.error is None
    assert not any(
        isinstance(m, Message) and m.text == SLEEP_POLL_PIVOT_PROMPT for m in end_3.messages
    )

    # 2. 10 consecutive sleep polls with varying durations & varying stdout ->
    #    nudges at turns 4 and 8 (capped at MAX_SLEEP_POLL_NUDGES = 2), no hard abort.
    durations = [2, 5, 3, 5, 2, 4, 3, 5, 2, 6]
    calls_10 = [("bash", {"command": f"sleep {d} && ps aux | grep render"}) for d in durations]
    stream_10, _, _, end_10 = await run_calls(
        calls_10, results=[[TextContent(text=f"still running {i}")] for i in range(10)]
    )
    assert end_10.error is None
    sleep_nudges = [
        m for m in end_10.messages if isinstance(m, Message) and m.text == SLEEP_POLL_PIVOT_PROMPT
    ]
    assert len(sleep_nudges) == MAX_SLEEP_POLL_NUDGES
    assert all((m.provider_payload or {}).get(RENDERED_INJECTION_KEY) is True for m in sleep_nudges)
    first_req = next(
        idx
        for idx, req in enumerate(stream_10.requests)
        if any(m.text == SLEEP_POLL_PIVOT_PROMPT for m in req.messages)
    )
    assert first_req == SLEEP_POLL_WARNING

    # 3. Negative controls: grep/echo mentioning sleep, or distinct multi-step scripts -> 0 nudges.
    non_poll_calls = [
        ("bash", {"command": 'grep "sleep 5" scripts/run.sh'}),
        ("bash", {"command": 'echo "sleep 5"'}),
        ("bash", {"command": "sleep 1 && ./step1.sh"}),
        ("bash", {"command": "sleep 1 && ./step2.sh"}),
        ("bash", {"command": "sleep 1 && ./step3.sh"}),
        ("bash", {"command": "sleep 1 && ./step4.sh"}),
    ]
    _, _, _, end_neg = await run_calls(
        non_poll_calls, results=[[TextContent(text=f"ok-{i}")] for i in range(len(non_poll_calls))]
    )
    assert end_neg.error is None
    assert not any(
        isinstance(m, Message) and m.text == SLEEP_POLL_PIVOT_PROMPT for m in end_neg.messages
    )


@pytest.mark.asyncio
async def test_gen15_long_sleep_and_compound_polling_triggers_nudge_at_3_turns():
    """Compound ``sleep <N> ; ...`` / ``sleep <N> && ...`` long sleeps (>= 30s)
    trigger ``SLEEP_POLL_PIVOT_PROMPT`` (nudging ``bash(timeout=600)`` or
    ``wait <pid>``) at turn 3 while 2 long-sleep turns stay clean."""
    from local_operator.harness.loop import (
        _SLEEP_POLL_CMD_RE,
        LONG_SLEEP_POLL_MIN_SECONDS,
        LONG_SLEEP_POLL_WARNING,
        MAX_SLEEP_POLL_NUDGES,
        SLEEP_POLL_PIVOT_PROMPT,
    )

    assert LONG_SLEEP_POLL_MIN_SECONDS == 30.0
    assert LONG_SLEEP_POLL_WARNING == 3
    assert "bash(timeout=600)" in SLEEP_POLL_PIVOT_PROMPT
    assert "wait <pid>" in SLEEP_POLL_PIVOT_PROMPT
    assert _SLEEP_POLL_CMD_RE.search("sleep 100; wc -l out.log") is not None
    assert _SLEEP_POLL_CMD_RE.search("sleep 110 && wc -l out.log") is not None
    assert _SLEEP_POLL_CMD_RE.search("while true; do sleep 30; wc -l log; done") is not None
    assert _SLEEP_POLL_CMD_RE.search('grep "sleep 100; wc" run.sh') is None

    # 1. 2 consecutive long sleeps -> below boundary (0 nudges).
    calls_2 = [
        ("bash", {"command": "sleep 100; wc -l render.log"}),
        ("bash", {"command": "sleep 110; wc -l render.log"}),
    ]
    _, _, _, end_2 = await run_calls(
        calls_2, results=[[TextContent(text=f"lines {i}")] for i in range(2)]
    )
    assert not any(
        isinstance(m, Message) and m.text == SLEEP_POLL_PIVOT_PROMPT for m in end_2.messages
    )

    # 2. 7 consecutive long sleeps (>= 30s, mixing `;`, `&&`, and `1m`) ->
    #    fires at turn 3 and turn 6 (capped at MAX_SLEEP_POLL_NUDGES=2).
    long_cmds = [
        "sleep 100; wc -l render.log",
        "sleep 110 && wc -l render.log",
        "sleep 115 ; wc -l render.log",
        "sleep 1m; tail -n 5 render.log",
        "sleep 45 && ps aux | grep ffmpeg",
        "sleep 60; wc -l render.log",
        "sleep 90; wc -l render.log",
    ]
    calls_7 = [("bash", {"command": cmd}) for cmd in long_cmds]
    stream_7, _, _, end_7 = await run_calls(
        calls_7, results=[[TextContent(text=f"progress {i}")] for i in range(7)]
    )
    assert end_7.error is None
    nudges = [
        m for m in end_7.messages if isinstance(m, Message) and m.text == SLEEP_POLL_PIVOT_PROMPT
    ]
    assert len(nudges) == MAX_SLEEP_POLL_NUDGES
    first_req = next(
        idx
        for idx, req in enumerate(stream_7.requests)
        if any(m.text == SLEEP_POLL_PIVOT_PROMPT for m in req.messages)
    )
    assert first_req == LONG_SLEEP_POLL_WARNING

    # 3. Compound `;` and `&&` equivalence on short sleeps still triggers at turn 4.
    short_mixed = [
        ("bash", {"command": "sleep 2; ps aux"}),
        ("bash", {"command": "sleep 3 && ps aux"}),
        ("bash", {"command": "sleep 4 ; ps aux"}),
        ("bash", {"command": "sleep 5 && ps aux"}),
    ]
    _, _, _, end_short = await run_calls(
        short_mixed, results=[[TextContent(text=f"s-{i}")] for i in range(4)]
    )
    assert any(
        isinstance(m, Message) and m.text == SLEEP_POLL_PIVOT_PROMPT for m in end_short.messages
    )


@pytest.mark.asyncio
async def test_stepper_counter_25_clicks_no_false_stagnation_while_frozen_clock_aborts():
    """BLOCKER-2 regression: clicking a ``+`` stepper button 25 times while a
    14pt counter increments ``1..25`` on a 1280x720 desktop canvas must produce
    0 visual stagnation nudges, 0 ``no_progress`` warnings, and 0 hard aborts;
    25 genuinely unchanged frames with a ticking top-bar clock on the same
    stepper button DO trigger stagnation at 6, warning at 12, and abort at 24."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    from local_operator.harness.loop import VISUAL_STAGNATION_PIVOT_PROMPT

    try:
        font14 = ImageFont.load_default(size=14)
    except TypeError:
        font14 = ImageFont.load_default()

    def _stepper_frame(*, count: int, clock_shade: int) -> list[ImageContent]:
        img = Image.new("RGB", (1280, 720), (242, 244, 248))
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, 1280, 26), fill=(32, 36, 44))
        draw.rectangle((1120, 4, 1260, 22), fill=(clock_shade, clock_shade, clock_shade))
        draw.rectangle((0, 686, 1280, 720), fill=(28, 32, 40))
        draw.rectangle((320, 60, 1220, 640), fill=(255, 255, 255), outline=(180, 186, 196))
        draw.text((402, 194), str(count), fill=(20, 24, 32), font=font14)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return [
            ImageContent(
                data=base64.b64encode(buf.getvalue()).decode("ascii"),
                mime_type="image/png",
            )
        ]

    # 1. Progressing 25-click '+' stepper (1..25): zero nudges, zero warnings, zero aborts!
    stepper_calls = [("click", {"x": 460, "y": 200})] * 25
    progressing_frames = [
        _stepper_frame(count=i + 1, clock_shade=60 + (i * 7) % 180) for i in range(25)
    ]
    _, executed_prog, nudges_prog, end_prog = await run_calls(
        stepper_calls, results=progressing_frames
    )
    assert len(executed_prog) == 25
    assert nudges_prog == []
    assert end_prog.error is None
    assert not any(
        isinstance(m, Message) and m.text == VISUAL_STAGNATION_PIVOT_PROMPT
        for m in end_prog.messages
    )

    # 2. Frozen 25-click '+' stepper (stuck at count=1 while top-bar clock ticks every turn):
    #    triggers visual stagnation nudge at 6, NO_PROGRESS_WARNING at 12, hard-abort at 24!
    frozen_frames = [_stepper_frame(count=1, clock_shade=60 + (i * 7) % 180) for i in range(25)]
    _, executed_frozen, nudges_frozen, end_frozen = await run_calls(
        stepper_calls, results=frozen_frames
    )
    assert len(executed_frozen) == NO_PROGRESS_LIMIT
    assert len(nudges_frozen) == 1
    assert end_frozen.error is not None and "No progress" in end_frozen.error
    assert any(
        isinstance(m, Message) and m.text == VISUAL_STAGNATION_PIVOT_PROMPT
        for m in end_frozen.messages
    )
