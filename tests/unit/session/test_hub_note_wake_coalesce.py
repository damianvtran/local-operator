"""A child's unprompted hub note and its own settle wake the parent ONCE.

Measured motivation (see ``harness.comms.HUB_NOTE_WAKE_GRACE_S``): 60%
of child->parent notes were followed by the same job's settle within 120 s,
and each note cut the parent's parked ``wait`` short — one full-context model
call to read the note and re-issue ``wait``, then a second wake for the result.

Every test here drives a REAL ``Session`` and its real ``SubagentComms``, with
scripted job runners standing in for children (no provider), so the wake path
is the one production runs: ``reply_to_parent`` -> ``queue_aside_coalesced`` ->
``_PeerArrival.mark`` -> the ``wait`` tool's park loop.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from local_operator.harness import comms as comms_module
from local_operator.harness.message_types import HUB_MESSAGE_TYPE
from local_operator.harness.types import (
    CustomMessage,
    Message,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
)
from tests.unit.session.test_session import ScriptedStream, make_session, wait_for


def _grace(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    # Each test states the window it is about rather than inheriting the default.
    monkeypatch.setattr(comms_module, "HUB_NOTE_WAKE_GRACE_S", seconds)


#: The status the parent writes before it parks. These turns open on a person's
#: prompt, and a reply is owed before a blocking ``wait`` (session/owed_reply.py:
#: without it the wait is refused). Long enough to count as the reply.
STATUS_BEFORE_WAIT = (
    "Status: the child is running and has not reported yet. I am parking on its job "
    "now and will relay its result to you as soon as it lands; nothing else is in "
    "flight, no files have changed, and there is nothing you need to do in the "
    "meantime while the review is in progress."
)


def _wait_call(job_id: str, call_id: str = "w1", wait_ms: int = 600_000) -> list[StreamEvent]:
    return [
        StreamTextDelta(delta=STATUS_BEFORE_WAIT),
        StreamToolCallDelta(
            index=0,
            id=call_id,
            name="wait",
            argument_delta=json.dumps({"job_id": job_id, "wait_ms": wait_ms}),
        ),
        StreamEndEvent(stop_reason="toolUse"),
    ]


def _tool_texts(messages: list[Any]) -> list[str]:
    return [m.text for m in messages if isinstance(m, Message) and m.role == "tool"]


def _wire(messages: list[Any]) -> str:
    return "\n".join(getattr(m, "text", "") or "" for m in messages)


async def _no_leaks(session: Any) -> None:
    await session.dispose()
    assert not session._background_tasks, "dispose must reap every deferred-mark timer"


@pytest.mark.asyncio
async def test_note_then_settle_wakes_the_parked_wait_once_with_the_result(tmp_path, monkeypatch):
    """(1) note, settle 2 s later: ONE wait return carrying the result; the
    note rides the very next request."""
    _grace(monkeypatch, 20.0)
    release = asyncio.Event()
    turns: list[list[StreamEvent]] = []
    stream = ScriptedStream(turns)
    session = make_session(tmp_path, stream)
    comms = session.subagent_comms

    async def child(job_id, signal, report_progress):
        await release.wait()
        comms.reply_to_parent(job_id, "report: all three fixtures pass")
        await asyncio.sleep(2.0)
        return "final: fixtures pass, PR ready"

    job_id = session.jobs.register("task", "reviewer", child)
    turns.append(_wait_call(job_id))
    turns.append([StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")])

    prompt = asyncio.ensure_future(session.prompt("await the reviewer"))
    await wait_for(lambda: len(stream.requests) == 1)
    await asyncio.sleep(0.05)
    started = time.perf_counter()
    release.set()
    await asyncio.wait_for(prompt, timeout=10)
    elapsed = time.perf_counter() - started

    assert len(stream.requests) == 2, "the note must not buy its own model call"
    assert 1.8 < elapsed < 5.0, elapsed
    follow_up = stream.requests[1].messages
    [wait_text] = _tool_texts(follow_up)
    assert "still running" not in wait_text
    assert "final: fixtures pass, PR ready" in wait_text
    assert "report: all three fixtures pass" in _wire(follow_up), "the note must not be lost"
    assert session._peer_arrival.arrivals() == {HUB_MESSAGE_TYPE: 1}, "marked exactly once"
    await _no_leaks(session)


@pytest.mark.asyncio
async def test_note_without_settle_interrupts_the_wait_after_the_grace(tmp_path, monkeypatch):
    """(2) a genuine mid-job note still arrives — at most ``grace`` late."""
    _grace(monkeypatch, 0.5)
    gate = asyncio.Event()
    turns: list[list[StreamEvent]] = []
    stream = ScriptedStream(turns)
    session = make_session(tmp_path, stream)
    comms = session.subagent_comms
    noted = asyncio.Event()

    async def child(job_id, signal, report_progress):
        await noted.wait()
        comms.reply_to_parent(job_id, "I am blocked: no staging credentials")
        await gate.wait()
        return "late"

    job_id = session.jobs.register("task", "deployer", child)
    turns.append(_wait_call(job_id))
    turns.append([StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")])

    prompt = asyncio.ensure_future(session.prompt("await the deploy"))
    await wait_for(lambda: len(stream.requests) == 1)
    await asyncio.sleep(0.05)
    started = time.perf_counter()
    noted.set()
    await asyncio.wait_for(prompt, timeout=5)
    elapsed = time.perf_counter() - started

    assert 0.4 < elapsed < 2.0, f"the note must wait out the grace, no longer: {elapsed:.2f}s"
    follow_up = stream.requests[1].messages
    [wait_text] = _tool_texts(follow_up)
    assert "still running" in wait_text and "hub message" in wait_text
    assert "I am blocked: no staging credentials" in _wire(follow_up)
    row = session.jobs.get(job_id)
    assert row is not None and row.status == "running"
    gate.set()
    await _no_leaks(session)


@pytest.mark.asyncio
async def test_an_answer_to_an_armed_question_is_never_delayed(tmp_path, monkeypatch):
    """(3) the armed path resolves the asker's future synchronously and does
    not go through the deferred mark at all."""
    _grace(monkeypatch, 30.0)
    gate = asyncio.Event()
    session = make_session(tmp_path, ScriptedStream([]))
    comms = session.subagent_comms

    async def child(job_id, signal, report_progress):
        await gate.wait()
        return "done"

    job_id = session.jobs.register("task", "parser", child)
    comms.record_launch(job_id, "parser")

    class _Child:
        def __init__(self) -> None:
            self.asides: list[Any] = []

        def queue_aside(self, thunk):
            self.asides.append(thunk)

        def steer_message(self, message):  # pragma: no cover - unused here
            pass

        def subscribe(self, handler):
            return lambda: None

    fake = _Child()
    comms.attach(job_id, fake, tmp_path)
    session._is_streaming = True  # a busy parent: the case that WOULD defer a note
    try:
        question = asyncio.ensure_future(comms.ask(job_id, "are you stuck?", 5_000))
        await wait_for(lambda: bool(fake.asides))
        [thunk] = fake.asides
        thunk()  # the child's boundary materializes the question: now armed
        started = time.perf_counter()
        assert comms.reply_to_parent(job_id, "not stuck") == "answered the parent's question"
        reply = await asyncio.wait_for(question, timeout=1)
        assert time.perf_counter() - started < 0.5
        assert reply.text == "not stuck"
        assert not session._background_tasks, "an answer must not arm a deferred mark"
    finally:
        session._is_streaming = False
        gate.set()
    await _no_leaks(session)


@pytest.mark.asyncio
async def test_dispose_inside_the_window_leaks_nothing_and_loses_nothing(tmp_path, monkeypatch):
    """(4) dispose cancels the timer, still counts the arrival, and the note
    stays queued for the boundary."""
    _grace(monkeypatch, 30.0)
    gate = asyncio.Event()
    session = make_session(tmp_path, ScriptedStream([]))
    comms = session.subagent_comms

    async def child(job_id, signal, report_progress):
        await gate.wait()
        return "done"

    job_id = session.jobs.register("task", "worker", child)
    session._is_streaming = True
    comms.reply_to_parent(job_id, "halfway there")
    session._is_streaming = False
    assert session._peer_arrival.count() == 0, "a busy parent's wake is deferred"
    assert len(session._background_tasks) == 1
    assert len(session._aside_thunks) == 1, "the note itself is queued immediately"

    await session.dispose()
    assert not session._background_tasks
    assert session._peer_arrival.arrivals() == {HUB_MESSAGE_TYPE: 1}, "cancel still marks"
    [thunk] = session._aside_thunks
    assert callable(thunk)
    note = thunk()
    assert isinstance(note, CustomMessage)
    assert "halfway there" in note.details["body"]
    from local_operator.session.transcript import Transcript

    restored = Transcript(session._transcript.directory).build_llm_history()
    assert sum("halfway there" in json.dumps(m.model_dump(mode="json")) for m in restored) == 1
    print("\ndispose restored transcript: halfway there appears exactly once")
    gate.set()


@pytest.mark.asyncio
async def test_a_zero_window_is_todays_behaviour_exactly(tmp_path, monkeypatch):
    """(5) knob = 0: immediate mark, plain aside, no timer — mid-turn too."""
    _grace(monkeypatch, 0.0)
    gate = asyncio.Event()
    turns: list[list[StreamEvent]] = []
    stream = ScriptedStream(turns)
    session = make_session(tmp_path, stream)
    comms = session.subagent_comms
    noted = asyncio.Event()

    async def child(job_id, signal, report_progress):
        await noted.wait()
        comms.reply_to_parent(job_id, "report")
        await asyncio.sleep(1.0)
        return "final"

    job_id = session.jobs.register("task", "reviewer", child)
    turns.append(_wait_call(job_id, "w1"))
    turns.append(_wait_call(job_id, "w2"))
    turns.append([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    prompt = asyncio.ensure_future(session.prompt("await"))
    await wait_for(lambda: len(stream.requests) == 1)
    await asyncio.sleep(0.05)
    started = time.perf_counter()
    noted.set()
    await wait_for(lambda: len(stream.requests) == 2, timeout=2)
    assert time.perf_counter() - started < 0.5, "the note interrupted the wait at once"
    [first] = _tool_texts(stream.requests[1].messages)
    assert "still running" in first
    await asyncio.wait_for(prompt, timeout=5)
    assert len(stream.requests) == 3, "today: note and settle are two wakes, two calls"
    gate.set()
    await _no_leaks(session)


@pytest.mark.asyncio
async def test_an_idle_parent_is_marked_at_once(tmp_path, monkeypatch):
    """An aside does not open a turn on an idle parent today; nothing is parked
    to cut short, so deferral would only add latency. Unchanged."""
    _grace(monkeypatch, 30.0)
    gate = asyncio.Event()
    session = make_session(tmp_path, ScriptedStream([]))

    async def child(job_id, signal, report_progress):
        await gate.wait()
        return "done"

    job_id = session.jobs.register("task", "worker", child)
    session.subagent_comms.reply_to_parent(job_id, "fyi")
    assert session._peer_arrival.count() == 1
    assert not session._background_tasks
    gate.set()
    await _no_leaks(session)


@pytest.mark.asyncio
async def test_three_child_fan_out_costs_fewer_parent_calls(tmp_path, monkeypatch):
    """Acceptance: the parent's model calls for 3 children that each note and
    then settle within 5 s, counted from the ACTUAL run, before vs after."""
    from local_operator.tools import builtin as builtin_module

    await_any_settled = builtin_module._await_any_settled

    async def run(grace: float) -> int:
        _grace(monkeypatch, grace)
        turns: list[list[StreamEvent]] = []

        class Stream(ScriptedStream):
            # The parent re-issues `wait` on whatever is still running, which is
            # the behaviour the transcripts show; a script cannot know in
            # advance how many wakes the run will take, so it answers live.
            def __call__(self, request, signal):
                self.requests.append(request)
                rows = {j: session.jobs.get(j) for j in ids}
                running = [j for j, row in rows.items() if row and row.status == "running"]
                undelivered = [j for j, row in rows.items() if row and not row.consumed]
                events: list[StreamEvent]
                if running or undelivered:
                    target = running or undelivered
                    events = _wait_call(target[0], f"w{len(self.requests)}")
                    events[1] = StreamToolCallDelta(
                        index=0,
                        id=f"w{len(self.requests)}",
                        name="wait",
                        argument_delta=json.dumps({"job_id": target, "wait_ms": 600_000}),
                    )
                else:
                    events = [StreamTextDelta(delta="all done"), StreamEndEvent(stop_reason="stop")]

                async def gen():
                    for event in events:
                        yield event

                return gen()

        stream = Stream(turns)
        session = make_session(tmp_path / f"g{grace}", stream)
        comms = session.subagent_comms
        start = asyncio.Event()
        baseline_parks: asyncio.Queue[None] = asyncio.Queue()

        async def await_parent_park(jobs, job_ids, remaining, signal=None, peer_event=None):
            # Provider call ENTRY is too early: a note arriving during that call
            # can be drained into its context without buying a separate turn.
            # This hook is after the previous wake's turn and wait re-arm. Its
            # preconditions pin the real event-driven path, not polling, abort,
            # an already-set wake, or a timeout shorter than our deadlock guard.
            assert jobs is session.jobs
            assert job_ids
            assert all(jobs.get(j) is not None and jobs.get(j).status == "running" for j in job_ids)
            assert all(not jobs.settled_event(j).is_set() for j in job_ids)
            assert signal is None or not signal.aborted
            assert peer_event is not None and not peer_event.is_set()
            assert 30 < remaining <= 600
            start.set()
            if grace == 0.0:
                baseline_parks.put_nowait(None)
            # Publication does not itself mean "parked". No await intervenes:
            # the real helper creates pending event waiters and suspends in
            # asyncio.wait before a released child can run on this loop.
            await await_any_settled(jobs, job_ids, remaining, signal, peer_event)

        monkeypatch.setattr(builtin_module, "_await_any_settled", await_parent_park)

        def child_for(delay_note: float, delay_settle: float):
            async def child(job_id, signal, report_progress):
                await start.wait()
                await asyncio.sleep(delay_note)
                if grace == 0.0:
                    await baseline_parks.get()
                comms.reply_to_parent(job_id, f"report from {job_id}")
                await asyncio.sleep(delay_settle)
                if grace == 0.0:
                    await baseline_parks.get()
                return f"final from {job_id}"

            return child

        ids = [
            session.jobs.register("task", f"c{i}", child_for(0.3 + i * 1.5, 1.0 + i))
            for i in range(3)
        ]
        # Only the baseline separates all six note/settle wakes into turns.
        # Gating the coalesced run's settles on a note wake would deadlock it:
        # those notes deliberately do not interrupt the parent's parked wait.
        prompt = asyncio.ensure_future(session.prompt("fan out"))
        await asyncio.wait_for(prompt, timeout=30)
        await wait_for(lambda: not session._background_tasks, timeout=5)
        calls = len(stream.requests)
        await _no_leaks(session)
        return calls

    before = await run(0.0)
    after = await run(20.0)
    print(f"\nfan-out parent model calls: before={before} after={after}")
    assert after < before, (before, after)
    assert after == 4, "one initial call + one per settle; no call is spent on a note"
    assert before == 7, "one initial call + a note wake and a settle wake per child"


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["ordinary-tool", "sibling-settle"])
async def test_early_delivery_discharges_wake_before_parent_reparks(
    tmp_path, monkeypatch, boundary
):
    """An already-read Y note cannot interrupt a later wait for X (R1).

    Compare the actual adaptive provider requests against grace=0, not an
    arithmetic prediction: the old delayed wake bought a fourth request.
    """
    from local_operator.harness.types import AgentTool, TextContent, ToolResult

    async def run(grace):
        _grace(monkeypatch, grace)
        start = asyncio.Event()

        async def slow(call_id, args, signal, on_update, context):
            start.set()
            await asyncio.sleep(0.3)
            return ToolResult(
                tool_call_id=call_id, tool_name="slow", content=[TextContent(text="ok")]
            )

        class Adaptive:
            def __init__(self):
                self.requests = []

            def __call__(self, request, signal):
                self.requests.append(request)
                if len(self.requests) == 1:
                    if boundary == "sibling-settle":
                        events = _wait_call(sibling)
                        start.set()
                    else:
                        events = [
                            StreamToolCallDelta(
                                index=0, id="slow1", name="slow", argument_delta="{}"
                            ),
                            StreamEndEvent(stop_reason="toolUse"),
                        ]
                elif (row := session.jobs.get(x)) is not None and row.status == "running":
                    events = _wait_call(x, f"x{len(self.requests)}")
                else:
                    events = [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]

                async def generate():
                    for event in events:
                        yield event

                return generate()

        stream = Adaptive()
        tool = AgentTool(name="slow", parameters={"type": "object", "properties": {}}, execute=slow)
        session = make_session(tmp_path / f"{boundary}-{grace}", stream, tools=[tool])
        comms = session.subagent_comms

        async def child_y(job_id, signal, report_progress):
            await start.wait()
            await asyncio.sleep(0.05)
            comms.reply_to_parent(job_id, "Y already delivered")
            await asyncio.sleep(3)
            return "Y done"

        async def child_x(job_id, signal, report_progress):
            await start.wait()
            await asyncio.sleep(1.3)
            return "X done"

        async def child_sibling(job_id, signal, report_progress):
            await start.wait()
            await asyncio.sleep(0.3)
            return "sibling done"

        session.jobs.register("task", "Y", child_y)
        x = session.jobs.register("task", "X", child_x)
        sibling = session.jobs.register("task", "sibling", child_sibling)
        await asyncio.wait_for(session.prompt("work"), timeout=8)
        calls = len(stream.requests)
        assert "Y already delivered" in _wire(stream.requests[1].messages)
        assert "still running" not in _tool_texts(stream.requests[-1].messages)[-1]
        await _no_leaks(session)
        return calls

    before, after = await run(0.0), await run(0.7)
    print(f"\nearly delivery {boundary}: grace=0 calls={before}; grace=0.7 calls={after}")
    assert (before, after) == (3, 3)


@pytest.mark.asyncio
async def test_cancel_before_timer_starts_still_marks_once(tmp_path, monkeypatch):
    """A never-started coroutine has no finally; the done callback owes the mark (R2)."""
    _grace(monkeypatch, 20)
    session = make_session(tmp_path, ScriptedStream([]))
    session._is_streaming = True
    session.queue_aside_coalesced(
        lambda: CustomMessage(custom_type=HUB_MESSAGE_TYPE, details={"body": "pending"}),
        settled=asyncio.Event(),
        grace_s=20,
    )
    [timer] = session._background_tasks
    timer.cancel()  # deliberately no await between spawn and cancellation
    await asyncio.gather(timer, return_exceptions=True)
    await asyncio.sleep(0)
    assert session._peer_arrival.arrivals() == {HUB_MESSAGE_TYPE: 1}
    session._is_streaming = False
    await _no_leaks(session)


@pytest.mark.asyncio
async def test_dispose_parked_parent_restores_note_without_provider_call(tmp_path, monkeypatch):
    """Q1: disposal while a real wait is parked preserves the parent's copy."""
    from local_operator.session.transcript import Transcript

    _grace(monkeypatch, 20)
    release = asyncio.Event()
    hold = asyncio.Event()
    turns = []
    stream = ScriptedStream(turns)
    session = make_session(tmp_path, stream)
    comms = session.subagent_comms

    async def child(job_id, signal, report_progress):
        await release.wait()
        comms.reply_to_parent(job_id, "durable parked-parent report")
        await hold.wait()
        return "done"

    job_id = session.jobs.register("task", "child", child)
    turns.append(_wait_call(job_id))
    prompt = asyncio.create_task(session.prompt("wait for child"))
    try:
        await wait_for(lambda: len(stream.requests) == 1)
        await asyncio.sleep(0.05)
        release.set()
        await wait_for(lambda: bool(session._coalesced_notes))
        await session.dispose()
        await asyncio.gather(prompt, return_exceptions=True)
        restored = Transcript(session._transcript.directory).build_llm_history()
        rows = [
            m
            for m in restored
            if "durable parked-parent report" in json.dumps(m.model_dump(mode="json"))
        ]
        assert len(rows) == 1
        assert len(stream.requests) == 1, "shutdown durability must not buy a provider call"
        assert not session._background_tasks
        print("\nparked-parent dispose: restored note rows=1; provider calls=1; timers=0")
    finally:
        hold.set()
        if not prompt.done():
            prompt.cancel()
            await asyncio.gather(prompt, return_exceptions=True)
        await session.dispose()
