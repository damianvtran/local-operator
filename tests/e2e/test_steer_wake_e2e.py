"""End-to-end: a steer admitted while no turn is live opens its own turn.

The operator's report (2026-10-09): "I tried to steer this session and it
didn't respond to my messages until a subagent completed, it stayed idle with
running subagents." Probe-measured on the base this file was written against,
two holes produced it:

* ``Session.steer`` / ``steer_message`` only QUEUED. Every other delivery path
  re-checks ``_is_streaming`` and has an idle arm that opens a turn
  (``receive_peer_message``, wakes, monitors); the composer steer path had
  none, so a steer admitted while idle sat on the steering queue until an
  unrelated wake opened a turn whose boundary drain took it (probe result:
  qsize stayed 1 and zero provider calls over 5 s).
* A steer queued while a turn streamed past its LAST drain boundary was
  re-queued by the turn-end flush (``_flush_parked_deliveries`` hands over
  ``CustomMessage``s; a plain steer keeps its place) and nothing re-checked
  the queue afterwards (probe result: after turn end, calls=1, qsize=1, the
  row stranded until the next unrelated turn).

Both are pinned here against ASSEMBLED sessions: the real ``Session``, the
real agent loop, the real ``wait`` tool where one is involved, and only the
provider scripted. The wake's cost contract is asserted explicitly, because
the historical wake shape (an empty-initial run draining only from its second
iteration) spends one paid no-op call before the steer's own -- every cell
that pins a wake asserts the provider call it bought CARRIES the steer.

The busy arms are pinned as unchanged: a steer against a live turn still
folds at the next boundary without opening a rival turn, and the peer/mailbox
delivery arms keep their own (already correct) idle and no-wake shapes.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.message_types import ASK_RESPONSE_MESSAGE_TYPE
from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    AgentMessage,
    AgentStartEvent,
    AgentTool,
    CustomMessage,
    MessageStartEvent,
    SteeringDeliveredEvent,
    TextContent,
    ToolExecutionStartEvent,
    ToolResult,
)
from local_operator.harness.wake import DueWake, WakeSchedule
from local_operator.monitors.delivery import MonitorDelivery
from local_operator.session.runtime.inbox import (
    SOURCE_USER,
    InboxLine,
    append_inbox,
    peek_inbox,
)
from local_operator.session.session import Session
from tests.e2e.harness import (
    ScriptedStream,
    build_session,
    dispose_quietly,
    text_turn,
    tool_call_turn,
)
from tests.e2e.watchdog import bounded

pytestmark = pytest.mark.e2e

BOUND_S = 90.0

#: How long a cell waits for a wake the runtime OWES. The healthy path is one
#: event-loop iteration of local work (no network, no subprocess), measured in
#: milliseconds in the probe; the bound exists for a loaded CI runner, not
#: because the work is slow.
WAKE_WAIT_S = 10.0


def _session(config_dir: Path, name: str, stream: ScriptedStream, *, tools: Any = ()) -> Session:
    return build_session(config_dir / "sessions" / name, stream, cwd=config_dir, tools=tools)


async def _poll_until(predicate: Any, timeout_s: float = WAKE_WAIT_S) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return predicate()


async def _until(predicate: Any, *, what: str, timeout_s: float = WAKE_WAIT_S) -> None:
    if not await _poll_until(predicate, timeout_s):
        raise AssertionError(f"timed out after {timeout_s}s waiting for {what}")


def _request_texts(request: Any) -> list[str]:
    texts: list[str] = []
    for message in request.messages:
        for block in message.content or []:
            text = getattr(block, "text", "") or (
                block.get("text") if isinstance(block, dict) else ""
            )
            if text:
                texts.append(text)
    return texts


def _calls_carrying(stream: ScriptedStream, needle: str, *, after: int = 0) -> list[int]:
    """1-based indices of provider calls (later than ``after``) carrying ``needle``."""
    return [
        index
        for index, request in enumerate(stream.requests, start=1)
        if index > after and any(needle in text for text in _request_texts(request))
    ]


def _context_count(session: Session, needle: str) -> int:
    """User-role context messages whose text carries ``needle``."""
    count = 0
    for message in session._context.messages:
        if getattr(message, "role", None) != "user":
            continue
        for block in getattr(message, "content", None) or []:
            text = getattr(block, "text", "") or (
                block.get("text") if isinstance(block, dict) else ""
            )
            if needle in (text or ""):
                count += 1
                break
    return count


def _transcript_count(session: Session, needle: str) -> int:
    """Persisted message rows whose text carries ``needle``."""
    count = 0
    for entry in session._transcript.entries():
        if entry.type != "message" or entry.payload.get("kind") != "message":
            continue
        for block in entry.payload.get("content", []):
            if needle in str(block.get("text") or ""):
                count += 1
                break
    return count


def _steer_events(
    events: list[AgentEvent], needle: str
) -> tuple[list[SteeringDeliveredEvent], list[MessageStartEvent]]:
    delivered = [event for event in events if isinstance(event, SteeringDeliveredEvent)]
    announced = [
        event
        for event in events
        if isinstance(event, MessageStartEvent)
        and needle in str(getattr(event.message, "text", "") or "")
    ]
    return delivered, announced


@pytest.mark.asyncio
async def test_an_idle_steer_opens_its_own_turn_and_delivers_exactly_once(
    headless_tui_env: Path,
) -> None:
    """The headline cell: idle session, one op-steer, one new provider call.

    The call must be the STEER's (it carries the text) rather than the empty
    warm-up the pre-fix wake shape spent first, and the row must land exactly
    once in context and on disk, with the queue empty afterwards.
    """
    stream = ScriptedStream([text_turn("first answer"), text_turn("steered answer")])
    session = _session(headless_tui_env, "idle-steer", stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    try:
        with bounded(BOUND_S, "an idle steer opening its own turn"):
            await session.prompt("say something")
            await _until(lambda: not session._is_streaming, what="the first turn to end")
            assert len(stream.requests) == 1

            started = time.perf_counter()
            session.steer("STEER-ONE")
            await _until(
                lambda: len(stream.requests) == 2 and session._steering_queue.qsize() == 0,
                what="the steer's wake turn to run and drain",
            )
            elapsed = time.perf_counter() - started

            # Promptly, and at the cost of ONE call, which carries the steer:
            # an opening drain that still spent the historical empty warm-up
            # would show two calls with the text only on the second.
            assert elapsed < 2.0, f"the wake took {elapsed:.2f}s"
            assert len(stream.requests) == 2
            assert _calls_carrying(stream, "STEER-ONE", after=1) == [2]
            delivered, announced = _steer_events(events, "STEER-ONE")
            assert len(delivered) == 1 and delivered[0].count == 1
            assert len(announced) == 1
            assert _context_count(session, "STEER-ONE") == 1
            assert _transcript_count(session, "STEER-ONE") == 1
            assert stream.exhausted_at is None
    finally:
        await dispose_quietly(session)


@pytest.mark.asyncio
async def test_a_running_subagent_does_not_gate_the_idle_wake(headless_tui_env: Path) -> None:
    """The operator's exact scenario: running children, an idle session, a steer.

    The children are real ``task`` rows in the session's job manager (the same
    predicate the TUI's stop ladder counts), and they must not gate the wake --
    the steer is the user's new intent, not something the children own.
    """
    stream = ScriptedStream([text_turn("first answer"), text_turn("steered answer")])
    session = _session(headless_tui_env, "idle-steer-with-child", stream)
    job_id = session.jobs.register("task", "coder", _forever_job)
    try:
        with bounded(BOUND_S, "a steer beside a running subagent"):
            await session.prompt("say something")
            await _until(lambda: not session._is_streaming, what="the first turn to end")
            assert session.running_subagents() == 1

            session.steer("STEER-CHILD")
            await _until(
                lambda: len(stream.requests) == 2 and session._steering_queue.qsize() == 0,
                what="the steer's wake turn to run and drain",
            )
            assert _calls_carrying(stream, "STEER-CHILD", after=1) == [2]
            assert _context_count(session, "STEER-CHILD") == 1
            assert session.running_subagents() == 1, "the wake must not disturb the children"
            assert stream.exhausted_at is None
    finally:
        await session.jobs.cancel(job_id)
        await dispose_quietly(session)


def _due_wake() -> DueWake:
    return DueWake(
        schedule=WakeSchedule(id="w1", message="WAKE-TAIL", next_due_at=0, created_at=0),
        occurrence=1,
        planned_total=1,
        final=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("parked", [None, "wake", "dismissal"])
async def test_a_tail_parked_steer_is_woken_by_the_turn_end_flush(
    headless_tui_env: Path, monkeypatch: pytest.MonkeyPatch, parked: str | None
) -> None:
    """A steer queued past a turn's last drain gets its own follow-up turn.

    The interleaving is FORCED (a held ``_mark_code_requests_dirty`` in the
    tail -- the thread hop that held the window open on CI), not waited for:
    while the turn is held the steer is queued (busy latch, no wake), the turn
    is released, and the turn-end flush must open the steer's consumer.
    """
    stream = ScriptedStream(
        [text_turn("turn done"), text_turn("follow-up answer"), text_turn("extra call")]
    )
    session = _session(headless_tui_env, "tail-parked", stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    in_tail = asyncio.Event()
    release = asyncio.Event()
    armed = [True]
    original = Session._mark_code_requests_dirty

    async def held_mark(self: Session) -> None:
        if armed[0]:
            armed[0] = False
            in_tail.set()
            await release.wait()
        return await original(self)

    monkeypatch.setattr(Session, "_mark_code_requests_dirty", held_mark)
    try:
        with bounded(BOUND_S, "a steer parked in a turn's tail"):
            task = asyncio.ensure_future(session.prompt("go"))
            await asyncio.wait_for(in_tail.wait(), BOUND_S)
            assert session._is_streaming, "the turn must still be live in its tail"
            if parked == "wake":
                await session._deliver_wake(_due_wake())
            elif parked == "dismissal":
                receipt = CustomMessage(
                    custom_type=ASK_RESPONSE_MESSAGE_TYPE,
                    attribution="user",
                    id="ask-response-a-1",
                    details={"ask_id": "a-1", "status": "dismissed", "reason": "moot"},
                )
                await session.deliver_ask_messages([receipt])
            session.steer("STEER-TAIL", producer_command_id="cmd-first")
            session.steer("STEER-NEXT", producer_command_id="cmd-second", delivery="queue")
            assert session._steering_queue.qsize() == 2 + int(parked is not None)
            assert len(stream.requests) == 1, "a live turn must not open a rival wake"
            release.set()
            await asyncio.wait_for(task, BOUND_S)
            # Wait through both the custom opener and the guarded steer wake.
            # Sampling at request two would miss a redundant continuation.
            await _until(lambda: not session._background_tasks, what="both consumers to settle")
            assert not session.queued_steering()
            texts = ("STEER-TAIL", "STEER-NEXT")
            assert [_calls_carrying(stream, text) for text in texts] == [[2], [2]]
            if parked == "wake":
                assert _calls_carrying(stream, "WAKE-TAIL") == [2]
            elif parked == "dismissal":
                assert session.transcript.has_entry("ask-response-a-1")
            for text in texts:
                assert _context_count(session, text) == _transcript_count(session, text) == 1
            assert len(stream.requests) == 2
            request = "\n".join(_request_texts(stream.requests[1]))
            assert request.index("STEER-TAIL") < request.index("STEER-NEXT")
            assert [
                entry.payload["producer_command_id"]
                for entry in session._transcript.entries()
                if entry.payload.get("producer_command_id")
            ] == ["cmd-first", "cmd-second"]
            delivered, announced = _steer_events(events, "STEER-")
            assert [event.count for event in delivered] == [2]
            assert tuple(getattr(event.message, "text", "") for event in announced) == texts
            assert stream.exhausted_at is None
    finally:
        release.set()
        await dispose_quietly(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("opener", ["wake", "deferred", "peer", "monitor"])
async def test_an_unsolicited_opener_ahead_on_the_lock_carries_the_person_on_call_one(
    headless_tui_env: Path, monkeypatch: pytest.MonkeyPatch, opener: str
) -> None:
    stream = ScriptedStream([text_turn("answer"), text_turn("extra call")])
    session = _session(headless_tui_env, "lock-race", stream)
    try:
        with bounded(BOUND_S, "a delivery queued ahead of a person"):
            async with session._turn_lock:
                marker = "WAKE-TAIL"
                if opener == "peer":
                    marker = "PEER-AHEAD"
                    await session.receive_peer_message(marker, mode="steer", sender={"pid": 41})
                elif opener == "monitor":
                    marker = "MONITOR-AHEAD"
                    await session._deliver_monitor(
                        MonitorDelivery(
                            monitor_id="m1",
                            name="build",
                            tool="check",
                            changes=1,
                            checks=1,
                            skipped=0,
                            delta_text=marker,
                            at_ms=0,
                        )
                    )
                else:
                    if opener == "deferred":
                        # Park at admission, then let the real deadline fire: no
                        # prior operator turn means the quiet window is over.
                        monkeypatch.setattr(session, "_operator_active", lambda: True)
                    await session._deliver_wake(_due_wake())
                    if opener == "deferred":
                        assert session._parked_wake_task is not None
                        await session._parked_wake_task
                # Give the opener the lock's first place before the steer exists.
                await asyncio.sleep(0)
                session.steer("PERSON-BEHIND")
            await _until(lambda: not session._background_tasks, what="the racing wakes to settle")
            assert _calls_carrying(stream, "PERSON-BEHIND") == [1]
            assert _calls_carrying(stream, marker) == [1]
            assert len(stream.requests) == 1
            assert not session.queued_steering()
    finally:
        await dispose_quietly(session)


@pytest.mark.asyncio
async def test_peer_retry_during_opening_commit_is_not_a_second_steer(
    headless_tui_env: Path,
) -> None:
    stream = ScriptedStream([text_turn("answer"), text_turn("extra call")])
    session = _session(headless_tui_env, "peer-retry", stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    peer_id = "peer-" + "a" * 32

    async def send_peer() -> None:
        await session.receive_peer_message(
            "PEER-ONCE", mode="steer", sender={"pid": 57}, message_id=peer_id
        )

    try:
        with bounded(BOUND_S, "a peer retry racing the opening append"):
            # Hold publication so the retry sees a busy turn but no durable ID,
            # regardless of disk speed. The opening drain runs after the commit.
            async with session.transcript._lock:
                await send_peer()
                session.steer("PERSON-ONCE", producer_command_id="op-once")
                await _until(lambda: session._is_streaming, what="the peer turn to start")
                assert not session.transcript.has_entry(peer_id)
                await send_peer()
            await _until(lambda: not session._background_tasks, what="both wakes to settle")
            assert len(stream.requests) == 1
            request = "\n".join(_request_texts(stream.requests[0]))
            assert request.count("PEER-ONCE") == request.count("PERSON-ONCE") == 1
            assert sum(m.id == peer_id for m in session._context.messages) == 1
            assert sum(row.id == peer_id for row in session.transcript.entries()) == 1
            assert _context_count(session, "PERSON-ONCE") == 1
            assert _transcript_count(session, "PERSON-ONCE") == 1
            delivered, announced = _steer_events(events, "PERSON-ONCE")
            assert [event.count for event in delivered] == [1]
            assert len(announced) == 1
            assert not session.queued_steering()
            assert not session._steering_producers
            assert not session._steer_delivery
    finally:
        await dispose_quietly(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["wake", "owner", "harness"])
async def test_only_a_person_spooled_into_an_unsolicited_turn_advances_to_call_one(
    headless_tui_env: Path, case: str
) -> None:
    stream = ScriptedStream([text_turn("answer"), text_turn("continuation")])
    session = _session(headless_tui_env, "spooled-steer", stream)
    try:
        with bounded(BOUND_S, "the first-turn spool drain"):
            line = InboxLine(
                text="SPOOLED-ROW",
                sender={},
                source=SOURCE_USER,
                command_id="spooled-id",
                harness_injected=case == "harness",
            )
            assert append_inbox(session.transcript.directory, line)
            if case == "owner":
                await session.prompt("OWNER-PROMPT")
            else:
                await session._deliver_wake(_due_wake())
                await _until(lambda: not session._background_tasks, what="the wake to settle")
            # A normal prompt keeps its first request; a harness continuation
            # alone is not a person. In both cases the usual boundary still runs.
            expected = 1 if case == "wake" else 2
            assert _calls_carrying(stream, line.text) == [expected]
            assert len(stream.requests) == expected
            assert _transcript_count(session, line.text) == 1
            assert not peek_inbox(session.transcript.directory)
    finally:
        await dispose_quietly(session)


@pytest.mark.asyncio
async def test_recalling_at_the_opening_drain_keeps_the_custom_turn(
    headless_tui_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = ScriptedStream([text_turn("wake answer")])
    session = _session(headless_tui_env, "wake-recall", stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    drain = session._drain_steering
    recalled_at: list[int] = []

    async def recall_then_drain() -> list[AgentMessage]:
        if not recalled_at:
            assert session.recall_steering(queued)
            recalled_at.append(len(stream.requests))
        return await drain()

    monkeypatch.setattr(session, "_drain_steering", recall_then_drain)
    try:
        with bounded(BOUND_S, "a steer recalled after opening-drain selection"):
            await session._deliver_wake(_due_wake())
            session.steer("RECALLED-ROW")
            (queued,) = session.queued_steering()
            await _until(lambda: not session._background_tasks, what="the wake to settle")
            assert recalled_at == [0]
            assert len(stream.requests) == 1 and _calls_carrying(stream, "WAKE-TAIL") == [1]
            assert not _calls_carrying(stream, "RECALLED-ROW")
            assert _transcript_count(session, "RECALLED-ROW") == 0
            assert _steer_events(events, "RECALLED-ROW") == ([], [])
    finally:
        await dispose_quietly(session)


@pytest.mark.asyncio
async def test_a_busy_steer_still_folds_at_the_next_boundary(
    headless_tui_env: Path,
) -> None:
    """The busy arm is unchanged: a live turn takes the steer; no rival turn opens.

    The tool is non-interruptible, so the steer waits for it (the established
    fold) and rides the turn's next request. A wake opened beside a live turn
    would show a THIRD call -- and exhaust the two-turn tape.
    """
    started = asyncio.Event()
    release = asyncio.Event()

    async def execute(
        tool_call_id: str,
        args: dict[str, Any],
        signal: Any,
        on_update: Any,
        context: Any,
    ) -> ToolResult:
        started.set()
        await release.wait()
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="echo", content=[TextContent(text="ok")]
        )

    echo = AgentTool(
        name="echo",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        execute=execute,
    )
    stream = ScriptedStream(
        [
            tool_call_turn(text="working", tool_name="echo", tool_call_id="c1", arguments={}),
            text_turn("adjusted"),
        ]
    )
    session = _session(headless_tui_env, "busy-fold", stream, tools=[echo])
    try:
        with bounded(BOUND_S, "a busy steer folding at the boundary"):
            task = asyncio.ensure_future(session.prompt("start"))
            await asyncio.wait_for(started.wait(), BOUND_S)
            session.steer("STEER-BUSY")
            assert len(stream.requests) == 1
            release.set()
            await asyncio.wait_for(task, BOUND_S)

            assert len(stream.requests) == 2
            assert _calls_carrying(stream, "STEER-BUSY", after=1) == [2]
            assert _context_count(session, "STEER-BUSY") == 1
            assert _transcript_count(session, "STEER-BUSY") == 1
            assert session._steering_queue.qsize() == 0
            assert stream.exhausted_at is None
    finally:
        release.set()
        await dispose_quietly(session)


@pytest.mark.asyncio
async def test_a_steer_interrupts_a_parked_wait_and_is_consumed(
    headless_tui_env: Path,
) -> None:
    """A turn parked in ``wait`` on a running job hears the steer within seconds.

    The wait's budget is ten minutes and the job never settles, so nothing but
    the steering interrupt can end the block: the tool must return its
    still-running shape, the job must keep running, and the steer must ride
    the very next provider call.
    """
    from local_operator.tools.builtin import build_wait_tool

    directory = headless_tui_env / "sessions" / "steer-wait"
    # The model's first turn is appended once the job id exists (the wait tool
    # needs a REAL row to block on); the tape is indexed by call, so building
    # the session around a stream whose first turn is filled in below is safe.
    stream = ScriptedStream([text_turn("resumed after the steer")])
    session = build_session(directory, stream, cwd=headless_tui_env)
    # The runtime builds the tool inventory; this cell wires the ONE builtin
    # under test, from the same factory the registry uses.
    wait_tool = build_wait_tool(session._build_tool_context())
    assert wait_tool is not None
    session._tools = [wait_tool]
    job_id = session.jobs.register("task", "long-build", _forever_job)
    stream.turns.insert(
        0,
        tool_call_turn(
            # A person opened this turn: a long blocking wait needs a real status
            # beside it (session/owed_reply.py refuses a bare one since #5474).
            text=(
                "The long-running build job is started and actively running now. "
                "Nothing has failed and no extra setup is pending; I am parking "
                "on that build job and will report the final outcome as soon as "
                "it finishes or as soon as you steer this turn with new instructions."
            ),
            tool_name="wait",
            tool_call_id="wait-1",
            arguments={"job_id": job_id, "wait_ms": 600_000},
        ),
    )
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    task: asyncio.Task[Any] | None = None
    try:
        with bounded(BOUND_S, "a steer interrupting a parked wait"):
            task = asyncio.ensure_future(session.prompt("wait for the build"))
            await _until(
                lambda: any(
                    isinstance(event, ToolExecutionStartEvent) and event.tool_name == "wait"
                    for event in events
                ),
                what="the wait tool to start",
            )
            started = time.perf_counter()
            session.steer("STEER-WAIT")
            await asyncio.wait_for(task, BOUND_S)
            elapsed = time.perf_counter() - started

            assert elapsed < 30.0, f"the wait heard the steer only after {elapsed:.1f}s"
            assert len(stream.requests) == 2
            second = _request_texts(stream.requests[1])
            assert any("STEER-WAIT" in text for text in second), "the steer never reached the model"
            assert any(
                "still running" in text for text in second
            ), "the wait's still-running shape never reached the model"
            assert _context_count(session, "STEER-WAIT") == 1
            assert _transcript_count(session, "STEER-WAIT") == 1
            row = session.jobs.get(job_id)
            assert row is not None and row.status == "running"
            assert stream.exhausted_at is None
    finally:
        await session.jobs.cancel(job_id)
        await dispose_quietly(session)


@pytest.mark.asyncio
async def test_a_steer_ends_a_parked_ask_and_is_consumed(
    headless_tui_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sibling passive wait: a blocking ``ask`` parked on a person.

    The ask tool is ``interruptible`` by design (design §4: "a stop or a
    steering message arriving while the question is up has to be able to end
    the call"), so a steer must end the parked question the way it ends a
    parked ``wait`` -- and be delivered on the next request rather than
    waiting behind the unanswered prompt. The handler never answers, so only
    the steering interrupt can finish the turn.
    """
    from local_operator.asks import policy

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", False)
    stream = ScriptedStream(
        [
            tool_call_turn(
                text="asked",
                tool_name="ask",
                tool_call_id="ask-1",
                arguments={
                    "questions": [
                        {
                            "id": "q1",
                            "question": "Deploy or roll back?",
                            "options": [
                                {"label": "Deploy", "description": "ships the head"},
                                {"label": "Roll back", "description": "returns to the tag"},
                            ],
                        }
                    ]
                },
            ),
            text_turn("resumed after the steer"),
        ]
    )
    session = _session(headless_tui_env, "steer-ask", stream)
    session._has_ui = False
    never = asyncio.Event()

    async def never_answers(questions: Any) -> None:
        await never.wait()

    session.set_ask_handler(never_answers)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    try:
        with bounded(BOUND_S, "a steer ending a parked ask"):
            task = asyncio.ensure_future(session.prompt("decide the release"))
            await _until(
                lambda: any(
                    isinstance(event, ToolExecutionStartEvent) and event.tool_name == "ask"
                    for event in events
                ),
                what="the ask tool to park",
            )
            started = time.perf_counter()
            session.steer("STEER-ASK")
            await asyncio.wait_for(task, BOUND_S)
            elapsed = time.perf_counter() - started

            assert elapsed < 30.0, f"the parked ask heard the steer only after {elapsed:.1f}s"
            assert len(stream.requests) == 2
            second = _request_texts(stream.requests[1])
            assert any("STEER-ASK" in text for text in second), "the steer never reached the model"
            assert any(
                "interrupted by steering" in text for text in second
            ), "the cancelled ask's result never reached the model"
            assert _context_count(session, "STEER-ASK") == 1
            assert _transcript_count(session, "STEER-ASK") == 1
            assert stream.exhausted_at is None
    finally:
        never.set()
        await dispose_quietly(session)


@pytest.mark.asyncio
async def test_the_peer_and_mailbox_arms_keep_their_shapes(headless_tui_env: Path) -> None:
    """The delivery arms beside the steer are unchanged.

    * ``mode="steer"`` while idle opens its own turn (its idle arm predates
      this change and must keep working);
    * ``mode="mailbox", wake=False`` while idle stays record-only: the row is
      persisted and NO turn opens -- the steer wake must not have widened this
      arm into one that spends calls.
    """
    stream = ScriptedStream([text_turn("peer turn")])
    session = _session(headless_tui_env, "peer-arms", stream)
    try:
        with bounded(BOUND_S, "the peer arms beside the steer"):
            detail = await session.receive_peer_message(
                "PEER-STEER", mode="steer", sender={"pid": 41}
            )
            assert detail
            await _until(lambda: len(stream.requests) == 1, what="the peer steer's turn")
            assert any("PEER-STEER" in text for text in _request_texts(stream.requests[0]))
            await _until(lambda: not session._is_streaming, what="the peer turn to end")

            await session.receive_peer_message("MAILBOX-QUIET", mode="mailbox", wake=False)
            # Give any wrongly-spawned turn every chance to show itself.
            await asyncio.sleep(0.3)
            assert len(stream.requests) == 1, "a no-wake mailbox delivery must open no turn"
            assert any(
                "MAILBOX-QUIET" in str(entry.payload)
                for entry in session._transcript.entries()
                if entry.type == "message"
            ), "the quiet row must still be durable"
            assert stream.exhausted_at is None
    finally:
        await dispose_quietly(session)


@pytest.mark.asyncio
async def test_an_idle_steer_recalled_before_its_wake_runs_costs_nothing(
    headless_tui_env: Path,
) -> None:
    """The guard's whole point: a wake whose queue emptied first retires silently.

    Recall is synchronous, so no ordering luck is involved: the steer is in
    the queue when the wake is spawned and out of it before the wake can run.
    The wake must find nothing, open nothing, and spend NO provider call.
    """
    stream = ScriptedStream([text_turn("first answer")])
    session = _session(headless_tui_env, "recalled", stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    try:
        with bounded(BOUND_S, "a recalled steer retiring its wake"):
            await session.prompt("say something")
            await _until(lambda: not session._is_streaming, what="the first turn to end")
            assert len(stream.requests) == 1

            session.steer("STEER-RECALL")
            queued = session.queued_steering()
            assert len(queued) == 1
            assert session.recall_steering(queued[0]) is True

            # Let the spawned wake run and retire.
            await asyncio.sleep(0.3)
            assert session._steering_queue.qsize() == 0
            assert len(stream.requests) == 1, "an empty wake must cost no provider call"
            assert [event for event in events if isinstance(event, SteeringDeliveredEvent)] == []
            assert stream.exhausted_at is None
    finally:
        await dispose_quietly(session)


@pytest.mark.asyncio
async def test_two_wakes_for_one_steer_open_exactly_one_turn(headless_tui_env: Path) -> None:
    """Arrivals race for the lock; the queue still gets ONE consumer.

    ``steer`` spawns its own wake, and a second wake for the same row is
    requested here by hand. Whichever acquires the lock first drains the steer;
    the other's under-lock guard must find the queue empty and retire -- one
    provider call, one row, no double injection.
    """
    stream = ScriptedStream([text_turn("first answer"), text_turn("steered answer")])
    session = _session(headless_tui_env, "double-wake", stream)
    try:
        with bounded(BOUND_S, "two wakes racing for one steer"):
            await session.prompt("say something")
            await _until(lambda: not session._is_streaming, what="the first turn to end")

            session.steer("STEER-RACE")
            session._ensure_steering_wake()
            await _until(
                lambda: len(stream.requests) == 2 and session._steering_queue.qsize() == 0,
                what="exactly one wake to drain the steer",
            )
            # One more beat for a second wake to reveal itself if the guard failed.
            await asyncio.sleep(0.3)
            assert len(stream.requests) == 2, "a second wake ran against an empty queue"
            assert _calls_carrying(stream, "STEER-RACE", after=1) == [2]
            assert _context_count(session, "STEER-RACE") == 1
            assert _transcript_count(session, "STEER-RACE") == 1
            assert stream.exhausted_at is None
    finally:
        await dispose_quietly(session)


@pytest.mark.asyncio
async def test_a_wake_that_loses_its_row_before_the_opening_drain_opens_nothing(
    headless_tui_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The retire-empty rule: a wake whose queue emptied first spends NOTHING.

    THE WINDOW (agent review round 1, MINOR-1's mechanism): the wake's
    under-lock guard can pass while another drain has already taken one row
    and suspended mid-append; that in-flight drain then takes the rest, and
    the wake's opening drain finds the queue empty. Forced deterministically
    here -- the wake is held AFTER its guard (before the run), the test drains
    the row itself, then releases -- so any runner speed sees the same order.

    Without the retire the wake would continue to a first provider call
    carrying nothing new (a paid no-op). With it: no provider request, no
    ``agent_start``/``agent_end`` pair, and the row is durable regardless --
    delivered by the drain that actually took it.
    """
    stream = ScriptedStream([text_turn("first answer")])
    session = _session(headless_tui_env, "retire-empty", stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    held = asyncio.Event()
    release = asyncio.Event()
    state = {"armed": False}
    original = Session._flush_shell_records

    async def held_flush(self2: Session) -> None:
        # ``_prompt_messages`` awaits this AFTER the under-lock guard and
        # BEFORE the run: reaching the hold is proof the guard passed on a
        # non-empty queue.
        if state["armed"]:
            state["armed"] = False
            held.set()
            await release.wait()
        return await original(self2)

    monkeypatch.setattr(Session, "_flush_shell_records", held_flush)
    try:
        with bounded(BOUND_S, "a wake losing its row before the opening drain"):
            await session.prompt("say something")
            await _until(lambda: not session._is_streaming, what="the first turn to end")
            baseline = len(stream.requests)
            mark = len(events)

            state["armed"] = True
            session.steer("STEER-RETIRE")
            await asyncio.wait_for(held.wait(), 10.0)  # the wake passed its guard
            assert session._steering_queue.qsize() == 1
            drained = await session._drain_steering()  # the in-flight drain takes it
            assert [getattr(message, "text", "") for message in drained] == ["STEER-RETIRE"]
            release.set()

            await _until(
                lambda: not session._is_streaming and session._steering_queue.qsize() == 0,
                what="the wake to retire",
            )
            await asyncio.sleep(0.2)
            assert len(stream.requests) == baseline, "the retired wake must spend no provider call"
            boundary = [
                event
                for event in events[mark:]
                if isinstance(event, (AgentStartEvent, AgentEndEvent))
            ]
            assert boundary == [], "a run retired before it opened must emit no boundary pair"
            assert _transcript_count(session, "STEER-RETIRE") == 1
            assert stream.exhausted_at is None
    finally:
        release.set()
        await dispose_quietly(session)


async def _forever_job(job_id: str, signal: Any, report_progress: Any) -> str:
    """A job that never settles: the state every parked wait sits in."""
    await asyncio.sleep(3600)
    return "never"
