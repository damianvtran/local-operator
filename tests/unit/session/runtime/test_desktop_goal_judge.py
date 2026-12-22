"""The runtime's judge wiring: the trigger, the queue, the stamp, the guards.

What this file is for, and why it uses a REAL ``Session`` for the interesting
half: the edge-triggered judge is only correct if it is wired to the RIGHT event
(the runtime's own session subscription, not the prompt drain, which documents
its own gap) and if its continuation is admitted through the ORDINARY queue
rather than a second concurrency path. Both of those are properties of the
composition, so the two tests that matter drive a real session through a real
handle and read the durable rows and the provider requests back.

The guards — ownership, a running loop, the boot re-arm — are driven through the
handle with the runtime suite's own ``FakeSession`` double, because what they
assert is WHICH of them fires and not what a turn does.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.harness.types import (
    AgentEndEvent,
    ChatRequest,
    Message,
    MessageStartEvent,
    ModelSpec,
    NoticeEvent,
    StreamEndEvent,
    StreamTextDelta,
)
from local_operator.session.goal import GoalState
from local_operator.session.goal_judge import (
    GOAL_JUDGE_FAILURES,
    STALLED_BREAKER_NOTICE,
    goal_continuation_prompt,
)
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from tests.unit.session.runtime.test_serving import FakeSession

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)

JUDGE_CONTINUE = "VERDICT: CONTINUE\nThere is more to do"
JUDGE_ACHIEVED = "VERDICT: ACHIEVED\nAll the work is done"
#: An answer with no readable verdict: the strike the breaker counts.
JUDGE_UNREADABLE = "I think it is probably done, maybe?"

#: How the judge's own request is recognised in the stream. Matched on the
#: JUDGE PROMPT's opening words, never on a request count: a count makes every
#: assertion below sensitive to how many turns the fixture happens to script.
JUDGE_MARKER = "judging whether a standing goal"


async def wait_for(predicate, timeout: float = 10.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.005)


class JudgeStream:
    """A scripted provider stream that knows which call is the judge's.

    Judge answers come from ``verdicts``, one per judge call, and every other
    request is an ordinary turn that ends. That split is what lets a test say
    "two verdicts, three turns" without counting array indices.
    """

    def __init__(self, verdicts: list[str]) -> None:
        self.verdicts = list(verdicts)
        self.requests: list[ChatRequest] = []
        self.judge_calls: list[str] = []
        self.turn_calls = 0
        #: When set, the judge's call parks on it — the deterministic way to hold
        #: a verdict open while another message arrives.
        self.judge_gate: asyncio.Event | None = None
        self.judge_started = asyncio.Event()

    def __call__(self, request: ChatRequest, signal: Any = None):
        self.requests.append(request)
        texts = [(message.text or "") for message in request.messages]
        is_judge = any(JUDGE_MARKER in text for text in texts)
        if is_judge:
            self.judge_calls.append("")
        else:
            self.turn_calls += 1
        answer = self.verdicts.pop(0) if (is_judge and self.verdicts) else ""

        async def gen():
            if is_judge:
                self.judge_started.set()
                if self.judge_gate is not None:
                    await self.judge_gate.wait()
                if answer:
                    yield StreamTextDelta(delta=answer)
            else:
                # An ordinary turn answers in prose: a wordless stop on a
                # person-asked run is re-asked once (wordless-stop recovery),
                # which would add a request and a persisted row these cells
                # count (``turn_calls``, ``_user_messages``).
                yield StreamTextDelta(delta="done")
            yield StreamEndEvent(stop_reason="stop")

        return gen()


def make_owner_session(directory, stream) -> Session:
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(directory),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    # Naming is a SECOND provider call this file is not about: an unnamed
    # conversation would spend a request on a title (and a scripted verdict on
    # nothing), so the fixture arrives named.
    session.set_conversation_name("judge fixture", user_set=True)
    return session


def make_handle(session: Session) -> ServingSessionHandle:
    """A handle with the runtime's own boot registration installed.

    ``subscribe`` is what installs the turn-end trigger — the runtime does it in
    its prologue with no client attached. Skipping it is exactly how a test would
    certify a judge that never fires.
    """
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd="/tmp")
    handle.subscribe(lambda: None)
    return handle


def _user_messages(session: Session) -> list[Message]:
    """The user rows, TYPED as ``Message``.

    ``session.history()`` is the ``AgentMessage`` union, so reading ``.text`` or
    ``.provider_payload`` off a row is a type error until the row is narrowed —
    the same narrowing the e2e cells make inline, kept here because four cells
    need it.
    """
    return [
        row
        for row in session.history()
        if isinstance(row, Message) and getattr(row, "role", "") == "user"
    ]


def _user_rows(session: Session) -> list[str]:
    """Every user-role row the session's own context carries, in order."""
    return [
        getattr(row, "text", "") for row in session.history() if getattr(row, "role", "") == "user"
    ]


@pytest.mark.asyncio
async def test_an_agent_end_admits_a_continuation_through_the_prompt_queue(tmp_path):
    """The whole chain: judge → CONTINUE → one queued turn → judge → ACHIEVED.

    The continuation is asserted through the durable rows and the provider
    requests, because "it was admitted as a task through the FIFO" is only
    provable by the turn having actually run.
    """
    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(tmp_path / "sess", stream)
    assert session.arm_goal("Ship it") == "Ship it"
    handle = make_handle(session)
    try:
        await handle.prompt("Ship it", command_id="c1", wait_complete=True)
        await wait_for(lambda: session.goal_status == "done")
        # TWO judge calls — one per verdict — which is the assertion that the
        # admitted continuation's own turn end did NOT start a second judge: the
        # chain judges what it admitted, in its own loop.
        assert len(stream.judge_calls) == 2
        # ...and exactly two ordinary turns: the user's own, and the one
        # continuation the judge admitted through the queue.
        assert stream.turn_calls == 2
        assert _user_rows(session) == ["Ship it", goal_continuation_prompt("Ship it")]
        # ACHIEVED settled the goal through the SAME call `/goal --done` makes.
        assert session.goal_status == "done"
        assert session.goal == "Ship it"
        history = session.history_view()
        assert [entry["status"] for entry in history] == ["done"]
        assert history[0]["reason"] == "All the work is done"
        assert session.goal_judge is not None
        assert session.goal_judge["state"] == "done"
        assert session.goal_judge["verdict"] == "achieved"
        # The continuation row is durable and carries the STRUCTURAL stamp, so a
        # viewer that never heard of the recogniser still knows not to paint it.
        continuation = [
            row
            for row in _user_messages(session)
            if row.text == goal_continuation_prompt("Ship it")
        ]
        assert len(continuation) == 1
        assert continuation[0].provider_payload == {
            "harness_injected": True,
            "lop_remote_prompt": True,
        }
        # MINOR-3: the handle carries no judge-only command id. The id was minted,
        # stored and cleared and read by nothing; what tells the judge's turn from
        # a user's is the STRUCTURAL stamp asserted above, and the id is now local
        # to the prompt call that needs it.
        assert not hasattr(handle, "_goal_judge_command_id")
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", [JUDGE_ACHIEVED, JUDGE_CONTINUE])
async def test_a_real_loop_taking_over_a_held_judge_leaves_the_goal_waiting(tmp_path, verdict):
    # Hold the LOOP's real provider turn, not an ownership callback: the runtime
    # must observe the live task while the standing goal's aside answer arrives.
    class HeldLoopStream(JudgeStream):
        def __init__(self):
            super().__init__([verdict])
            self.loop_started = asyncio.Event()
            self.loop_gate = asyncio.Event()

        def __call__(self, request, signal=None):
            events = super().__call__(request, signal)
            is_loop_turn = request.purpose != "aside" and self.turn_calls == 2

            async def gen():
                if is_loop_turn:
                    self.loop_started.set()
                    await self.loop_gate.wait()
                async for event in events:
                    yield event

            return gen()

    stream = HeldLoopStream()
    stream.judge_gate = asyncio.Event()
    session = make_owner_session(tmp_path / "sess", stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        await handle.prompt("Ship it", command_id="synthetic-user-turn", wait_complete=True)
        await asyncio.wait_for(stream.judge_started.wait(), 2)
        loop = handle._loop_driver()
        loop.start("1", session.goal)
        await asyncio.wait_for(stream.loop_started.wait(), 2)
        assert loop.running and handle._loop_owns_the_verdict()
        stream.judge_gate.set()
        driver = handle._goal_judge_driver()
        assert driver is not None
        await driver.settle(timeout=2)

        assert len(stream.judge_calls) == 1
        assert stream.turn_calls == 2
        assert session.goal_status == "active"
        assert session.goal_judge is not None
        assert session.goal_judge["state"] == "waiting"
        assert session.goal_judge["verdict"] == ""
        assert session.history_view() == []
        assert goal_continuation_prompt("Ship it") not in _user_rows(session)
        assert not driver.in_flight
        assert loop.running
    finally:
        stream.judge_gate.set()
        stream.loop_gate.set()
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_the_continuation_runs_after_a_message_admitted_during_the_judge(tmp_path):
    """Steering races the judge by construction, and the FIFO decides the order.

    A message arriving while the verdict is being computed is appended to the
    same queue, so it is drained BEFORE the continuation the judge is about to
    admit (arrival order); the verdict for the context it read is then dropped by
    the staleness guard, and the re-judge settles the goal against the context
    that now exists.
    """
    # THREE verdicts: the first is dropped by the staleness guard (a turn this
    # judge did not admit ended while it was in flight), the re-judge continues,
    # and the third call — on the continuation — is the one that settles.
    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(tmp_path / "sess", stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    stream.judge_gate = asyncio.Event()
    try:
        await handle.prompt("Ship it", command_id="c1", wait_complete=True)
        await stream.judge_started.wait()
        # The user speaks while the judge is mid-call.
        await handle.prompt("actually, do X first", command_id="c2", wait_complete=True)
        # ...and only now does the judge answer.
        stream.judge_gate.set()
        await wait_for(lambda: session.goal_status == "done")
        rows = _user_rows(session)
        assert rows.index("actually, do X first") < rows.index(goal_continuation_prompt("Ship it"))
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_an_error_turn_sets_waiting_and_admits_nothing(tmp_path):
    stream = JudgeStream([JUDGE_ACHIEVED])
    session = make_owner_session(tmp_path / "sess", stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        session._emit_nowait(AgentEndEvent(messages=[], error="provider exploded", generation=1))
        await asyncio.sleep(0.05)
        assert session.goal_judge is not None
        assert session.goal_judge["state"] == "waiting"
        assert stream.judge_calls == []
        assert stream.requests == []
        # The goal stays ACTIVE: an error is not a release, and the next turn end
        # re-arms the judge.
        assert session.goal_status == "active"
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_an_injected_continuation_row_is_stamped_and_never_announced(tmp_path):
    """The stamp and the announce decision, exercised on the runtime's own path."""
    from local_operator.harness.rows import is_harness_chrome

    session = make_owner_session(tmp_path / "sess", JudgeStream([JUDGE_ACHIEVED]))
    seen: list[str] = []

    def watch(event: Any) -> None:
        if isinstance(event, MessageStartEvent) and getattr(event.message, "role", "") == "user":
            seen.append(getattr(event.message, "text", ""))

    session.subscribe(watch)
    try:
        await session.prompt(
            goal_continuation_prompt("Ship it"), harness_injected=True, message_id="m1"
        )
        rows = _user_messages(session)
        assert len(rows) == 1
        assert rows[0].provider_payload == {"harness_injected": True}
        assert is_harness_chrome(rows[0].text)
        # The row is durable and NOT announced: a front end that cannot recognise
        # chrome is never asked to paint it either.
        assert seen == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_ordinary_prompt_carries_no_stamp_and_is_announced(tmp_path):
    """The other half: the default must not quietly mark every user row."""
    session = make_owner_session(tmp_path / "sess", JudgeStream([JUDGE_ACHIEVED]))
    seen: list[str] = []

    def watch(event: Any) -> None:
        if isinstance(event, MessageStartEvent) and getattr(event.message, "role", "") == "user":
            seen.append(getattr(event.message, "text", ""))

    session.subscribe(watch)
    try:
        await session.prompt("just talk to me", message_id="m2")
        rows = _user_messages(session)
        assert len(rows) == 1
        # The harness marker is what "stamped" means here; ADR 0009's input
        # surface stamp rides every human row and is not chrome.
        assert "harness_injected" not in (rows[0].provider_payload or {})
        assert rows[0].provider_payload == {"lop_input_surface": "tui"}
        assert seen == ["just talk to me"]
    finally:
        await session.dispose()


class GoalDouble(FakeSession):
    """The runtime suite's session double, plus the judged-goal record.

    Delegating to a REAL ``GoalState`` — the same call ``test_goal_submission``
    makes — so the guards below are asserted against state that actually moves
    rather than against a stub that agrees with whatever the code asks.
    """

    def __init__(self, *, locality: str = "this-process") -> None:
        super().__init__()
        self.goal_state = GoalState()
        self.complete_aside_calls: list[str] = []
        #: The judge's answer for the next aside. One field rather than a scripted
        #: queue: the cell below stalls on its FIRST judge call, so a queue would
        #: only be carrying a fiction.
        self.verdict = JUDGE_ACHIEVED
        self.runtime_locality = locality  # type: ignore[misc]

    recovery_due = True

    def goal_recovery_due(self) -> bool:
        return self.recovery_due

    @property
    def goal(self) -> str:
        return self.goal_state.text

    @property
    def goal_status(self) -> str:
        return self.goal_state.status

    @property
    def goal_token(self) -> str:
        return self.goal_state.token

    @property
    def goal_turn_serial(self) -> int:
        return 1

    @property
    def goal_judge_state(self) -> Any:
        return self.goal_state.judge

    def note_goal_judge(self, **changes: Any) -> None:
        for name, value in changes.items():
            setattr(self.goal_state.judge, name, value)

    def mark_goal_done(self, reason: str = "") -> Any:
        return self.goal_state.mark_done(reason)

    async def complete_aside(self, turns: list[Any], **kwargs: Any) -> str:
        self.complete_aside_calls.append(turns[0].text)
        return self.verdict


def _double_handle(session: GoalDouble) -> ServingSessionHandle:
    return ServingSessionHandle(session, asyncio.get_running_loop(), cwd="/tmp")


@pytest.mark.asyncio
async def test_a_follower_never_judges():
    """§3.2: a follower TUI, the phone and a cold viewer must never spend."""
    follower = GoalDouble(locality="this-machine")
    follower.goal_state.arm("Ship it")
    handle = _double_handle(follower)
    try:
        handle._maybe_judge_goal(AgentEndEvent(messages=[], generation=1))
        await asyncio.sleep(0.05)
        assert follower.complete_aside_calls == []
        assert follower.prompt_calls == []
        # The ownership check declines BEFORE the driver is even constructed,
        # which is the strongest form of "a follower never judges".
        assert handle._goal_judge is None
    finally:
        await handle.dispose()


@pytest.mark.asyncio
async def test_a_running_loop_owns_the_verdict():
    session = GoalDouble()
    session.goal_state.arm("Ship it")
    handle = _double_handle(session)

    class _RunningDriver:
        running = True

        async def cancel(self) -> None:
            return None

    handle._goal_loop = _RunningDriver()
    try:
        handle._maybe_judge_goal(AgentEndEvent(messages=[], generation=1))
        await asyncio.sleep(0.05)
        assert session.complete_aside_calls == []
        assert session.prompt_calls == []
    finally:
        await handle.dispose()


@pytest.mark.asyncio
async def test_the_boot_rearm_checks_the_due_time_before_judging():
    continuing = GoalDouble()
    continuing.goal_state.arm("Ship it")
    continuing.goal_state.judge.state = "continuing"
    handle = _double_handle(continuing)
    try:
        handle.rearm_goal_judge()
        await wait_for(lambda: bool(continuing.complete_aside_calls))
        assert len(continuing.complete_aside_calls) == 1
        assert continuing.goal_status == "done"
    finally:
        await handle.dispose()

    waiting = GoalDouble()
    waiting.goal_state.arm("Ship it")
    waiting.goal_state.judge.state = "waiting"
    waiting.recovery_due = False
    other = _double_handle(waiting)
    try:
        other.rearm_goal_judge()
        await asyncio.sleep(0.05)
        # A recent waiting record does not bypass the recovery cadence.
        assert waiting.complete_aside_calls == []
        assert waiting.goal_status == "active"
        waiting.recovery_due = True
        other.rearm_goal_judge()
        await wait_for(lambda: waiting.goal_status == "done")
        assert len(waiting.complete_aside_calls) == 1
    finally:
        await other.dispose()


@pytest.mark.asyncio
async def test_a_due_stalled_record_can_settle_after_restart():
    session = GoalDouble()
    session.goal_state.arm("Ship it")
    session.goal_state.judge.state = "stalled"
    handle = _double_handle(session)
    try:
        handle.rearm_goal_judge()
        await wait_for(lambda: session.goal_status == "done")
        assert len(session.complete_aside_calls) == 1
    finally:
        await handle.dispose()


@pytest.mark.asyncio
async def test_a_refused_continuation_leaves_no_command_reservation_behind():
    """Agent review round 1, MINOR-2, reproduced before it was fixed.

    A continuation refused with ``TurnInFlight`` used to be parked by the drain
    as ``prompt-transfer`` so a client could retry the same id as a STEER. The
    judge never does: it publishes ``waiting`` and re-arms at the next turn end
    with a fresh id. Measured before the fix, three refusals left three entries
    in the map, and nothing but dispose would have cleared them. The parking is
    gone (Q1-5), and this still pins that nothing is left behind.
    """
    from local_operator.session.errors import TURN_IN_FLIGHT, TurnInFlight

    class Refusing(GoalDouble):
        # The durable-admission keywords are declared so the drain takes the
        # branch a real ``Session`` takes, the one that records the transfer.
        async def prompt(  # type: ignore[override]
            self,
            text: str,
            images: Any = None,
            *,
            message_id: str = "",
            admitted: Any = None,
            producer_command_id: str = "",
            harness_injected: bool = False,
        ) -> None:
            self.prompt_calls.append(text)
            raise TurnInFlight(TURN_IN_FLIGHT)

    session = Refusing()
    session.verdict = JUDGE_CONTINUE
    session.goal_state.arm("Ship it")
    handle = _double_handle(session)
    try:
        for generation in (1, 2, 3):
            handle._maybe_judge_goal(AgentEndEvent(messages=[], generation=generation))
            await wait_for(lambda: len(session.prompt_calls) == generation)
            # The next turn end is ignored while this judge is still in flight,
            # so each generation waits for the driver to have let go.
            await wait_for(lambda: not handle._goal_judge.in_flight)
        assert session.goal_state.judge.state == "waiting"
        assert handle._command_reservations._commands == {}
    finally:
        await handle.dispose()


def _capture_notices(session: GoalDouble) -> list[Any]:
    """Install the runtime's emit seam and hand back what it collects.

    ``_emit_notice`` reads ``session._emit`` and drops to a log when it is
    absent, so a test that wants the user-visible half has to supply the seam —
    the same substitution ``test_serving``'s notice tests make.
    """
    seen: list[Any] = []

    async def _emit(event: Any) -> None:
        seen.append(event)

    session._emit = _emit
    return seen


async def _drain_notices(handle: ServingSessionHandle) -> None:
    """Let any queued notice task run, then drain its holder.

    ``_emit_notice`` is fire-and-forget by design (a notice must not delay the
    judge), so the work it did is only observable once these settle.
    """
    await asyncio.sleep(0.05)
    for task in list(handle._mcp_reload_tasks):
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_stall_reaches_attached_surfaces_once_and_names_the_breaker():
    """Design round 1, D2: the state was announced nowhere.

    A goal whose judge has stopped auto-continuing looked exactly like one that
    is quietly waiting, which is the reading this receipt removes.

    It stalls on the FIRST judge call of the run, so no continuation turn is ever
    admitted — the assertion is about the announcement and not about the prompt
    queue — and it is reached through the runtime's OWN trigger
    (``rearm_goal_judge``, the boot path that drives ``_drive`` without the
    turn-end streak reset).
    """
    breaker = GoalDouble()
    breaker.goal_state.arm("Ship it")
    # A restored record that is one strike short of the breaker: the next
    # unreadable verdict is what fires it.
    breaker.goal_state.judge.state = "continuing"
    breaker.goal_state.judge.failures = GOAL_JUDGE_FAILURES - 1
    breaker.verdict = JUDGE_UNREADABLE
    breaker_seen = _capture_notices(breaker)
    handle = _double_handle(breaker)
    try:
        handle.rearm_goal_judge()
        await _drain_notices(handle)
        assert [event.text for event in breaker_seen] == [STALLED_BREAKER_NOTICE]
        assert breaker.goal_judge_state.reason == "judge could not decide"
        # A tick inside the cooldown cannot start another episode.
        breaker.recovery_due = False
        handle.rearm_goal_judge()
        await _drain_notices(handle)
        assert len(breaker_seen) == 1
    finally:
        await handle.dispose()


#: Past the old cap of 12. The policy file drives 40; each turn here is a real one.
LONG_STREAK = 16


@pytest.mark.asyncio
async def test_the_owner_continues_past_the_old_cap_until_achieved(tmp_path):
    """Real queue, real turns: every CONTINUE verdict is a turn, then ACHIEVED.

    Starts from the record an older build left when it stopped a goal at 12, so
    this is also the proof that such a session resumes and is not stopped again.
    """
    stream = JudgeStream([JUDGE_CONTINUE] * LONG_STREAK + [JUDGE_ACHIEVED])
    session = make_owner_session(tmp_path / "sess", stream)
    session.arm_goal("Ship it")
    session.note_goal_judge(
        state="stalled", run=12, verdict="continue", reason="stopped after 12 continuations"
    )
    handle = make_handle(session)
    try:
        await handle.prompt("keep going", command_id="c1", wait_complete=True)
        await wait_for(lambda: session.goal_status == "done", timeout=60)
        assert _user_rows(session).count(goal_continuation_prompt("Ship it")) == LONG_STREAK
        assert len(stream.judge_calls) == LONG_STREAK + 1
        assert session.goal_judge is not None
        assert session.goal_judge["state"] == "done"
        assert session.goal_judge["run"] == LONG_STREAK
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_a_user_stop_ends_a_long_streak_on_the_owner(tmp_path):
    """The user's own stop, through the owner's real abort, admits nothing more."""
    stop_at = 14

    class HeldTurnStream(JudgeStream):
        def __init__(self):
            super().__init__([JUDGE_CONTINUE] * LONG_STREAK)
            self.held = asyncio.Event()

        def __call__(self, request, signal=None):
            events = super().__call__(request, signal)
            # The user's own turn is call 1, so this holds continuation `stop_at`.
            hold = self.turn_calls == stop_at + 1 and request.purpose != "aside"

            async def gen():
                if hold:
                    self.held.set()
                    await asyncio.Event().wait()
                async for event in events:
                    yield event

            return gen()

    stream = HeldTurnStream()
    session = make_owner_session(tmp_path / "sess", stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        await handle.prompt("Ship it", command_id="c1", wait_complete=True)
        await asyncio.wait_for(stream.held.wait(), 60)
        await handle.abort()
        driver = handle._goal_judge_driver()
        assert driver is not None
        await wait_for(lambda: not driver.in_flight)
        await asyncio.sleep(0.05)
        assert session.goal_judge is not None
        assert session.goal_judge["state"] == "waiting"
        assert session.goal_judge["run"] == stop_at
        assert stream.turn_calls == stop_at + 1
        assert len(stream.judge_calls) == stop_at
    finally:
        await handle.dispose()
        await session.dispose()


def _age_goal_record(directory) -> None:
    """Make the recovery check due, as if five quiet minutes had passed."""
    import os
    import time

    from local_operator.resume import GOAL_SIDECAR_NAME
    from local_operator.wakes.goals import GOAL_RETRY_S

    clock = time.time() - GOAL_RETRY_S - 1
    os.utime(directory / GOAL_SIDECAR_NAME, (clock, clock))


async def _stop_while_judging(session, handle, stream) -> None:
    """The user's stop, landing between turns with the verdict still open."""
    stream.judge_gate = asyncio.Event()
    await handle.prompt("Ship it", command_id="c1", wait_complete=True)
    await asyncio.wait_for(stream.judge_started.wait(), 20)
    assert not session.is_streaming, "the point of the case: no turn is running"
    # The op a stop button sends, through the real dispatch: that is where the
    # stop is marked as the user's.
    await RuntimeServer(handle, kind="tui")._dispatch("abort", {"op": "abort"})
    stream.judge_gate.set()
    driver = handle._goal_judge_driver()
    await wait_for(lambda: not driver.in_flight)
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_a_user_stop_while_judging_holds_through_recovery_and_restart(tmp_path):
    """The stop ends the goal's own work until the user acts, and nothing else."""
    directory = tmp_path / "stoppedgoal"
    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(directory, stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        await _stop_while_judging(session, handle, stream)
        assert stream.turn_calls == 1, "only the user's own turn ran"
        assert session.goal == "Ship it" and session.goal_status == "active"
        assert session.goal_judge_state.state == "waiting"
        _age_goal_record(directory)
        handle.rearm_goal_judge()
        await asyncio.sleep(0.05)
        assert len(stream.judge_calls) == 1, "recovery must not restart a stopped goal"
    finally:
        await handle.dispose()
        await session.dispose()

    # A restart is not the user coming back.
    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(directory, stream)
    handle = make_handle(session)
    try:
        assert session.goal_judge_state.held
        _age_goal_record(directory)
        handle.rearm_goal_judge()
        await asyncio.sleep(0.05)
        assert stream.requests == []

        # Neither is a turn the harness opened for itself.
        await handle.prompt("a wake", command_id="w1", wait_complete=True, harness_injected=True)
        await asyncio.sleep(0.05)
        assert stream.judge_calls == [] and stream.turn_calls == 1

        # Their next message is.
        await handle.prompt("carry on", command_id="c2", wait_complete=True)
        await wait_for(lambda: session.goal_status == "done")
        assert _user_rows(session).count(goal_continuation_prompt("Ship it")) == 1
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_a_user_stop_withdraws_a_queued_continuation(tmp_path):
    """Verdict in, continuation queued, turn not yet started: the stop still wins."""
    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(tmp_path / "sess", stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        stream.judge_gate = asyncio.Event()
        await handle.prompt("Ship it", command_id="c1", wait_complete=True)
        await asyncio.wait_for(stream.judge_started.wait(), 20)
        # The lock stands in for whatever the queue is waiting behind. Taken
        # before the verdict arrives, so the continuation cannot start first.
        await session._turn_lock.acquire()
        try:
            stream.judge_gate.set()
            await wait_for(lambda: session.goal_judge_state.state == "continuing")
            await asyncio.sleep(0.05)
            await RuntimeServer(handle, kind="tui")._dispatch("abort", {"op": "abort"})
        finally:
            session._turn_lock.release()
        driver = handle._goal_judge
        assert driver is not None
        await wait_for(lambda: not driver.in_flight)
        assert stream.turn_calls == 1
        assert goal_continuation_prompt("Ship it") not in _user_rows(session)
        assert session.goal_judge_state.state == "waiting"
        assert session.goal_judge_state.held
        # A deliberate stop is not a failed turn, so it leaves no incident row.
        rows = "".join(path.read_text() for path in (tmp_path / "sess").glob("*.jsonl"))
        assert "Ship it" in rows and "session_incident" not in rows
        # A stop the user asked for is not a failed turn in their transcript.
        rows = "".join(path.read_text() for path in (tmp_path / "sess").rglob("*.jsonl"))
        assert "Ship it" in rows and "session_incident" not in rows
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_a_user_stop_holds_after_a_restart_cut_the_judge_off(tmp_path):
    """The record still says `judging` and nothing is: the stop must hold anyway."""
    directory = tmp_path / "handedoff"
    stream = JudgeStream([JUDGE_CONTINUE])
    session = make_owner_session(directory, stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    stream.judge_gate = asyncio.Event()  # never set: the verdict never comes
    try:
        await handle.prompt("Ship it", command_id="c1", wait_complete=True)
        await asyncio.wait_for(stream.judge_started.wait(), 20)
        handle.begin_retire("build-flip")
        handle.request_stop()
    finally:
        await handle.dispose()
        await session.dispose()

    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(directory, stream)
    handle = make_handle(session)
    try:
        assert session.goal_judge_state.state == "judging"
        assert handle._goal_judge is None, "the point of the case: no judge is running"
        await RuntimeServer(handle, kind="tui")._dispatch("abort", {"op": "abort"})
        assert session.goal_judge_state.state == "waiting"
        assert session.goal_judge_state.held
        _age_goal_record(directory)
        handle.rearm_goal_judge()
        await asyncio.sleep(0.05)
        assert stream.requests == []
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_a_stop_outlives_a_message_that_was_still_being_decoded(tmp_path, monkeypatch):
    """The user sent a picture and THEN pressed stop. The stop is the later act."""
    import local_operator.session.runtime.serving as serving_module

    decoding, decoded = asyncio.Event(), asyncio.Event()

    async def slow_decode(images: Any) -> list[Any]:
        decoding.set()
        await decoded.wait()
        return []

    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(tmp_path / "sess", stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        stream.judge_gate = asyncio.Event()
        await handle.prompt("Ship it", command_id="c1", wait_complete=True)
        await asyncio.wait_for(stream.judge_started.wait(), 20)
        monkeypatch.setattr(serving_module, "_image_blocks_async", slow_decode)
        picture = [{"data_b64": "", "mime_type": "image/png"}]
        message = asyncio.create_task(
            handle.prompt("look at this", picture, command_id="c2", wait_complete=True)
        )
        await asyncio.wait_for(decoding.wait(), 20)
        await RuntimeServer(handle, kind="tui")._dispatch("abort", {"op": "abort"})
        decoded.set()
        await message
        assert session.goal_judge_state.held
    finally:
        assert stream.judge_gate is not None
        stream.judge_gate.set()
        await handle.dispose()
        await session.dispose()


def _queue_card(session: Session) -> tuple[Any, str]:
    """A question card on the session's real queue, open for ten minutes."""
    queue = session.ask_queue()
    assert queue is not None
    options = [{"label": "yes"}, {"label": "no"}]
    questions = [{"id": "q0", "question": "Which one?", "options": options}]
    outcome = queue.enqueue(questions, 600)
    assert outcome["ok"] is True, outcome
    return queue, outcome["details"]["ask_id"]


async def _pass_the_deadline(queue: Any) -> None:
    late = queue._now() + 700_000
    queue._now = lambda: late
    await queue.reconcile()


async def _recovery_check(session: Session, handle: ServingSessionHandle, directory) -> None:
    await wait_for(lambda: not session.is_streaming and not session._turn_lock.locked())
    _age_goal_record(directory)
    handle.rearm_goal_judge()
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["in time", "late"])
async def test_answering_a_card_lets_a_stopped_goal_continue(tmp_path, when):
    """The answer is the user acting: it must not run one turn and then go quiet."""
    directory = tmp_path / "sess"
    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(directory, stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        queue, ask_id = _queue_card(session)
        await _stop_while_judging(session, handle, stream)
        if when == "late":
            await _pass_the_deadline(queue)
            await _recovery_check(session, handle, directory)
            assert session.goal_judge_state.held and stream.turn_calls == 1
        await handle.ask_respond(ask_id, {"q0": ["yes"]}, by="desktop")
        await wait_for(lambda: session.goal_status == "done")
        assert goal_continuation_prompt("Ship it") in _user_rows(session)
        assert not session.goal_judge_state.held
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending",
    ["decline", "dismiss", "withdraw", "deadline", "agent files a chat answer", "agent files late"],
)
async def test_a_card_nobody_answered_leaves_a_stopped_goal_held(tmp_path, ending):
    directory = tmp_path / "sess"
    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(directory, stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        queue, ask_id = _queue_card(session)
        await _stop_while_judging(session, handle, stream)
        if ending == "decline":
            await handle.ask_decline(ask_id, by="desktop")
        elif ending == "dismiss":
            await handle.ask_dismiss(ask_id, by="desktop")
        elif ending == "withdraw":
            assert queue.withdraw(ask_id, reason="moot")["ok"] is True
            await queue.reconcile()
        elif ending.startswith("agent files"):
            # The agent's own tool, recorded as a user answer. The words can be
            # from before the stop, so they are not the user coming back.
            if ending == "agent files late":
                await _pass_the_deadline(queue)
            words = {"q0": ["yes"]}
            filed = session.withdraw_ask(ask_id, reason="answered_in_chat", answers=words)
            assert filed["ok"] is True, filed
            await queue.reconcile()
            await wait_for(lambda: stream.turn_calls == 2)
        else:
            await _pass_the_deadline(queue)
        await asyncio.sleep(0.05)
        await _recovery_check(session, handle, directory)
        assert session.goal_judge_state.held
        assert len(stream.judge_calls) == 1
        assert goal_continuation_prompt("Ship it") not in _user_rows(session)
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_an_answer_whose_record_cannot_be_read_keeps_the_stop(tmp_path, monkeypatch):
    """The answer is still delivered; only the user's stop is not lifted by it."""
    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(tmp_path / "sess", stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        queue, ask_id = _queue_card(session)
        await _stop_while_judging(session, handle, stream)
        assert session.respond_ask(ask_id, {"q0": ["yes"]}, by="desktop")["ok"] is True
        monkeypatch.setattr(queue, "find", lambda *_args: None)
        await queue.reconcile()
        await wait_for(lambda: stream.turn_calls == 2)
        assert session.goal_judge_state.held
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_a_stop_after_the_answer_still_holds_the_goal(tmp_path):
    """The answer waits on a live turn, then the user stops. The stop is later."""
    started = asyncio.Event()

    class HeldTurnStream(JudgeStream):
        def __call__(self, request, signal=None):
            events = super().__call__(request, signal)
            hold = self.turn_calls == 1

            async def gen():
                if hold:
                    started.set()
                    await asyncio.Event().wait()
                async for event in events:
                    yield event

            return gen()

    directory = tmp_path / "sess"
    stream = HeldTurnStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(directory, stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        _queue, ask_id = _queue_card(session)
        await handle.prompt("Ship it", command_id="c1")
        await asyncio.wait_for(started.wait(), 20)
        await handle.ask_respond(ask_id, {"q0": ["yes"]}, by="desktop")
        await RuntimeServer(handle, kind="tui")._dispatch("abort", {"op": "abort"})
        # The parked answer is still delivered, in a turn of its own.
        await wait_for(lambda: stream.turn_calls == 2)
        await _recovery_check(session, handle, directory)
        assert session.goal_judge_state.held
        assert stream.judge_calls == []
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["session abort", "supervisor cancel", "restart handoff"])
async def test_an_abort_the_harness_makes_does_not_hold_the_goal(tmp_path, origin):
    """The other direction: a goal nobody stopped must recover without help."""
    directory = tmp_path / "abortedgoal"
    stream = JudgeStream([JUDGE_CONTINUE] * 3)
    session = make_owner_session(directory, stream)
    session.arm_goal("Ship it")
    handle = make_handle(session)
    stream.judge_gate = asyncio.Event()
    try:
        await handle.prompt("Ship it", command_id="c1", wait_complete=True)
        await asyncio.wait_for(stream.judge_started.wait(), 20)
        if origin == "session abort":
            session.abort("steering")
        elif origin == "supervisor cancel":
            frame = {"op": "cancel", "mode": "immediate"}
            await RuntimeServer(handle, kind="tui")._dispatch("cancel", frame)
        else:
            handle.begin_retire("build-flip")
            handle.request_stop()
    finally:
        stream.judge_gate.set()
        await handle.dispose()
        await session.dispose()

    stream = JudgeStream([JUDGE_ACHIEVED])
    session = make_owner_session(directory, stream)
    handle = make_handle(session)
    try:
        assert not session.goal_judge_state.held
        _age_goal_record(directory)
        handle.rearm_goal_judge()
        await wait_for(lambda: session.goal_status == "done")
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_a_stop_with_nothing_running_does_not_hold_the_goal(tmp_path, monkeypatch):
    """A stray press on an idle session must not suspend a goal that recovers."""
    session = make_owner_session(tmp_path / "sess", JudgeStream([]))
    session.arm_goal("Ship it")
    handle = make_handle(session)
    try:
        await handle.abort(user_stop=True)
        assert not session.goal_judge_state.held

        # A loop between two turns IS something running, as it is in the terminal.
        async def cancel() -> None:
            loop.running = False

        loop = SimpleNamespace(running=True, cancel=cancel)
        monkeypatch.setattr(handle, "_goal_loop", loop)
        await handle.abort(user_stop=True)
        assert session.goal_judge_state.held
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_an_achieved_goal_reaches_surfaces_with_no_stall_receipt():
    """The negative control: settling passes through `done`, never `stalled`."""
    session = GoalDouble()
    session.goal_state.arm("Ship it")
    session.goal_state.judge.state = "continuing"
    session.verdict = JUDGE_ACHIEVED
    seen = _capture_notices(session)
    handle = _double_handle(session)
    try:
        handle.rearm_goal_judge()
        await _drain_notices(handle)
        assert session.goal_status == "done"
        assert [event for event in seen if isinstance(event, NoticeEvent)] == []
    finally:
        await handle.dispose()


@pytest.mark.asyncio
async def test_due_waiting_record_recovers_through_real_owner_and_fork(tmp_path):
    import os
    import time

    from local_operator.resume import GOAL_SIDECAR_NAME
    from local_operator.wakes.goals import GOAL_RETRY_S

    directory = tmp_path / "syntheticgoal"
    original = make_owner_session(directory, JudgeStream([]))
    original.arm_goal("Ship it")
    original.note_goal_judge(state="waiting", verdict="continue", run=6, failures=0)
    await original.dispose()
    clock = time.time() - GOAL_RETRY_S - 1
    os.utime(directory / GOAL_SIDECAR_NAME, (clock, clock))

    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    session = make_owner_session(directory, stream)
    handle = make_handle(session)
    try:
        assert session.goal_judge_state.state == "waiting"
        assert session.goal_judge_state.run == 6
        # A parked approval owns the session even if nothing is streaming.
        gate = asyncio.get_running_loop().create_future()
        handle._pending_futures["synthetic-approval"] = gate
        handle.rearm_goal_judge()
        assert handle._goal_judge is None
        handle._pending_futures.pop("synthetic-approval")
        gate.cancel()

        handle.rearm_goal_judge()
        handle.rearm_goal_judge()
        await wait_for(lambda: session.goal_status == "done")
        assert len(stream.judge_calls) == 2
        assert stream.turn_calls == 1
        assert [m.text for m in _user_messages(session)] == [goal_continuation_prompt("Ship it")]
        assert session.history_view()[0]["reason"] == "All the work is done"
    finally:
        await handle.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", [JUDGE_ACHIEVED, JUDGE_CONTINUE])
async def test_goal_edit_retires_held_verdict_without_replacing_or_submitting(tmp_path, verdict):
    from local_operator.resume import read_goal_record, read_session_attachment

    directory = tmp_path / "syntheticgoal"
    stream = JudgeStream([verdict])
    stream.judge_gate = asyncio.Event()
    session = make_owner_session(directory, stream)
    assert session.frontend_state.goal_edit_revision is None
    session.arm_goal("Prior objective")
    session.arm_goal("Ship it")
    before = read_goal_record(directory)
    assert before
    prior = session.history_view()
    revision = session.frontend_state.goal_edit_revision
    assert revision == session.goal_token and revision
    handle = make_handle(session)
    try:
        await handle.prompt("Ship it", command_id="synthetic-user-turn", wait_complete=True)
        await asyncio.wait_for(stream.judge_started.wait(), 2)
        old_context = (revision, session.goal_turn_serial)
        assert handle._goal_prompt_current(old_context)
        edit = json.dumps({"text": "  Ship it\nafter tests  ", "expected_revision": revision})
        result = await handle.run_slash_authoritative("goal-edit", edit, None)
        assert result["data"] == {"type": "goal_edited"}
        assert session.frontend_state.goal == "Ship it\nafter tests"
        assert session.frontend_state.goal_edit_revision == session.goal_token != revision
        assert not handle._goal_prompt_current(old_context)
        stream.judge_gate.set()
        driver = handle._goal_judge_driver()
        assert driver is not None
        await driver.settle(timeout=2)
        assert stream.turn_calls == 1 and _user_rows(session) == ["Ship it"]
        assert session.goal_judge_state.state == "waiting"
        assert session.goal_judge_state.verdict == ""
        assert session.history_view() == prior
        after = read_goal_record(directory)
        attachment = read_session_attachment(directory)
        assert after and attachment
        assert after["created_at"] == before["created_at"]
        assert after["goal"] == attachment.goal == session.goal
        assert after["token"] == session.goal_token
        stale = await handle.run_slash_authoritative("goal-edit", edit, None)
        assert stale["data"] == {"code": "goal_changed"}
    finally:
        stream.judge_gate.set()
        await handle.dispose()
        await session.dispose()

    restored = make_owner_session(directory, JudgeStream([]))
    try:
        assert restored.goal == "Ship it\nafter tests"
        assert restored.frontend_state.goal_edit_revision == after["token"]
        assert restored.history_view() == prior
        restored.mark_goal_done()
        assert restored.frontend_state.goal_edit_revision is None
        assert not restored.edit_goal("overwrite", expected_revision=after["token"])
    finally:
        await restored.dispose()


@pytest.mark.asyncio
async def test_goal_edit_rejects_same_text_rearm_invalid_objectives_and_cleared_slots(tmp_path):
    session = make_owner_session(tmp_path / "syntheticgoal", JudgeStream([]))
    session.arm_goal("check")
    revision = session.goal_token
    session.arm_goal("check")
    handle = make_handle(session)
    try:
        assert not session.edit_goal("overwrite", expected_revision=revision)
        revision = session.goal_token
        assert session.edit_goal(" check ", expected_revision=revision)
        prior = session.history_view()
        for value in [" ", "--stop", "Delete", "--done", "history", "a" * 2001, 12, "\ud800"]:
            raw = json.dumps({"text": value, "expected_revision": revision})
            refusal = await handle.run_slash_authoritative("goal-edit", raw, None)
            assert refusal["data"] == {"code": "goal_invalid"}
        for raw in ["not JSON", "null", "{}", "[]"]:
            refusal = await handle.run_slash_authoritative("goal-edit", raw, None)
            assert refusal["data"] == {"code": "goal_invalid"}
        assert session.goal == "check" and session.goal_token == revision
        assert session.history_view() == prior
        assert session.edit_goal("--clear the backlog", expected_revision=revision)
        revision = session.goal_token
        session.delete_goal()
        assert not session.edit_goal("resurrect", expected_revision=revision)
        assert not session.goal and not _user_rows(session)
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [False, True])
async def test_goal_controls_compare_on_owner_after_an_intervening_write(tmp_path, terminal):
    from local_operator.tui.app import OperatorApp

    session = make_owner_session(tmp_path / "syntheticgoal", JudgeStream([]))
    handle = make_handle(session)

    async def factory():
        return session

    if terminal:
        app = OperatorApp(factory)
        app._session = session
        route = app.run_slash_authoritative
    else:
        route = handle.run_slash_authoritative

    async def act(verb, revision, **kwargs):
        args = json.dumps({"expected_revision": revision, **kwargs})
        reply = await route("goal-" + verb, args, consumers={"goal_set"})
        return reply["data"]

    try:
        vacant = session.frontend_state.goal_control_revision
        assert vacant
        changed = {"code": "goal_changed"}
        for text in ["done", "--bad", " ", "x" * 2001]:
            assert await act("start", vacant, text=text) == {"code": "goal_invalid"}
        session.arm_goal("First")
        assert await act("start", vacant, text="Stale") == changed
        first = session.frontend_state.goal_control_revision
        assert first and session.edit_goal("Second", expected_revision=first)
        for verb in ["stop", "finish"]:
            assert await act(verb, first) == changed
        assert session.goal == "Second" and session.history_view() == []
        second = session.frontend_state.goal_control_revision
        assert await act("dismiss", second) == changed
        assert await act("finish", second) == {"type": "goal_done"}
        assert await act("stop", second) == changed  # same token, different status
        session.arm_goal("Another")
        session.mark_goal_done()
        assert await act("dismiss", second) == changed
        assert session.goal == "Another"
        assert await act("dismiss", session.goal_token) == {"type": "goal_dismissed"}
        assert await act("start", vacant, text="Replayed") == changed
        empty = session.frontend_state.goal_control_revision
        assert await act("start", empty, text=" New ") == {
            "type": "goal_set",
            "stored": "New",
            "request": "New",
        }
        assert await act("start", empty, text="New") == changed
        assert await act("stop", session.goal_token) == {"type": "goal_cleared"}
        assert await act("start", empty, text="New") == changed
        assert not session.goal and not _user_rows(session)
        assert [r["text"] for r in session.history_view()] == ["Another", "Second"]
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_goal_edit_migrates_attachment_only_goal_without_settling(tmp_path):
    from local_operator.resume import read_goal_record, write_session_attachment

    directory = tmp_path / "syntheticgoal"
    directory.mkdir()
    write_session_attachment(directory, team="", agent="", goal="Migrate ledger")
    session = make_owner_session(directory, JudgeStream([]))
    handle = make_handle(session)
    try:
        frame = session.frontend_state
        assert frame.goal_status == "active" and frame.goal_edit_revision == session.goal_token
        assert frame.goal_control_revision == frame.goal_edit_revision
        args = json.dumps({"text": "Review ledger", "expected_revision": frame.goal_edit_revision})
        receipt = await handle.run_slash_authoritative("goal-edit", args)
        assert receipt["data"] == {"type": "goal_edited"}
        record = read_goal_record(directory)
        assert record and record["status"] == session.goal_status == "active"
        assert record["goal"] == "Review ledger" and not record["created_at"]
        assert not session.history_view() and not _user_rows(session)
    finally:
        await handle.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_goal_judge_continuation_stays_silent_while_human_turn_notifies(
    tmp_path, monkeypatch
):
    """End-to-end ServingSessionHandle + GoalJudge CONTINUE: Turn 0 (human)
    notifies and spawns one rung-4 OS banner; Turn 1 (goal continuation) stamps
    ``notify=False`` and ``_announce_completion()`` returns ``_ANNOUNCE_SETTLED``
    with zero OS banner spawns."""
    from pathlib import Path

    import local_operator.session.runtime.serving as serving_module
    import local_operator.tui.notify as notify_module

    # Opt in to rung-4 banner delivery under the isolated test HOME so the
    # positive control on Turn 0 proves banners are live and Turn 1's silence
    # comes from ``notify=False``, never from a global test-host veto.
    monkeypatch.delenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", raising=False)
    monkeypatch.setattr("local_operator.supervisors.real_home", lambda: Path.home().resolve())
    banners: list[dict[str, Any]] = []

    def fake_detached_notify(title: str, body: str, **kwargs: Any) -> bool:
        banners.append({"title": title, "body": body, **kwargs})
        return True

    monkeypatch.setattr(notify_module, "detached_notify", fake_detached_notify)

    stream = JudgeStream([JUDGE_CONTINUE, JUDGE_ACHIEVED])
    stream.judge_gate = asyncio.Event()
    session = make_owner_session(tmp_path / "sess", stream)
    assert session.arm_goal("Review AWS cost increase") == "Review AWS cost increase"
    handle = make_handle(session)
    monkeypatch.setattr(handle, "_watching_surfaces", lambda: frozenset())

    ends: list[AgentEndEvent] = []

    def record_end(event: Any) -> None:
        if isinstance(event, AgentEndEvent):
            ends.append(event)

    session.subscribe(record_end)

    try:
        # Turn 0: real human prompt opens the standing goal -> notifies.
        await handle.prompt("Review AWS cost increase", command_id="c1", wait_complete=True)
        await asyncio.wait_for(stream.judge_started.wait(), 5)
        await wait_for(
            lambda: session._attention_run_settled
            and bool(session._attention.get("completion_token"))
        )
        if handle._completion_task is not None:
            await asyncio.wait_for(handle._completion_task, 5)
        await wait_for(lambda: len(banners) == 1)

        turn0_state = await session.refresh_attention()
        assert len(ends) == 1
        assert ends[0].notify is True
        assert session._run_triggers == {"user"}
        assert turn0_state["kind"] == "complete"
        assert turn0_state["unseen"] is True
        assert turn0_state["notify"] is True
        assert turn0_state["human_unread"] is not None
        assert len(banners) == 1

        # Release the judge: VERDICT: CONTINUE queues Turn 1 (harness_injected=True),
        # then Turn 1 completes and VERDICT: ACHIEVED settles the goal.
        banners.clear()
        turn0_token = turn0_state["completion_token"]
        stream.judge_gate.set()
        await wait_for(lambda: session.goal_status == "done")
        await wait_for(
            lambda: session._attention_run_settled
            and session._attention.get("completion_token") not in (None, turn0_token)
        )
        if handle._completion_task is not None:
            await asyncio.wait_for(handle._completion_task, 5)

        turn1_state = await session.refresh_attention()
        assert stream.turn_calls == 2
        assert len(stream.judge_calls) == 2
        assert len(ends) == 2
        assert ends[0].notify is True
        assert ends[1].notify is False
        assert session._run_triggers == {"injected"}
        assert turn1_state["kind"] == "complete"
        assert turn1_state["unseen"] is True
        assert turn1_state["notify"] is False
        assert turn1_state["completion_token"] != turn0_token
        # Turn 0's unread human answer stays intact (nobody viewed it yet), and
        # Turn 1's injected continuation did not stamp a new human_unread row.
        assert turn1_state["human_unread"] == turn0_state["human_unread"]
        assert banners == [], "automatic on_turn_settled announce must spawn zero OS banners"

        # Direct rung-4 check confirms _announce_completion settles silently.
        outcome = await asyncio.to_thread(handle._announce_completion)
        assert outcome == serving_module._ANNOUNCE_SETTLED
        assert banners == []
    finally:
        stream.judge_gate.set()
        await handle.dispose()
        await session.dispose()
