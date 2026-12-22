"""The TUI host's half of the judged-goal lifecycle.

Two rules are why this file exists rather than leaning on the driver's own tests.

**A follower terminal never judges.** ``runtime_locality`` answers whether the
loop that runs this session's turns is on THIS event loop, and a terminal
attached to somebody else's runtime answers ``"this-machine"``. Judging from
there would mint a second verdict against a conversation the owner is still
writing — and spend tokens — so the hook declines before the driver is built.

**The judge is wired to the turn's END, not to a prompt.** Every assertion below
drives a real ``TurnEnded`` through the app's own message pump, because that is
the edge the trigger is hung on: a test that called the worker directly would
pass with the hook deleted.

The judge's POLICY (cap, breaker, staleness, re-arm) is not re-tested here — it
is one object shared with the runtime, and ``tests/unit/session/test_goal_judge``
pins it. What is local to this host is the wiring, the reuse of the app's single
`complete_aside` call, and the fact that harness chrome is never painted.
"""

from __future__ import annotations

import asyncio

import pytest

from local_operator.session.errors import TurnInFlight
from local_operator.session.goal_judge import (
    GOAL_JUDGE_FAILURES,
    STALLED_BREAKER_NOTICE,
    STALLED_BREAKER_REASON,
    goal_continuation_prompt,
)
from local_operator.tui.app import OperatorApp
from local_operator.tui.events import TurnEnded, UserMessageStart
from local_operator.tui.widgets.transcript import NoticeBlock

from .test_app_pilot import GoalSession, _factory
from .waiting import settle

GOAL = "land the OAuth refresh fix"
CONTINUE = "VERDICT: CONTINUE\nmore to do"
ACHIEVED = "VERDICT: ACHIEVED\nthe work is done"
#: An answer with no readable verdict: the strike the breaker counts.
UNREADABLE = "I think it is probably done, maybe?"


def _armed(verdicts: list[str] | None = None, *, due: bool = False) -> GoalSession:
    """A fake holding a REAL armed record, with the judge's answers scripted."""
    session = GoalSession()
    session.arm_goal(GOAL)
    session.goal_recovery_due = lambda: due  # type: ignore[attr-defined]
    session.judge_verdicts = list(verdicts if verdicts is not None else [ACHIEVED])
    return session


async def _settle(pilot, cycles: int = 12) -> None:
    for _ in range(cycles):
        await pilot.pause()


async def _boot_settled(pilot, app: OperatorApp, session: GoalSession) -> None:
    """Join boot before a test posts its own `TurnEnded`; pacing is not enough.

    `_maybe_judge_goal_turn` drops a TurnEnded outright while the session is not
    yet adopted (`_session is None`) or while boot's goal re-arm worker still
    holds `judge_in_flight` — by design, since boot's own chain judges then. So a
    test that posts after a fixed number of `pilot.pause()` calls is betting the
    CPU finished boot first; on a loaded shard it loses, the turn end is
    swallowed and the assertions after it fail (CI job 131111268234, PR #3858;
    reproduced for every poster in this file by delaying the re-arm worker
    0.5 s). Waiting on the two facts the hook reads is the join, and `settle`'s
    own deadline turns a boot that never finishes into a loud failure.
    """
    await settle(
        pilot,
        lambda: app._session is session and not app._interaction.goal.judge_in_flight,
        what="boot adopted the session and its goal re-arm released the judge",
        workers=("session",),
    )


def _watch_turn_end_hook(
    monkeypatch: pytest.MonkeyPatch, app: OperatorApp
) -> list[tuple[bool, bool]]:
    """Record what `_maybe_judge_goal_turn` saw on each `TurnEnded` it received.

    The negative tests below assert that the judge STANDS DOWN — no call, no
    prompt — and an assertion that something did not happen also holds when
    the turn end never reached the guard under test. The hook drops a turn end
    before any guard while the session is unadopted or boot's re-arm still
    holds `judge_in_flight`, so under boot lag those tests passed without
    exercising the stand-down at all (QA #3859, Q2). Each entry is
    `(session adopted, judge free)` at the moment the hook ran; `[(True, True)]`
    proves the one turn end got past both readiness early-returns, leaving the
    guard the test names as the only thing that can have stopped the judge.

    Wrapped on the instance through `monkeypatch` rather than via a product
    hook: the app calls `self._maybe_judge_goal_turn(message)`, so the instance
    attribute wins, and the original still runs unchanged.
    """
    seen: list[tuple[bool, bool]] = []
    original = app._maybe_judge_goal_turn

    def watched(message: TurnEnded) -> None:
        seen.append((app._session is not None, not app._interaction.goal.judge_in_flight))
        original(message)

    monkeypatch.setattr(app, "_maybe_judge_goal_turn", watched)
    return seen


@pytest.mark.asyncio
async def test_a_local_turn_end_judges_once_and_settles_the_goal() -> None:
    session = _armed([ACHIEVED])
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        app.post_message(TurnEnded(aborted=False, error=None))
        await _settle(pilot)
        # Exactly ONE aside for one verdict: the judge call is the app's own
        # `complete_aside`, reused rather than duplicated.
        assert session.judge_calls == 1
        assert session.goal_status == "done"
        assert [row["text"] for row in session.history_view()] == [GOAL]
        assert session.prompts == [], "an ACHIEVED verdict admits no continuation"
        # ...and the judge asked WITHOUT the aside's off-record framing. Both
        # judges share ``_ask_judge``, so this is the standing-goal half of the
        # pin ``test_the_judge_asks_without_the_aside_instruction`` makes for the
        # `/loop` one: losing the flag frames a VERDICT request as "no work is
        # being asked for, answer briefly", silently and only on a remote host.
        assert session.judge_instruction == [False]


@pytest.mark.asyncio
async def test_a_continuation_is_admitted_once_and_then_judged() -> None:
    session = _armed([CONTINUE, ACHIEVED])
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        app.post_message(TurnEnded(aborted=False, error=None))
        await _settle(pilot)
        assert session.prompts == [goal_continuation_prompt(GOAL)]
        # The continuation's own turn end is swallowed by `in_flight`, and the
        # driver judges the turn it awaited — so two verdicts, not three.
        assert session.judge_calls == 2
        assert session.goal_status == "done"


@pytest.mark.asyncio
async def test_a_follower_terminal_never_judges(monkeypatch: pytest.MonkeyPatch) -> None:
    """§3.2: the owner judges; the watcher does not spend.

    `_boot_settled` is the right join here too, though this terminal does not own
    the session: a follower never claims `judge_in_flight` (boot's re-arm and the
    turn-end hook both refuse a non-owner before claiming it), so the predicate
    reduces to adoption — the one readiness early-return the follower shares
    with an owner.
    """
    session = _armed()
    session.runtime_locality = "this-machine"  # type: ignore[misc]

    def owner_only(_session: GoalSession) -> bool:
        pytest.fail("the viewer must not even look up owner-side recovery eligibility")

    monkeypatch.setattr(GoalSession, "goal_recovery_due", property(owner_only), raising=False)
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        seen = _watch_turn_end_hook(monkeypatch, app)
        app.post_message(TurnEnded(aborted=False, error=None))
        await _settle(pilot)
        assert seen == [(True, True)], "the ownership guard, not boot, dropped the turn end"
        assert session.judge_calls == 0
        assert session.prompts == []
        assert session.goal_status == "active"


@pytest.mark.asyncio
async def test_a_running_loop_owns_the_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _armed()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        seen = _watch_turn_end_hook(monkeypatch, app)
        app._loop_running = True
        try:
            app.post_message(TurnEnded(aborted=False, error=None))
            await _settle(pilot)
            assert seen == [(True, True)], "the loop guard, not boot, dropped the turn end"
            assert session.judge_calls == 0
        finally:
            app._loop_running = False


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", [ACHIEVED, CONTINUE])
async def test_a_loop_taking_over_a_held_tui_answer_yields_to_waiting(monkeypatch, verdict):
    # Exercise the mounted app's TurnEnded hook and live interaction flag. This
    # host uses a fake session; the runtime test covers an actual GoalLoop task.
    session = _armed([verdict])
    started = asyncio.Event()
    release = asyncio.Event()
    complete_aside = session.complete_aside

    async def held(*args, **kwargs):
        started.set()
        await release.wait()
        return await complete_aside(*args, **kwargs)

    monkeypatch.setattr(session, "complete_aside", held)
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        app.post_message(TurnEnded(aborted=False, error=None))
        # settle's own deadline is the hang guard; the judge worker is held on
        # `release` by design, so it is deliberately not a named join.
        await settle(pilot, started.is_set, what="the turn-end judge reached complete_aside")
        app._loop_running = True
        try:
            release.set()
            await _settle(pilot)
            assert session.judge_calls == 1
            assert session.goal_status == "active"
            assert session.goal_judge is not None
            assert session.goal_judge["state"] == "waiting"
            assert session.goal_judge["verdict"] == ""
            assert session.prompts == []
            assert session.history_view() == []
        finally:
            release.set()
            app._loop_running = False


@pytest.mark.asyncio
async def test_an_error_turn_waits_without_judging(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _armed()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        seen = _watch_turn_end_hook(monkeypatch, app)
        app.post_message(TurnEnded(aborted=False, error="provider exploded"))
        await _settle(pilot)
        assert seen == [(True, True)], "the error guard, not boot, dropped the turn end"
        assert session.judge_calls == 0
        assert session.goal_judge is not None
        assert session.goal_judge["state"] == "waiting"
        # The goal stays ACTIVE: an error is not a release.
        assert session.goal_status == "active"


@pytest.mark.asyncio
async def test_a_persistently_refused_continuation_parks_at_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The BOUND on the deferred admission, and the no-spin rule it keeps.

    The refusal is waited out only while it can clear (see QA-Q1's test above):
    a session that refuses for longer than the ceiling parks the record at
    `waiting`, which is honest — nothing is being spent — and the next turn end
    re-arms the judge. What must never happen is a SECOND judge run, and that is
    what this asserts: the driver's policy answers a refused admission with
    `waiting`, never with another verdict.

    The two windows are shortened rather than slept through, so the test pins the
    bound instead of depending on how long the suite is willing to wait.
    """
    from local_operator.tui import app as app_mod

    monkeypatch.setattr(app_mod, "_GOAL_CONTINUATION_ADMISSION_S", 0.05)
    monkeypatch.setattr(app_mod, "_GOAL_CONTINUATION_ADMISSION_RETRY_S", 0.005)

    session = _armed([CONTINUE, CONTINUE, CONTINUE])
    attempts: list[str] = []

    async def refuse(text: str, images=None) -> None:  # noqa: ANN001
        attempts.append(text)
        raise TurnInFlight("a turn is already running")

    session.prompt = refuse  # type: ignore[method-assign]
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        app.post_message(TurnEnded(aborted=False, error=None))
        await asyncio.sleep(0.2)
        await _settle(pilot, 20)
        # It ASKED again while the refusal could still clear, and gave up at the
        # ceiling rather than spinning: more than one attempt, bounded.
        assert len(attempts) > 1
        assert session.judge_calls == 1
        assert session.goal_judge is not None
        assert session.goal_judge["state"] == "waiting"
        # The goal stays ACTIVE: a refusal is not a release either.
        assert session.goal_status == "active"


@pytest.mark.asyncio
async def test_the_continuation_row_is_never_painted_as_the_users_words() -> None:
    """The live-suppression leg (§4.1), asserted on the surface that paints."""
    from local_operator.tui.widgets.transcript import TranscriptView, UserBlock

    session = _armed([])
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _settle(pilot, 2)
        # An owner on a build that still announces chrome, or any older
        # producer: the announcement arrives here and must paint NOTHING.
        app.post_message(UserMessageStart(goal_continuation_prompt(GOAL), 0))
        await _settle(pilot)
        painted = [
            block
            for block in app.query_one(TranscriptView).blocks()
            if isinstance(block, UserBlock)
        ]
        assert painted == []
        # ...while the user's own words still paint, so the leg is a filter and
        # not a mute.
        app.post_message(UserMessageStart("my own message", 0))
        await _settle(pilot)
        painted = [
            block
            for block in app.query_one(TranscriptView).blocks()
            if isinstance(block, UserBlock)
        ]
        assert [block.text() for block in painted] == ["my own message"]


@pytest.mark.asyncio
async def test_the_stamp_alone_suppresses_a_row_the_recogniser_would_miss() -> None:
    """Either signal: the structural marker is exact where it exists."""
    from local_operator.tui.widgets.transcript import TranscriptView, UserBlock

    session = _armed([])
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _settle(pilot, 2)
        app.post_message(UserMessageStart("harness words in the user's shape", 0, injected=True))
        await _settle(pilot)
        painted = [
            block
            for block in app.query_one(TranscriptView).blocks()
            if isinstance(block, UserBlock)
        ]
        assert painted == []


def _stall_notices(app) -> list[str]:
    """The stall receipts actually PAINTED, off the widgets in the transcript.

    Read from the mounted blocks rather than from a recorded call, so a notice
    that was built and never shown cannot pass this.
    """
    return [
        block.text() or ""
        for block in app.query(NoticeBlock)
        if "goal stalled" in (block.text() or "")
    ]


@pytest.mark.asyncio
async def test_a_stall_is_announced_once_and_names_the_breaker() -> None:
    """The final reviewer strike announces the breaker on this host too."""
    session = _armed([UNREADABLE])
    session.note_goal_judge(failures=GOAL_JUDGE_FAILURES - 1)
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        app.post_message(TurnEnded(aborted=False, error=None))
        await _settle(pilot)
        assert session.goal_judge is not None
        assert session.goal_judge["state"] == "stalled"
        assert session.goal_judge["reason"] == STALLED_BREAKER_REASON
        assert _stall_notices(app) == [STALLED_BREAKER_NOTICE]


@pytest.mark.asyncio
async def test_a_goal_an_older_build_stalled_runs_until_achieved() -> None:
    """No turn limit on this host either, and an old cap stall is not a dead end.

    The restored record is the one a build before 2026-12-21 left behind at 12
    continuations. One message restarts it, and 40 CONTINUE verdicts later it is
    still working: only ACHIEVED ends it, with no stall announced on the way.
    """
    session = _armed([CONTINUE] * 40 + [ACHIEVED])
    session.note_goal_judge(state="stalled", run=12, reason="stopped after 12 continuations")
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        app.post_message(TurnEnded(aborted=False, error=None))
        await settle(
            pilot,
            lambda: session.goal_status == "done" and not app._interaction.goal.judge_in_flight,
            what="the goal ran until its ACHIEVED verdict",
        )
        assert session.prompts == [goal_continuation_prompt(GOAL)] * 40
        assert session.goal_judge is not None
        assert session.goal_judge["run"] == 40
        assert _stall_notices(app) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["escape", "ctrl+c"])
@pytest.mark.parametrize("phase", ["judging", "queued"])
async def test_a_stop_between_turns_holds_the_goal_until_the_user_returns(
    monkeypatch: pytest.MonkeyPatch, key: str, phase: str
) -> None:
    """Nothing is streaming here, which is why the key used to do nothing."""
    session = _armed([CONTINUE, ACHIEVED], due=True)
    gate = asyncio.Event()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        # Boot's own recovery check is not this test's subject.
        monkeypatch.setattr(session, "goal_recovery_due", lambda: False)
        await _boot_settled(pilot, app, session)
        if phase == "judging":
            answer = session.complete_aside

            async def held_answer(*args, **kwargs):
                await gate.wait()
                return await answer(*args, **kwargs)

            monkeypatch.setattr(session, "complete_aside", held_answer)
        else:
            # Every admission meets a session that has not let go of its lock.
            session.turn_in_flight_prompts = 10_000
        app.post_message(TurnEnded(aborted=False, error=None))
        state = "judging" if phase == "judging" else "continuing"
        await settle(pilot, lambda: session.goal_judge["state"] == state, what=state)
        await pilot.press(key)
        gate.set()
        session.turn_in_flight_prompts = 0
        await settle(
            pilot, lambda: not app._interaction.goal.judge_in_flight, what="the chain let go"
        )
        assert session.prompts == []
        assert session.goal_judge["state"] == "waiting"
        assert session.goal_status == "active"

        # The recovery check is due and must leave a stopped goal alone.
        calls = session.judge_calls
        monkeypatch.setattr(session, "goal_recovery_due", lambda: True)
        app._poll_goal_recovery()
        await _settle(pilot)
        assert session.judge_calls == calls and session.prompts == []

        # A message from the user is what lets it continue.
        app._submit_prompt("carry on")
        await _settle(pilot)
        assert not session.goal_judge_state.held


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["escape", "ctrl+c"])
async def test_a_stop_holds_a_goal_whose_judge_a_restart_cut_off(key: str) -> None:
    """The restored record says `judging`, the panel shows it, and nothing runs."""
    session = _armed([CONTINUE])
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        session.note_goal_judge(state="judging")
        assert not app._interaction.goal.judge_in_flight
        await pilot.press(key)
        assert session.goal_judge_state.held
        assert session.goal_judge["state"] == "waiting"


@pytest.mark.asyncio
async def test_ctrl_c_on_an_idle_terminal_does_not_hold_the_goal() -> None:
    """It is also how people leave, and leaving must not suspend the goal."""
    session = _armed([ACHIEVED])
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        await pilot.press("ctrl+c")
        assert not session.goal_judge_state.held


@pytest.mark.asyncio
async def test_the_stall_is_not_announced_again_by_a_later_frame() -> None:
    """ONCE PER ENTRY: a later frame beside the SAME state announces nothing.

    The frame used here is the streak reset — a turn that ended in error resets
    it, and that publish (`{"run": 0}`) lands while the state still reads
    `stalled`, which is exactly the "later frame that still reads stalled" the
    receipt must not repeat on. The state then moves to `waiting` and stays
    silent too, so what this pins is that only the ENTRY into `stalled` speaks.
    The state after is asserted as well: the silence above is the guard working,
    not the second frame failing to run.
    """
    session = _armed([UNREADABLE])
    session.note_goal_judge(failures=GOAL_JUDGE_FAILURES - 1)
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        app.post_message(TurnEnded(aborted=False, error=None))
        await _settle(pilot)
        assert _stall_notices(app) == [STALLED_BREAKER_NOTICE]
        app.post_message(TurnEnded(aborted=False, error="provider exploded"))
        await _settle(pilot)
        assert session.goal_judge is not None
        assert session.goal_judge["state"] == "waiting"
        assert _stall_notices(app) == [STALLED_BREAKER_NOTICE]


@pytest.mark.asyncio
async def test_a_continuation_refused_by_a_closing_turn_is_admitted_after_it_closes() -> None:
    """QA-Q1: the edge the judge fires on is the one moment the lock is held.

    `TurnEnded` is posted from the session's HELD end event, which the turn's own
    pipeline flushes with `_turn_lock` still held — so the FIRST admission of
    every continuation meets `TurnInFlight`, and a host that gave up there left
    the goal inert with the verdict already in hand (the measured app behaviour:
    `calls=3`, `status=active`, `judge=waiting`, and `tests/e2e` `assert 3 == 5`).

    The fake raises it the way the real session does rather than accepting
    everything, which is the reason no unit test saw this before: a `prompt` that
    never refuses cannot exercise an admission path that must wait.
    """
    session = _armed([CONTINUE, ACHIEVED])
    session.turn_in_flight_prompts = 1
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        app.post_message(TurnEnded(aborted=False, error=None))
        # The retry gap is real time (a thread-backed teardown resolves on the
        # clock, not on a loop-turn budget), so the settle below has to let it
        # elapse rather than only pumping messages.
        await asyncio.sleep(0.2)
        await _settle(pilot, 20)
        assert session.prompts == [goal_continuation_prompt(GOAL)]
        # ...and the chain continued: the admitted turn was judged and settled.
        assert session.judge_calls == 2
        assert session.goal_status == "done"


@pytest.mark.asyncio
async def test_a_continuation_carries_the_structural_harness_stamp() -> None:
    """Agent review MAJOR-2: the one host that did not stamp its own row.

    The TUI's live paint and its replay are covered by the text recogniser, so
    the omission was invisible here — but the DESKTOP is marker-only by contract
    (`docs/DESKTOP_API.md`), and this row is durable in the shared store, so a
    continuation written by a local TUI replayed there as the user's own words.
    """
    session = _armed([CONTINUE, ACHIEVED])
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot_settled(pilot, app, session)
        app.post_message(TurnEnded(aborted=False, error=None))
        await _settle(pilot, 20)
        assert session.prompts == [goal_continuation_prompt(GOAL)]
        assert session.injected_prompts == [goal_continuation_prompt(GOAL)]


@pytest.mark.asyncio
async def test_a_restored_continuation_re_arms_at_boot_without_a_typed_turn() -> None:
    """Agent review MAJOR-1: trigger 3 had no caller on this host.

    Driven with NO `TurnEnded` at all: the restored record alone must re-engage
    the judge, which is the app-reopened case the operator asked for. Reproduced
    before the fix as `judge_calls after boot = 0`, no prompt admitted.
    """
    session = _armed([CONTINUE, ACHIEVED], due=True)
    # The exact restored shape: a continuation was in flight when the terminal
    # closed, so the record reads `continuing` with a spent streak.
    session.note_goal_judge(state="continuing", verdict="continue", run=2)
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        # Join the re-arm itself, not a time window. Boot adopts the session and
        # starts the re-arm worker in one synchronous stretch (`_boot_session`:
        # `_adopt_session` ... `_rearm_goal_judge_on_boot`, no await between),
        # and that worker owns the whole chain — judge, admitted continuation,
        # second judge — releasing `judge_in_flight` only in its `finally`. So
        # "adopted and judge free" is "the re-arm finished", which is exactly
        # what `_boot_settled` waits on. The old `sleep(0.2)` + 20 pauses was a
        # bet that boot finished inside that window, lost under >=1.0 s of
        # re-arm or adoption lag (QA #3859, Q1); nothing here needs the clock.
        await _boot_settled(pilot, app, session)
        assert session.judge_calls >= 1, "the restored record alone re-armed the judge"
        assert session.prompts == [goal_continuation_prompt(GOAL)]
        assert session.goal_status == "done"


@pytest.mark.asyncio
async def test_a_recent_waiting_goal_is_not_re_armed_at_boot() -> None:
    """Boot is not a shortcut around the cooldown."""
    session = _armed([ACHIEVED])
    session.note_goal_judge(state="waiting")
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(100, 30)) as pilot:
        await asyncio.sleep(0.2)
        await _settle(pilot, 20)
        assert session.judge_calls == 0
        assert session.prompts == []


@pytest.mark.asyncio
async def test_a_replaced_session_is_not_silenced_by_the_old_judgement() -> None:
    """Agent review round 2, MINOR-1: the in-flight flag belongs to the SOURCE.

    ``/reload`` and ``/resume`` replace the session MID-JUDGE. While the flag
    lived on the app, a judgement still running for the OLD session swallowed the
    NEW session's first turn end, so that goal was skipped once — and a session
    with no further turns never reached the next one. Scoped to the binding, the
    replacement judges its own first turn end.
    """
    first = _armed()
    second = _armed()
    app = OperatorApp(lambda: _factory(first))
    async with app.run_test(size=(100, 30)) as pilot:
        await _settle(pilot, 2)
        # The state an in-flight judgement leaves behind, staged on the binding
        # that is about to be replaced: the OLD session's judge has not released
        # its claim yet.
        app._interaction.goal.judge_in_flight = True
        stale = app._interaction

        app._adopt_session(second)
        await _settle(pilot, 2)

        assert app._interaction is not stale, "a replacement leases a new source"
        assert (
            app._interaction.goal.judge_in_flight is False
        ), "the new session's own binding must not start silenced"
        app.post_message(TurnEnded(aborted=False, error=None))
        await _settle(pilot)
        assert second.judge_calls == 1, "the new session's first turn end is judged"
        assert second.goal_status == "done"
        assert first.judge_calls == 0, "and the replaced session is not judged again"
