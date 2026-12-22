"""The goal judge's policy, with no app, no provider and no event loop scaffolding.

Every collaborator the driver needs is a callable, so this file can drive the
whole lifecycle — judge, continuation, breaker, staleness, re-arm — through
one recording harness, and each assertion below names the rule it pins rather than
the mechanism it happens to use.

The three rules worth reading the tests for:

* **Fail-safe CONTINUE on an unreadable verdict** is ``_parse_loop_verdict``'s own
  documented contract for its ``None`` return ("the caller treats it as a
  fail-safe CONTINUE plus a judge-failure strike, never as a release"), so a
  broken judge keeps the work moving and the STRIKE counter is what stops it.
* **The staleness guard drops a verdict whose context moved**, and the driver
  re-judges instead of leaving the goal inert — a foreign turn's own end was
  swallowed by ``in_flight``, so nothing else would re-arm it.
* **A goal has no turn limit**: a readable CONTINUE always earns another turn, so
  only ACHIEVED, the user, or the unreadable-verdict breaker ends a streak.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from local_operator.session.goal import GoalJudgeState
from local_operator.session.goal_judge import (
    GOAL_JUDGE_FAILURES,
    MAX_GOAL_REJUDGES,
    STALLED_BREAKER_NOTICE,
    STALLED_BREAKER_REASON,
    STALLED_UNKNOWN_NOTICE,
    GoalJudge,
    goal_continuation_prompt,
    goal_stalled_notice,
)

ACHIEVED = "VERDICT: ACHIEVED\nAll the work is done"
CONTINUE = "VERDICT: CONTINUE\nThere is more to do"
UNREADABLE = "I think it is probably done, maybe?"

#: Well past 12, the count builds before 2026-12-21 stopped at.
LONG_STREAK = 40
#: The reason those builds persisted, in the bytes an old ``goal.json`` holds.
LEGACY_CAP_REASON = "stopped after 12 continuations"


class Harness:
    """A recording double for every collaborator the driver talks to."""

    def __init__(
        self,
        *,
        goal: str = "Ship the release",
        status: str = "active",
        token: str = "goal-token",
        judge_state: GoalJudgeState | None = None,
        serial: int = 0,
        answers: list[str] | None = None,
        loop_running: bool = False,
        continuations: bool = True,
    ) -> None:
        self.goal_text = goal
        self.continuations_open = continuations
        self.status_value = status
        self.token_value = token
        self.state = judge_state or GoalJudgeState(state="waiting")
        self.serial_value = serial
        self.answers = list(answers or [])
        self.loop = loop_running
        self.judge_calls: list[str] = []
        self.prompts: list[str] = []
        self.settled: list[str] = []
        self.changed: list[dict[str, object]] = []
        #: Hooks a test uses to make the WORLD move while the judge is in flight.
        # Typed as the callables they are: these doubles' whole point is that a
        # test can install a hook on the judge/prompt edge, and an `object`
        # declaration made every call site a type error that a `type: ignore`
        # then had to cover — which is how a rename here would slip through.
        self.on_judge: Callable[[Any], None] | None = None
        self.on_prompt: Callable[[Any], None] | None = None
        self.prompt_error: BaseException | None = None
        self.judge_started = asyncio.Event()
        self.release_judge = asyncio.Event()

    def build(self) -> GoalJudge:
        return GoalJudge(
            judge=self.judge,
            prompt=self.prompt_turn,
            changed=self.note,
            settled=self.settle,
            goal=lambda: self.goal_text,
            status=lambda: self.status_value,
            token=lambda: self.token_value,
            serial=lambda: self.serial_value,
            judge_state=lambda: self.state,
            loop_running=lambda: self.loop,
            continuations=lambda: self.continuations_open,
        )

    # -- collaborators ---------------------------------------------------------

    async def judge(self, prompt_text: str) -> str:
        self.judge_calls.append(prompt_text)
        self.judge_started.set()
        if self.on_judge is not None:
            self.on_judge(self)
        await self.release_judge.wait()
        if not self.answers:
            return CONTINUE
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):  # pragma: no cover - defensive
            raise answer
        return answer

    async def prompt_turn(self, text: str) -> None:
        self.prompts.append(text)
        if self.on_prompt is not None:
            self.on_prompt(self)
        if self.prompt_error is not None:
            raise self.prompt_error

    def note(self, fields: dict[str, object]) -> None:
        """Apply a publish the way ``Session.note_goal_judge`` does."""
        self.changed.append(dict(fields))
        for key, value in fields.items():
            setattr(self.state, key, value)

    def settle(self, reason: str) -> None:
        self.settled.append(reason)
        self.status_value = "done"
        self.state.state = "done"

    # -- convenience -----------------------------------------------------------

    def trigger(self) -> object:
        return self.build()


async def _judge_all(h: Harness) -> None:
    """Drive one successful turn end with the judge never blocking."""
    h.release_judge.set()
    await h.build().on_turn_end(error=False, aborted=False, serial=h.serial_value)


def _continue_then_achieved(h: Harness) -> None:
    """The faithful world: each admitted continuation advances the turn serial."""
    h.serial_value += 1


# --- the happy paths ----------------------------------------------------------


@pytest.mark.asyncio
async def test_achieved_marks_done_once_and_admits_nothing():
    h = Harness(answers=[ACHIEVED])
    await _judge_all(h)
    assert h.settled == ["All the work is done"]
    assert h.prompts == []
    assert len(h.judge_calls) == 1
    # The judge's prompt is the loop's own question, asked once, in this codebase's
    # single judge voice.
    assert h.judge_calls[0] == (
        "You are judging whether a standing goal has been fully achieved, based on "
        "the conversation above (the work done so far).\n\nGOAL: Ship the release\n\n"
        "Answer with a single line, exactly one of:\n"
        "  VERDICT: ACHIEVED\n"
        "  VERDICT: CONTINUE\n"
        "Then, on the next line, one short sentence of reason. Judge strictly: "
        "answer ACHIEVED only if the goal is fully and verifiably met, not merely "
        "in progress. If unsure, answer CONTINUE. Answer in text only and do not "
        "call any tool: this is a verdict on the conversation above, and a tool "
        "or function call here is rejected and returned to you as an error."
    )
    assert h.state.state == "done"
    assert h.state.verdict == "achieved"


@pytest.mark.asyncio
async def test_continue_admits_exactly_one_continuation_then_judges_it():
    h = Harness(answers=[CONTINUE, ACHIEVED])
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    await _judge_all(h)
    assert len(h.prompts) == 1
    assert h.prompts == [goal_continuation_prompt("Ship the release")]
    assert h.state.run == 1
    assert len(h.judge_calls) == 2
    assert h.settled == ["All the work is done"]


@pytest.mark.asyncio
async def test_a_readable_continuation_publishes_continuing_with_its_reason():
    h = Harness(answers=[CONTINUE, ACHIEVED])
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    await _judge_all(h)
    assert any(
        fields.get("state") == "continuing" and fields.get("run") == 1 for fields in h.changed
    )


# --- the breaker, and no turn limit -------------------------------------------


@pytest.mark.asyncio
async def test_three_consecutive_unreadable_verdicts_stall_the_goal():
    """Unreadable answers never release a goal or authorize another work turn."""
    h = Harness(answers=[UNREADABLE] * 10)
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    await _judge_all(h)
    for _ in range(GOAL_JUDGE_FAILURES - 1):
        await h.build().rearm_on_resume()
    assert h.state.state == "stalled"
    assert h.state.reason == STALLED_BREAKER_REASON
    assert h.prompts == []
    assert len(h.judge_calls) == GOAL_JUDGE_FAILURES
    # A stall is a stop, not a release: nothing was marked done.
    assert h.settled == []


@pytest.mark.asyncio
async def test_a_readable_verdict_clears_the_strike_count():
    """The breaker is for consecutive MALFUNCTION (goal_loop.py:128's rule)."""
    h = Harness(answers=[UNREADABLE, CONTINUE, UNREADABLE, UNREADABLE, ACHIEVED])
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    await _judge_all(h)
    for _ in range(3):
        await h.build().rearm_on_resume()
    assert h.state.state == "done"
    assert h.settled == ["All the work is done"]
    # Two strikes never reach the breaker, and the readable CONTINUE reset them.
    assert h.state.failures == 0


@pytest.mark.asyncio
async def test_a_goal_continues_until_achieved_with_no_turn_limit():
    """Operator decision, 2026-12-21: a cap nobody asked for must not end a goal."""
    h = Harness(answers=[CONTINUE] * LONG_STREAK + [ACHIEVED])
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    await _judge_all(h)
    assert len(h.prompts) == LONG_STREAK
    # `run` is a plain count: one step per continuation, never held or reset.
    assert [f["run"] for f in h.changed if "run" in f] == list(range(1, LONG_STREAK + 1))
    assert "stalled" not in [f.get("state") for f in h.changed]
    assert h.state.state == "done"
    assert h.settled == ["All the work is done"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["turn stopped", "goal cleared", "goal marked done"])
async def test_a_user_stop_ends_a_long_streak(stop):
    """With no cap, the user's own stop is what ends a healthy streak early."""
    stop_at = 30
    h = Harness(answers=[CONTINUE] * LONG_STREAK)

    def on_prompt(h):
        h.serial_value += 1
        if len(h.prompts) < stop_at:
            return
        if stop == "turn stopped":
            # Both hosts raise out of ``prompt`` when the turn ends aborted.
            h.prompt_error = RuntimeError("goal continuation aborted")
        elif stop == "goal cleared":
            h.goal_text = h.token_value = ""
        else:
            h.status_value = "done"

    h.on_prompt = on_prompt
    await _judge_all(h)
    assert len(h.prompts) == len(h.judge_calls) == stop_at
    assert h.state.state == ("waiting" if stop == "turn stopped" else "continuing")
    assert h.settled == []


@pytest.mark.asyncio
async def test_the_breaker_still_stalls_after_a_long_streak():
    """Removing the turn limit leaves the unreadable-verdict bound in force."""
    h = Harness(answers=[CONTINUE] * LONG_STREAK + [UNREADABLE] * GOAL_JUDGE_FAILURES)
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    await _judge_all(h)
    for _ in range(GOAL_JUDGE_FAILURES - 1):
        assert h.state.state == "waiting"
        await h.build().rearm_on_resume()
    assert h.state.state == "stalled"
    assert h.state.reason == STALLED_BREAKER_REASON
    assert len(h.prompts) == LONG_STREAK


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["message", "recovery"])
async def test_a_goal_an_older_build_stalled_at_its_cap_resumes(trigger):
    """The persisted record is not a dead end: either edge restarts the work."""
    h = Harness(
        answers=[CONTINUE] * LONG_STREAK + [ACHIEVED],
        judge_state=GoalJudgeState(
            state="stalled", run=12, verdict="continue", reason=LEGACY_CAP_REASON
        ),
    )
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    h.release_judge.set()
    if trigger == "message":
        await h.build().on_turn_end(error=False, aborted=False, serial=0)
    else:
        await h.build().rearm_on_resume()
    assert h.changed[0]["run"] == 0
    assert len(h.prompts) == LONG_STREAK
    assert h.state.state == "done"
    assert LEGACY_CAP_REASON not in [f.get("reason") for f in h.changed]


# --- the stall's announcement (design round 1, D2) ----------------------------


def test_the_stall_notice_names_the_breaker():
    assert (
        goal_stalled_notice({"state": "stalled", "reason": STALLED_BREAKER_REASON})
        == STALLED_BREAKER_NOTICE
    )
    assert STALLED_BREAKER_REASON in STALLED_BREAKER_NOTICE


def test_only_a_move_INTO_stalled_is_an_announceable_edge():
    """The once-per-entry rule, at the seam the hosts call.

    `{"run": 0}` is the diff the streak reset publishes at a foreign turn end
    (`test_the_streak_resets_when_a_foreign_turn_ends` pins that shape), which is
    the ordinary "later frame" beside a state that stays `stalled`: it must not
    announce. Neither may a move to any other state, nor an empty diff.
    """
    assert goal_stalled_notice({"run": 0}) is None
    assert goal_stalled_notice({"state": "stalled", "reason": STALLED_BREAKER_REASON}) is not None
    assert goal_stalled_notice({"state": "waiting"}) is None
    assert goal_stalled_notice({"state": "judging"}) is None
    assert goal_stalled_notice({}) is None


def test_a_stall_reason_this_build_cannot_name_still_says_something():
    """Another writer's cause, newer or older, must not leave a stall unannounced."""
    assert goal_stalled_notice({"state": "stalled", "reason": "a newer cause"}) == (
        STALLED_UNKNOWN_NOTICE
    )
    assert (
        goal_stalled_notice({"state": "stalled", "reason": LEGACY_CAP_REASON})
        == STALLED_UNKNOWN_NOTICE
    )
    assert goal_stalled_notice({"state": "stalled"}) == STALLED_UNKNOWN_NOTICE


@pytest.mark.asyncio
async def test_the_breaker_announces_once_across_its_whole_episode():
    """Three strikes publish three diffs; exactly ONE is the stall's entry.

    The two strike publishes move `failures` and leave the state alone, so a
    host that emitted per publish would repeat itself twice before saying the
    thing worth saying at all.
    """
    h = Harness(answers=[UNREADABLE] * 10)
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    await _judge_all(h)
    for _ in range(GOAL_JUDGE_FAILURES - 1):
        await h.build().rearm_on_resume()
    announced = [notice for notice in map(goal_stalled_notice, h.changed) if notice]
    assert announced == [STALLED_BREAKER_NOTICE]
    # The strikes really did publish their own diffs — so the count above is not
    # one because nothing else moved.
    assert [fields.get("failures") for fields in h.changed if "failures" in fields] == [
        1,
        2,
        GOAL_JUDGE_FAILURES,
    ]


@pytest.mark.asyncio
async def test_a_repeated_stall_still_carries_its_reason_on_the_transition():
    """The reason is in the diff even when the SAME bound fires twice.

    The diff publishes only what moved, and a second stall from the same bound
    publishes the reason it published the first time — so the one fact the
    receipt exists to carry would be dropped, and every surface reading the
    transition would announce a stop it cannot name. Driven here rather than
    through a host because it is a property of what the judge PUBLISHES.
    """
    h = Harness(answers=[UNREADABLE] * 10)
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    await _judge_all(h)
    for _ in range(GOAL_JUDGE_FAILURES - 1):
        await h.build().rearm_on_resume()
    assert [fields for fields in h.changed if fields.get("state") == "stalled"]

    # A second episode, begun the way the real one is: a turn end re-arms the
    # judge on the stalled goal, and the breaker fires again.
    h.answers = [UNREADABLE] * 10
    await h.build().on_turn_end(error=False, aborted=False, serial=h.serial_value)

    stalls = [fields for fields in h.changed if fields.get("state") == "stalled"]
    assert len(stalls) == 2
    assert [fields.get("reason") for fields in stalls] == [
        STALLED_BREAKER_REASON,
        STALLED_BREAKER_REASON,
    ]
    assert [goal_stalled_notice(fields) for fields in stalls] == [
        STALLED_BREAKER_NOTICE,
        STALLED_BREAKER_NOTICE,
    ]


@pytest.mark.asyncio
async def test_a_settled_goal_announces_no_stall():
    """The negative control: ACHIEVED passes through `done`, never `stalled`."""
    h = Harness(answers=[ACHIEVED])
    await _judge_all(h)
    assert [notice for notice in map(goal_stalled_notice, h.changed) if notice] == []


@pytest.mark.asyncio
async def test_the_streak_resets_when_a_foreign_turn_ends():
    """RULINGS R4: `run` counts the work since somebody last spoke."""
    h = Harness(
        answers=[CONTINUE, ACHIEVED],
        judge_state=GoalJudgeState(state="waiting", run=LONG_STREAK),
    )
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    await _judge_all(h)
    assert h.state.state == "done"
    assert {"run": 0} in h.changed
    assert len(h.prompts) == h.state.run == 1


# --- the guards ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_running_loop_owns_the_verdict():
    """The one double-judge class the design must not have."""
    h = Harness(answers=[ACHIEVED], loop_running=True)
    await _judge_all(h)
    assert h.judge_calls == []
    assert h.changed == []
    assert h.settled == []


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [ACHIEVED, CONTINUE, UNREADABLE])
@pytest.mark.parametrize("serial_moves", [False, True])
async def test_a_loop_taking_over_during_an_answer_yields_without_consuming_it(
    answer, serial_moves
):
    # A serial-only retry is valid, but a live loop owns judging independently of
    # the serial. Hold the actual await so both ownership changes happen there.
    h = Harness(answers=[answer, ACHIEVED])
    driver = h.build()
    task = asyncio.create_task(driver.on_turn_end(error=False, aborted=False, serial=0))
    await h.judge_started.wait()
    h.loop = True
    if serial_moves:
        h.serial_value += 1
    h.release_judge.set()
    await task

    assert len(h.judge_calls) == 1
    assert h.prompts == h.settled == []
    assert h.state == GoalJudgeState(state="waiting")
    assert h.changed == [{"state": "judging"}, {"state": "waiting"}]
    assert not driver.in_flight


@pytest.mark.asyncio
async def test_a_loop_taking_over_after_a_continuation_prevents_the_next_ask():
    h = Harness(answers=[CONTINUE, ACHIEVED])

    def takeover(h):
        h.serial_value += 1
        h.loop = True

    h.on_prompt = takeover
    h.release_judge.set()
    driver = h.build()
    await driver.on_turn_end(error=False, aborted=False, serial=0)

    assert len(h.judge_calls) == len(h.prompts) == 1
    assert h.settled == []
    assert h.state.state == "waiting"
    assert h.state.run == 1
    assert h.state.verdict == "continue"
    assert h.state.failures == 0
    assert h.changed[-1] == {"state": "waiting"}
    assert not driver.in_flight


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["answer", "continuation"])
async def test_a_replacement_goal_is_not_written_when_a_loop_also_takes_over(boundary):
    h = Harness(answers=[CONTINUE, ACHIEVED])
    replacement = GoalJudgeState(state="waiting", reason="replacement sentinel")
    writes_at_replacement = []

    def replace(h):
        h.loop = True
        h.token_value = "replacement-token"
        h.state = replacement
        writes_at_replacement.append(len(h.changed))

    if boundary == "answer":
        h.on_judge = replace
    else:
        h.on_prompt = replace
    h.release_judge.set()
    driver = h.build()
    await driver.on_turn_end(error=False, aborted=False, serial=0)

    assert len(h.judge_calls) == 1
    assert len(h.changed) == writes_at_replacement[0]
    assert h.state == GoalJudgeState(state="waiting", reason="replacement sentinel")
    assert h.settled == []
    assert len(h.prompts) == (boundary == "continuation")
    assert not driver.in_flight


@pytest.mark.asyncio
async def test_yielding_to_a_loop_releases_the_claim_for_a_later_foreign_turn():
    h = Harness(answers=[ACHIEVED, ACHIEVED])
    h.on_judge = lambda h: setattr(h, "loop", True)
    h.release_judge.set()
    driver = h.build()
    await driver.on_turn_end(error=False, aborted=False, serial=0)
    assert h.state.state == "waiting"
    assert not driver.in_flight

    h.loop = False
    h.on_judge = None
    h.serial_value += 1
    await driver.on_turn_end(error=False, aborted=False, serial=h.serial_value)
    assert len(h.judge_calls) == 2
    assert h.settled == ["All the work is done"]
    assert not driver.in_flight


@pytest.mark.asyncio
async def test_an_error_or_aborted_turn_waits_without_judging():
    for kwargs in ({"error": True, "aborted": False}, {"error": False, "aborted": True}):
        h = Harness(answers=[ACHIEVED])
        h.release_judge.set()
        await h.build().on_turn_end(serial=0, **kwargs)
        assert h.judge_calls == []
        assert h.settled == []
        assert h.state.state == "waiting"


@pytest.mark.asyncio
async def test_a_goal_that_is_not_active_is_left_alone():
    for status in ("done", "cleared"):
        h = Harness(answers=[ACHIEVED], status=status)
        await _judge_all(h)
        assert h.judge_calls == []


@pytest.mark.asyncio
async def test_a_goal_with_no_token_is_not_judged():
    """No token means no staleness guard, and a guard that cannot fire is worse."""
    h = Harness(answers=[ACHIEVED], token="")
    await _judge_all(h)
    assert h.judge_calls == []


# --- the staleness guard ------------------------------------------------------


@pytest.mark.asyncio
async def test_a_verdict_whose_context_moved_is_dropped_and_the_judge_retries():
    """A foreign turn ended mid-judge: neither outcome may be applied.

    The verdict was formed against a context the session has left, so marking the
    goal done or pushing a continuation under a user who is mid-conversation would
    both be dishonest. That foreign turn's OWN end was swallowed by ``in_flight``,
    so the driver is the only thing that can re-arm the goal — which is what the
    re-judge is for, bounded by ``MAX_GOAL_REJUDGES``.
    """
    h = Harness(answers=[ACHIEVED] * 10)
    h.on_judge = lambda _h: setattr(_h, "serial_value", _h.serial_value + 1)
    await _judge_all(h)
    assert len(h.judge_calls) == MAX_GOAL_REJUDGES + 1
    assert h.prompts == []
    assert h.settled == []
    assert h.state.state == "waiting"


@pytest.mark.asyncio
async def test_a_verdict_is_applied_when_the_context_moved_only_once():
    """The retry is a repair, not a second opinion: one movement, one re-judge."""
    h = Harness(answers=[UNREADABLE, ACHIEVED])
    calls = {"n": 0}

    def move_once(_h: Harness) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            _h.serial_value += 1

    h.on_judge = move_once
    await _judge_all(h)
    assert len(h.judge_calls) == 2
    assert h.settled == ["All the work is done"]


@pytest.mark.asyncio
async def test_a_replaced_goal_drops_its_verdict_without_retrying():
    """A moved TOKEN is not a moved context: that goal is simply not this one."""
    h = Harness(answers=[ACHIEVED] * 5)
    h.on_judge = lambda _h: setattr(_h, "token_value", "another-goal")
    await _judge_all(h)
    assert len(h.judge_calls) == 1
    assert h.settled == []
    assert h.prompts == []
    # The record now belongs to a DIFFERENT goal, so this driver settles nothing
    # on it: the only thing it may have published is the `judging` state of a call
    # that was already in flight when the goal changed.
    assert h.state.state != "done"


# --- admission refusals -------------------------------------------------------


@pytest.mark.asyncio
async def test_a_rejected_admission_waits_rather_than_retrying():
    """A refusal is a `waiting`, never a retry; the next turn end re-arms."""
    from local_operator.session.errors import TurnInFlight

    h = Harness(answers=[CONTINUE, CONTINUE, CONTINUE])
    h.prompt_error = TurnInFlight("a turn is already running")
    await _judge_all(h)
    assert len(h.prompts) == 1
    assert h.state.state == "waiting"
    assert h.settled == []


# --- in_flight and re-arm -----------------------------------------------------


@pytest.mark.asyncio
async def test_in_flight_suppresses_a_second_trigger():
    h = Harness(answers=[ACHIEVED])
    driver = h.build()
    first = asyncio.ensure_future(driver.on_turn_end(error=False, aborted=False, serial=0))
    await h.judge_started.wait()
    assert driver.in_flight is True
    # A second edge — the continuation's own turn end — must not start a judge.
    await driver.on_turn_end(error=False, aborted=False, serial=1)
    assert len(h.judge_calls) == 1
    h.release_judge.set()
    await first
    assert driver.in_flight is False
    assert h.settled == ["All the work is done"]


@pytest.mark.asyncio
async def test_start_turn_end_claims_in_flight_before_the_task_exists():
    """The event-path claim is synchronous, so one loop tick cannot race it."""
    h = Harness(answers=[ACHIEVED])
    driver = h.build()
    driver.start_turn_end(error=False, aborted=False, serial=0)
    assert driver.in_flight is True
    # The second call in the SAME tick is refused, before either task has run.
    driver.start_turn_end(error=False, aborted=False, serial=0)
    h.release_judge.set()
    await asyncio.sleep(0)
    for _ in range(5):
        if not driver.in_flight:
            break
        await asyncio.sleep(0)
    assert len(h.judge_calls) == 1


@pytest.mark.asyncio
async def test_rearm_on_resume_judges_only_a_nonterminal_state():
    for state in ("continuing", "judging", "waiting", "stalled"):
        h = Harness(answers=[ACHIEVED], judge_state=GoalJudgeState(state=state, run=4))
        h.release_judge.set()
        await h.build().rearm_on_resume()
        assert len(h.judge_calls) == 1, state
    for state in ("done", "idle"):
        h = Harness(answers=[ACHIEVED], judge_state=GoalJudgeState(state=state))
        h.release_judge.set()
        await h.build().rearm_on_resume()
        assert h.judge_calls == [], state


@pytest.mark.asyncio
async def test_rearm_on_resume_continues_the_streak_rather_than_resetting_it():
    """A restart is not a user-authored turn: the count must survive it."""
    h = Harness(
        answers=[CONTINUE, ACHIEVED],
        judge_state=GoalJudgeState(state="continuing", run=LONG_STREAK),
    )
    h.on_prompt = lambda _h: _continue_then_achieved(_h)
    h.release_judge.set()
    await h.build().rearm_on_resume()
    assert {"run": 0} not in h.changed
    assert h.state.run == LONG_STREAK + 1
    assert h.state.state == "done"


# --- a headless host's end (`lop exec`) ---------------------------------------


@pytest.mark.asyncio
async def test_a_closed_host_records_a_continue_as_waiting_and_admits_nothing():
    """exec's contract: the verdict is recorded, and no turn follows the run's end."""
    h = Harness(answers=[CONTINUE], continuations=False)
    await _judge_all(h)
    assert h.prompts == [], "no continuation after a headless run's work is over"
    assert h.settled == []
    assert h.state.state == "waiting"
    assert h.state.verdict == "continue"
    assert h.state.reason == "There is more to do"
    assert h.state.run == 0, "nothing was admitted, so nothing was counted"


@pytest.mark.asyncio
async def test_a_closed_host_still_settles_an_achieved_goal():
    h = Harness(answers=[ACHIEVED], continuations=False)
    await _judge_all(h)
    assert h.settled == ["All the work is done"]
    assert h.state.state == "done"


@pytest.mark.asyncio
async def test_settle_waits_for_the_verdict_in_flight():
    """The race exec lost: the judge started at the last turn end, dispose came first."""
    h = Harness(answers=[ACHIEVED])
    driver = h.build()
    driver.start_turn_end(error=False, aborted=False, serial=0)
    await h.judge_started.wait()
    asyncio.get_running_loop().call_later(0.05, h.release_judge.set)
    await driver.settle(timeout=5)
    assert h.settled == ["All the work is done"], "the paid verdict was recorded"
    assert not driver.in_flight


@pytest.mark.asyncio
async def test_settle_is_bounded_and_leaves_the_judge_running():
    """A timeout ends the WAIT, not the judge: the record keeps `judging` for resume."""
    h = Harness(answers=[ACHIEVED])
    driver = h.build()
    driver.start_turn_end(error=False, aborted=False, serial=0)
    await h.judge_started.wait()
    await driver.settle(timeout=0.05)
    assert driver.in_flight, "the shielded judge was not cancelled by the bound"
    assert h.state.state == "judging"
    h.release_judge.set()
    await asyncio.sleep(0.05)
    assert h.settled == ["All the work is done"]


@pytest.mark.asyncio
async def test_settle_with_nothing_in_flight_returns_at_once():
    driver = Harness().build()
    await asyncio.wait_for(driver.settle(timeout=30), 1)
