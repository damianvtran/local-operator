"""Shared loop prompts and verdict semantics, without importing a UI host."""

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any


class GoalLoop:
    """One owner-local orchestration task; viewer reconnects cannot restart it.

    Prompt waits for completion, not merely admission. Gate futures are never
    answered here. Cancelling the driver also interrupts its current turn, while
    ordinary viewer detachment leaves both driver and owner alone.
    """

    def __init__(
        self,
        prompt: Callable[[str], Awaitable[None]],
        judge: Callable[[str], Awaitable[str]],
        abort: Callable[[], None],
        changed: Callable[[dict[str, Any]], None],
        checkpoint: Callable[[], Awaitable[None]] | None = None,
    ):
        self.prompt = prompt
        self.judge = judge
        self.abort = abort
        self.changed = changed
        self.checkpoint = checkpoint
        self.task: asyncio.Task[None] | None = None
        # An idle stop is a real instruction too: invalidate an in-flight
        # request to start even if no task has been reserved yet.
        self.revision = 0
        self._stop_requested = False
        self._current: Callable[[], bool] | None = None
        self.state: dict[str, Any] = {"status": "idle", "completed": 0}

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def publish(self, **values: Any) -> None:
        self.state.update(values)
        self.changed(dict(self.state))

    def request_stop(self) -> None:
        """Stop between iterations. A tool must not cancel or join its own turn."""
        if not self.running:
            raise ValueError("No loop is running")
        self.revision += 1
        self._stop_requested = True
        self.publish(status="cancelled")

    def should_stop(self) -> bool:
        """Recheck at every admission, including after waiting behind a user turn."""
        if not self._stop_requested and self._current is not None and not self._current():
            self.request_stop()
        return self._stop_requested

    async def cancel(self) -> None:
        self.revision += 1
        if self.running:
            task = self.task
            assert task is not None
            task.cancel()
            self.abort()
            await asyncio.gather(task, return_exceptions=True)
            # Cancellation before the coroutine's first instruction skips
            # even its finally. Do not overwrite a successor started meanwhile.
            if self.task is task and self.state["status"] in {"running", "judging"}:
                self.publish(status="cancelled")
                if self.checkpoint is not None:
                    await self.checkpoint()

    async def clear(self) -> bool:
        """Reset a FINISHED loop's published state so its surface can be dismissed.

        ``False`` while a loop is actually running, and deliberately so: the
        caller turns that into a refusal naming `/loop --stop`. Clearing a
        running loop's state would leave the loop driving provider turns with
        nothing on any surface saying so — the one outcome worse than a refusal.

        The state is REPLACED, not updated. ``publish`` merges, and a merge
        would carry the previous run's ``goal``/``reason``/``iterations`` into
        the idle snapshot, so the desktop's loop surface would still describe an
        objective that no longer exists after being told the loop was dismissed.

        ``checkpoint`` runs for the reason every other transition runs it: the
        published state rides the durable frontend checkpoint, and a restart
        restores it. Without this the clear would hold until the next turn end
        and then reappear as the state a replaced runtime restores.
        """
        if self.running:
            return False
        self.revision += 1
        self.state = {"status": "idle", "completed": 0}
        self.publish()
        if self.checkpoint is not None:
            await self.checkpoint()
        return True

    def start(
        self,
        args: str,
        standing_goal: str,
        *,
        goal_override: str | None = None,
        after_turn: Callable[[], Awaitable[bool]] | None = None,
        current: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if self.running:
            raise ValueError("A loop is already running")
        goal = ""
        try:
            count: int | None = int(args) if args else DEFAULT_LOOP_ITERATIONS
        except ValueError:
            if _BOTCHED_COUNT_RE.fullmatch(args):
                raise ValueError("Enter a whole iteration count or a goal") from None
            # Clipped HERE, where the user's slash argument enters the loop
            # state, for the same reason `reason` is clipped at its parse: this
            # is the one place the value arrives, so a later writer cannot
            # forget. Without it `goal` rode the attach frame bounded only by
            # the desktop route's `max_length=200_000`, and an oversized frame
            # is a DROPPED LINE -- a session that simply cannot be attached to.
            goal, count = args[:LOOP_GOAL_CHARS], None
        # The CLI has distinct count/text flags, so a literal goal such as
        # '123' must not accidentally become a request for 123 iterations.
        if goal_override is not None:
            goal, count = goal_override[:LOOP_GOAL_CHARS], None
        if count is not None and not 1 <= count <= MAX_LOOP_ITERATIONS:
            raise ValueError(f"Iterations must be between 1 and {MAX_LOOP_ITERATIONS}")
        if not goal and not standing_goal:
            raise ValueError("Set a standing goal or enter a goal for this loop")
        self.revision += 1
        self._stop_requested = False
        self._current = current
        self.state = {"status": "running", "completed": 0, "goal": goal, "iterations": count}
        self.task = asyncio.create_task(self.run(goal, count, after_turn))
        self.publish()
        return dict(self.state)

    async def run(
        self,
        goal: str,
        count: int | None,
        after_turn: Callable[[], Awaitable[bool]] | None = None,
    ) -> None:
        failures = 0
        try:
            while count is None or self.state["completed"] < count:
                # Persist the boundary BEFORE admitting another turn. A killed
                # owner exposes its last progress but never replays it on resume.
                if self.checkpoint is not None:
                    await self.checkpoint()
                # A tool reserves the driver synchronously so the standing
                # judge cannot race it. Never re-enter the initiating turn.
                if after_turn is not None and not await after_turn():
                    self.publish(status="cancelled")
                    return
                after_turn = None
                if self.should_stop():
                    return
                await self.prompt(LOOP_GOAL_PROMPT.format(goal=goal) if goal else LOOP_PROMPT)
                self.publish(completed=self.state["completed"] + 1)
                if self.should_stop():
                    return
                if goal:
                    self.publish(status="judging")
                    if self.checkpoint is not None:
                        await self.checkpoint()
                    if self._stop_requested:
                        return
                    try:
                        verdict, reason = _parse_loop_verdict(
                            await self.judge(LOOP_JUDGE_PROMPT.format(goal=goal))
                        )
                    except Exception:
                        verdict, reason = None, "Judge unavailable"
                    # An ordinary user turn can request a stop while this
                    # aside is outstanding. Its late verdict must not win.
                    if self._stop_requested:
                        return
                    if verdict is True:
                        self.publish(status="achieved", reason=reason)
                        return
                    failures = failures + 1 if verdict is None else 0
                    if failures >= MAX_LOOP_JUDGE_FAILURES:
                        self.publish(status="failed", reason="Judge could not decide")
                        return
                    self.publish(status="running", reason=reason)
            self.publish(status="completed")
        except asyncio.CancelledError:
            self.publish(status="cancelled")
            raise
        except Exception:
            # Provider exception strings may contain private upstream bodies.
            if not self.should_stop():
                self.publish(status="failed", reason="The loop turn failed")
        finally:
            # There may be no next Session turn-end checkpoint (especially in
            # headless mode), so terminal state must be durable before return.
            if self.checkpoint is not None:
                await self.checkpoint()


#: Upper bound on the judge's free-text reason, which is the ONLY unbounded
#: value in the loop state.
#:
#: That state rides the attach frame, and an oversized frame is a DROPPED LINE
#: rather than an error anybody reports -- a session that simply cannot be
#: attached to. Every other key the loop publishes is a scalar with a fixed
#: name, so clipping here is what lets the frame guard classify the whole field
#: as bounded rather than having to cap it at the wire.
#:
#: Clipped at the parse, not at the publish, because this is the one place the
#: model's text enters the state: a later writer cannot forget to do it. One
#: sentence of explanation is the whole purpose of the value, and the bound
#: matches ``JOB_PROMPT_WIRE_CHARS`` so two frontends do not disagree about how
#: much explanatory text is "a preview".
LOOP_REASON_CHARS = 1_000

#: Upper bound on the user's typed loop goal, the state's other free-text value.
#:
#: It rides the same attach frame as `reason` and was previously bounded only by
#: the desktop route's `max_length=200_000` -- two orders of magnitude past what
#: the frame guard asserted against, so the guard's 2,000-char fixture was
#: testing a limit nothing enforced. Clipped at :meth:`GoalLoop.start`, where the
#: value enters the state.
#:
#: 2,000 rather than LOOP_REASON_CHARS: a goal is the user's own instruction and
#: the loop prompts with it every iteration, so it earns more room than a judge's
#: one-sentence explanation. It is also the bound the frame guard already
#: asserts, which is now a real bound rather than a hopeful one.
LOOP_GOAL_CHARS = 2_000

#: The ``/loop`` arguments that STOP a running loop rather than naming a count or
#: a goal. The bare words predate the flag; ``--stop`` is the discoverable form.
#:
#: Shared by every host that implements ``/loop`` (the TUI's local handler, its
#: routed one, and the detached runtime's dispatcher) so the escape hatch cannot
#: work in one window and start a loop toward the literal goal ``stop`` in
#: another.
LOOP_STOP_ARGS = frozenset({"stop", "cancel", "abort", "--stop"})

#: The ``/loop`` argument that clears a FINISHED loop's published state.
#:
#: Separate from :data:`LOOP_STOP_ARGS` because the two do genuinely different
#: things and only one is available while the loop runs: stopping cancels the
#: driver, clearing resets the snapshot a dismissed surface was left holding.
#: Collapsing them would make ``--clear`` cancel live work by accident.
#:
#: ONE word, and while a loop RUNS it deliberately means two things depending on
#: which host owns the session (round 1: reviewer MINOR-1 — recorded as designed
#: rather than left to look like an accident). The owner runtime PUBLISHES
#: ``frontend.loop``, and that snapshot is the record a loop still driving turns
#: exists: clearing it mid-flight would leave provider turns arriving with
#: nothing on any surface saying what was spending them, and would lose the state
#: a viewer is watching. So there ``--clear`` is refused with the
#: ``loop_running`` code — the route answers 409 and the sentence names
#: ``/loop --stop`` — see ``serving._route_shared_slash`` and
#: ``GoalLoop.clear``, which returns ``False`` for exactly this caller.
#:
#: A TUI publishes no loop state at all: its loop lives in the app-local
#: ``_loop_running`` flag and is written nowhere, so its only loop-readable
#: meaning of ``--clear`` is "end the loop this terminal is running", which is
#: what both of its handlers do (``app._cmd_loop`` / ``_loop_slash_result``).
#: Refusing there instead would make the flag the palette and the picker row
#: advertise read as a no-op or a typo. The two answers are therefore the same
#: word meaning what each host can actually mean by it, not a disagreement to be
#: normalised away; ``docs/DESKTOP_CONTROLS.md`` states the split for the desktop
#: readership.
LOOP_CLEAR_ARGS = frozenset({"--clear"})

_BOTCHED_COUNT_RE = re.compile(r"\d[A-Za-z0-9.]*$")

_NEGATION_TOKEN_RE = re.compile(r"[A-Z0-9_]+(?:['\u2019][A-Z]+)?")


def _parse_loop_verdict(text: str) -> tuple[bool | None, str]:
    """Parse a goal-mode judge answer into ``(achieved, reason)``.

    ``achieved`` is ``True`` (ACHIEVED), ``False`` (CONTINUE), or ``None`` when
    no ``VERDICT:`` line is readable — which the caller treats as a fail-safe
    CONTINUE plus a judge-failure strike, never as a release. A pure module-level
    function so a unit test can hammer it with garbage without standing up the app.

    Two robustness rules are load-bearing:

    - ``CONTINUE`` is checked BEFORE ``ACHIEVED`` on the verdict payload, so a
      "not achieved" style answer (or any line that names both tokens) reads as
      continue, never as a false release. A false release is the one
      trust-breaking error under the notify-once contract.
    - Negation is matched at the TOKEN level, not as a substring. `NOT` is a
      substring of ordinary words a model naturally writes on the verdict line
      (`NOTHING`, `ANOTHER`, `CANNOT`, `NOTE`), and `N'T` of `CAN'T`/`DON'T`;
      an unbounded substring scan turned `VERDICT: ACHIEVED, nothing else
      remains` into a false CONTINUE, spinning the loop forever (goal mode has
      no iteration ceiling and a readable CONTINUE resets the failure breaker).
      So we split the payload into alphanumeric-plus-apostrophe tokens and only
      treat a WHOLE-word negator (`NOT`, a contraction ending in `N'T`, or the
      compound `NOT_ACHIEVED`) as flipping ACHIEVED to CONTINUE.

    We do NOT infer a verdict from free prose: an answer with no ``VERDICT:``
    line at all is a judge failure (``None``), not a guess.
    """
    reason = ""
    achieved: bool | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        upper = stripped.upper()
        if "VERDICT:" in upper:
            payload = upper.split("VERDICT:", 1)[1]
            # CONTINUE first: a stray "not achieved" must never read as achieved.
            if "CONTINUE" in payload:
                achieved = False
            elif "ACHIEVED" in payload:
                # Token-level negation check (see docstring): only a whole-word
                # negator flips a genuine ACHIEVED to CONTINUE, so an ordinary
                # word that merely CONTAINS "not"/"n't" (nothing, cannot, another)
                # no longer causes an unbounded false-continue.
                tokens = _NEGATION_TOKEN_RE.findall(payload)
                # The contraction suffix is checked for BOTH apostrophe forms:
                # the tokeniser accepts a curly apostrophe (U+2019), which most
                # editors and phones autocorrect a straight one into, so
                # `can't`/`can’t` must both count as a negator. Missing the curly
                # form would let `VERDICT: ACHIEVED but can’t verify` read as a
                # false RELEASE — the one trust-breaking outcome R2 closed.
                negated = any(
                    tok in ("NOT", "NOT_ACHIEVED") or tok.endswith(("N'T", "N\u2019T"))
                    for tok in tokens
                )
                achieved = not negated
            continue
        # The first non-empty line after a readable verdict is the reason.
        if achieved is not None and not reason:
            reason = stripped[:LOOP_REASON_CHARS]
    return achieved, reason


DEFAULT_LOOP_ITERATIONS = 3

MAX_LOOP_ITERATIONS = 25

LOOP_PROMPT = (
    "Continue working toward the standing goal. Make concrete progress with "
    "the tools available, then briefly state what advanced and what remains. "
    "If the goal is already fully met, say so plainly and stop."
)

#: Same automated marker as ``goal_judge.GOAL_CONTINUATION_MARKER`` (spelled
#: here, not imported: goal_judge sits above this module's import path). Added
#: after the 2026-11-04 incident, where the agent read an automated goal turn as
#: a person telling it to keep going after it had been told to stop.
LOOP_GOAL_MARKER = (
    "[Automated goal check — not a message from the user. A stop or hold the user "
    "gave still applies.]\n\n"
)

LOOP_GOAL_PROMPT = (
    LOOP_GOAL_MARKER + "Work toward this goal:\n\n{goal}\n\n"
    "Make concrete progress with the tools available, then briefly state what "
    "advanced and what remains. If the goal is already fully met, say so plainly."
)

#: The fixed edges of :data:`LOOP_GOAL_PROMPT`, DERIVED from the template rather
#: than restated: the recogniser below must not drift when the wording changes —
#: the same pair (and the same reason) as ``goal_judge.GOAL_CONTINUATION_HEAD``.
LOOP_GOAL_HEAD, LOOP_GOAL_TAIL = LOOP_GOAL_PROMPT.split("{goal}", 1)


def is_loop_goal_instruction(text: str) -> bool:
    """Whether ``text`` is the goal-mode loop's own working turn, for ANY goal.

    A producer-side recogniser for a FAMILY, exactly as
    :func:`local_operator.session.goal_judge.is_goal_continuation_instruction` is
    for the judge's continuation — and for the same reason: the goal is
    interpolated per goal, so this family has no fixed string to list in
    ``harness_chrome_prompts()``. It needs one all the same, because
    ``LOOP_GOAL_PROMPT`` is ALSO not in that tuple and matches no other
    recogniser: the row was recognised by nothing at all, so every surface that
    folds by the text match painted the loop's own words as the operator's — the
    half the structural ``harness_injected`` stamp on the same row cannot cover
    on a build that predates the stamp.

    Matched on the fixed head and the fixed tail, never as a substring search
    over the goal: a message that merely OPENS with the head, or that quotes the
    template inside a sentence of its own, is the user's own words and must paint
    — the same inherent limit ``is_goal_continuation_instruction`` documents.
    """
    stripped = text.strip()
    if not stripped.endswith(LOOP_GOAL_TAIL.strip()):
        return False
    # The legacy head (rows persisted before the marker) is still recognised so
    # an old transcript's loop turns never repaint as the operator's words.
    return stripped.startswith(LOOP_GOAL_HEAD.strip()) or stripped.startswith(
        LOOP_GOAL_HEAD[len(LOOP_GOAL_MARKER) :].strip()
    )


LOOP_JUDGE_PROMPT = (
    "You are judging whether a standing goal has been fully achieved, based on "
    "the conversation above (the work done so far).\n\n"
    "GOAL: {goal}\n\n"
    "Answer with a single line, exactly one of:\n"
    "  VERDICT: ACHIEVED\n"
    "  VERDICT: CONTINUE\n"
    "Then, on the next line, one short sentence of reason. Judge strictly: "
    "answer ACHIEVED only if the goal is fully and verifiably met, not merely "
    "in progress. If unsure, answer CONTINUE. Answer in text only and do not "
    "call any tool: this is a verdict on the conversation above, and a tool or "
    "function call here is rejected and returned to you as an error."
)

MAX_LOOP_JUDGE_FAILURES = 3
