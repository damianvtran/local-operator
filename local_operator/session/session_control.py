"""One turn's authority over its owner's existing goal and loop drivers."""

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from local_operator.session.goal import MAX_GOAL_CHARS, _goal_objective, goal_status_for
from local_operator.session.goal_loop import LOOP_GOAL_CHARS, MAX_LOOP_ITERATIONS

if TYPE_CHECKING:
    from local_operator.session.session import Session


def turn_control(
    session: "Session",
    *,
    available: Callable[[], bool],
    loop_revision: Callable[[], object],
    loop: Callable[[str, str | None, int | None, Callable[[], Awaitable[bool]]], dict[str, Any]],
    notify: Callable[[], None],
) -> Callable[..., Awaitable[dict[str, Any]]]:
    """Snapshot at turn construction, not after the model or an approval returns."""
    generation = session.goal_turn_serial
    abort_epoch = session._abort_epoch

    def revision() -> tuple[str | None, str, object]:
        # Marking done retains the token. A clear/re-arm can reuse the text.
        return session.goal_control_revision, session.goal_status, loop_revision()

    expected = revision()

    def current() -> bool:
        context = session._context.tool_context
        return (
            available()
            and not session._disposed
            and not session._owned_work_closing
            and not session._declared_tools_unattended
            and not session._abort_requested
            and not session._graceful_cancel_requested
            and session._abort_epoch == abort_epoch
            and session.goal_turn_serial == generation
            and context is not None
            and context.session_control is control
        )

    async def after_turn() -> bool:
        # Only the driver awaits this. A tool joining its own turn would deadlock.
        # The lock covers the logical end, including held ends and compaction;
        # a cancelled pipeline with no end must not reuse a prior success.
        async with session._turn_lock:
            return (
                current()
                and session._last_outcome_generation == generation
                and session._last_turn_outcome == "completed"
                and revision() == expected
            )

    async def control(
        kind: str,
        action: str,
        *,
        prompt: str | None = None,
        iterations: int | None = None,
    ) -> dict[str, Any]:
        nonlocal expected
        if not current() or not session.is_streaming:
            raise ValueError("Session controls require the current live owner turn.")
        if action != "status":
            self_stop = kind == "loop" and action == "stop" and session._run_loop_iteration
            if not session._run_control_input and not self_stop:
                raise ValueError("Changing a goal or loop requires a direct user request.")
            if revision() != expected or not expected[0]:
                raise ValueError("Goal or loop changed during this turn. Respect the newer state.")
        if action in {"status", "stop"} and (prompt is not None or iterations is not None):
            raise ValueError("Status and stop take no objective or iteration count.")

        if kind == "goal" and action in {"status", "set"}:
            status = goal_status_for(session.goal, session.goal_status)
            if action == "set":
                if not isinstance(prompt, str) or iterations is not None:
                    raise ValueError("Supply only the objective text for a goal.")
                try:
                    objective = _goal_objective(prompt)
                except ValueError:
                    raise ValueError(
                        f"Use a nonempty goal of at most {MAX_GOAL_CHARS} characters, not a flag."
                    ) from None
                if status != "active" or objective != session.goal:
                    session.arm_goal(objective)
                    status = session.goal_status
                    expected = revision()
                    notify()
            return {"goal": session.goal, "status": status or "idle"}

        if kind != "loop" or action not in {"status", "start", "stop"}:
            raise ValueError("Unsupported session control.")
        if action == "start":
            if prompt is not None:
                if iterations is not None or not isinstance(prompt, str):
                    raise ValueError("Supply either a loop objective or an iteration count.")
                prompt = prompt.strip()
                if not prompt or len(prompt) > LOOP_GOAL_CHARS:
                    raise ValueError(f"Supply a loop objective of 1–{LOOP_GOAL_CHARS} characters.")
                try:
                    prompt.encode("utf-8")
                except UnicodeEncodeError:
                    raise ValueError("Use a valid UTF-8 objective.") from None
            else:
                if type(iterations) is not int or not 1 <= iterations <= MAX_LOOP_ITERATIONS:
                    raise ValueError(
                        f"Supply a whole iteration count from 1 to {MAX_LOOP_ITERATIONS}."
                    )
                if not session.goal or session.goal_status == "done":
                    raise ValueError("Set an active standing goal before starting a counted loop.")

        # No await between the revision check and mutation. An agent's own
        # accepted change may be followed by another call in the same turn;
        # reading a status must never bless a newer human edit.
        state = loop(action, prompt, iterations, after_turn)
        if action != "status":
            expected = revision()
        return state

    return control
