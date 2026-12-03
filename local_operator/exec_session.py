"""One ordinary session lifetime for foreground and detached exec.

The runtime owns the prompt queue and loop scheduler; the renderer observes
that lifetime once. Publishing discovery never implicitly installs gates.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from typing import Any

from local_operator.exec_startup import (
    apply_saver_startup,
    apply_startup,
    report_unresolved_declared_tools,
)
from local_operator.i18n.keys import wire_exec as _wd
from local_operator.i18n.text import tr

logger = logging.getLogger(__name__)

#: RFC §3.1 render point for this slice's copy.
_t = tr("wire.exec")


async def _finish_browser_scope(session: Any, outcome: str) -> None:
    """Release the run's browser scope, if this build has that seam yet.

    Deliberately INERT until the browser owner's ``finish_browser_scope`` lands
    (PR #798): resolved by name so this file carries no speculative import of an
    API that does not exist, and simply does nothing on a build without it.

    Two properties are structural rather than incidental, because getting them
    wrong is how a cleanup helper starts corrupting outcomes:

    * **It can never alter the run's verdict.** The caller ignores the result
      and this function returns ``None``, so ``closed``, ``pending`` (a session
      with no lease/sidecar, or a bounded timeout) and ``unresolved`` (a stale
      generation or a scope mismatch) are all non-fatal by construction. The
      terminal ledger row is written by the worker afterwards regardless.
    * **No exception escapes.** A cleanup failure must not convert a succeeded
      run into a crashed one, so everything is swallowed to a debug log.

    The generation is the browser resource's execution-LEASE generation, read
    off the live session and passed verbatim. Exec's own ``process_generation``
    (a PID start-token) is deliberately NOT used here: it proves a recycled PID
    is not our worker in the exec ledger, which is a different question from
    which continuous run owns a browser scope.
    """
    finish = getattr(session, "finish_browser_scope", None)
    if finish is None:
        return
    try:
        generation = getattr(session, "browser_generation", None)
        if not generation:
            return
        # Awaited BEFORE the terminal outcome is published, per the contract.
        result = await finish(
            scope_id=session.session_id,
            generation=generation,
            outcome=outcome,
        )
        logger.debug("exec browser scope finish: %s", result)
    except Exception:  # noqa: BLE001 — cleanup must never fail a finished run
        logger.debug("exec browser scope finish failed", exc_info=True)


def _auto_bind_exec_work_session(session: Any, args: Any, team: Any) -> None:
    """Auto-bind a fresh eligible ``lop exec`` session to its org WorkScope (best-effort)."""

    cfg_dir = getattr(session, "_config_dir", None)
    sid = getattr(session, "session_id", None) or getattr(session, "_session_id", None)
    if not cfg_dir or not sid:
        return
    try:
        from local_operator.guard.session_scope import auto_bind_work_session

        active_team = team or getattr(session, "active_team", None)
        team_id = str(getattr(active_team, "id", "") or "").strip() or None
        team_name = (
            str(getattr(active_team, "name", "") or "").strip()
            or str(getattr(args, "team", "") or "").strip()
            or None
        )
        agent_id: str | None = None
        agent_name: str | None = None
        if not team_id and not team_name:
            agent_id = str(getattr(session, "_agent_id", "") or "").strip() or None
            agent_name = (
                str(getattr(session, "active_agent", "") or "").strip()
                or str(getattr(args, "profile", "") or "").strip()
                or str(getattr(args, "agent_name", "") or "").strip()
                or str(getattr(args, "agent", "") or "").strip()
                or None
            )
        auto_bind_work_session(
            cfg_dir,
            str(sid),
            team_id=team_id,
            team_name=team_name,
            agent_id=agent_id,
            agent_name=agent_name,
        )
    except Exception:  # noqa: BLE001 -- Guard auto-bind must never break exec startup
        logger.debug("exec guard auto-bind skipped", exc_info=True)


def _auto_finish_exec_work_session_sync(cfg_dir: Any, session_id: str) -> None:
    """Best-effort auto-finish for a completed non-interactive batch ``lop exec`` work session.

    Runs the zero-egress local checker before promoting to ``GuardV2Queue`` and
    attempting ``WorkV2Uploader.flush_all()``. Never raises and never alters
    ``lop exec`` exit status.
    """

    try:
        from pathlib import Path

        from local_operator.guard.session_scope import (
            SHARE_STATE_ELIGIBLE,
            is_session_sealed,
            read_work_binding,
        )
        from local_operator.guard.work_runtime import (
            WorkV2Uploader,
            finish_work_session,
        )
        from local_operator.session import temporary as _temp

        root = Path(cfg_dir)
        binding = read_work_binding(root, session_id)
        if binding is None or binding.share_state != SHARE_STATE_ELIGIBLE:
            return
        if is_session_sealed(root, session_id):
            return
        sdir = root / "sessions" / session_id
        if not _temp.guard_privacy_markers_absent(root, session_id, expected_session_dir=sdir):
            return
        finish_work_session(root, session_id)
        WorkV2Uploader(root).flush_all()
    except Exception:  # noqa: BLE001 -- Guard auto-finish must never fail a finished run
        logger.debug("exec guard auto-finish failed", exc_info=True)


async def _auto_finish_exec_work_session(session: Any, args: Any, terminal: str) -> None:
    if terminal != "succeeded" or getattr(args, "workstream", False):
        return
    cfg_dir = getattr(session, "_config_dir", None)
    sid = getattr(session, "session_id", None) or getattr(session, "_session_id", None)
    if not cfg_dir or not sid:
        return
    await asyncio.to_thread(_auto_finish_exec_work_session_sync, cfg_dir, str(sid))


def session_cwd(session: Any) -> str:
    """The directory this session works in, for the runtime record it publishes.

    The session carries it (``create_session(cwd=...)``), and every other spawn
    path already derives the record from the SESSION rather than the process — see
    ``launch._spawn_runtime``'s ``LOP_MOBILE_CHILD_CWD``. Reading the private
    attribute with a fallback matches how ``exec_control`` and the record writer
    read the same session elsewhere; the fallback keeps a double that predates the
    field building today's record instead of failing.
    """
    return str(getattr(session, "_cwd", "") or os.getcwd())


async def run_session(session: Any, prompt: str, args: Any, team: Any) -> int:
    from local_operator.headless_print import run_print_mode
    from local_operator.providers.anthropic_cache_ttl import mark_automation_session
    from local_operator.session.runtime.exec_control import start_exec_control

    # An exec run's calls follow each other within seconds and it ends at the
    # turn's end, so its main thread keeps the 5m prompt-cache TTL (see
    # ``AUTOMATION_LONG_GAP_1H_THRESHOLD_S``). Covers the foreground run and the
    # ``--background`` worker, which both land here.
    #
    # NOT a ``--workstream`` run: that is a long-lived, listed session an agent
    # manages and the operator engages later, so it idles like a main thread.
    # Replayed on this machine's ledger (600 agent-workstream sessions, 128,990
    # turn calls): the first >= 240 s gap is a median 834 s and 283 sessions hit
    # one, so 5m-until-the-gap saves ~33.8M base-equivalent tokens of 1h writes
    # but costs ~44.9M in rewrites at the gap. The foreground, solo QA runs
    # measured for this rule (56 ledgers, max start-to-start gap 28 s) never
    # latched.
    #
    # NOT a run with a ``team`` attached either: its manager's turn ends while
    # its subagents work and a wake opens the next turn minutes later, which is
    # the idle gap the main thread's 1h exists for. Replayed on this machine's
    # exec-jobs ledger (agent review round 1, MAJOR-1), team-led exec runs
    # netted -1.66M base-equivalent under 5m-until-the-gap (57 jobs, median
    # first long gap 638 s) while solo runs were roughly neutral to positive.
    #
    # The team may be the SESSION'S, not the argument's: ``Session.__init__``
    # -> ``_restore_attachment`` re-attaches a stored team on resume, and
    # ``exec --resume <id>`` without ``--team`` (how the ``sessions`` tool
    # resumes) passes ``team=None``. A restore waiting on its definition
    # (``_unresolved_team``) attaches on the next turn, so it counts as a team
    # too. Replayed (agent review round 2): resumed team-restored jobs netted
    # -3.89M base-equivalent when marked (594 jobs); resumed solo +2.69M (128).
    if (
        not getattr(args, "workstream", False)
        and team is None
        and getattr(session, "active_team", None) is None
        and not getattr(session, "_unresolved_team", "")
    ):
        mark_automation_session(session)
    control = None
    try:
        apply_startup(session, args, team)
        _auto_bind_exec_work_session(session, args, team)
        await apply_saver_startup(session, args)
        control = await start_exec_control(
            session,
            # THE SESSION'S OWN DIRECTORY, NOT THE PROCESS'S. This value becomes
            # the published record's cwd (``exec_control`` -> handle projection ->
            # record), and the record is what a successor's BOOT RECONCILE
            # compares against a recorded move (``RuntimeServer._serve`` ->
            # ``cwd_move.reconcile_move``). Handing it ``os.getcwd()`` made a
            # `lop exec --resume` that correctly STARTED in a session's recorded
            # destination publish a record naming the directory the person
            # happened to run the command in — so the move was settled
            # ``superseded`` and the next start went back to the source (agent
            # review round 2, MAJOR; QA round 2, same finding).
            cwd=session_cwd(session),
            yolo=bool(args.yolo),
            supervised=bool(getattr(args, "control", False)),
            # A resumed run inherits its conversation's outstanding asks (#2803):
            # its open asks, their deadline wakes and every response row the log
            # owes are that conversation's work, and a turn that cannot see them
            # leaves them stale for whichever turn comes next — the operator's
            # #2803 report. Read with ``getattr`` for the same reason the flags
            # above are: tests build args objects that predate the field.
            resumed=bool(getattr(args, "resume", None)),
            # A FRESH `sessions spawn` workstream (`--workstream`, no `--resume`)
            # gets the same queued ask: it is listed, operator-visible work whose
            # questions must reach the inbox without a resume first. Plain
            # `lop exec` and ephemeral spawns carry no flag and stay ask-free.
            workstream=bool(getattr(args, "workstream", False)),
            # The supervisor's descriptor, if one was inherited (stage E). Read with
            # ``getattr`` for the same reason the ``control`` flag above is: this
            # runner is also driven by tests and by the detached worker, which build
            # args objects that predate the flag.
            supervisor_fd=getattr(args, "supervisor_fd", None),
        )
        lifetime = asyncio.current_task()

        def stop() -> None:
            session.abort("stopped by supervisor")
            if lifetime is not None:
                # Stop the lifetime, not merely the active turn: a loop may be
                # between turns or judging when the supervisor ends the run.
                asyncio.get_running_loop().call_soon(lifetime.cancel)

        control.handle.on_stop_requested = stop
        # A standing goal is JUDGED in exec but not auto-continued: `--loop` is
        # exec's continuation mechanism. Closed before the first turn because the
        # judge fires at every turn end, so a gate closed at teardown would lose
        # the race to a fast verdict (see `close_goal_continuations`).
        await control.handle.close_goal_continuations()
        if getattr(args, "effort", None):
            await control.handle.set_effort(args.effort)
        job_id = getattr(args, "job_id", None)
        if job_id:
            from local_operator.exec_mode import update_job_running

            update_job_running(job_id, session)
        print(control.endpoint_line, file=sys.stderr, flush=True)
    except BaseException:
        if control is not None:
            await control.aclose()
        await session.dispose()
        raise

    count = getattr(args, "loop", None)
    goal = getattr(args, "loop_goal", None)

    # Settled as the run proceeds so the browser scope is finalized with the
    # SAME terminal string the ledger records, rather than a second guess at it.
    # `cancelled` is recorded here because only this frame sees the
    # CancelledError; `failed` is read back from the renderer at teardown,
    # because a provider error arrives as an EVENT the renderer folds into its
    # verdict and never reaches this frame at all.
    outcome: dict[str, str] = {"terminal": "succeeded"}

    # Provenance belongs to this exec input, not to the daemon/process lifetime.
    # A later attached operator prompt still carries its own local typed witness.
    machine_input = os.environ.get("LOCAL_OPERATOR_AGENT_SHELL") == "1"

    async def submit(text: str) -> bool:
        completed = await control.handle.run_headless_prompt(text, owner_typed=not machine_input)
        if not completed:
            # A raising turn emits no error event, so the renderer has nothing
            # to print. Report the queue's recorded reason on stderr, where the
            # rest of exec's diagnostics go.
            reason = control.handle.last_prompt_failure or _t(_wd.turn_did_not_complete())
            print(
                # i18n: ignore stable prefix + dynamic payload
                f"exec failed: {reason}",
                file=sys.stderr,
                flush=True,
            )
        return completed

    async def continuation() -> bool:
        try:
            return await control.handle.run_headless_loop(count=count, goal=goal)
        except asyncio.CancelledError:
            outcome["terminal"] = "cancelled"
            raise

    async def close(failed: bool = False) -> None:
        await control.handle.cancel_headless_loop()
        # The standing goal's judge may still be deciding the run's last turn.
        # Wait for that verdict (bounded) so it is recorded rather than dropped
        # and re-bought on resume. A CONTINUE leaves the goal `waiting`, because
        # continuations were closed at the start of the run.
        await control.handle.settle_goal_judge_headless()
        if failed and outcome["terminal"] == "succeeded":
            outcome["terminal"] = "failed"
        # Asked HERE, at the end, rather than when the declaration was applied:
        # MCP servers connect in the background, so a name that is unreachable at
        # startup may simply be a server that has not finished connecting. Once
        # the run is over nothing is in flight, so an unreachable name is the
        # typo it looks like — see ``report_unresolved_declared_tools``.
        report_unresolved_declared_tools(session, args)
        # The ledger's own vocabulary, so one run cannot describe its end two
        # different ways to two consumers. Settled by now: the renderer runs
        # this teardown after every turn and the loop have finished.
        await _finish_browser_scope(session, outcome["terminal"])
        await _auto_finish_exec_work_session(session, args, outcome["terminal"])
        await control.aclose()

    return await run_print_mode(
        session,
        [prompt] if prompt.strip() else [],
        json_mode=bool(args.json_mode),
        before_dispose=close,
        prompt_handler=submit,
        continuation=continuation if count is not None or goal is not None else None,
    )
