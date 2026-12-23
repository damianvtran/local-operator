"""``lop services heavy {wait,run,first,status}``: the heavy-job slot from a shell.

WHY THIS EXISTS. The machine-wide heavy-job lease (:mod:`local_operator.heavy_lease`,
PR #4104) queues heavy builds and test runs that go through the agent's ``bash``
tool. Everything else had no first-class way to take part: sessions and agents on
mesh nodes coordinated the slot by hand with peer messages ("slot granted" /
"slot released"), or by polling ``pgrep -f`` loops, which match the waiter's own
shell and parents and so never see the slot free (the delivery guide forbids
them). These verbs give a shell, a script or an operator the same queue:

* ``wait``   blocks until a slot is FREE and returns WITHOUT taking it, for a
  caller that only needs to know the machine is quiet;
* ``run``    takes a slot, runs one command as a child holding it, and frees it
  once the run is provably over -- not merely when its leader exits: inside a
  systemd user scope until the scope's cgroup is gone, else until its process
  group is empty (:mod:`local_operator.heavy_scope`) -- normally, on
  SIGINT/SIGTERM/SIGHUP, or killed;
* ``first``  moves one job that is already waiting ahead of the others, for a
  production fix or incident; ``run --first`` does it for the job it starts. Both
  need a reason, which status and the audit log show;
* ``status`` prints the ``lop services status`` row plus one line per holder and
  per waiting job, with the time its own wait limit leaves it.

CONSTRAINTS. Locking semantics belong to ``heavy_lease`` and are reused, never
re-implemented: ``run`` acquires through :func:`heavy_lease.acquire` exactly as
the ``bash`` tool does, so a CLI holder and a tool holder stand in one line,
first come first served. ``run`` always takes a full slot, never the small-job
lane: without a systemd scope nothing here enforces a memory cap on its payload.
``wait`` never probes a flock — a probe would briefly take the slot and could
make a real acquirer's non-blocking attempt fail — it reads the holder records,
the same source ``lop services status`` trusts.

Exit codes: ``wait``/``run`` return :data:`EXIT_TIMED_OUT` (75, ``EX_TEMPFAIL``)
when the queue bound runs out, so a script can tell "never ran" from a command
that ran and failed; ``run --start-by`` returns :data:`EXIT_LATE_START` (79)
when the deadline passed before the child was spawned; ``run`` otherwise
returns the child's code (``128 + N`` for a child ended by signal N, the shell
convention). Off (``bash.heavy_jobs.enabled=
false``) or an unsupported platform (no POSIX flock) is not an error: ``wait`` and
``status`` say so and return 0, ``run`` says so and runs the command unqueued.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Sequence, TextIO, cast

from local_operator import bounded_contract, heavy_audit, heavy_lease, heavy_scope

#: ``EX_TEMPFAIL`` from sysexits.h: "try again later" is exactly what a full queue
#: means, and it is distinct from the 1/2 a failing command usually returns.
EXIT_TIMED_OUT = 75

#: ``run --start-by`` passed before the child could be spawned: never started.
#: The same number ``scripts/run_bounded.py`` returns for the same breach, so a
#: scheduler reads one code whichever wrapper it used (see bounded_contract).
EXIT_LATE_START = bounded_contract.EXIT_LATE_START

#: ``exit_unknown`` on the release row of a run whose command never started.
EXIT_NOT_STARTED = "not-started"

#: The audit ``label`` of a ``lop services heavy wait`` that timed out.
WAIT_LABEL = "heavy wait"

#: How often a waiter prints its "queued behind …" line. The bash tool streams
#: one a second into a live UI; a terminal or a log file only needs to show it is
#: alive and who it waits for, and one line a second floods a build log.
NOTE_EVERY_SECONDS = 5.0

#: Audit events ``status`` shows: enough to see the last two jobs' take/release
#: pairs, short enough to stay a glance. The whole trail is the jsonl file.
STATUS_EVENTS = 5

#: How often ``wait`` re-reads the holder records. Matches the lease's own poll
#: so a freed slot is noticed as fast as a real acquirer would notice it.
_POLL_SECONDS = 0.25

#: The signals ``run`` forwards to its child's group and treats as "stop now".
#:
#: Built defensively because this module is imported on every platform (the
#: CLI parser reaches it) and Windows has neither ``signal.SIGHUP`` nor
#: ``os.killpg``: a literal ``signal.SIGHUP`` here made the whole module raise
#: AttributeError at import there. Without ``killpg`` there is no group to
#: forward to, so the tuple is empty and ``run`` installs no handlers at all --
#: the unqueued fallback then never reaches ``killpg``, and a console Ctrl-C
#: still reaches the child because it shares the console. On POSIX the tuple
#: is exactly ``(SIGINT, SIGTERM, SIGHUP)``, as before.
_FORWARDED: tuple[int, ...] = (
    tuple(
        sig
        for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None))
        if sig is not None
    )
    if hasattr(os, "killpg")
    else ()
)


def _queue_off_line() -> str | None:
    """The off/unsupported line ``lop services status`` prints, or None when live.

    Reused from :func:`local_operator.services._heavy_job_lines` so the two
    commands can never word the same state differently.
    """
    if heavy_lease.supported() and heavy_lease.configured_settings().enabled:
        return None
    from local_operator.services import _heavy_job_lines

    lines = _heavy_job_lines()
    return lines[0] if lines else None


def _free_slots(directory: Any, slots: int) -> tuple[bool, list[heavy_lease.Holder]]:
    """Whether some slot below ``slots`` has no live holder, plus the holders.

    Only slots below the CURRENT count matter: :func:`heavy_lease.try_acquire`
    only ever tries those, so a holder left on a higher index after auto sizing
    shrank the count does not free anything an acquirer could take.
    """
    holders = heavy_lease.read_holders(directory, slots)
    return len({holder.slot for holder in holders}) < max(1, slots), holders


def wait_command(
    timeout: float | None,
    *,
    out: TextIO | None = None,
    sleep: Callable[[float], Any] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Block until a heavy-job slot is free; never take it.

    ``timeout`` defaults to the configured queue bound
    (``LOCAL_OPERATOR_HEAVY_JOB_WAIT_S``), so ``wait`` gives up exactly when a
    heavy ``bash`` command started now would have been refused.
    """
    out = out if out is not None else sys.stderr
    off = _queue_off_line()
    if off is not None:
        print(off, file=out)
        return 0
    settings = heavy_lease.configured_settings()
    directory = heavy_lease.lease_dir()
    # A `wait` inside a leased command (its own ancestor holds the slot) would
    # otherwise wait for that ancestor to finish, i.e. for itself: return at
    # once, but only on a VERIFIED inherited lock (heavy_lease.inherited_lease;
    # a bare or forged LOCAL_OPERATOR_HEAVY_LEASE queues as before).
    inherited = heavy_lease.inherited_lease(directory)
    if inherited is not None:
        heavy_lease.record_nested(
            directory,
            inherited,
            session_id=os.environ.get("LOCAL_OPERATOR_SESSION_ID", ""),
            label=WAIT_LABEL,
        )
        print(heavy_lease.nested_line(inherited), file=out, flush=True)
        return 0
    bound = timeout if timeout is not None else settings.wait_seconds
    started = clock()
    last_note: float | None = None
    while True:
        free, holders = _free_slots(directory, settings.slots)
        if free:
            return 0
        waited = clock() - started
        if waited >= bound:
            # Same fields as acquire()'s timeout line, so a waiter that gave up
            # is on the trail whichever command queued (PR #4264 Q1). The label
            # is fixed: `wait` runs no command, and there is nothing to filter.
            heavy_audit.record(
                directory,
                "timeout",
                pid=os.getpid(),
                session=os.environ.get("LOCAL_OPERATOR_SESSION_ID") or None,
                label=WAIT_LABEL,
                waited_s=round(waited, 3),
                holders=[holder.pid for holder in holders],
            )
            message = heavy_lease.refusal_message(holders, waited, "lop services heavy wait", bound)
            print(message, file=out)
            return EXIT_TIMED_OUT
        if last_note is None or waited - last_note >= NOTE_EVERY_SECONDS:
            last_note = waited
            print(heavy_lease.queued_line(holders, waited, limit_s=bound), file=out, flush=True)
        sleep(min(_POLL_SECONDS, max(0.01, bound - waited)))


def _exit_code(returncode: int) -> int:
    """Popen's ``-N`` for "killed by signal N" as the shell's ``128 + N``."""
    return 128 - returncode if returncode < 0 else returncode


def run_command(
    argv: Sequence[str],
    timeout: float | None,
    *,
    out: TextIO | None = None,
    start_by: float | None = None,
    clock: Callable[[], float] = time.time,
    require_scope: bool = False,
    runtime_max: int | None = None,
    first: str | None = None,
) -> int:
    """Run ``argv`` holding a heavy-job slot; release it once the run is provably over.

    "Over" is decided by :mod:`local_operator.heavy_scope`, not by the
    leader's exit: with a systemd user scope the slot is held until the
    scope's cgroup is gone (MemoryMax/RuntimeMaxSec bound the run); without
    one, until the child's process group is empty, disclosed as uncontained.
    ``require_scope`` (``--require-scope``, or ``LOCAL_OPERATOR_HEAVY_SCOPE=
    require``) refuses with :data:`heavy_scope.EXIT_NO_SCOPE` (69) before
    queueing when no scope is possible. ``runtime_max`` (``--runtime-max``,
    whole seconds, already range-checked by the parser) is the scope's
    RuntimeMaxSec and wins over any other source; a run stopped at it exits
    :data:`heavy_scope.EXIT_RUNTIME_EXCEEDED` (80).

    ``first`` (``--first REASON``) puts the job ahead of the ordinary line. When
    that is refused (:data:`heavy_lease.FIRST_MAX` are first already) it says so and
    waits in arrival order, so an urgent job never loses its place by asking.

    ``start_by`` (epoch seconds, ``--start-by``) is the latest the child may be
    spawned. It is checked AFTER the queue wait and immediately before
    ``Popen``: a run admitted in time that then queued past its window is
    refused with :data:`EXIT_LATE_START`, the child is never spawned, and the
    slot it just took is released by the ``finally`` below. ``None`` (the flag
    absent) skips the check entirely, so behaviour is unchanged.

    The child leads its OWN session and process group (``start_new_session``,
    the same spawn shape the ``bash`` tool uses) and the lease record names
    that group (``note_pgid``), which is what the lease was designed around: if
    this ``lop`` process is SIGKILLed the child keeps the slot through its
    inherited lock descriptor and ``read_holders`` still reports it by its live
    group, and a forwarded signal reaches the whole build tree (``make -j``
    workers too), not just its first process.

    Its own group also means a terminal's Ctrl-C reaches only this process,
    which forwards it exactly once (a shared group would deliver it twice). The
    cost is that the child has no controlling terminal, so a tty stdin is
    replaced with ``/dev/null`` — heavy jobs are builds and tests, not
    interactive programs, and an inherited tty fd would be one it cannot own.
    A piped stdin is passed through untouched.

    Nested inside another leased command (a verified
    ``LOCAL_OPERATOR_HEAVY_LEASE``, see ``heavy_lease.inherited_lease``), the
    run does not queue and takes NO slot of its own: it shares its ancestor's,
    as any child of a leased command does. So a nested run that outlives the
    ancestor (started in the background) keeps running with no slot once the
    ancestor releases, and an unrelated heavy job may start beside it; that is
    the residual a self-backgrounded child already has (``heavy_lease``'s
    module docstring), not a second queue.
    """
    # The one narrowing of `out` for this function. typeshed types
    # `sys.stderr` as `TextIO | MaybeNone` (an Any), and an assignment of a
    # partly-Any value narrows back to the declared `TextIO | None`; the cast
    # keeps `out` a plain TextIO for heavy_scope's IO[str] parameters.
    out = out if out is not None else cast(TextIO, sys.stderr)
    if not argv:
        # Refused before queueing: a slot taken for nothing would make every
        # other heavy job on the machine wait for it.
        from local_operator.i18n.keys import cli_services_heavy as copy
        from local_operator.i18n.text import tr

        print(tr("cli.services_heavy")(copy.no_command()), file=out)
        return 2
    received: list[int] = []

    def _on_signal(signum: int, _frame: Any) -> None:
        # Record only. heavy_scope's hold loop is the ONE path that forwards
        # each recorded signal to the run (the whole scope or the process
        # group), within one poll; signalling the leader's group here as well
        # delivered one Ctrl-C to the leader twice. Before a child exists the
        # record alone cancels: acquire() aborts on it, and heavy_scope.run
        # never starts a payload once it is set.
        received.append(signum)

    # Refused before queueing, like a missing command: a slot taken for a run
    # that will not start would make every other heavy job wait for nothing.
    refused = heavy_scope.refuse_if_required(require_scope, out)
    if refused is not None:
        return refused
    previous = {sig: signal.signal(sig, _on_signal) for sig in _FORWARDED}
    # An InheritedLease when this `run` sits inside another leased command (see
    # heavy_lease.HEAVY_LEASE_INHERITED_ENV): acquire() returns it at once
    # instead of queueing behind our own ancestor (the 2026-11-20 deadlock), and
    # its release() is a no-op, so the `finally` below never frees the
    # ancestor's slot.
    lease: heavy_lease.Lease | heavy_lease.InheritedLease | None = None
    exit_code: list[int] = []
    #: heavy_scope's evidence for the release audit row (unit, result, memory
    #: peak or sampled maximum with peak_source — ``none``, never a missing
    #: key, when no figure exists — linger, containment, teardown_proven);
    #: empty when nothing was spawned.
    evidence: dict[str, Any] = {}
    try:
        off = _queue_off_line()
        if off is not None:
            print(off, file=out, flush=True)
        else:
            settings = heavy_lease.configured_settings()
            bound = timeout if timeout is not None else settings.wait_seconds
            last_note: list[float] = []
            # What the run says it may use. Only a declaration where no scope
            # enforces it, but without one the small-job lane has to stay shut
            # for this whole run (heavy_lease._fits), and `heavy run` was 16 of
            # the 23 h held in the recorded day.
            declared = heavy_scope.resolve_limits(argv, os.environ, runtime_max=runtime_max)

            def _on_wait(line: str) -> None:
                # acquire() offers a line about once a second; print one per
                # NOTE_EVERY_SECONDS (the first one at once).
                now = time.monotonic()
                if not last_note or now - last_note[0] >= NOTE_EVERY_SECONDS:
                    last_note[:] = [now]
                    print(line, file=out, flush=True)

            def _put_first(ticket: heavy_lease.Ticket | None) -> None:
                assert first is not None
                moved = (
                    heavy_lease.put_first(heavy_lease.lease_dir(), ticket.id, first, by=_asked_by())
                    if ticket is not None
                    else heavy_lease.Moved("none")
                )
                print(_moved_line(moved, waits=True), file=out, flush=True)

            result = asyncio.run(
                heavy_lease.acquire(
                    heavy_lease.lease_dir(),
                    settings.slots,
                    wait_seconds=bound,
                    reason="lop services heavy run",
                    session_id=os.environ.get("LOCAL_OPERATOR_SESSION_ID", ""),
                    # The operator typed this line, so there is no session
                    # credential store to redact against; it is shown verbatim
                    # by `lop services status`, like a `ps` listing would.
                    command=shlex.join(argv),
                    memory_mb=declared.memory_budget_mb,
                    on_wait=_on_wait,
                    aborted=lambda: bool(received),
                    on_joined=_put_first if first is not None else None,
                )
            )
            if result is None:
                return 128 + received[0]
            if isinstance(result, heavy_lease.Refusal):
                print(result.message, file=out)
                return EXIT_TIMED_OUT
            if isinstance(result, heavy_lease.InheritedLease):
                print(heavy_lease.nested_line(result), file=out, flush=True)
            # Only a caller that passes `foreground_seconds` gets this one.
            assert not isinstance(result, heavy_lease.Queued)
            lease = result
        if received:
            return 128 + received[0]
        if start_by is not None:
            # Wall clock, not monotonic: the deadline is a calendar time stated
            # by another host.
            now = clock()
            if now > start_by:
                from local_operator.i18n.keys import cli_services_heavy as copy
                from local_operator.i18n.text import tr

                # The breach goes on the lease trail as well as stderr, so
                # "did my 08:05Z window run?" is answered from the trail file
                # (`<config>/run/heavy-jobs/heavy-lease.jsonl`), not a lost
                # terminal. `heavy status` shows the row only while the queue
                # is enabled: with it off, status returns before reading the
                # trail (pre-existing behaviour), but the row is still written.
                # Same field names as take/timeout; `slot` only when one was
                # taken (queue off has none). record() swallows every error:
                # the trail is evidence, and a failed write must never turn
                # the 79 below into anything else. Written BEFORE the finally
                # releases the slot, so the trail reads take → late-start →
                # release for a run that queued past its window.
                # Queue off never took a slot, so the lease dir (which
                # acquire() creates) may not exist yet and record() would drop
                # the row; create it the way acquire() does, best effort.
                directory = heavy_lease.lease_dir()
                try:
                    directory.mkdir(parents=True, exist_ok=True)
                except OSError:
                    pass
                heavy_audit.record(
                    directory,
                    "late-start",
                    slot=lease.slot if lease is not None else None,
                    pid=os.getpid(),
                    session=os.environ.get("LOCAL_OPERATOR_SESSION_ID") or None,
                    label=heavy_audit.command_label(shlex.join(argv)),
                    start_by=round(start_by, 3),
                    late_s=round(now - start_by, 3),
                )

                line = copy.late_start(
                    start_by=bounded_contract.utc_stamp(start_by),
                    now=bounded_contract.utc_stamp(now),
                    late=f"{now - start_by:.1f}",
                )
                print(tr("cli.services_heavy")(line), file=out, flush=True)
                return EXIT_LATE_START
        fd = lease.fileno() if lease is not None else None
        stdin = subprocess.DEVNULL if _stdin_is_tty() else None
        inherited: tuple[int, ...] = (fd,) if fd is not None else ()
        # The child gets the lock fd AND the marker naming it, so a `heavy run`
        # or bash-tool lease anywhere below it runs under this slot instead of
        # queueing behind it; with no fd passed, any marker this process
        # inherited is cleared rather than handed to a child that lacks the fd.
        child_env = dict(os.environ)
        heavy_lease.export_marker(child_env, lease if fd is not None else None)

        def _on_spawn(proc: subprocess.Popen[bytes]) -> None:
            # Signals are not forwarded here: a signal that arrived before or
            # during the spawn stays in `received`, and heavy_scope's hold
            # loop forwards it on its first poll (or, when the scope never
            # started, nothing is spawned at all).
            if lease is not None:
                lease.note_pgid(proc.pid)

        # Returns only once the run is provably over (scope cgroup absent) or
        # as far as provable without a scope (process group empty), so the
        # `finally` below can no longer free the slot while a child the leader
        # left behind keeps working. The leader's real exit status comes back,
        # also after a forwarded signal.
        outcome = heavy_scope.run(
            argv,
            slot=lease.slot if isinstance(lease, heavy_lease.Lease) else None,
            env=child_env,
            stdin=stdin,
            pass_fds=inherited,
            received=received,
            on_spawn=_on_spawn,
            out=out,
            limits=heavy_scope.resolve_limits(argv, child_env, runtime_max=runtime_max),
            require=require_scope or heavy_scope.mode() == "require",
        )
        evidence.update(outcome.audit)
        if outcome.ran:
            exit_code.append(outcome.returncode)
        return outcome.returncode
    finally:
        if lease is not None:
            # The child's code goes into the audit trail's release line; None
            # when the child never ran (spawn failure, signal before Popen),
            # written as `exit: null` with `exit_unknown=not-started`.
            if not exit_code:
                evidence.setdefault("exit_unknown", EXIT_NOT_STARTED)
            if received:
                # A cancelled run must not read as an ordinary exit: the
                # leader may well exit 0 from its own SIGTERM handler. Which
                # signal `heavy run` received (and forwarded), by name.
                evidence["cancelled"] = heavy_lease.signal_name(received[0])
            long_hold = (
                heavy_lease.long_hold_line(
                    lease.held_seconds, len(heavy_lease.waiting_line(heavy_lease.lease_dir()))
                )
                if isinstance(lease, heavy_lease.Lease)
                else None
            )
            lease.release(exit_code=exit_code[0] if exit_code else None, extra=evidence)
            if long_hold is not None:
                print(long_hold, file=out, flush=True)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _stdin_is_tty() -> bool:
    try:
        return os.isatty(sys.stdin.fileno())
    except (AttributeError, OSError, ValueError):
        return False


def _age(seconds: float) -> str:
    """``8s``, ``3m05s``, ``1h02m``: compact enough for a one-line holder row."""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def _asked_by() -> str:
    """Who put a job first, for the audit log: the session, or a terminal."""
    return os.environ.get("LOCAL_OPERATOR_SESSION_ID") or "terminal"


def _waiter_name(waiter: heavy_lease.Waiting) -> str:
    return f"{waiter.who()} {waiter.label}".strip()


def _moved_line(moved: heavy_lease.Moved, target: str = "", *, waits: bool = False) -> str:
    """The outcome of a request to go first, as one line.

    ``waits`` is ``run --first``: the job is in line whatever the outcome, so a
    refusal says it now waits in arrival order.
    """
    from local_operator.i18n.keys import cli_services_heavy as copy
    from local_operator.i18n.text import tr

    names = "; ".join(_waiter_name(waiter) for waiter in moved.waiting)
    if moved.outcome == "moved":
        line = copy.first_moved(job=names)
    elif moved.outcome == "already":
        line = copy.first_already(job=names)
    elif moved.outcome == "full":
        reasons = "; ".join(f"{_waiter_name(w)} ({w.reason})" for w in moved.waiting)
        line = copy.first_full(most=str(heavy_lease.FIRST_MAX), jobs=reasons)
    elif moved.outcome == "several":
        ids = "; ".join(f"{waiter.id} {_waiter_name(waiter)}" for waiter in moved.waiting)
        line = copy.first_several(target=target, jobs=ids)
    elif moved.outcome == "old":
        line = copy.first_old(job=names)
    elif moved.outcome == "none" and not waits:
        line = copy.first_none(target=target)
    else:
        line = copy.first_busy()
    text = tr("cli.services_heavy")
    return text(line) + (" " + text(copy.first_waits()) if waits and not moved.ok else "")


def first_command(target: str, reason: str, *, out: TextIO | None = None) -> int:
    """Move the waiting job ``target`` (pid, or id from ``status``) to the front.

    0 when it is first now; :data:`EXIT_TIMED_OUT` when it may work later (others
    are first already); 1 when it cannot.
    """
    out = out if out is not None else sys.stdout
    off = _queue_off_line()
    if off is not None:
        print(off, file=out)
        return 0
    moved = heavy_lease.put_first(heavy_lease.lease_dir(), target, reason, by=_asked_by())
    print(_moved_line(moved, target), file=out)
    if moved.ok:
        return 0
    return EXIT_TIMED_OUT if moved.outcome in ("full", "busy") else 1


def status_command(*, out: TextIO | None = None, now: float | None = None) -> int:
    """The ``lop services status`` heavy-jobs row, then each holder and each waiting job."""
    from local_operator.i18n.keys import cli_services_heavy as copy
    from local_operator.i18n.text import tr

    out = out if out is not None else sys.stdout
    off = _queue_off_line()
    if off is not None:
        print(off, file=out)
        return 0
    settings = heavy_lease.configured_settings()
    directory = heavy_lease.lease_dir()
    print(heavy_lease.status_line(directory, settings.slots, now=now), file=out)
    now = time.time() if now is None else now
    text = tr("cli.services_heavy")
    for holder in heavy_lease.read_holders(directory):
        line = copy.holder(
            slot=str(holder.slot),
            holder=holder.who(),
            age=_age(now - holder.started_at),
            command=holder.command or "?",
        )
        print(text(line), file=out)
    for place, waiter in enumerate(heavy_lease.waiting_line(directory), 1):
        fields = {
            "place": str(place),
            "job": _waiter_name(waiter),
            "id": waiter.id,
            "age": _age(now - waiter.arrived_at),
        }
        # No limit on record: a job of the build that wrote empty tickets.
        print(
            text(
                copy.waiter(**fields, left=_age(waiter.until - now))
                if waiter.until is not None
                else copy.waiter_no_limit(**fields)
            ),
            file=out,
        )
        if waiter.first:
            print(text(copy.waiter_first(reason=waiter.reason, by=waiter.put_by or "?")), file=out)
    # The audit trail's tail (local_operator/heavy_audit.py), so "did those two
    # jobs serialize?" is answerable here without opening the file. The holder
    # line above already gives pid/session/age; the matching ``take`` line
    # below adds its label and absolute start time.
    #
    # The waiter count is on the first row (heavy_lease.status_line): waiters now
    # hold a ticket each, whose lock also proves the waiter is alive.
    path = heavy_audit.audit_path(directory)
    events = heavy_audit.tail(directory, STATUS_EVENTS)
    if not events:
        print(text(copy.no_events(path=str(path))), file=out)
        return 0
    print(text(copy.events_header(path=str(path))), file=out)
    for entry in events:
        line = copy.event_line(
            time=heavy_audit.iso_time(entry.get("ts")), record=heavy_audit.describe(entry)
        )
        print(text(line), file=out)
    return 0
