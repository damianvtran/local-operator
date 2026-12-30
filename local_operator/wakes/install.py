"""Install-on-demand for the wake supervisor — the chokepoint, not yet the
installer.

There is exactly one writer of schedule state, ``Session._persist_wake_schedules``,
so there is exactly one place to ask "does something outside this process
now need to exist to fire these?" That question is this function. It is
called after every non-empty persist, idempotently and best-effort: the
persist has already succeeded by the time it runs, and nothing it does (or
fails to do) may change that.

The supervisor it installs is :mod:`local_operator.wakes.supervisor`, run as
a LaunchAgent on macOS, a ``systemd --user`` service on Linux and a Task
Scheduler task on Windows, and shaped after ``local_operator.mobile.install``.
``KeepAlive: {SuccessfulExit: False}`` is the load-bearing key on macOS: the
supervisor exits 0 when the wake index empties, and that setting is what lets
a FINISHED supervisor stay down while a CRASHED one restarts. The same
distinction is spelled ``Restart=on-failure`` in the systemd unit and is
carried by ``RestartOnFailure`` plus the periodic trigger on Windows. The next
persist calls this hook again and brings it back.

Install-on-demand rather than install-at-setup, because the cost only makes
sense once there is something to supervise: a user who never schedules a wake
never gets the process.

**"No installer for this platform" and "wakes only fire while a session is
open" used to be the answer on Linux and Windows, and that is the whole point
of ``lop wake``.** Nothing ran when no TUI was open, so a scheduled wake fired
only when a human next opened that session — silently, with no error anywhere.
All three platforms now install a supervisor; :func:`is_supported` answers
``False`` only where there is genuinely no user-level supervisor to install
into (see :mod:`local_operator.supervisors`).

**"Installed" now means RUNNING, and that change fixed a permanent miss.**
The hook used to answer "is it installed?" with ``launchctl print`` returning
0, which is true of a job launchd merely *knows about*. A job that has exited
still prints, still returns 0, and reports ``state = not running``, measured
on a scratch label:

.. code-block:: text

    $ launchctl print gui/501/com.local-operator.waketest ; echo $?
    state = not running
    runs = 1
    0

Combined with self-retirement that is a permanent hole: the supervisor exits
0 on an empty index, the next persist writes an index entry and asks to
install, the hook says "already installed" because the dead job still prints,
and nothing is running to fire the wake. ``KeepAlive`` does not help — a
successful exit is exactly what it is configured not to restart. The wake
then surfaces only when a human next opens the session, with no log line
anywhere. :func:`supervisor_state` is the fix: it parses the print output for
a live pid/state rather than trusting the exit code, and
:func:`ensure_supervisor_installed` REPAIRS what it finds (``kickstart`` when
loaded-but-stopped, ``bootstrap`` when absent).
"""

from __future__ import annotations

import logging
import os
import plistlib
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from local_operator import launchd, procname, procstate, supervisors
from local_operator.i18n.keys import wire_wakes_supervisor
from local_operator.i18n.messages import render_resolved
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.paths import config_dir as ambient_config_dir
from local_operator.wakes.lock import WakeLockBusy, WakeLockUnavailable, WakeWriteLock

logger = logging.getLogger(__name__)

#: LaunchAgent label, matching ``mobile.install``'s spelling so the two
#: supervised units read as siblings in ``launchctl list``.
LABEL = "com.local-operator.wakes"

#: Linux user unit and timer. Deliberately NOT suffixed per config root, for
#: the same reason ``LABEL`` is not: the unit RECORDS the store it supervises in
#: ``EnvironmentVariables``/``Environment=``, so a second store retargets the
#: one supervised unit rather than shadowing it — exactly how the plist behaves.
SYSTEMD_UNIT = "local-operator-wakes.service"
SYSTEMD_TIMER = "local-operator-wakes.timer"

#: Task Scheduler task name (Windows), same reasoning.
TASK_NAME = "Local Operator wake supervisor"

#: Reported when this host has no user service supervisor this hook can install
#: into.
#:
#: Names them, and stops claiming there is no installer at all: ``"no supervisor
#: installer for this platform"`` was the pre-PR fact, and after this branch all
#: three platforms have one — what is missing is a SUPERVISOR on this host. The
#: three sibling daemons state it this way (:func:`supervisors.no_supervisor_error`)
#: and a user who reads four refusals should not get two different stories. The
#: remedy clause stays where it was, in the line the CLI prints beneath this one
#: ("wakes fire only while a session is open").
UNSUPPORTED_REASON = (
    "no supported user service supervisor found (launchctl on macOS, "
    "systemctl --user on Linux, Task Scheduler via schtasks on Windows)"
)


def plist_path() -> Path:
    """Where THIS platform's supervisor registration lives.

    Named for the launchd plist because that was the only platform it
    addressed; what it means is "the registration file", and the three callers
    that matter (this installer, ``uninstall``, and the ``lop wake status``
    lines that report the path) all mean that too. On Windows Task Scheduler
    keeps its registration in its own store — the registry — so the answer there
    is the definition file this installer wrote, which exists exactly when we
    registered a task.
    """
    kind = supervisors.supervisor()
    if kind == supervisors.SYSTEMCTL:
        return supervisors.systemd_unit_path(SYSTEMD_UNIT)
    if kind == supervisors.SCHTASKS:
        return task_record_path(ambient_config_dir())
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def systemd_timer_path() -> Path:
    return supervisors.systemd_unit_path(SYSTEMD_TIMER)


def _task_identity() -> supervisors.TaskDaemonIdentity:
    """Windows process identity for the wake supervisor daemon.

    ``kill_tree=False`` matches ``KillMode=process``: stopping the supervisor
    must not tree-kill runtime children it is not allowed to reap blindly.
    """
    return supervisors.TaskDaemonIdentity(
        module="local_operator.wakes.supervisor",
        kill_tree=False,
    )


def task_record_path(config_dir: Path) -> Path:
    """Our own copy of the task definition registered for ``config_dir``.

    Task Scheduler stores its copy in the registry and ``schtasks /Query`` is
    the authoritative question, so this is a RECORD: it makes "is anything
    registered for this store, and with which command?" answerable without a
    subprocess, and it is what ``plist_path()`` answers with on Windows.
    """
    return config_dir / "supervisor" / "wakes-task.xml"


def log_path(config_dir: Path) -> Path:
    return config_dir / "logs" / "wake-supervisor.log"


#: How often launchd re-runs the supervisor on its own (seconds).
#:
#: This is a bounded self-heal, and it deliberately SOFTENS the invariant the
#: rest of this module documents — "a machine with no wakes left runs no
#: supervisor at all" is now "a machine with no wakes left runs the supervisor
#: briefly every 15 minutes, where it reads an empty index and exits 0 again".
#: That reversal is bought knowingly, because the alternative is the permanent
#: miss above: every other repair path in this file needs SOMETHING to call it
#: (a persist, a ``lop wake status``), and the failure mode is precisely the
#: one where nothing is left running to make that call. ``StartInterval`` is
#: the only mechanism that does not depend on a live process.
#:
#: Safe, and measured rather than assumed (scratch label, 20 s job, 5 s
#: interval): launchd started runs at +0 s, +25 s and +51 s — it does NOT
#: start a second instance while the job runs, it waits for the current one to
#: exit. And it DOES re-run a job that exited 0, which ``KeepAlive:
#: {SuccessfulExit: False}`` alone would not.
#:
#: 900 s because it must be well under the shortest realistic wake cadence
#: (the live machine's tightest recurring wake is 20 min) so a resurrected
#: supervisor still catches the next occurrence, while an idle wake-free
#: machine pays only ~96 short-lived reads of an empty directory a day.
SELF_HEAL_INTERVAL_S = 900

#: How long a plist without ``ProcessType`` stands before a wake persist puts the
#: key back. It is the whole bound on the tug-of-war with sessions on builds that
#: predate the key: each of their persists may strip it, and this side answers at
#: most once per interval, so the supervisor reloads at most twice in one.
PROCESS_TYPE_RESTORE_S = 600

#: The first release whose supervisor tells a plist reload from a real stop
#: (``supervisor._stop_is_plist_reload``, PR #5631). An older one ends every
#: session it woke when it is reloaded.
PLIST_RELOAD_AWARE = (0, 130, 7)

#: How long :func:`finish_reload` lets a reload settle before it looks. An old job
#: can still resolve after its ``bootout`` until launchd kills it, so an earlier
#: look would take the job that is going away for the one that should replace it.
#: launchd's default ``ExitTimeOut`` is 20 s and the live job reports 5 s.
RELOAD_SETTLE_S = 30.0

#: :func:`finish_reload`'s retry pauses, doubling from the first to the second.
RELOAD_RETRY_S = (5.0, 60.0)


def is_supported() -> bool:
    """Whether this machine has a user supervisor this hook can install into.

    Binary-guarded, not platform-guarded (see :mod:`local_operator.supervisors`):
    a Linux without systemd is a real machine with no user manager, and a
    ``False`` here is what makes ``lop wake status`` say "wakes fire only while
    a session is open" instead of pretending something supervises them.
    """
    return supervisors.supervisor() is not None


def render_systemd(config_dir: Path) -> str:
    """The Linux user unit — the ``KeepAlive`` contract, in systemd's words.

    Three keys are load-bearing and each replaces one launchd setting:

    * ``Restart=on-failure`` — the ``KeepAlive{SuccessfulExit: false}``
      analogue, and NOT ``Restart=always``: the supervisor exits 0 when the
      index empties, and that exit has to STICK or an empty-index machine runs
      a supervisor forever.
    * ``Environment=LOCAL_OPERATOR_CONFIG_DIR=`` — the plist's
      ``EnvironmentVariables``: the store is part of the contract, so a second
      profile (or a test) supervises its own store.
    * the separate ``.timer`` (:func:`render_systemd_timer`) — the
      ``StartInterval`` self-heal, which is the one repair that needs no live
      caller.
    """
    image = procname.supervised_image() or Path(sys.executable)
    return supervisors.render_systemd_unit(
        description="Local Operator wake supervisor",
        # Both halves are QUOTED, and for the same measured reason (see
        # ``supervisors.quoted``): an interpreter under a path with a space made
        # the unit unstartable ("Command /home/a is not executable"), and an
        # unquoted ``Environment=`` assignment truncates the store at its first
        # word — silently, so the supervisor would watch a different store than
        # the one the wake was armed in. The quoting rule lives in
        # ``supervisors`` because the tunnel arm was already spelling it.
        exec_start=f"{supervisors.quoted(str(image))} -m local_operator.wakes.supervisor",
        # THE RELAY'S CHOICE, FOR THE RELAY'S REASON (see the ``kill_mode``
        # comment in ``supervisors.render_systemd_unit``): the session runtimes
        # this supervisor starts are detached (``start_new_session``) but stay
        # in its CGROUP, so systemd's default ``control-group`` made every stop
        # or restart of this unit SIGTERM every wake-spawned session and
        # SIGKILL it 90 s later — shorter than the runtime's own signal drain
        # (``SIGNAL_DRAIN_S``), so honest turns were cut, not only parked ones
        # (agent review round 1 on #3028, M2). Under ``process`` only the
        # supervisor itself is stopped; sessions end through their own verbs.
        # An installed unit picks this up on the next ``install`` (the rewrite
        # below compares the rendered text and reloads the manager).
        kill_mode="process",
        post_lines=[
            f"Environment={supervisors.quoted(f'{CONFIG_DIR_ENV}={config_dir}')}",
            *supervisors.output_redirect_lines(log_path(config_dir)),
        ],
    )


def render_systemd_timer() -> str:
    """The ``.timer`` that re-runs the supervisor every ``SELF_HEAL_INTERVAL_S``.

    ``OnUnitInactiveSec`` and not ``OnCalendar``: the semantic being reproduced
    is launchd's ``StartInterval``, which (measured) does NOT start a second
    instance while the job runs — it waits for the current one to exit.
    ``systemd`` behaves the same way for an ``OnUnitInactiveSec`` timer, and the
    timer is ``WantedBy=timers.target`` so enabling it is enough. The store lives
    in the SERVICE unit, not here: the timer only decides when to start it.
    """
    return supervisors.render_systemd_timer(
        description="Local Operator wake supervisor self-heal",
        unit=SYSTEMD_UNIT,
        interval_seconds=SELF_HEAL_INTERVAL_S,
    )


def render_task_xml(config_dir: Path) -> str:
    """The Windows task: logon start, restart-on-failure, 15-minute self-heal.

    ``interval_minutes`` is the ``StartInterval``/``OnUnitInactiveSec`` analogue
    and is the reason the wake supervisor ports to Windows at all: a wake armed
    on a machine where nothing is running needs a mechanism that does not depend
    on a live caller.
    """
    image = procname.supervised_image() or Path(sys.executable)
    return supervisors.render_task_xml(
        description="Local Operator wake supervisor (fire due wakes)",
        image=str(image),
        argv=["-m", "local_operator.wakes.supervisor"],
        environment={CONFIG_DIR_ENV: str(config_dir)},
        log=log_path(config_dir),
        interval_minutes=max(1, SELF_HEAL_INTERVAL_S // 60),
        user_id=supervisors.current_user_id(),
    )


def _launchd_is_addressable() -> bool:
    """Whether this process may bootstrap into the REAL user's launchd domain.

    ``launchctl`` has no notion of a sandbox: it always addresses the calling
    user's live session, whatever ``Path.home()`` has been redirected to. A
    test that patches ``home`` to a tmpdir — the ordinary way to test an
    installer — would therefore write a harmless plist and then bootstrap a
    REAL supervised unit into the developer's session, pointed at a pytest
    tmpdir that is deleted moments later. That happened during development:
    ``launchctl print gui/501/com.local-operator.wakes`` showed a live unit
    whose plist path was under ``/private/var/folders/…/pytest-of-damian/``.

    So the plist is written wherever ``plist_path()`` says, but launchd is
    only ADDRESSED when that path is the one the real passwd home produces.
    The file half of the installer stays fully testable; the half that reaches
    outside the process refuses to run under a redirected home.

    IDENTITY, NOT LOCATION. This asked ``is_relative_to(real_home)`` until
    round 1 (R4) showed it fails OPEN whenever a redirected home lands inside
    the real one — `TMPDIR` set under ``$HOME`` is not exotic (it is how you
    avoid ``/var/folders`` cleanup races), and it makes pytest's ``tmp_path``,
    and therefore a patched ``Path.home()``, satisfy a containment test. That
    re-arms precisely the incident above, and no test using ``tmp_path`` could
    catch it because ``tmp_path`` follows ``TMPDIR`` too.

    Comparing against the path BUILT from the passwd entry closes it: a
    redirected home produces a different path wherever it points, so the only
    way to satisfy this is to genuinely be the real home.
    """
    # The identity test itself lives in :mod:`local_operator.launchd`, because
    # the other three daemon installers now need exactly it and a guard whose
    # reasoning is this sharp should exist once. The reasoning above stays here:
    # it records the incident that put the guard in.
    return launchd.is_own_plist(plist_path(), LABEL)


def _shared_label_refusal(config_dir: Path) -> str | None:
    """Why the SHARED supervised unit must not serve ``config_dir``, or ``None``.

    ``launchd.shared_label_refusal`` plus this module's log line, wrapped in one
    place because the log is the half that gets forgotten: the caller receives
    an ``InstallOutcome`` reason nobody prints, so a skipped install is silent
    and the operator is left wondering why her supervisor never came back. That
    silence is how the 2026-10-08 incident ran for ~8 minutes (QA round 2: a
    desktop-managed backend with a scratch store under the real home repointed
    the operator's own ``com.local-operator.wakes`` plist and bootstrapped it
    into the real ``gui/<uid>`` domain).
    """
    refusal = launchd.shared_label_refusal(config_dir)
    if refusal is not None:
        logger.warning("wake supervisor: %s", refusal)
    return refusal


def render_plist(config_dir: Path) -> dict[str, object]:
    """The whole supervised-unit plan in one pure function.

    Every consumer (install, tests) reads this same rendering, so what the
    tests assert is what launchd is handed.
    """
    return {
        "Label": LABEL,
        # ``launchd_job`` rather than ``launchd_program``: ``Program`` carries
        # the branded interpreter image and ``ProgramArguments[0]`` this
        # supervisor's role label, so the four supervised daemons stop reading
        # as one indistinguishable row. macOS names this background item by the
        # basename of ``ProgramArguments[0]``, so a bare ``sys.executable`` is
        # what makes installing a supervised unit notify 'python3 is running in
        # the background'. The trade-off that shape accepts is recorded in
        # ``procname.launchd_job``; with no link to plant this is byte-for-byte
        # the plist this function wrote before. On a machine with the generation
        # layout ``Program`` is the stable shim instead (see
        # ``procname.supervised_image``) and the label is unchanged.
        **procname.launchd_job(
            "local_operator.wakes.supervisor",
            label=procname.branded_argv0(procname.LABEL_WAKES),
        ),
        "RunAtLoad": True,
        # SELF-RETIREMENT, and the reason this key is not optional: the
        # supervisor exits 0 when the index empties. Keying restarts on
        # unsuccessful exit only is what makes that exit STICK, so a machine
        # with no wakes left runs no supervisor at all. A plain KeepAlive:true
        # would restart it forever against an empty index.
        "KeepAlive": {"SuccessfulExit": False},
        # The bounded self-heal, and the one repair that needs no live caller.
        # See SELF_HEAL_INTERVAL_S for why this softens the self-retirement
        # invariant directly above, and for the measurement showing launchd
        # will not start a second instance while one is running.
        "StartInterval": SELF_HEAL_INTERVAL_S,
        # Without this key launchd applies its default CPU and I/O throttling,
        # and every session runtime this supervisor spawns inherits it. On a
        # busy machine a woken session then got about 1% CPU (18 s in 31
        # minutes) and could take over half an hour to boot and read its card.
        # An installed job picks this up through ``refresh_plist_if_stale``.
        "ProcessType": "Interactive",
        "StandardOutPath": str(log_path(config_dir)),
        "StandardErrorPath": str(log_path(config_dir)),
        # The config dir is part of the contract: the supervisor reads the
        # index under it, and a test or a second profile must be able to run
        # its own supervisor against its own store.
        "EnvironmentVariables": {"LOCAL_OPERATOR_CONFIG_DIR": str(config_dir)},
    }


def _domain() -> str:
    """``gui/<uid>`` — the launchd domain every caller feeds to ``launchctl``.

    The platform guard is INSIDE this function rather than at its call sites,
    each of which is behind ``if kind == supervisors.LAUNCHCTL``: ``os.getuid``
    does not exist off POSIX, so an unguarded call was an ``AttributeError``
    waiting for any arm that forgot the check, and a guard at the call site is
    invisible to a reader — and to the static scan that grades this branch —
    which cannot see that the arm is unreachable. Guarded here, the function is
    safe to call anywhere on its own merits.
    """
    if procstate.is_windows():
        raise RuntimeError("launchd domains exist only on macOS")
    return f"gui/{os.getuid()}"


def _launchctl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 — fixed argv, no shell
        ["launchctl", *args], capture_output=True, text=True, timeout=15
    )


@dataclass(frozen=True)
class SupervisorState:
    """What launchd actually has, as opposed to what the plist says.

    ``loaded`` is "launchd knows this label"; ``running`` is "a process is
    alive behind it". The two disagree exactly in the case this module exists
    to fix, and that is why they are separate fields rather than one boolean.
    ``pid`` is present only when running; ``detail`` carries the state word
    for the status surface.

    ``verifiable`` is a THIRD state, and it is not a technicality: launchd has
    no sandbox, so a probe run against an isolated store still addresses the
    real user's domain and answers about the real user's supervisor. Reporting
    that as this store's supervisor is the same class of lie this module
    exists to remove — it tells someone their wakes are supervised while the
    running process watches a different store entirely. When ``verifiable`` is
    False, ``loaded``/``running``/``pid`` say nothing about the store that was
    asked about, and a caller must not render them.
    """

    loaded: bool
    running: bool
    pid: int | None = None
    detail: str = ""
    verifiable: bool = True


#: ``state = <word>`` values that POSITIVELY mean "not running". Deliberately
#: an allowlist of stopped states rather than "anything that is not
#: 'running'": launchd's vocabulary is not ours to enumerate exhaustively, and
#: the cost of the two errors is asymmetric. Reading an unknown state as
#: stopped would kickstart a healthy supervisor (and, worse, do it on the
#: persist path, every persist, forever); reading it as running only means a
#: repair we would have liked does not happen, which is the status quo this
#: change improves on. So the parse FAILS SAFE: unparseable output is treated
#: as running.
_STOPPED_STATES = frozenset({"not running", "exited", "stopped", "waiting"})


def _parse_supervisor_state(stdout: str) -> tuple[bool, int | None, str]:
    """``(running, pid, detail)`` from one ``launchctl print`` body.

    Pure so the parse is testable against recorded launchctl output without a
    subprocess; see ``tests/unit/wakes/test_install.py``.
    """
    pid: int | None = None
    state = ""
    for raw in stdout.splitlines():
        line = raw.strip()
        # `pid = 47545` is the strongest signal launchd gives: it is printed
        # only while a process is alive behind the label.
        if line.startswith("pid =") and pid is None:
            value = line.partition("=")[2].strip()
            if value.isdigit():
                pid = int(value)
        elif line.startswith("state =") and not state:
            state = line.partition("=")[2].strip().lower()
    if pid is not None:
        return True, pid, state or "running"
    if state in _STOPPED_STATES:
        return False, None, state
    # No pid AND no state we recognise as stopped: fail safe (see
    # _STOPPED_STATES). `detail` still carries whatever was read so a status
    # reader is not told a confident lie.
    return True, None, state


def supervisor_state(config_dir: Path) -> SupervisorState:
    """Whether a supervisor process is actually alive FOR ``config_dir``.

    ``config_dir`` is REQUIRED rather than implied, because the label is
    global while the store is not. Both installer guards are applied here, at
    the probe itself, so no caller can accidentally report the operator's live
    supervisor as the supervisor of a sandboxed store. That exact wrong answer
    was produced during validation: an isolated run printed
    ``running (pid 47545)`` — the real LaunchAgent, watching the real store,
    while the store under test was in a tmpdir.

    ONE ``launchctl print``, parsed \u2014 not a print plus a second probe. This
    runs on the persist path (every wake write goes through
    :func:`ensure_supervisor_installed`), so a second subprocess here would be
    a cost paid by every scheduling operation on the machine.
    """
    kind = supervisors.supervisor()
    if kind is None:
        return SupervisorState(
            loaded=False, running=False, verifiable=False, detail=UNSUPPORTED_REASON
        )
    if kind == supervisors.SYSTEMCTL:
        return _systemd_supervisor_state(config_dir)
    if kind == supervisors.SCHTASKS:
        return _task_supervisor_state(config_dir)
    if not _launchd_is_addressable() or _shared_label_refusal(config_dir) is not None:
        # Same two guards the installer uses to decide whether it may ACT;
        # asking is subject to them for the same reason, because the answer
        # would be about someone else's store.
        return SupervisorState(
            loaded=False,
            running=False,
            verifiable=False,
            # Display text (the desktop Schedules page and `lop` status print it),
            # keyed in the deferred ``wire.wakes_supervisor`` namespace and
            # rendered now, in the active language. Nothing branches on the words.
            detail=render_resolved(wire_wakes_supervisor.shared_unit_mismatch()),
        )
    result = _launchctl("print", f"{_domain()}/{LABEL}")
    if result.returncode == launchd.JOB_ABSENT_EXIT:
        # Not loaded at all. This is the only honest "no" launchctl gives by
        # exit code; a loaded-but-dead job also returns 0 (module docstring).
        return SupervisorState(loaded=False, running=False, detail="not loaded")
    if result.returncode != 0:
        # Any other error says nothing about the job. Read as "not loaded", it made
        # the installer boot out a supervisor that may be running.
        why = (result.stderr or "").strip() or f"exit {result.returncode}"
        return SupervisorState(
            loaded=False,
            running=False,
            verifiable=False,
            detail=f"launchctl could not read the supervisor's state: {why}",
        )
    running, pid, detail = _parse_supervisor_state(result.stdout)
    return SupervisorState(loaded=True, running=running, pid=pid, detail=detail)


#: ActiveState words that POSITIVELY mean "not serving", for the same
#: asymmetric-cost reason as ``_STOPPED_STATES`` above, plus one MEASURED case:
#: ``activating`` with ``auto-restart`` is what systemd shows while it retries a
#: CRASHING unit (observed on a real systemd 255 crash loop), and a unit systemd
#: is still retrying is not a supervisor that can fire a wake. A `start` on such
#: a unit is a no-op — systemd merges the job into the pending one — so treating
#: it as stopped costs nothing and stops a crash loop reading as "running".
_SYSTEMD_STOPPED_STATES = frozenset({"inactive", "failed", "deactivating", "activating"})


def _parse_systemd_state(stdout: str) -> SupervisorState:
    """``SupervisorState`` from one ``systemctl --user show`` body.

    Pure so the parse is testable against recorded systemctl output without a
    subprocess. ``LoadState=not-found`` is the only honest "systemd has never
    heard of this unit"; everything else it prints describes a unit it knows,
    and a unit whose process exited 0 (the supervisor's self-retirement) is
    exactly the ``loaded but not running`` state the installer has to repair.
    """
    fields: dict[str, str] = {}
    for raw in stdout.splitlines():
        key, _, value = raw.partition("=")
        if key.strip():
            fields[key.strip()] = value.strip()
    active = fields.get("ActiveState", "").lower()
    sub = fields.get("SubState", "")
    main = fields.get("MainPID", "0")
    pid = int(main) if main.isdigit() and main != "0" else None
    detail = f"{active}/{sub}" if sub else active
    if fields.get("LoadState", "") == "not-found":
        return SupervisorState(loaded=False, running=False, detail="not loaded")
    if active in _SYSTEMD_STOPPED_STATES:
        return SupervisorState(loaded=True, running=False, detail=detail)
    if active == "active" and pid is not None:
        return SupervisorState(loaded=True, running=True, pid=pid, detail=detail)
    # Unknown vocabulary: fail safe (see _SYSTEMD_STOPPED_STATES).
    return SupervisorState(loaded=True, running=True, pid=pid, detail=detail or "unknown")


def _systemd_supervisor_state(config_dir: Path) -> SupervisorState:
    """The Linux probe: one ``systemctl --user show``.

    A user manager that cannot be reached at all (no D-Bus, a plain SSH login
    without lingering) is ``verifiable=False`` and NOT "not loaded" — the
    difference matters, because the status surface renders the first as "cannot
    be verified for this store" and the second as "nothing is installed", and
    only one of those is actionable by installing something.
    """
    if not supervisors.systemd_unit_is_addressable(SYSTEMD_UNIT) or _shared_label_refusal(
        config_dir
    ):
        return SupervisorState(
            loaded=False,
            running=False,
            verifiable=False,
            detail=(
                "this store is not the one the shared unit serves; the user manager "
                "cannot supervise it"
            ),
        )
    shown = supervisors.systemctl_user(
        "show", "--property=LoadState,ActiveState,SubState,MainPID", SYSTEMD_UNIT
    )
    if shown.returncode != 0:
        text = (shown.stderr or shown.stdout or "").strip()
        if supervisors.is_bus_failure(text):
            return SupervisorState(
                loaded=False,
                running=False,
                verifiable=False,
                detail=supervisors.translate_systemctl_error(text),
            )
        return SupervisorState(loaded=False, running=False, detail="not loaded")
    return _parse_systemd_state(shown.stdout)


def _task_supervisor_state(config_dir: Path) -> SupervisorState:
    """The Windows probe: one ``schtasks /Query``.

    ``running`` comes from Task Scheduler's own status word. No pid is available
    through ``schtasks``, so ``pid`` stays ``None`` — reporting a guess would be
    worse than reporting nothing, and the field is optional by design.
    """
    if not supervisors.task_scheduler_is_addressable(config_dir):
        return SupervisorState(
            loaded=False,
            running=False,
            verifiable=False,
            detail="this store is outside the real profile; Task Scheduler cannot supervise it",
        )
    # THE OWNERSHIP RULE REACHES THIS ARM TOO (review round 2, M1). One task
    # name per user, so a scratch store INSIDE the real profile — which
    # ``task_scheduler_is_addressable`` (containment) passes, exactly as
    # containment passed the launchd incident's store — must not replace the
    # task the operator's own store registered. The weakest link is stated
    # rather than hidden: ``USERPROFILE`` is what this asks about the home, and
    # a process that spoofs it can still answer for the real profile.
    #
    # The module's own wrapper (not ``launchd.shared_label_refusal``) so the arm
    # has ONE seam with the install side, which is the name the tests' allowed-
    # store fixture patches.
    refusal = _shared_label_refusal(config_dir)
    if refusal is not None:
        return SupervisorState(
            loaded=False,
            running=False,
            verifiable=False,
            detail=f"this store is not the one the shared task serves; {refusal}",
        )
    registered, running, detail = supervisors.task_state(TASK_NAME)
    if not registered:
        return SupervisorState(loaded=False, running=False, detail=detail or "not loaded")
    # ``running is True`` and not ``running``: a localized Windows cannot be
    # asked to spell "Running", so the parse answers ``None`` for a status word
    # it does not recognise, and calling that "not running" is the definite
    # falsehood ``supervisors.task_state`` exists to avoid. ``verifiable`` is
    # the field this module already carries for exactly that state, so the
    # CLI's "cannot be verified" line covers it.
    return SupervisorState(
        loaded=True,
        running=running is True,
        verifiable=running is not None,
        pid=None,
        detail=detail or "ready",
    )


@dataclass(frozen=True)
class InstallOutcome:
    """What the hook did. ``installed`` is "a supervisor is now in place"
    (freshly installed OR already present); ``reason`` explains a False."""

    installed: bool
    reason: str = ""


#: Retained so a caller pinned to the stub's vocabulary still resolves. The
#: hook no longer reports it — kept because it is part of the published
#: surface this module shipped with, and removing a name is a separate
#: decision from filling in the implementation behind it.
NOT_AVAILABLE_REASON = "supervisor not yet available"


def _uninstalled_marker(root: Path) -> Path:
    # An absent unit cannot distinguish a first install from deliberate removal.
    return root / ".wake-supervisor-uninstalled"


def _restore_held_marker(root: Path) -> Path:
    # Its mtime is when a wake save last found the restore unsafe.
    return root / ".wake-supervisor-restore-held"


def _supervisor_lock(root: Path) -> WakeWriteLock:
    # This is store-wide and separate from session wake-write locks: arming a
    # wake can reach the installer from the session persist path. Only entry
    # points take it; the underlying installer never reacquires it.
    return WakeWriteLock(root, name=".wake-supervisor.lock")


def ensure_supervisor_installed(config_dir: Path) -> InstallOutcome:
    """Install on demand after an explicit install or a new wake arm."""
    try:
        config_dir.mkdir(parents=True, exist_ok=True)
        with _supervisor_lock(config_dir):
            result = _ensure_supervisor_installed(config_dir)
            if result.installed:
                try:
                    _uninstalled_marker(config_dir).unlink(missing_ok=True)
                except OSError:
                    logger.warning(
                        "wake supervisor: could not clear uninstall marker", exc_info=True
                    )
            return result
    except (OSError, WakeLockBusy, WakeLockUnavailable) as exc:
        return InstallOutcome(installed=False, reason=f"install failed: {exc}")


def _ensure_supervisor_installed(config_dir: Path) -> InstallOutcome:
    """Make sure the wake supervisor is installed for ``config_dir``.

    Contract (binding on the real implementation, not just the stub):

    - **Idempotent.** Called after every persist; an already-installed
      supervisor is a cheap check, never a reinstall.
    - **Never raises.** The caller is the wake persist path; an installer
      failure is logged and reported through the outcome, never propagated.
      The persist has already succeeded and must stay succeeded.
    - **Best-effort.** A platform with no user-level supervisor at all (a
      Linux without systemd, see :mod:`local_operator.supervisors`) reports
      ``installed=False`` and the session carries on firing its own wakes
      in-process. That is the only platform where a wake can sit unfired, and
      the reason it is reported rather than passed over in silence.
    """
    kind = supervisors.supervisor()
    if kind is None:
        return InstallOutcome(installed=False, reason=UNSUPPORTED_REASON)
    if kind == supervisors.SYSTEMCTL:
        return _ensure_systemd_installed(config_dir)
    if kind == supervisors.SCHTASKS:
        return _ensure_task_installed(config_dir)
    try:
        wanted = render_plist(config_dir)
        path = plist_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        log_path(config_dir).parent.mkdir(parents=True, exist_ok=True)

        # Idempotent by CONTENT, not by existence. A plist from an older
        # release names a different interpreter or config dir, and treating
        # "a file is there" as "installed" would leave that stale unit running
        # forever — the wakes would fire against the wrong store.
        current = None
        if path.exists():
            try:
                current = plistlib.loads(path.read_bytes())
            except Exception:  # noqa: BLE001 — an unreadable plist is a stale one
                current = None
        if _lacks_only_process_type(current, wanted) and not _may_restore_process_type(
            path, config_dir
        ):
            # A PLIST THAT LACKS ONLY ``ProcessType`` IS NOT REPAIRED ON SIGHT.
            # This check runs on every persist of a session with schedules, and
            # sessions on older builds run the same check against a plist without
            # the key. If both sides rewrote on sight, every persist would undo
            # the other's and reload the supervisor. See
            # ``_may_restore_process_type`` for when this side does answer.
            current = wanted
        addressable = _launchd_is_addressable()
        if current == wanted and not addressable:
            # A redirected home: the plist is the only half we own here, and
            # it already matches. Probing launchd would address the REAL
            # domain from a sandbox (see `_launchd_is_addressable`).
            #
            # It must NOT claim "already installed" (round 1, Q1). Nothing
            # supervises this store — the first call in the same store says
            # "plist written; launchd not addressable from here" and
            # `wake status` says "cannot be verified for this store", so
            # answering in the old two-valued vocabulary made three surfaces
            # disagree about one store. `installed=False` for the same reason:
            # this PR's whole thesis is that "installed" stops meaning "a file
            # exists".
            return InstallOutcome(
                installed=False,
                reason=(
                    "plist already written; launchd not addressable from here; "
                    "it takes effect at your next login"
                ),
            )
        if current == wanted and addressable:
            state = supervisor_state(config_dir)
            if not state.verifiable:
                # The write+reload below would boot out whatever is running. The
                # next save asks again.
                return InstallOutcome(installed=False, reason=state.detail)
            if state.running:
                return InstallOutcome(installed=True, reason="already installed")
            if state.loaded:
                # THE REPAIR THAT CLOSES THE PERMANENT MISS. The plist is
                # right and launchd knows the label, but the process exited
                # (self-retirement on an empty index, or a crash KeepAlive
                # declined to restart). The old code read this as "already
                # installed" and left the armed wake with nothing to fire it.
                #
                # `kickstart -k` rather than bootout+bootstrap: it is the
                # narrower operation (restart this job) and does not briefly
                # unregister the label. The `-k` is what makes it a repair
                # rather than a no-op if the state read were ever wrong.
                #
                # Safe to run mid-engage, and that is load-bearing: a runtime
                # this supervisor spawned is DETACHED (`start_new_session=True`,
                # `session/runtime/launch.py`), so killing and restarting the
                # supervisor cannot kill a candidate mid-construction. The
                # restarted supervisor re-reads the index and finds the wake
                # still armed — at worst it re-engages and the lease
                # arbitration hands it the existing runtime.
                result = _launchctl("kickstart", "-k", f"{_domain()}/{LABEL}")
                if result.returncode != 0:
                    return InstallOutcome(
                        installed=False,
                        reason=(
                            "supervisor was loaded but not running and could not be "
                            f"restarted: {result.stderr.strip() or result.returncode}"
                        ),
                    )
                logger.info("wake supervisor was loaded but not running; restarted it")
                return InstallOutcome(installed=True, reason="restarted a stopped supervisor")
            # Loaded=False with a matching plist: launchd forgot the label (a
            # reboot with the agent removed, a hand `bootout`). Falls through
            # to the write+bootstrap below, which is the correct repair.

        refusal = _shared_label_refusal(config_dir)
        if refusal is not None:
            # ONE rule now, for both halves and both platforms: the shared unit
            # serves the DEFAULT store only. Containment under the real home was
            # the old rule and it let a scratch store INSIDE the home take the
            # operator's unit (2026-10-08). See `_shared_label_refusal`.
            return InstallOutcome(installed=False, reason=refusal)
        path.write_bytes(plistlib.dumps(wanted))
        if not addressable:
            # A redirected home (a test, a sandbox): the plist is written and
            # verifiable, but loading it would install a real unit into the
            # developer's own launchd session. See `_launchd_is_addressable`.
            return InstallOutcome(
                installed=False,
                reason=(
                    "plist written; launchd not addressable from here; "
                    "it takes effect at your next login"
                ),
            )
        # bootout first so a reinstall replaces a loaded stale unit; a missing
        # unit makes this a no-op, which is why `reload_job` ignores that
        # result. The rest of the pair — waiting for launchd to release the
        # label, retrying past the measured teardown race, and checking the job
        # is registered — is the whole reason this is not written inline. See
        # :mod:`local_operator.launchd`.
        _start_reload_guard(config_dir)
        reloaded = launchd.reload_job(label=LABEL, path=path, runner=_launchctl)
        if not reloaded.ok:
            return InstallOutcome(
                installed=False,
                reason=f"launchctl could not load the supervisor: {reloaded.detail}",
            )
        return InstallOutcome(installed=True, reason="installed")
    except Exception as exc:  # noqa: BLE001 — NEVER raises: the persist already won
        logger.debug("wake supervisor install failed", exc_info=True)
        return InstallOutcome(installed=False, reason=f"install failed: {exc}")


def _ensure_systemd_installed(config_dir: Path) -> InstallOutcome:
    """The Linux arm of :func:`ensure_supervisor_installed`.

    Same three properties as the launchd arm, in the same order, because they
    are the contract rather than a launchd detail: idempotent by CONTENT (a unit
    from an older build names a different interpreter or store), the file half
    runs under a redirected home while the manager is only addressed when the
    unit is the one the real home owns, and a loaded-but-dead unit is RESTARTED
    rather than counted as installed. The systemd arm adds one thing the plist
    has no analogue for: the ``.timer`` that re-runs the supervisor every
    ``SELF_HEAL_INTERVAL_S``, which is what makes a wake armed on an otherwise
    idle machine fire.
    """
    try:
        refusal = _shared_label_refusal(config_dir)
        if refusal is not None:
            # THE SAME RULE AS THE PLIST ARM, and before anything is written:
            # the shared unit serves the DEFAULT store only (2026-10-08). The
            # containment test this replaced refused a store outside the real
            # home but let a scratch store inside it take the operator's unit.
            return InstallOutcome(installed=False, reason=refusal)
        wanted = render_systemd(config_dir)
        unit = supervisors.systemd_unit_path(SYSTEMD_UNIT)
        timer = supervisors.systemd_unit_path(SYSTEMD_TIMER)
        unit.parent.mkdir(parents=True, exist_ok=True)
        log_path(config_dir).parent.mkdir(parents=True, exist_ok=True)
        # ``addressable`` is the HOME-IDENTITY test alone, exactly as the plist
        # arm's ``_launchd_is_addressable()`` is (see its docstring): "would a
        # supervisor call here address the REAL user manager?". It must NOT be
        # ANDed with the store test — the refusal a few lines down exists to
        # catch the case where the unit path IS the real one but the store is
        # not, and folding the store test in here makes that refusal
        # unreachable (``addressable and not _config_lives_in_real_home``
        # becomes unsatisfiable).
        #
        # The AND was a machine-damage defect, not a live one: with a real HOME
        # and a store outside it, ``addressable`` went False, control fell
        # through this refusal, and the installer overwrote the operator's real
        # ``~/.config/systemd/user/local-operator-wakes.service`` with one whose
        # ``Environment=`` pointed at a sandbox store — silently, since the
        # outcome still read "unit written; the user manager is not addressable
        # from here".
        #
        # The refusal that used to live here is now ``_shared_label_refusal``,
        # asked ONCE at the top of this function and before anything is written:
        # the shared unit serves the DEFAULT store only, which is a stricter rule
        # than "inside the real home" (2026-10-08). ``addressable`` keeps its
        # narrower job — whether the user manager may be ADDRESSED from here —
        # and stays un-ANDed with the store test for the reason above.
        addressable = supervisors.systemd_unit_is_addressable(SYSTEMD_UNIT)
        current = None
        if unit.exists():
            try:
                current = unit.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                current = None
        if current == wanted and not addressable:
            return InstallOutcome(
                installed=False,
                reason=(
                    "unit already written; the user manager is not addressable from here; "
                    "it takes effect at your next login"
                ),
            )
        if current == wanted and addressable:
            state = _systemd_supervisor_state(config_dir)
            if state.running:
                return InstallOutcome(installed=True, reason="already installed")
            if state.loaded:
                # The same repair the launchd arm makes with `kickstart -k`: the
                # unit is right and systemd knows it, but the process exited
                # (self-retirement on an empty index, or a crash). `start` on a
                # known unit is the narrow operation; the timer would repair this
                # within SELF_HEAL_INTERVAL_S anyway, but the wake is due now.
                started = supervisors.systemctl_user("start", SYSTEMD_UNIT)
                if started.returncode != 0:
                    return InstallOutcome(
                        installed=False,
                        reason=(
                            "supervisor was loaded but not running and could not be "
                            f"restarted: {supervisors.translate_systemctl_error(started.stderr)}"
                        ),
                    )
                logger.info("wake supervisor was loaded but not running; started it")
                return InstallOutcome(installed=True, reason="restarted a stopped supervisor")
        unit.write_text(wanted, encoding="utf-8")
        timer.write_text(render_systemd_timer(), encoding="utf-8")
        if not addressable:
            return InstallOutcome(
                installed=False,
                reason=(
                    "unit written; the user manager is not addressable from here; "
                    "it takes effect at your next login"
                ),
            )
        # Lingering BEFORE enable --now: without a user manager the enable fails
        # with the bus error, and enabling linger is what spawns one. Best-effort,
        # so a refusal does not fail the install.
        supervisors.enable_linger()
        supervisors.systemctl_user("daemon-reload")
        # THREE calls, each doing one thing, none of them a duplicate of another:
        #
        # 1. enable the service — the `RunAtLoad` half, so it starts at login.
        # 2. enable --now the TIMER — the `StartInterval` half: it re-runs the
        #    service once it is no longer active, which is the self-heal that
        #    needs no live caller. Enabling a timer does NOT enable the unit it
        #    activates, which is why both are enabled.
        # 3. start the service — because `enable --now <timer>` only schedules
        #    the first fire (in SELF_HEAL_INTERVAL_S), and the wake that
        #    triggered this install is due NOW. macOS gets this from
        #    `bootstrap` running the job immediately; without step 3 a wake armed
        #    on a freshly installed Linux would sit for a quarter of an hour.
        supervisors.systemctl_user("enable", SYSTEMD_UNIT)
        enabled = supervisors.systemctl_user("enable", "--now", SYSTEMD_TIMER)
        if enabled.returncode:
            return InstallOutcome(
                installed=False,
                reason=(
                    "systemctl could not load the supervisor: "
                    f"{supervisors.translate_systemctl_error(enabled.stderr)}"
                ),
            )
        started = supervisors.systemctl_user("start", SYSTEMD_UNIT)
        if started.returncode:
            return InstallOutcome(
                installed=False,
                reason=(
                    "the supervisor unit was registered but could not be started: "
                    f"{supervisors.translate_systemctl_error(started.stderr)}"
                ),
            )
        return InstallOutcome(installed=True, reason="installed")
    except Exception as exc:  # noqa: BLE001 — NEVER raises: the persist already won
        logger.debug("wake supervisor systemd install failed", exc_info=True)
        return InstallOutcome(installed=False, reason=f"install failed: {exc}")


def _ensure_task_installed(config_dir: Path) -> InstallOutcome:
    """The Windows arm: register the task, or restart a stopped one.

    Same contract as the other two arms, and one honest difference recorded here
    rather than in a footnote: Task Scheduler publishes no pid, so "restarted a
    stopped supervisor" is decided by the task's own status word plus the
    trigger, not by an observed process.
    """
    try:
        wanted = render_task_xml(config_dir)
        record = task_record_path(config_dir)
        if not supervisors.task_scheduler_is_addressable(config_dir):
            return InstallOutcome(
                installed=False,
                reason=(
                    "config dir is outside the real profile; "
                    "not registering a scheduled task for it"
                ),
            )
        # The same one-name-per-user rule the launchd and systemd arms apply
        # (review round 2, M1): without it a scratch store under the real
        # profile could re-register the operator's own task.
        refusal = _shared_label_refusal(config_dir)
        if refusal is not None:
            return InstallOutcome(installed=False, reason=refusal)
        current = None
        if record.exists():
            try:
                current = record.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                current = None
        if current == wanted:
            registered, running, detail = supervisors.task_state(TASK_NAME)
            # ``running is True``: see ``_task_supervisor_state``. An
            # unverifiable status deliberately takes the same path as a stopped
            # one — the ``/Run`` below is harmless on a task that is already
            # up (Task Scheduler answers with its own words and the install
            # reports what it got), whereas claiming "already installed" from a
            # status we could not read would leave a dead supervisor in place.
            if registered and running is True:
                return InstallOutcome(installed=True, reason="already installed")
            if registered:
                started = supervisors.start_task(
                    TASK_NAME,
                    identity=_task_identity(),
                    log_hint=str(log_path(config_dir)),
                )
                if not started.ok:
                    return InstallOutcome(
                        installed=False,
                        reason=(
                            "supervisor task was registered but not running and could not be "
                            f"started: {started.detail[:200]}"
                        ),
                    )
                logger.info("wake supervisor task was registered but not running; started it")
                return InstallOutcome(installed=True, reason="restarted a stopped supervisor")
            logger.debug("wake supervisor task is gone (%s); registering it again", detail)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(wanted, encoding="utf-8")
        ok, detail = supervisors.create_task(TASK_NAME, wanted)
        if not ok:
            return InstallOutcome(
                installed=False, reason=f"schtasks could not register the supervisor: {detail}"
            )
        started = supervisors.start_task(
            TASK_NAME,
            identity=_task_identity(),
            log_hint=str(log_path(config_dir)),
        )
        if not started.ok:
            return InstallOutcome(
                installed=False,
                reason=(
                    "the supervisor task was registered but could not be started: "
                    f"{started.detail[:200]}"
                ),
            )
        return InstallOutcome(installed=True, reason="installed")
    except Exception as exc:  # noqa: BLE001 — NEVER raises: the persist already won
        logger.debug("wake supervisor task install failed", exc_info=True)
        return InstallOutcome(installed=False, reason=f"install failed: {exc}")


def _has_recoverable_goals(root: Path) -> bool:
    from local_operator.wakes.goals import candidates
    from local_operator.wakes.store import read_index

    # Future-due obligations count: without a supervisor nothing will spot
    # them when the existing recovery fence elapses.
    return bool(candidates(root, read_index(root)))


def goal_recovery_needs_refresh() -> bool:
    """Read-only dispatch hint when the macOS updater discovers no services."""
    root = ambient_config_dir()
    try:
        return (
            not _uninstalled_marker(root).exists()
            and (root / "sessions").is_dir()
            and _has_recoverable_goals(root)
            and _shared_label_refusal(root) is None
        )
    except OSError:
        logger.debug("wake supervisor: could not scan legacy goals", exc_info=True)
        return False


def bootstrap_goal_recovery(root: Path) -> None:
    """Migrate cold obligations on first startup, even with no unit to refresh."""
    receipt = root / ".goal-recovery-bootstrap-v1"
    if receipt.exists() or _uninstalled_marker(root).exists():
        return
    if not (root / "sessions").is_dir() or not is_supported():
        return
    recoverable = _has_recoverable_goals(root)
    with _supervisor_lock(root):
        # The scan can overlap uninstall. Check authority again while holding
        # the same lock as removal, and keep it through the service mutation.
        if receipt.exists() or _uninstalled_marker(root).exists():
            return
        if recoverable and not _ensure_supervisor_installed(root).installed:
            return  # Retry a refused install; automatic recovery never rearms.
        receipt.touch()


def refresh_plist_if_stale() -> launchd.PlistRefresh:
    """Rewrite the supervisor's plist when an older build wrote it.

    ``ensure_supervisor_installed`` already repairs by CONTENT, on every wake
    persist, so this is the one daemon whose staleness was never permanent —
    but that repair is only reached by a session that WRITES a wake. A machine
    that stops scheduling keeps running whatever plist was there last, so the
    upgrade path repairs it here too, on the same terms.

    Never raises, and the same two guards in the same order as the installer:
    the plist must be the one the real passwd home produces, and the store it
    records must live under the real home.
    """
    name = "wakes supervisor"
    try:
        kind = supervisors.supervisor()
        if kind != supervisors.LAUNCHCTL:
            # NOT "the unit is re-read on every start": systemd caches a unit's
            # definition until `daemon-reload`, and it is this installer's own
            # `daemon-reload` at install time that refreshes it. What makes the
            # omission harmless here is narrower, and true: the systemd unit and
            # the Windows task both name `procname.supervised_image()` — the shim
            # that resolves the pointer at exec — so there is no stale
            # INTERPRETER PATH for a rewrite to fix. The systemd unit's other
            # content (its `Environment="PATH=…"` line, `supervisors.systemd_path`)
            # CAN go stale, and is migrated by `_ensure_systemd_installed`'s
            # content comparison on the next wake arm, not here. A refresh for
            # the other two platforms needs its own decision (the upgrade path
            # that calls this only walks LaunchAgents; audit A24 in
            # `update._linux_refresh_steps`), not a plist function stretched to
            # cover them.
            return launchd.PlistRefresh(name=name, kind="unsupported")
        path = plist_path()
        if not _launchd_is_addressable():
            return launchd.PlistRefresh(name=name, kind="not-addressable")
        # The store the plist already names, not this process's ambient one: a
        # repair brings a unit up to date in place instead of migrating it. The
        # ambient dir is only the fallback for a plist that records none.
        store = launchd.config_dir_from_plist(launchd.load(path)) or ambient_config_dir()
        if _shared_label_refusal(store) is not None:
            return launchd.PlistRefresh(name=name, kind="not-addressable")
        if not store.is_dir() and not path.exists():
            return launchd.PlistRefresh(name=name, kind="not-installed")
        with _supervisor_lock(store):
            return _refresh_plist_locked(name, path, store)
    except Exception as exc:  # noqa: BLE001 — a repair must never fail an upgrade
        return launchd.PlistRefresh(name=name, kind="failed", detail=str(exc))


def _lacks_only_process_type(current: dict[str, object] | None, wanted: dict[str, object]) -> bool:
    """Is ``ProcessType`` the ONE thing the installed plist is missing?"""
    if current is None or "ProcessType" in current:
        return False
    return {**current, "ProcessType": wanted["ProcessType"]} == wanted


def _may_restore_process_type(path: Path, store: Path) -> bool:
    """Put ``ProcessType`` back now, on a plist that lacks only that key?

    WHY NOT LEAVE IT TO THE UPDATE (measured 2026-12-22). The 16:18 update had the
    key; at 16:48:44 a session still on 0.130.6 saved a wake and rewrote the plist
    without it, and nothing would have restored it before the next update. Every
    session woken meanwhile runs in launchd's throttled class, at priority 20
    instead of 31, which neither the runtime nor its children can leave from the
    inside. On the same builds that day, preparing a model call took p50 0.45 s and
    p90 4.4 s in that class against 0.12 s and 0.81 s outside it.

    The file's own mtime is when it was last stripped, so no second record can
    disagree with it. An mtime in the future counts as fresh.

    A "NOT NOW" IS REMEMBERED, because deciding it can take a census of every
    process: 9 to 16 s on a busy Mac, on the saving session's event loop, on every
    save. The memory is a file, not a module global, because a woken session is a
    new process that saves its wake and exits. It only ever delays the restore, so
    a marker that cannot be written costs the next save a census and nothing else.
    """
    if not _launchd_is_addressable():
        return False
    now = time.time()
    if now - path.stat().st_mtime < PROCESS_TYPE_RESTORE_S:
        return False
    held = _restore_held_marker(store)
    try:
        if 0 <= now - held.stat().st_mtime < PROCESS_TYPE_RESTORE_S:
            return False
    except OSError:
        pass  # never held, or unreadable: ask
    if not _reload_would_end_sessions(path, store):
        return True
    try:
        held.touch()
    except OSError:
        logger.debug("could not record the held ProcessType restore", exc_info=True)
    return False


def _reload_would_end_sessions(path: Path, store: Path) -> bool:
    """Would the RUNNING supervisor sweep its woken sessions if reloaded now?

    The first update that adds ``ProcessType`` stops a supervisor from the
    PREVIOUS build, so only protections that build already has can apply:

    * On the generation layout it sees that ``current`` moved
      (``supervisor._stop_is_build_restart``) and spares them.
    * One already on ``current`` has no move to see, and it is not always this
      build: after a rollback, a session on the newer build saves a wake against
      the older supervisor. Before :data:`PLIST_RELOAD_AWARE` it reads every reload
      as a real stop, so an older or unreadable version is not reloaded at all, even
      when it owns nothing: a wake can start a session after the count.
    * From that release on it recognises the rewrite by the file's bytes having
      changed since it started
      (``supervisor._stop_is_plist_reload``). That holds only if it started from
      the STRIPPED file. When an older session wrote that file but its reload
      never took effect, the supervisor still dates from the file with the key:
      putting the key back restores the very bytes it compares with, and it reads
      the reload as a real stop.
    * A pip or pipx install has no generation to compare, so that supervisor
      would sweep. Before this key an update never reloaded it at all.

    In the last two cases the reload waits until the supervisor owns nothing, by
    the census the Linux restart uses; ``None`` (could not count) is not zero. Nor
    is a launchd that did not answer the same as no supervisor running.
    """
    from local_operator import procstate, update
    from local_operator.wakes.owned_runtimes import count_owned

    job = launchd.observe_job(label=LABEL, path=path, run=_launchctl)
    pid = job.pid
    if pid is None:
        return job.state is not launchd.JobState.ABSENT
    moved = update.generation_staleness_of_process(pid)
    if moved:
        return False
    if moved is False:
        running = update.generation_version(update.generation_of_process(pid))
        version = update.parse_version(running)
        if version is None or version < PLIST_RELOAD_AWARE:
            return True
        # The EXACT start, not the birth token's whole second: launchd can restart
        # the job in the same second as the strip, and rounding down would read that
        # supervisor as older than the file. Unknown, or a tie, proves nothing.
        sample = procstate.process_sample(pid)
        started_us = None if sample is None else sample.started_us
        if started_us is not None and started_us * 1000 > path.stat().st_mtime_ns:
            return False
    return count_owned(store) != 0


def _start_reload_guard(store: Path) -> None:
    """Start :func:`finish_reload` in a process of its own, before a ``bootout``.

    A reload has a gap in which no supervisor is loaded, and the process making it
    can die there or give up on a launchd that refuses. Nothing then brings the
    supervisor back until some session saves a wake, and ``StartInterval`` cannot,
    because the job is not registered. A process that is already running covers
    both. One that cannot start is logged and the reload goes ahead, as before.
    """
    from local_operator.interpreter import python_argv
    from local_operator.proc import spawn_detached

    argv = python_argv("-m", "local_operator.wakes.finish_reload", str(store))
    if not spawn_detached(argv, cwd=str(store)):
        logger.warning("wake supervisor: could not start the reload guard; reloading without it")


def finish_reload(store: Path) -> int:
    """Load the supervisor if the reload that started this left none loaded.

    Runs detached (:func:`_start_reload_guard`). It takes the lock the reload holds,
    so it waits for that process to finish or die, and it looks once after
    :data:`RELOAD_SETTLE_S`, which is all a reload that worked costs.

    ONLY EVER ``bootstrap``, never ``bootout``: that could stop a healthy supervisor
    whose plist has not changed, which ends the sessions it woke. A probe launchd did
    not answer proves nothing either way and is asked again. Retries stop after
    :data:`SELF_HEAL_INTERVAL_S`; the next wake save or login then loads it.
    """
    try:
        with _supervisor_lock(store):
            pass
    except (OSError, WakeLockBusy, WakeLockUnavailable):
        pass  # still held: the settle below and the lock in each attempt cover it
    time.sleep(RELOAD_SETTLE_S)
    deadline = time.monotonic() + SELF_HEAL_INTERVAL_S
    pause, longest = RELOAD_RETRY_S
    tried = False
    while True:
        why = ""
        try:
            with _supervisor_lock(store):
                path = plist_path()
                # Checked under the lock, as removal is: this must not undo one.
                if _uninstalled_marker(store).exists() or not path.exists():
                    return 0
                state = supervisor_state(store)
                if state.loaded:
                    if tried:
                        logger.warning("wake supervisor: loaded again")
                    return 0
                if not state.verifiable:
                    why = state.detail
                else:
                    if not tried:
                        logger.warning(
                            "wake supervisor: a reload was interrupted or refused and "
                            "left no supervisor loaded; loading it again"
                        )
                    tried = True
                    result = _launchctl("bootstrap", _domain(), str(path))
                    if result.returncode == 0:
                        pause = RELOAD_RETRY_S[0]  # confirmed by the next look
                    else:
                        why = result.stderr.strip() or str(result.returncode)
        except Exception as exc:  # noqa: BLE001 — every failure here is retried
            why = str(exc) or type(exc).__name__
        if time.monotonic() >= deadline:
            logger.error(
                "wake supervisor: could not confirm it is loaded (%s); if it is not, "
                "scheduled wakes will not fire for closed sessions until one is saved "
                "or `lop wake install` is run",
                why or "launchd accepted it but does not list it",
            )
            return 1
        time.sleep(pause)
        pause = min(pause * 2, longest)


def _refresh_plist_locked(name: str, path: Path, store: Path) -> launchd.PlistRefresh:
    # Rewriting and reloading can revive the job too, not just the cold
    # installer. Keep every mutation behind the same uninstall authority check.
    if _uninstalled_marker(store).exists():
        return launchd.PlistRefresh(name=name, kind="not-installed")
    rendered = render_plist(store)
    if _lacks_only_process_type(launchd.load(path), rendered) and _reload_would_end_sessions(
        path, store
    ):
        # A later update adds the key, once no woken session would pay for it.
        logger.info("wake supervisor: ProcessType deferred; woken sessions are running")
        outcome = launchd.PlistRefresh(name=name, kind="current")
    else:
        outcome = launchd.rewrite_if_stale(name=name, path=path, rendered=rendered)
    if outcome.kind == "current":
        # A CURRENT PLIST IS NOT A CURRENT BUILD: this unit names the stable
        # shim, so its content is byte-identical across generations while a
        # daemon started from an older one keeps serving it. See
        # :func:`launchd.restart_if_build_moved`.
        outcome = launchd.restart_if_build_moved(
            name=name,
            label=LABEL,
            path=path,
            recovery="lop wake install",
            run=_launchctl,
        )
    if outcome.kind in {"not-installed", "current"} and _has_recoverable_goals(store):
        if not supervisor_state(store).running:
            installed = _ensure_supervisor_installed(store)
            return launchd.PlistRefresh(
                name=name,
                kind="revived" if installed.installed else "failed",
                detail=installed.reason,
            )
    if outcome.kind != "repaired":
        return outcome
    # bootout + bootstrap through the shared helper, unlike the
    # `kickstart -k` a few lines up in ``ensure_supervisor_installed``: that
    # repair restarts a STOPPED job whose plist is already correct, while
    # this one has just CHANGED the plist, and launchd restarts a kickstarted
    # job from its in-memory definition — measured, it keeps running the old
    # argv. See :mod:`local_operator.launchd`.
    _start_reload_guard(store)
    reloaded = launchd.reload_job(label=LABEL, path=path, runner=_launchctl)
    if not reloaded.ok:
        # Names the recovery, because the job is DOWN at this point: see
        # `launchd.reload_failure`.
        return reloaded.as_refresh_failure(name=name, path=path, recovery="lop wake install")
    return outcome


def _is_loaded(config_dir: Path) -> bool:
    """Whether launchd currently has the unit supervising ``config_dir``.

    **Loaded is not running, and the install path must not confuse the two.**
    This answers only "does launchd know the label", which a job that exited
    0 still satisfies \u2014 the blind spot that let an armed wake sit with no
    live supervisor. :func:`supervisor_state` is what the installer and the
    status surface use; this is kept because it is part of the published
    surface of this module and it remains the correct answer to its own,
    narrower question.
    """
    return supervisor_state(config_dir).loaded


def uninstall() -> InstallOutcome:
    """Remove the supervisor. Used by ``lop wake status --uninstall`` and tests.

    THE REMOVAL PATH OBEYS THE OWNERSHIP RULE TOO (review round 2, M4). The
    one-label guard covered installing but not removing, and it is the same
    blast radius: run from a store that is not the shared unit's — a QA
    scratch root, a deliberate alternate store — ``bootout`` reaches the
    operator's REAL ``gui/<uid>`` domain and the plist is unlinked, so the
    supervisor her own store installed is gone. Refusing here means only the
    store the label actually serves can take it down.
    """
    kind = supervisors.supervisor()
    if kind is None:
        return InstallOutcome(installed=False, reason=UNSUPPORTED_REASON)
    root = ambient_config_dir()
    refusal = _shared_label_refusal(root)
    if refusal is not None:
        return InstallOutcome(installed=False, reason=refusal)
    try:
        root.mkdir(parents=True, exist_ok=True)
        with _supervisor_lock(root):
            return _uninstall_locked(root, kind)
    except (OSError, WakeLockBusy, WakeLockUnavailable) as exc:
        return InstallOutcome(installed=False, reason=f"could not uninstall: {exc}")


def _uninstall_locked(root: Path, kind: str) -> InstallOutcome:
    # Persist the operator's decision before removing the unit: startup and
    # upgrade must not interpret a (possibly interrupted) uninstall as vacancy.
    try:
        _uninstalled_marker(root).touch()
    except OSError as exc:
        return InstallOutcome(installed=False, reason=f"could not record uninstall: {exc}")
    if kind == supervisors.SYSTEMCTL:
        # With KillMode=process, `disable --now` signals only the supervisor.
        # Its finally sweep normally forwards SIGTERM, but an unresponsive or
        # already-dead supervisor cannot. Sweep the same ownership record here
        # so removal never leaves a wake-owned runtime behind. The shared-label
        # guard above has already established that this is the store the unit
        # serves; a scratch/rig root is refused before reaching this code.
        from local_operator.wakes.owned_runtimes import sweep

        # SAME ownership record as the supervisor's own stop: the marker its
        # spawns carry in their environment. `any_owner` is right here because
        # the supervisor being removed may be dead and unable to name its own
        # token; the sweep is still scoped to THIS store, so no other install's
        # runtimes can be reached, and every candidate is re-identified by exact
        # pid, argv, root and session at signal time.
        swept = sweep(root, any_owner=True, why="uninstall")
        logger.info("wake supervisor: uninstall signalled %d owned runtime(s)", len(swept))
        unit = supervisors.systemd_unit_path(SYSTEMD_UNIT)
        timer = supervisors.systemd_unit_path(SYSTEMD_TIMER)
        if supervisors.systemd_unit_is_addressable(SYSTEMD_UNIT):
            # The timer first: disabling the service alone leaves a timer that
            # starts it again, which is the opposite of an uninstall.
            supervisors.systemctl_user("disable", "--now", SYSTEMD_TIMER)
            supervisors.systemctl_user("disable", "--now", SYSTEMD_UNIT)
        try:
            unit.unlink(missing_ok=True)
            timer.unlink(missing_ok=True)
        except OSError as exc:
            return InstallOutcome(installed=False, reason=f"could not remove the unit: {exc}")
        return InstallOutcome(installed=False, reason="uninstalled")
    if kind == supervisors.SCHTASKS:
        # ``/End`` before ``/Delete``: the delete deregisters the task but does
        # NOT interrupt the program it runs (Microsoft's own wording for the
        # verb), so without this a wake uninstall left a supervisor still firing
        # wakes from a store the caller believes it removed. The other two
        # platforms stop the job as part of the uninstall — ``bootout`` on
        # macOS, ``disable --now`` on Linux — and this is the Windows spelling.
        stopped = supervisors.stop_task(
            TASK_NAME,
            identity=_task_identity(),
            log_hint=str(log_path(root)),
            ignore_end_failure=True,
        )
        if not stopped.ok:
            return InstallOutcome(
                installed=False, reason=f"could not stop the task: {stopped.detail}"
            )
        ok, detail = supervisors.delete_task(TASK_NAME)
        if not ok:
            return InstallOutcome(installed=False, reason=f"could not remove the task: {detail}")
        task_record_path(root).unlink(missing_ok=True)
        return InstallOutcome(installed=False, reason="uninstalled")
    path = plist_path()
    if _launchd_is_addressable():
        _launchctl("bootout", _domain(), str(path))
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        return InstallOutcome(installed=False, reason=f"could not remove the plist: {exc}")
    return InstallOutcome(installed=False, reason="uninstalled")
