"""A machine-wide lease that limits how many heavy builds or tests run at once per host.

WHY THIS EXISTS
---------------
On 2026-11-16 at 02:06Z, lop-remote-node-2 (15.7 GB RAM) hit a global OOM:
several sessions ran parallel esbuild, node-22 and chrome builds at once, and the
kernel killed seven processes, among them a node-22 at 1.47 GB RSS. The fleet
rule "one heavy job at a time, memory-capped" existed only as guidance, and
agents running in parallel sessions do not coordinate on guidance.

The per-command memory guard (:mod:`local_operator.memory_guard`) could not
prevent it: it sizes and polices ONE command's process group, so every build
stayed under its own ceiling while their SUM exhausted the machine. What was
missing is a node-wide concurrency limit, and this module is that limit.

HOW IT WORKS
------------
A cross-process counting semaphore made of N slot files,
``<config_dir>/run/heavy-jobs/slot-<i>.lock``. Taking a slot is a non-blocking
``flock(LOCK_EX)`` on one of them; the lock is held by an open file descriptor
in the harness process for the life of the command, and the spawned command
inherits a duplicate of that descriptor (``Lease.fileno`` via ``pass_fds``).
Constraints this relies on:

* ``flock`` locks belong to the OPEN FILE DESCRIPTION, not the process, so two
  sessions inside one harness process (subagents share the pid) still exclude
  each other: each ``open`` makes its own description.
* The kernel drops the lock when the LAST descriptor for that description
  closes, including when the holder dies by SIGKILL or OOM. Because the
  command holds a duplicate, a harness killed mid-build does NOT free the slot
  while its (detached, ``start_new_session``) build keeps running and keeping
  its memory: the slot frees when the build exits too (PR #4104 QA Q1, where
  the next queued build started beside the orphan). The lock, not the JSON
  record, is the truth.
* On a NORMAL end the harness unlocks explicitly (``LOCK_UN`` on its own
  descriptor, which releases the lock for every duplicate) as soon as the
  command's shell exits, so a daemon the build left behind holding an
  inherited copy (an nx/turbo daemon) cannot pin the slot. The only residual:
  such a daemon outliving a harness that died outright keeps the slot until it
  exits; ``fuser <config_dir>/run/heavy-jobs/slot-N.lock`` finds it.
  A call the bash tool STOPPED (timeout, abort) with no scope to kill is the
  exception: a nested ``heavy run`` payload may still be running there, so
  the harness first waits, bounded, until no other process holds the lock
  (:meth:`Lease.wait_unshared`).
* A command that self-backgrounds (``(build &)``, ``nohup build &``) keeps
  the slot only until its shell exits, because of that same ``LOCK_UN``. The
  sessions guide forbids escaping the queue that way; the lease does not try
  to chase a process that deliberately left its process group.
* ``flock`` exists on Linux and macOS. On Windows ``fcntl`` is absent and the
  lease is DISABLED (:func:`supported` is False): there is no fleet of
  Windows build nodes to protect, and a half-working lease would be worse than
  none.
* ``flock`` is not reliable on network filesystems; the config dir is local on
  every supported install.

Each holder writes ``slot-<i>.json`` beside its lock (session id, harness pid,
command pgid, command preview, start time, and for a subagent its top-level
owning session and task label, :func:`session_owner`) so a waiter can say WHO
it is queued behind. The record is advisory: a record whose ``pid`` is dead is
stale and ignored, because only the flock can prove a slot is held.

RE-ENTRANT FOR DESCENDANTS
--------------------------
A leased command's children are inside its lease. The holder exports
``LOCAL_OPERATOR_HEAVY_LEASE=<slot>:<fd>`` (:data:`HEAVY_LEASE_INHERITED_ENV`)
beside the descriptor it passes down, and :func:`acquire` (so the bash tool,
including a nested lop runtime's, and ``lop services heavy run``) and
``heavy wait`` first check it with :func:`inherited_lease`. Verified means the
fd is open on this very ``slot-<i>.lock``, the slot's live record names a pid
other than the checking process, and a non-blocking ``flock`` on the fd
succeeds. A separately opened description is refused by the holder's lock, so
only the holder's own description passes; and since the holder itself also
passes that probe on its own fd, the pid check rules the holder out, leaving
its descendants. Then the command runs under that slot without taking another,
and a ``nested`` audit line is written. Anything less (a closed fd, a different
file, a lock not held, this process's own lease, a bare or forged variable) is
ignored and the command queues as before. A nested run SHARES its ancestor's
slot and never gets one of its own: it is inside the ancestor's lease exactly
as a backgrounded child is, so if it outlives the ancestor it runs on with no
slot (the same residual as the self-backgrounding bullet above). Why:
on 2026-11-20 a bash-tool lease on a ``go test -race`` line held the only slot
while a ``lop services heavy run`` inside that same line queued behind it for
its whole 3300 s timeout, and every other heavy command was refused at 900 s.

THE LINE, AND THE SMALL-JOB LANE (2026-12-22)
--------------------------------------------
Measured over 28 h on a 36 GB host with one slot: 396 refusals after 900 s
against 335 runs, and a waiter that ran had waited 426 s at the median, while
70% of the hold time was ``heavy run``, mostly whole scripts. Two causes were
the queue's own: waiters raced a 0.25 s flock poll, so arrival order meant
nothing, and a 20 s ``go test`` of one package needed the very slot a 40 minute
script was holding.

* THE LINE. Each waiter holds an ``flock`` on its own file in ``queue/``
  (:class:`Ticket`), named by arrival time. Only the first live ticket tries for
  a full slot. The lock is the liveness proof, as it is for the slots: a waiter
  killed by any means loses it and the next poll removes the file, and one that
  is alive but stopped (SIGSTOP) is passed over once its heartbeat is old.
* THE LANE. A SMALL job may also run in ``slot-4..6``, beside whatever holds the
  full slots. Small means the bash tool ENFORCES a cap of at most
  :data:`SMALL_JOB_MB` on it: the caller declared one (``memory_mb``), or the
  classifier proved the run narrow (:data:`_NARROW_REASONS`), in which case the
  lane imposes it. A wrong "narrow" verdict therefore costs that one command its
  run. The cap covers the group AND the descendants that left it, for as long as
  their parent link holds; a child re-parented to pid 1 is no longer counted, so
  a line that visibly detaches or starts a browser is never small
  (:data:`_DETACHES`). An auto-sized ceiling is never small, however
  little a starved host grants, so exhaustion cannot turn a build into one.
* WHAT ADMITS A SMALL JOB is one inequality, :func:`_fits`: memory available NOW
  covers its cap plus all the growth every live holder is still allowed (cap
  minus measured RSS). An unmeasurable host, a holder whose cap is unknown (an
  older lop's record) or a held lock with no record all answer "no", and the job
  waits in line for a full slot exactly as before.
* WHAT CHANGED IN THE INVARIANT. "One heavy job at a time" is now "one LARGE job
  at a time, plus small ones whose caps fit in memory measured available".
  Large jobs still exclude each other through the same slot files, and one never
  starts beside a small job unless its own cap fits too. The price is the
  reserve ``memory_guard`` leaves a single command (up to 1 GB): the lane may
  spend it. What is declared but not enforced (``heavy run`` on macOS has no
  scope) is counted at its declared budget; it could always exceed that.
* MIXED VERSIONS. An older lop tries only ``slot-0..3``, so it can neither take
  nor be blocked by a lane slot, ignores ``queue/``, and lists lane holders in
  its status because they are ordinary ``slot-N.json`` records. It does not
  stand in line, so until every session is updated it can still overtake.
* FIRST. A production fix may go ahead of everyone waiting (:func:`put_first`),
  never of a running job. "First" is part of the ticket's NAME, so the build that
  introduced tickets already sorts it first.

USING AND DISABLING IT
----------------------
The ``bash`` tool classifies each command with :func:`is_heavy` and, for a
heavy one, acquires a slot before spawning (see ``execute_bash``). A
non-heavy command never touches the lease. The kill switch is the config key
``bash.heavy_jobs.enabled`` (LIVE, read per heavy command; default on). Two
node tuning knobs are environment overrides: ``LOCAL_OPERATOR_HEAVY_JOB_SLOTS``
(0 = auto, see :func:`auto_slot_count`) and ``LOCAL_OPERATOR_HEAVY_JOB_WAIT_S``
(how long a heavy command queues before it is refused, default 900, or
:data:`BACKGROUND_WAIT_SECONDS_DEFAULT` for one queued as a background job;
separate from and never capped by the command's own ``timeout``).
``lop services status`` prints the current holders.
"""

from __future__ import annotations

import configparser
import json
import math
import os
import re
import shlex
import stat
import time
import tomllib
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)

from local_operator import heavy_audit
from local_operator.atomic_files import atomic_write_text

try:  # POSIX only; Windows has no flock and runs without the lease.
    import fcntl
except ImportError:  # pragma: no cover - exercised on Windows hosts
    fcntl = None  # type: ignore[assignment]

#: Where the one config key lives under ``values``; spelled once and pinned to
#: the ``settings_io`` row by a test, like ``memory_guard.BASH_MEMORY_*_PATH``.
HEAVY_JOBS_ENABLED_PATH: tuple[str, ...] = ("bash", "heavy_jobs", "enabled")

#: On by default: the failure it prevents (a node-wide OOM killing other
#: sessions' work) is far worse than the one it risks (a build waits its turn).
HEAVY_JOBS_ENABLED_DEFAULT = True

#: The slot count and the queue wait are ENVIRONMENT overrides, not config keys,
#: following ``memory_guard.ADMISSION_FLOOR_ENV``. Why: every config key must be a
#: localized ``/settings`` row (AGENTS.md "Adding a configuration key"), and these
#: two are node-operator tuning knobs nobody needs to discover in a settings
#: screen — the on/off switch is the one the operator does. Constraint: the
#: environment is the HARNESS process's, read per heavy command; set it where
#: lop is launched (shell profile, systemd unit) so every session on the node
#: agrees, because two processes that disagree on the slot count share only the
#: slots both of them count.
HEAVY_JOBS_SLOTS_ENV = "LOCAL_OPERATOR_HEAVY_JOB_SLOTS"
HEAVY_JOBS_WAIT_SECONDS_ENV = "LOCAL_OPERATOR_HEAVY_JOB_WAIT_S"

#: Names the slot a leased command runs under, as ``"<slot>:<fd>"``, exported to
#: the command's environment beside the inherited lock descriptor itself (the
#: bash tool and ``lop services heavy run`` both pass that fd down).
#:
#: WHY (the 2026-11-20 deadlock): the bash tool leased a whole line because it
#: contained ``go test -race`` and handed the lock fd to it; a ``lop services
#: heavy run --timeout 3300`` INSIDE that same line then queued for the slot its
#: own ancestor held, and waited out its whole timeout while every other heavy
#: command on the machine was refused at 900 s. The holder was alive, so no
#: liveness or pid-reuse check could see anything wrong: the lease simply was not
#: re-entrant. A descendant of a holder is already inside the lease, so it runs
#: under that slot instead of queueing for a second one.
#:
#: The variable alone is NEVER authority (any process can set it, and a stale one
#: is inherited by every grandchild): :func:`inherited_lease` trusts it only once
#: the named descriptor is proved to be the holder's own open lock.
HEAVY_LEASE_INHERITED_ENV = "LOCAL_OPERATOR_HEAVY_LEASE"
_INHERITED_MARKER = re.compile(r"(\d{1,6}):(\d{1,9})")
#: ``0`` (or unset) means "size from the host" (:func:`auto_slot_count`).
HEAVY_JOBS_SLOTS_DEFAULT = 0
#: Fifteen minutes: long enough to outlast a typical 5-10 minute build ahead in
#: the queue (PR #4104 QA K2 measured that a 120 s queue refused exactly that),
#: short enough that a wedged holder surfaces as a refusal, not a silent hang.
#: Deliberately NOT capped by the bash call's ``timeout``: that bounds the
#: command's own run, which starts at spawn, after the queue.
HEAVY_JOBS_WAIT_SECONDS_DEFAULT = 900
#: The same bound for a command queued as a BACKGROUND job, where nobody is
#: blocked by the wait and giving up only throws away its place in line. An hour,
#: not unbounded: the recorded demand exceeds what one slot serves, and a test
#: that finally starts hours later answers a question no one is asking any more.
#: An explicit ``LOCAL_OPERATOR_HEAVY_JOB_WAIT_S`` governs both.
BACKGROUND_WAIT_SECONDS_DEFAULT = 3600
#: Accepted ranges for the env overrides; a value outside (or non-finite, or
#: unparseable) falls back to the default rather than stopping a command.
_WAIT_SECONDS_RANGE = (1.0, 4 * 3600.0)

#: A caller asking for this much memory (``memory_mb``) is declaring a heavy
#: job whatever the command looks like.
HEAVY_MEMORY_MB_THRESHOLD = 1024

#: The largest enforced cap that still counts as a SMALL job (the lane, module
#: docstring). Deliberately the threshold above: the size at which a declaration
#: alone starts to make a command heavy is the size up to which it is small.
SMALL_JOB_MB = HEAVY_MEMORY_MB_THRESHOLD

#: Hosts at or below this much RAM get exactly one slot. node2's 15.7 GB OOM'd
#: with three builds in parallel; one is the only count proven safe there.
_SINGLE_SLOT_MAX_TOTAL_MB = 16 * 1024
#: Above that, one slot per this much AVAILABLE memory: a node-22 build peaked
#: at ~1.5 GB RSS and chrome/esbuild siblings several more, so 8 GB per slot
#: leaves headroom for everything else on the box.
_MB_PER_SLOT = 8 * 1024
_MAX_SLOTS = 4
#: The lane's slot files start above every index an older lop can try, which is
#: what makes a shared directory safe (module docstring, "MIXED VERSIONS").
_LANE_BASE = _MAX_SLOTS
#: Memory decides how many small jobs really run (:func:`_fits`); this bounds
#: what memory does not measure, CPU and disk on a host that is already busy.
_LANE_SLOTS = 3

#: How often a waiter retries; flock(LOCK_NB) is a syscall, so this is cheap.
_POLL_SECONDS = 0.25
#: The retry of a waiter that cannot be served yet: one behind others in line, or
#: one whose cap did not fit. The second costs a memory probe (``vm_stat``, at
#: worst a ``ps`` per holder), so it must not run four times a second.
_IDLE_POLL_SECONDS = 1.0
#: A live ticket not refreshed for this long belongs to a stopped process
#: (SIGSTOP, a wedged loop); it keeps its place but stops blocking the line. Well
#: above any stall seen at load 300+, and only liveness hangs on it.
_TICKET_STALE_SECONDS = 60.0
_TICKET_TOUCH_SECONDS = 5.0
#: How many jobs may wait as first at once, and how many may start in a row while
#: an ordinary job waits. Without the second bound a run of "urgent" jobs would
#: keep everyone else out until their wait limit ended.
FIRST_MAX = 2
#: How long :func:`put_first` tries for its lock, which is held for a file rename.
_FIRST_LOCK_SECONDS = 5.0
#: Characters of a reason kept: it is printed on one-line status rows.
_FIRST_REASON_CHARS = 200
#: After this long without the admission lock the waiter at the head falls back
#: to the slot files alone: a stopped process holding it must not stop the host.
_ADMISSION_STUCK_SECONDS = 30.0
#: A hold past this is named as long wherever holders are shown. The recorded p90
#: is 731 s, and it is scripts, not builds, that live above it.
LONG_HOLD_SECONDS = 600.0
#: Former raw-preview length of the holder record's ``command``. The record now
#: stores :func:`heavy_audit.command_label` (argv[0] plus a filtered subcommand)
#: instead, so no argv text reaches ``slot-N.json``, the status rows or the
#: waiter messages (PR #4264 Q3); kept as an outer bound on the stored label.
PREVIEW_CHARS = 80


@dataclass(frozen=True)
class HeavyClass:
    """Why a command counts as heavy, as a short human-readable label."""

    reason: str
    #: The line also starts a watcher/server (``pnpm build && pnpm dev``): it
    #: is still heavy, so it keeps the memory cap, but it takes NO slot, since
    #: the lease would last as long as the server (PR #4104 R2-1). The caller
    #: prints a note telling the agent to run the build on its own so it queues.
    long_lived: bool = False
    #: The line also POLLS the lease (``lop services status`` inside a loop):
    #: leased, it would hold the slot it waits for and wait on itself until
    #: killed (2026-11-22: ~21 min, two other sessions timed out behind it). The
    #: bash tool refuses such a line before taking a slot; see :func:`polls_lease`.
    polls_lease: bool = False
    #: The classifier proved the run narrow, so it may use the small-job lane
    #: under an imposed :data:`SMALL_JOB_MB` cap. See :data:`_NARROW_REASONS`.
    narrow: bool = False
    #: The line starts another lease taker (:data:`_NESTS_LEASE`). Its payload
    #: runs in its own process group, outside this call's cap, so the line is
    #: never small whatever it declares.
    nests_lease: bool = False
    #: The line detaches a process or starts a browser (:data:`_DETACHES`), so a
    #: child may end up where the cap cannot follow it: never small.
    detaches: bool = field(default=False, compare=False)

    def small_mb(self, declared_mb: float | None, ceiling_mb: int | None) -> int | None:
        """The enforced cap this job may use the lane under, or None if not small.

        ``ceiling_mb`` is the resolved ceiling, None when the memory guard is
        off: with nothing enforcing a cap there is no small job. A small AUTO
        ceiling does not count (module docstring).
        """
        if self.long_lived or self.nests_lease or self.detaches:
            return None
        if not ceiling_mb or ceiling_mb <= 0:
            return None
        if declared_mb is not None and 0 < declared_mb <= SMALL_JOB_MB:
            return min(int(ceiling_mb), SMALL_JOB_MB)
        if self.narrow and declared_mb is None:
            return min(int(ceiling_mb), SMALL_JOB_MB)
        return None

    def label(self, command: str) -> str:
        """The holder label: the segment that made the line heavy, else argv[0].

        :func:`heavy_audit.command_label` names a line by its FIRST command, so
        on 2026-11-20 ``cd … && rm -rf probe && … go test -race …`` held the
        machine's slot as ``rm`` and the operator could not tell what was
        running. ``reason`` is the classifier's own short name for the heavy
        segment (``go test``, ``pnpm build``); it still goes through
        ``command_label``'s privacy filter, and a reason that is not a command
        (``memory_mb=2048``) falls back to the line's label. The line's label
        also wins when it merely REFINES the reason's: the classifier normalises
        ``make test-all`` to the reason ``make test``, and the line's own
        ``make test-all`` (both already privacy-filtered) says more (PR #4351
        N1). A different first command (``make lint && make test-all``) keeps
        the reason's label.
        """
        named = heavy_audit.command_label(self.reason)
        line = heavy_audit.command_label(command)
        if named == "?" or line.startswith(named):
            return line
        return named


@dataclass(frozen=True)
class Holder:
    """One live slot holder, as read from its JSON record."""

    slot: int
    pid: int
    session_id: str
    command: str
    started_at: float
    pgid: int | None = None
    #: False when the harness pid is dead and only the command's group keeps
    #: the record live (a harness SIGKILLed mid-build): the pid alone would
    #: point an operator at a process that no longer exists (PR #4104 QA note).
    harness_alive: bool = True
    #: The TOP-LEVEL session that (through one or more delegations) owns
    #: ``session_id``; ``""`` when ``session_id`` is itself top-level or
    #: unknown. See :func:`session_owner`.
    owner_session_id: str = ""
    #: The subagent's task label as its delegator wrote it, when known.
    agent_label: str = ""
    #: The memory the holder may use (its cap, or ``heavy run``'s declared
    #: budget); None when unknown, as in every record an older lop wrote.
    memory_mb: int | None = None
    #: Why this job went first in line (:func:`put_first`); ``""`` if it did not.
    first: str = ""

    def who(self) -> str:
        """``<session>/<pid>`` when the session is known, else ``pid N``.

        Adds ``(subagent "<label>" of session <owner>)`` when a subagent holds
        the slot: subagents share their parent's harness pid, so the bare id
        and pid named nobody an operator could find (subagent b588aa6a379c
        held the only slot 25 min on 2026-12-10 and its owner was unknown).
        Adds ``(harness gone; command pgid N still running)`` when the
        orphaned command group, not the named harness, holds the slot.
        """
        who = f"{self.session_id}/{self.pid}" if self.session_id else f"pid {self.pid}"
        if self.owner_session_id:
            from local_operator.i18n.keys import cli_heavy_runner as copy
            from local_operator.i18n.text import tr

            line = (
                copy.holder_subagent_labelled(
                    who=who, label=self.agent_label, owner=self.owner_session_id
                )
                if self.agent_label
                else copy.holder_subagent(who=who, owner=self.owner_session_id)
            )
            who = tr("cli.heavy_runner")(line)
        if not self.harness_alive and self.pgid is not None:
            who += f" (harness gone; command pgid {self.pgid} still running)"
        return who


def supported() -> bool:
    """Whether this platform can host the lease at all (POSIX flock)."""
    return fcntl is not None


# -- classification ---------------------------------------------------------

#: Splits a command line into simple commands. ``&`` is included so that
#: ``build & other`` is two segments. Redirections (``2>&1``, ``&>f``) are
#: removed before this split, so their ``&`` never splits a command: see
#: :func:`_drop_redirections`.
_SEPARATORS = {"&&", "||", ";", "|", "&", "\n", "(", ")", ";;", "|&"}
_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
#: Shell reserved words that open a command in a loop or branch body
#: (``do pytest x``, ``then pytest x``, ``if pytest x``); the command is what
#: follows. ``time`` is not here: it is a wrapper in :data:`_PREFIX_WRAPPERS`.
_RESERVED_WORDS = frozenset({"do", "then", "else", "elif", "if", "while", "until", "!", "{"})

#: Wrappers that run "the rest of the line" as the real command: name ->
#: (positional arguments eaten before the wrapped command, options that take a
#: separate value). Per wrapper because one letter means different things:
#: ``nice -n 10`` takes a value, while ``taskset -c 0-3`` is a flag followed by
#: the positional cpu list.
_PREFIX_WRAPPERS: dict[str, tuple[int, frozenset[str]]] = {
    "timeout": (1, frozenset({"-s", "--signal", "-k", "--kill-after"})),
    "nice": (0, frozenset({"-n", "--adjustment"})),
    "nohup": (0, frozenset()),
    "setsid": (0, frozenset()),
    "time": (0, frozenset({"-f", "--format", "-o", "--output"})),
    "command": (0, frozenset()),
    "exec": (0, frozenset({"-a"})),
    "env": (0, frozenset({"-u", "--unset", "-C", "--chdir"})),
    "stdbuf": (0, frozenset({"-i", "-o", "-e"})),
    "ionice": (0, frozenset({"-c", "--class", "-n", "--classdata"})),
    "caffeinate": (0, frozenset({"-t", "-w"})),
    # `arch -arm64 pod install`: the Apple Silicon spelling of CocoaPods.
    "arch": (0, frozenset()),
    "taskset": (1, frozenset()),
    "chrt": (1, frozenset()),
    "prlimit": (0, frozenset({"-p", "--pid", "-o", "--output"})),
    "xvfb-run": (
        0,
        frozenset({"-n", "--server-num", "-s", "--server-args", "-e", "--error-file"})
        | frozenset({"-f", "--auth-file", "-p", "--xauth-protocol", "-w", "--wait"}),
    ),
    "corepack": (0, frozenset()),
    "npx": (0, frozenset({"-p", "--package"})),
    "bunx": (0, frozenset({"-p", "--package"})),
}

#: Package-manager scripts that run builds, test runners or type checks. These
#: are the scripts every JS repo on the fleet maps to tsc/vite/vitest/esbuild.
_PM_HEAVY_SCRIPT = re.compile(r"^(build|test|typecheck|type-check)(:.*)?$")
_PACKAGE_MANAGERS = ("pnpm", "npm", "yarn", "bun")
#: Options that take a separate value, per package manager: ``-w`` is npm's
#: ``--workspace <name>`` but pnpm's value-less ``--workspace-root``.
_PM_VALUE_OPTS = {"-C", "--dir", "--filter", "-F", "--prefix", "--cwd", "--workspace"}
#: Options that point the package manager at another package.json, so the
#: script table under the cwd no longer applies: fall back to name heuristics.
_PM_ELSEWHERE_OPTS = {"--filter", "-F", "-r", "--recursive", "--workspace", "-w", "--workspaces"}
_PM_DIR_OPTS = {"-C", "--dir", "--prefix", "--cwd"}
#: `npm <x>` runs a script only for these; any other word is an npm command.
_NPM_SCRIPT_ALIASES = {"test": "test", "t": "test", "tst": "test", "start": "start"}
#: Informational flags. The short ones count only as the SOLE argument
#: (``tsc -v``, ``vitest -h``), because ``-v`` is "verbose" for many test
#: runners (``pytest -v -n 4`` is a parallel run, not a version query).
_VERSION_FLAGS = {"--version", "-v", "-V", "--help", "-h"}
_INFO_FLAGS_ANYWHERE = {"--version", "--help"}
_SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
_PYTHON = re.compile(r"python(\d+(\.\d+)?)?")
#: JS tools that `node <path>/.bin/<tool>` (or `node …/tsc`) is really running.
_NODE_TOOLS = {"esbuild", "tsc", "vue-tsc", "vitest", "jest", "vite", "electron-vite"} | {
    "webpack",
    "rollup",
    "next",
}
#: Recursion bound for `bash -c`, package.json script bodies and wrappers that
#: re-dispatch. Cycles (`"build": "pnpm build"`) are stopped by a visited set of
#: (package dir, script), so this bound only limits honest nesting; 4 was too
#: shallow (`run_bounded.py -- bash -c "pnpm full"` over a three-script chain
#: fell off it, PR #4104 R2-3). Past it, :func:`_shallow_guess` decides from
#: tokens, never "light" by default.
_MAX_DEPTH = 8
#: package.json files larger than this are not read (a cheap read by contract).
_PACKAGE_JSON_MAX_BYTES = 1_000_000

#: Sentinel verdict: the segment is a watcher or a server that runs until it is
#: stopped. It never takes the slot (it would pin the machine's only slot for
#: hours while using little memory), and a command line containing one is not
#: leased at all, because the lease would last as long as the watcher. When the
#: same line also runs a heavy segment, see :data:`_HEAVY_LONG_LIVED`.
_LONG_LIVED = "\0long-lived"
#: Prefix verdict: heavy (the suffix is the reason) AND long-lived, as in
#: ``pnpm build && pnpm dev``. The build still needs the memory cap, yet a lease
#: would last as long as the server, so the caller takes no slot and tells the
#: agent to split the build out (PR #4104 R2-1).
_HEAVY_LONG_LIVED = "\0heavy-long-lived:"
#: Tools matched by :func:`_shallow_guess` past the recursion bound.
_SHALLOW_HEAVY_TOOLS = {"esbuild", "tsc", "vue-tsc", "vitest", "jest", "electron-vite"} | {
    "webpack",
    "rollup",
}
#: ``xcodebuild`` options that only PRINT something (versions, schemes, build
#: settings, destinations); anything else compiles or tests. Single-dash
#: spellings, which :data:`_INFO_FLAGS_ANYWHERE` does not cover.
_XCODEBUILD_INFO_FLAGS = frozenset(
    {"-version", "-list", "-showsdks", "-showBuildSettings", "-showBuildSettingsForIndex"}
    | {"-showdestinations", "-showTestPlans", "-usage", "-help", "-license"}
    | {"-checkFirstLaunchStatus", "-runFirstLaunch"}
)

#: Placeholder for a ``$(…)``/backtick substitution, masked out of the line
#: before tokenising. Why (node2, 2026-11-18): ``env $(env | grep -o
#: '^CMUX_[A-Z_]*' | sed 's/^/-u /') -u NO_COLOR make test-affected`` split
#: on the substitution's own ``(``/``|``/``)``, so the segment that held
#: ``make test-affected`` began with ``-u`` and the whole line came back
#: unclassified: a heavy run with no slot, which is how node2 OOM'd before the
#: lease existed. The substitution's body is classified on its own instead.
_SUBST = "__lop_subst__"

#: pytest options that consume the NEXT argument, so it is not a test target
#: (``-k expr``, ``--deselect x``). The ``--opt=value`` form needs no entry.
_PYTEST_VALUE_OPTS = frozenset(
    {"-k", "-m", "-p", "-c", "-o", "-W", "-r", "--rootdir", "--confcutdir", "--deselect"}
    | {"--ignore", "--ignore-glob", "--durations", "--maxfail", "--tb", "--junitxml"}
    | {"--basetemp", "--timeout", "--dist", "--log-level", "--override-ini", "--import-mode"}
    | {"--cov", "--cov-report", "--max-worker-restart", "--config-file", "--capture"}
    # Common plugins' value options (pytest-rerunfailures, -repeat, -html, -cov).
    | {"--reruns", "--reruns-delay", "--count", "--log-file", "--html", "--cov-config"}
)
#: Calls that never run a test: collection listings and plugin/fixture docs.
_PYTEST_INFO_FLAGS = frozenset({"--collect-only", "--co", "--fixtures", "--markers"})
#: pytest config files, in pytest's own precedence order per directory.
_PYTEST_CONFIGS = ("pytest.ini", ".pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg")
_PYTEST_CONFIG_MAX_BYTES = 1_000_000

_Seen = frozenset[tuple[str | None, str]]


def _mask_substitutions(command: str) -> tuple[str, list[str]]:
    """``command`` with each top-level ``$(…)``/backtick body replaced by
    :data:`_SUBST`, plus those bodies.

    Single-quoted text is literal in the shell (``echo '$(pnpm build)'`` runs
    nothing), so it is left alone. Parentheses nest (``$(a $(b))``); an
    unbalanced one masks to the end of the line, which errs toward classifying
    the body rather than hiding what follows it. Linear, no subprocess.
    """
    out: list[str] = []
    bodies: list[str] = []
    i, n = 0, len(command)
    in_single = in_double = False
    while i < n:
        char = command[i]
        if char == "\\" and not in_single:
            out.append(command[i : i + 2])
            i += 2
            continue
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif not in_single and (char == "`" or command.startswith("$(", i)):
            if char == "`":
                end = command.find("`", i + 1)
                end = n if end < 0 else end
                bodies.append(command[i + 1 : end])
                i = end + 1
            else:
                depth, j = 1, i + 2
                while j < n and depth:
                    depth += {"(": 1, ")": -1}.get(command[j], 0)
                    j += 1
                bodies.append(command[i + 2 : j - 1 if depth == 0 else j])
                i = j
            out.append(_SUBST)
            continue
        out.append(char)
        i += 1
    return "".join(out), bodies


def _unpack(verdict: str | None) -> tuple[str | None, bool]:
    """``(heavy reason or None, long-lived?)`` for any verdict string."""
    if verdict is None:
        return None, False
    if verdict == _LONG_LIVED:
        return None, True
    if verdict.startswith(_HEAVY_LONG_LIVED):
        return verdict[len(_HEAVY_LONG_LIVED) :], True
    return verdict, False


def _shallow_guess(command: str) -> str | None:
    """Token-only verdict once the recursion bound is reached (PR #4104 R2-3).

    A false negative is what the lease exists to prevent, so a chain too deep
    to resolve is judged by its words: a known heavy tool, or a package-manager
    script whose NAME is a build/test/typecheck. No package.json is read here.
    """
    words = command.split()
    for index, word in enumerate(words):
        name = os.path.basename(word.strip("'\""))
        if name in _SHALLOW_HEAVY_TOOLS:
            return name
        if (tool := _native_tool_name(word)) in _NATIVE_MOBILE_TOOLS:
            after_words: list[str] = []
            for later in words[index + 1 :]:
                if later in ("&&", "||", ";", "|", "&"):
                    break
                after_words.append(later.strip("'\""))
            if verdict := _classify_native_mobile(tool, after_words):
                return verdict
        is_module = name == "-m" and words[index + 1 : index + 2] == ["pytest"]
        if name == "pytest" or is_module:
            # Past the recursion bound a pytest gets the same verdict as a
            # resolved one, from its words up to the next shell operator.
            after: list[str] = []
            for later in words[index + (2 if is_module else 1) :]:
                if later in ("&&", "||", ";", "|", "&"):
                    break
                after.append(later.strip("'\""))
            if verdict := _classify_pytest(after, None):  # no cwd: token-only
                return verdict
        if name in _PACKAGE_MANAGERS:
            rest = [w.strip("'\"") for w in words[index + 1 :] if not w.startswith("-")]
            if rest[:1] in (["run"], ["run-script"]):
                rest = rest[1:]
            if rest and _PM_HEAVY_SCRIPT.match(rest[0]):
                return f"{name} {rest[0]}"
    return None


def _logical_lines(command: str) -> list[str] | None:
    """Split ``command`` at unquoted newlines; None when a quote never closes.

    A newline ends a simple command in the shell, but shlex reads it as plain
    whitespace, so ``echo hi\\npytest tests/unit`` lexed as ONE command (``echo``)
    and the pytest was never classified. This pre-pass restores the boundary:
    a newline inside single or double quotes stays in its token, a backslash-
    newline is a line continuation (removed, as the shell does), and a ``#`` at
    the start of a word is a comment to the end of its line, dropped so an
    apostrophe in it (``# don't``) cannot flip the quote state. ``\\r\\n`` is
    one newline. A heredoc body still here (:func:`_drop_heredoc_data` removes
    those that are only data) is read as command lines, which errs toward
    leasing. Linear, no subprocess.
    """
    lines: list[str] = []
    buf: list[str] = []
    in_single = in_double = False
    i, n = 0, len(command)
    while i < n:
        char = command[i]
        if char == "\\" and not in_single:
            following = command[i + 1 : i + 3]
            if following.startswith("\n") or following == "\r\n":
                i += 2 if following.startswith("\n") else 3  # continuation: joins the lines
                continue
            buf.append(command[i : i + 2])
            i += 2
            continue
        if in_single or in_double:
            if char == "'" and in_single:
                in_single = False
            elif char == '"' and in_double:
                in_double = False
            buf.append(char)
        elif char == "'":
            in_single = True
            buf.append(char)
        elif char == '"':
            in_double = True
            buf.append(char)
        elif char == "#" and (not buf or buf[-1] in " \t\r;&|()"):
            while i < n and command[i] != "\n":
                i += 1
            continue
        elif char == "\n" or (char == "\r" and command[i + 1 : i + 2] == "\n"):
            lines.append("".join(buf))
            buf = []
            i += 1 if char == "\n" else 2
            continue
        else:
            buf.append(char)
        i += 1
    if in_single or in_double:
        return None
    lines.append("".join(buf))
    return lines


#: A shell redirection word as the tokeniser yields it: an optional fd number
#: (or ``&`` in the whitespace-split fallback, ``&>f``), the operator, then
#: the operand when it is attached (``>f``, ``2>/dev/null``, ``<<EOF``). shlex
#: does not treat ``<``/``>`` as punctuation, so ``2>&1`` arrives as ``2>``,
#: ``&``, ``1`` and ``> f`` as ``>``, ``f``; :func:`_drop_redirections`
#: reassembles those. The attached operand never contains whitespace or a
#: separator character (only a fallback ``2>&1``'s ``&1``/``&-``): shlex
#: removes quotes, so a quoted ``bash -c '> /tmp/o; pytest tests/'`` body is
#: ONE token, and an unbounded operand once matched (and dropped) all of it.
_REDIRECTION = re.compile(r"(?:\d+|&)?(?:>>|<<<|<<-|<<|<>|>\||>|<)(&(?:\d+|-)|[^\s;&|()]*)")

#: Stand-ins for a QUOTED or backslash-escaped ``>``/``<`` while a line is
#: lexed (see :func:`_mark_line`). NUL can never occur in a shell word, so the
#: stand-ins cannot collide with real input and restore unambiguously.
_QUOTED_REDIRECT_CHARS = {">": "\0g", "<": "\0l"}


def _mark_line(line: str) -> str:
    """``line`` with quoted ``<``/``>`` masked and a glued ``&>`` made unambiguous.

    Why: posix shlex drops quotes, so after lexing a quoted ``'>'`` (an
    argument: ``make '>' test``) and a ``bash -c '> /tmp/o; pytest tests/'``
    body are indistinguishable from a redirection, and dropping them hid the
    heavy word beside them. Only an UNQUOTED operator is a redirection in the
    shell, so a quoted or ``\\``-escaped ``<``/``>`` is replaced by a stand-in
    here and restored after :func:`_drop_redirections`. A ``bash -c`` body
    therefore reaches its own classification intact, where its unquoted
    redirections are dropped in turn.

    Also: ``&>f`` (stdout+stderr) lexes as ``&``, ``>f`` exactly like the
    background ``cmd & >f next``, which is two commands. Only a GLUED,
    unquoted ``&>`` is the operator, so it is rewritten to `` >`` here and
    every ``&`` token left after lexing is a real separator. ``&&>``, ``|&>``
    and ``>&``/``<&`` keep their ``&`` as the shell's lexer does (``&&``,
    ``|&`` and fd duplication are read first). Expects a quote-balanced line
    from :func:`_logical_lines`; linear, no subprocess.
    """
    out: list[str] = []
    in_single = in_double = False
    i, n = 0, len(line)
    while i < n:
        char = line[i]
        if char == "\\" and not in_single:
            escaped = line[i + 1 : i + 2]
            out.append(char + _QUOTED_REDIRECT_CHARS.get(escaped, escaped))
            i += 2
            continue
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif in_single or in_double:
            char = _QUOTED_REDIRECT_CHARS.get(char, char)
        elif line[i : i + 2] in ("&&", "|&", ">&", "<&"):
            out.append(line[i : i + 2])  # read as one operator: `&` is not `&>`'s
            i += 2
            continue
        elif line[i : i + 2] == "&>":
            char = " "  # `&>f`/`&>>f` -> ` >f`: the `&` belongs to the redirection
        out.append(char)
        i += 1
    return "".join(out)


def _unmark(token: str) -> str:
    """Restore the quoted ``<``/``>`` :func:`_mark_line` masked."""
    if "\0" not in token:
        return token
    for char, stand_in in _QUOTED_REDIRECT_CHARS.items():
        token = token.replace(stand_in, char)
    return token


def _drop_redirections(tokens: list[str]) -> list[str]:
    """``tokens`` without shell redirections or their operands.

    Why: a redirection is never an argument of the program it decorates, but
    the lexer kept ``2>`` / ``> /tmp/o.log`` as words, so ``pytest -n 0 F.py
    2>&1`` counted ``2>`` as a non-``.py`` target, was classed "pytest
    <directory>" and queued for the machine's single heavy slot: subagent test
    calls written with ``2>&1`` waited 340-690 s for it, and two review rounds
    could not run their neighbour files.

    Decision: this runs AT THE TOKENISER, for every program family, not only
    pytest. Shell semantics strip redirections before exec for every program,
    so no family's verdict may legitimately depend on them; stripping them
    once here also keeps ``2>&1``'s ``&`` from splitting a stray segment and
    lets a leading redirection (``2>/dev/null pytest x``) reach the program.
    Only redirection tokens and their operands are removed; a separator token
    (``&`` included: :func:`_mark_line` already turned a glued ``&>`` into
    `` >``) is never consumed, and a token holding whitespace or a separator
    character (a quoted ``bash -c`` body) is never a redirection, so a heavy
    word outside a redirection is never hidden.

    Recognised: ``2>&1``, ``>&2``, ``>f``, ``>>f``, ``1>f``, ``2>f``, ``&>f``,
    ``&>>f``, ``<f``, ``>|f``, here-doc/here-string operators, and the spaced
    forms (``> f``, ``2> f``, ``>> f``, ``< f``). A process substitution
    (``<(cmd)``) keeps its body: only the operator goes, since ``(`` is a
    separator. A quoted ``'>'`` is an argument, not a redirection: the
    tokens arrive with quoted ``<``/``>`` masked by :func:`_mark_line`.
    Limit: an attached operand with quoted whitespace (``>"/tmp/a b"``) is
    kept as a word, which errs toward leasing.
    """
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        token = tokens[i]
        match = _REDIRECTION.fullmatch(token)
        if match is None:
            out.append(token)
            i += 1
            continue
        i += 1
        if match.group(1):
            continue  # operand attached: `>f`, `2>/dev/null`, `<<EOF`
        if i < n and (tokens[i] == "&" or (tokens[i] == "|" and token.endswith(">"))):
            i += 1  # `>&2`, `2>&1`, `<&0` (fd duplication) or `>|f` (clobber)
        if i < n and tokens[i] not in _SEPARATORS:
            i += 1  # the operand: `> f`, `2> f`, the `1` of `2>&1`
    return out


def _segments(command: str) -> list[list[str]]:
    """Split ``command`` into simple-command token lists; [] when unparseable.

    Simple commands end at ``; & | ( )``, ``&&``/``||`` AND an unquoted newline
    (see :func:`_logical_lines`).
    """
    lines = _logical_lines(command)
    tokens: list[str] = []
    try:
        if lines is None:
            raise ValueError("unbalanced quote")
        for line in lines:
            lexer = shlex.shlex(_mark_line(line), posix=True, punctuation_chars=";&|()")
            lexer.whitespace_split = True
            lexer.commenters = ""  # comments were dropped, quote-aware, above
            tokens.extend(lexer)
            tokens.append("\n")
    except ValueError:
        # An unbalanced quote: fall back to a plain whitespace split per line
        # rather than give up, so a heavy build with a stray quote still queues.
        tokens = []
        for line in command.splitlines():
            tokens.extend(line.split())
            tokens.append("\n")
    segments: list[list[str]] = [[]]
    for token in _drop_redirections(tokens):
        if token in _SEPARATORS:
            segments.append([])
        else:
            segments[-1].append(_unmark(token))
    return [segment for segment in segments if segment]


def _strip_wrappers(tokens: list[str]) -> list[str]:
    """Drop env assignments, reserved words and runner prefixes to reach the real program."""
    i = 0
    while i < len(tokens):
        token = tokens[i]
        base = os.path.basename(token)
        if _ENV_ASSIGNMENT.match(token) or token in _RESERVED_WORDS:
            i += 1
            continue
        if base == "systemd-run":
            # Everything up to `--` (or the first non-option) is systemd-run's.
            rest = tokens[i + 1 :]
            if "--" in rest:
                i = i + 1 + rest.index("--") + 1
                continue
            i += 1
            while i < len(tokens) and tokens[i].startswith("-"):
                i += 1
            continue
        if base in ("uv", "poetry", "pdm", "hatch", "pipenv") and tokens[i + 1 : i + 2] == ["run"]:
            i += 2
            while i < len(tokens) and tokens[i].startswith("-"):
                # `uv run --with x pytest`: value-taking options are common here.
                if tokens[i] in ("--with", "--python", "-p", "--project", "--directory", "--env"):
                    i += 1
                i += 1
            continue
        if base in ("uvx", "pipx"):
            i += 1
            while i < len(tokens) and tokens[i].startswith("-"):
                i += 1
            if base == "pipx" and i < len(tokens) and tokens[i] == "run":
                i += 1
            continue
        if base in _PREFIX_WRAPPERS:
            i += 1
            positionals, value_opts = _PREFIX_WRAPPERS[base]
            while i < len(tokens):
                if tokens[i] == "--":
                    i += 1
                    break
                if tokens[i].startswith("-") and tokens[i] != "-":
                    i += 2 if tokens[i] in value_opts else 1
                    continue
                if base == "env" and (_ENV_ASSIGNMENT.match(tokens[i]) or tokens[i] == _SUBST):
                    # A substitution in env's argument position expands to
                    # flags/assignments (`env $(… sed 's/^/-u /') make test`).
                    i += 1
                    continue
                if positionals > 0:
                    positionals -= 1
                    i += 1
                    continue
                break
            continue
        break
    return tokens[i:]


def _watch_flag(arg: str) -> bool:
    """``--watch``/``--watchAll`` (or ``=true``-style values) on any tool."""
    if arg in ("--watch", "--watchAll", "--watch-all"):
        return True
    for flag in ("--watch=", "--watchAll="):
        if arg.startswith(flag):
            return arg[len(flag) :].lower() not in ("false", "0", "no")
    return False


def _script_is_long_lived(name: str) -> bool:
    """``dev``, ``serve``, ``start``, ``watch``, ``*:watch``, ``build:watch``…"""
    parts = [part for part in re.split(r"[:\-_.]", name.lower()) if part]
    if not parts:
        return False
    return (
        "watch" in parts
        or parts[0] in ("dev", "serve", "start", "preview")
        or parts[-1] in ("serve", "start")
    )


def _positionals(args: list[str]) -> list[str]:
    return [arg for arg in args if not arg.startswith("-")]


def _cd(cwd: str | None, args: list[str]) -> str | None:
    """The directory after ``cd <args>``; None once it is unknowable (``cd -``)."""
    if cwd is None:
        return None
    target = args[0] if args else "~"
    if target == "-" or "$" in target:
        return None
    return os.path.join(cwd, os.path.expanduser(target))


def _package_scripts(directory: str | None) -> dict[str, str] | None:
    """``scripts`` from the nearest package.json at or above ``directory``.

    Why: ``pnpm build`` is only as heavy as what its script runs, and what
    exec would run when no script has that name is the binary itself. Cheap by
    contract: one small JSON read, no package-manager subprocess; any failure
    means "unknown" and the caller falls back to name heuristics.
    """
    if not directory:
        return None
    try:
        current = Path(directory).expanduser().resolve()
    except (OSError, RuntimeError):
        return None
    for folder in (current, *current.parents):
        path = folder / "package.json"
        try:
            if not path.is_file():
                continue
            if path.stat().st_size > _PACKAGE_JSON_MAX_BYTES:
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        scripts = data.get("scripts") if isinstance(data, dict) else None
        if not isinstance(scripts, dict):
            return {}
        return {k: v for k, v in scripts.items() if isinstance(k, str) and isinstance(v, str)}
    return None


#: Reasons that mean "heavy, but a reliably narrow run". Only what is provable from
#: the words qualifies; anything else keeps its plain reason and waits for a full
#: slot. (A targeted low-worker pytest needs no entry: it takes no slot at all.)
_GO_TEST_NARROW = "go test <package>"
_NARROW_REASONS = frozenset({_GO_TEST_NARROW})


def _heavier(first: str | None, second: str | None) -> str | None:
    """The reason for a line running both: a full-size one wins, else the first.

    ``go test ./a -run X && go build ./...`` is a build, whichever comes first.
    """
    if first is None or (first in _NARROW_REASONS and second is not None):
        return second
    return first


#: ``go test`` flags that take a separate value, so it is not read as a package.
_GO_TEST_VALUE_FLAGS = frozenset(
    {"run", "skip", "timeout", "count", "p", "parallel", "cpu", "tags", "mod", "modfile"}
    | {"overlay", "o", "outputdir", "ldflags", "gcflags", "asmflags", "covermode", "C"}
    | {"coverprofile", "cpuprofile", "memprofile", "blockprofile", "mutexprofile", "trace"}
    | {"shuffle", "vet", "list", "benchtime", "fuzztime", "pkgdir", "buildmode"}
)
#: Flags that make even one package a big run: the race detector multiplies memory
#: 5-10x, ``coverpkg`` instruments other packages, the rest run arbitrary work.
_GO_TEST_WIDE_FLAGS = frozenset({"race", "msan", "asan", "bench", "fuzz", "coverpkg"}) | {
    "exec",
    "toolexec",
    "a",
}
#: The same bar as :data:`_PYTEST_LIGHT_MAX_WORKERS`, for ``go``'s ``-p``.
_GO_TEST_NARROW_MAX_P = 2


def _classify_go_test(args: list[str], assignments: Sequence[str]) -> str:
    """``go test <package>`` for a reliably narrow run, else ``go test``.

    Narrow: every package is named literally (none means the current directory),
    and either ``-p`` holds the parallelism to two or it is a single package with
    a ``-run`` filter. A pattern (``./...``), a shell expansion, ``GOFLAGS`` in
    the prefix and :data:`_GO_TEST_WIDE_FLAGS` are not. Unknown flags' values
    read as extra packages, which only ever makes a run look wider.
    """
    if any(a.startswith("GOFLAGS=") for a in assignments):
        return "go test"
    packages: list[str] = []
    parallel: str | None = None
    filtered = False
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if not arg.startswith("-"):
            packages.append(arg)
            continue
        name, has_value, value = arg.lstrip("-").partition("=")
        if name == "args":
            break  # the rest belongs to the test binary
        if name in _GO_TEST_WIDE_FLAGS:
            return "go test"
        if not has_value and name in _GO_TEST_VALUE_FLAGS:
            value = args[index] if index < len(args) else ""
            index += 1
        if name == "p":
            parallel = value
        elif name == "run":
            filtered = bool(value)
    if any("..." in p or _SUBST in p or set(p) & set("$*?[{") for p in packages):
        return "go test"
    if parallel is not None:
        serial = parallel.isdigit() and 0 < int(parallel) <= _GO_TEST_NARROW_MAX_P
        return _GO_TEST_NARROW if serial else "go test"
    return _GO_TEST_NARROW if filtered and len(packages) <= 1 else "go test"


#: The opening of a here-document: ``<<EOF``, ``<<-'EOF'``, ``<<\\EOF``.
_HEREDOC = re.compile(r"<<-?[ \t]*(\\?)(['\"]?)([A-Za-z_][\w.-]*)\2")


def _heredoc_openings(line: str, quotes: list[str]) -> list[re.Match[str]] | None:
    """The here-documents ``line`` really opens, or None when that is unclear.

    ``<<EOF`` inside quotes or a comment opens nothing. Reading it as an opening
    swallowed the lines up to the next real ``EOF``, a build among them, and so
    called a heavy command light (PR #5654 round 1, m2). ``quotes`` is the open
    quoting carried from line to line: ``'``, ``"``, or ``(`` for a ``$(``.
    """
    found: list[re.Match[str]] = []
    index = 0
    if re.search(r"\bcase\b", line) and ("(" in quotes or "$(" in line):
        return None  # an arm's lone ")" would close the substitution early
    while index < len(line):
        char = line[index]
        state = quotes[-1] if quotes else ""
        if state == "'":
            if char == "'":
                quotes.pop()
        elif char == "\\":
            index += 1
        elif char == "`":
            return None
        elif line.startswith("$(", index):
            quotes.append("(")
            index += 1
        elif char == '"':
            if state == '"':
                quotes.pop()
            else:
                quotes.append('"')
        elif state != '"':
            if char == "'":
                if line[index - 1 : index] == "$":
                    return None  # $'...' has its own escapes
                quotes.append("'")
            elif char == "(":
                quotes.append("(")
            elif char == ")":
                if not state:
                    return None  # a `case` arm, or a line this does not follow
                quotes.pop()
            elif char == "#" and (index == 0 or line[index - 1] in " \t;&|("):
                break
            elif line.startswith("<<<", index):
                index += 2
            elif line.startswith("<<", index):
                opening = _HEREDOC.match(line, index)
                if opening is None:
                    return None
                found.append(opening)
                index = opening.end() - 1
        index += 1
    return found


#: Interpreters whose own language a here-document would be, given by any path.
_NOT_A_SHELL = re.compile(r"(?:python|node|ruby|perl)[\d.]*")
#: Words that may run a here-document's text as shell commands, wherever in the
#: line they stand (``gtimeout 60 bash x.sh``), besides :data:`_SHELLS`.
_MAY_RUN_TEXT = frozenset({"source", ".", "eval", "ssh", "xargs", "parallel", "make", "sudo"}) | {
    "su",
    "at",
    "batch",
    "tmux",
    "screen",
}


def _drop_heredoc_data(command: str) -> str:
    """``command`` without the here-document bodies that cannot run as shell.

    Why: a body was read as command lines, so writing a review comment that says
    "`go test ./...` passed" queued for the machine's build slot. In the
    recorded day 169 of 549 heavy calls were heavy only through such text; this
    rule clears 86 of them, 18 of which had been refused after 900 s.

    A body is data only when nothing left on the line could execute it: no
    shell-like word, no program named by a variable, and no program or ``*.sh``
    file the line may have written itself, which it would mention twice. Any
    doubt keeps the old reading, as does a delimiter that never closes. The
    substitutions in an unquoted body do run, so those stay.
    """
    if "<<" not in command:
        return command
    lines = command.split("\n")
    rest: list[str] = []
    substituted: list[str] = []
    found = False
    index = 0
    quotes: list[str] = []
    while index < len(lines):
        line = lines[index]
        rest.append(line)
        index += 1
        openings = _heredoc_openings(line, quotes)
        if openings is None:
            return command
        for opening in openings:
            body: list[str] = []
            while index < len(lines) and lines[index].strip("\t\r") != opening.group(3):
                body.append(lines[index])
                index += 1
            if index >= len(lines):
                return command
            index += 1
            found = True
            if not opening.group(1) and not opening.group(2):
                # Quotes mean nothing in a here-document: `'$(x)'` still runs x.
                text = "\n".join(body).replace("'", "")
                substituted.extend(_mask_substitutions(text)[1])
    if not found or quotes:
        return command
    kept = "\n".join(rest)
    masked, bodies = _mask_substitutions(kept)
    files: list[str] = []
    for segment in [*_segments(masked), *(t for b in bodies for t in _segments(b))]:
        words = _strip_wrappers(list(segment))
        if not words:
            continue
        if "/" in words[0] or words[0].startswith("$") or _SUBST in words[0]:
            files.append(os.path.basename(words[0]) if "/" in words[0] else "")
        for position, word in enumerate(words):
            if os.path.basename(word) in _SHELLS | _MAY_RUN_TEXT:
                return command
            if word.endswith(".sh") and (position or "/" not in word):
                files.append(os.path.basename(word))
    for name in files:
        if _NOT_A_SHELL.fullmatch(name):
            continue
        if not re.fullmatch(r"[\w.-]+", name):
            return command  # named by a variable or a pattern
        if len(re.findall(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", command)) > files.count(name):
            return command
    return "\n".join([kept, *substituted])


def _classify_command(
    command: str, cwd: str | None, depth: int, seen: _Seen = frozenset()
) -> str | None:
    """Heavy reason, :data:`_LONG_LIVED`, a :data:`_HEAVY_LONG_LIVED` verdict,
    or None for a whole command line.

    Every segment is classified: a long-lived segment no longer hides a heavy
    one beside it (``pnpm build && pnpm dev`` is heavy AND long-lived).
    """
    if depth > _MAX_DEPTH:
        return _shallow_guess(command)
    heavy: str | None = None
    long_lived = False
    command, bodies = _mask_substitutions(_drop_heredoc_data(command))
    for body in bodies:
        # `$(pnpm build)` still runs the build; only its heaviness counts, since
        # a watcher's output can never be substituted (it would never end).
        heavy = _heavier(heavy, _unpack(_classify_command(body, cwd, depth + 1, seen))[0])
    for segment in _segments(command):
        if segment[0] in ("cd", "pushd"):
            cwd = _cd(cwd, segment[1:])
            continue
        reason, lived = _unpack(_classify_segment(segment, cwd, depth, seen))
        long_lived = long_lived or lived
        heavy = _heavier(heavy, reason)
    if long_lived:
        return _HEAVY_LONG_LIVED + heavy if heavy else _LONG_LIVED
    return heavy


def _shell_c_string(args: list[str]) -> str | None:
    """The command string of ``bash -c '…'`` / ``sh -lc '…'``, if any."""
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("-o", "+o"):
            i += 2
            continue
        if arg.startswith("--"):
            if arg == "--":
                return None
            i += 1
            continue
        if not arg.startswith("-"):
            return None  # a script file: not inspected
        if "c" in arg[1:]:
            return args[i + 1] if i + 1 < len(args) else None
        i += 1
    return None


_NATIVE_MOBILE_TOOLS = frozenset({"xcodebuild", "pod-install", "expo", "pod", "eas", "eas-cli"})


def _native_tool_name(token: str) -> str:
    """The tool a token names: no quotes, directory or npx ``@version``; the
    package ``@expo/cli`` (what ``npx @expo/cli`` runs) is ``expo``."""
    token = token.strip("'\"")
    if re.fullmatch(r"@expo/cli(@[^/]*)?", token):
        return "expo"
    return re.sub(r"@[^/]*$", "", os.path.basename(token))


def _classify_native_mobile(program: str, args: list[str]) -> str | None:
    """Native iOS/Expo build tools: ``xcodebuild``, ``expo run:ios|prebuild``,
    ``pod install``/``pod-install``, ``eas build --local``.

    Why (2026-11-22): the lease counted none of these, so several lanes compiled
    iOS apps at once and the host reached load 290-750 on 14 cores. ``program``
    may carry an npx version (``eas-cli@latest``). Informational calls
    (``xcodebuild -version|-list``, ``pod --version``, ``-h``) and everything else
    (``expo start``, ``pod repo update``, a REMOTE ``eas build``) are not heavy.
    """
    if "-h" in args:  # `-h` is help for these tools (`xcodebuild -help` is listed below)
        return None
    first = _positionals(args)[:1]
    if program == "xcodebuild":
        return None if any(a in _XCODEBUILD_INFO_FLAGS for a in args) else "xcodebuild"
    if program == "pod-install":
        return "pod install"
    # Subcommand anywhere in the line, not the first positional: an option VALUE
    # can come first (`pod --project-directory ios install`, `expo --config a run:ios`).
    if program == "pod" and "install" in args:
        return "pod install"
    if program == "expo":
        for sub in ("run:ios", "prebuild"):
            if sub in args:
                return f"expo {sub}"
    local = any(a in ("--local", "--local=true") for a in args)
    if program in ("eas", "eas-cli") and first == ["build"] and local:
        return "eas build --local"
    return None


def _classify_pm(
    program: str, args: list[str], cwd: str | None, depth: int, seen: _Seen = frozenset()
) -> str | None:
    """``pnpm|npm|yarn|bun …``: classify what it really runs."""
    pkg_dir, elsewhere = cwd, False
    i = 0
    while i < len(args) and args[i].startswith("-"):
        opt, _, attached = args[i].partition("=")
        if opt in _PM_ELSEWHERE_OPTS:
            elsewhere = True
        value = attached or (args[i + 1] if i + 1 < len(args) else "")
        if opt in _PM_DIR_OPTS:
            pkg_dir = _cd(pkg_dir, [value])
        takes_value = opt in _PM_VALUE_OPTS or (program == "npm" and opt == "-w")
        i += 2 if takes_value and not attached else 1
    if i >= len(args):
        return None
    sub, rest = args[i], args[i + 1 :]
    if sub in ("exec", "dlx", "x"):
        j = 0
        while j < len(rest) and rest[j].startswith("-"):
            if rest[j] == "--":
                j += 1
                break
            j += 2 if rest[j] in ("-p", "--package") else 1
        return _classify_segment(rest[j:], pkg_dir, depth + 1, seen) if rest[j:] else None
    explicit_run = sub in ("run", "run-script")
    if explicit_run:
        j = 0
        while j < len(rest) and rest[j].startswith("-"):
            j += 2 if rest[j] in _PM_VALUE_OPTS else 1
        if j >= len(rest):
            return None
        script, extra = rest[j], rest[j + 1 :]
    elif program == "npm":
        if sub not in _NPM_SCRIPT_ALIASES:
            return None  # `npm build`, `npm install`: npm commands, not scripts
        script, extra = _NPM_SCRIPT_ALIASES[sub], rest
    else:
        script, extra = sub, rest
    # `pnpm test -- --watch`, `pnpm test --watch`: the flag reaches the runner.
    if any(_watch_flag(arg) for arg in extra):
        return _LONG_LIVED
    # The NAME wins first for watchers: `"test:watch": "vitest"` runs vitest
    # in watch mode in a terminal, which its body alone does not show.
    if _script_is_long_lived(script):
        return _LONG_LIVED
    scripts = None if elsewhere else _package_scripts(pkg_dir)
    body = scripts.get(script) if scripts else None
    if (pkg_dir, script) in seen:
        body = None  # a script that (indirectly) calls itself: judge it by name
    if body is not None:
        # A flag added to `pnpm py` does not change the pytest its body names (the
        # name still decides the slot), so no `-n 0` is assumed in there.
        token = _ASSUME_SERIAL_PYTEST.set(False)
        try:
            verdict = _classify_command(body, pkg_dir, depth + 1, seen | {(pkg_dir, script)})
        finally:
            _ASSUME_SERIAL_PYTEST.reset(token)
        reason, lived = _unpack(verdict)
        if lived:
            return _HEAVY_LONG_LIVED + f"{program} {script}" if reason else _LONG_LIVED
        if reason is not None:
            return f"{program} {script}"
    if _PM_HEAVY_SCRIPT.match(script):
        return f"{program} {script}"
    if body is None and not explicit_run and program != "npm":
        # No script by that name: pnpm/yarn/bun run the local binary, so
        # `pnpm vitest run` is vitest and `pnpm tsc --noEmit` is tsc.
        return _classify_segment([script, *extra], pkg_dir, depth + 1, seen)
    return None


def _task_names(args: list[str]) -> list[str]:
    """Target names in an nx/turbo argv: ``proj:build``, ``-t build,test``…"""
    names: list[str] = []
    take_next = False
    for arg in args:
        if take_next:
            names.extend(arg.split(","))
            take_next = False
            continue
        opt, eq, value = arg.partition("=")
        if opt in ("-t", "--target", "--targets", "--task", "--tasks"):
            if eq:
                names.extend(value.split(","))
            else:
                take_next = True
            continue
        if not arg.startswith("-"):
            names.extend(
                part for chunk in arg.split(",") for part in chunk.split(":")[1:2] or [chunk]
            )
    return names


#: The bounded runner's file name (scripts/run_bounded.py).
RUN_BOUNDED_SCRIPT = "run_bounded.py"


def run_bounded_invocation(tokens: Sequence[str]) -> tuple[str, list[str]] | None:
    """``(script token, run_bounded's own argv)`` when run_bounded is the program
    ``tokens`` runs.

    Only two shapes count, both positional: the script itself as the program
    (``scripts/run_bounded.py …``), or a python interpreter whose FIRST argument
    is the script (``.venv/bin/python scripts/run_bounded.py …``). A mention
    anywhere else (``echo run_bounded.py``, a shell's ``$0``, ``python -c CODE
    run_bounded.py``) is data, not the program; so is an interpreter option
    whose attached value merely ends in the name (``python -X/x/run_bounded.py
    evil.py``, ``-cCODE#/run_bounded.py``): a first argument starting with
    ``-`` is an option, never the script. Interpreter options and
    wrappers (``python -u``, ``env A=1 python``, ``uv run python``) are NOT
    looked through: the classifier strips wrappers before calling this, and
    heavy_scope deliberately does not, so those forms lose the guard's
    headroom there (the safe direction).
    """
    if not tokens:
        return None
    program = os.path.basename(tokens[0])
    if program == RUN_BOUNDED_SCRIPT:
        return tokens[0], list(tokens[1:])
    if (
        _PYTHON.fullmatch(program)
        and len(tokens) > 1
        and not tokens[1].startswith("-")
        and os.path.basename(tokens[1]) == RUN_BOUNDED_SCRIPT
    ):
        return tokens[1], list(tokens[2:])
    return None


def _classify_segment(
    tokens: list[str], cwd: str | None, depth: int = 0, seen: _Seen = frozenset()
) -> str | None:
    if depth > _MAX_DEPTH:
        return _shallow_guess(" ".join(tokens))
    stripped = _strip_wrappers(tokens)
    # Assignments in the prefix (`PYTEST_ADDOPTS=-n8 pytest x.py`, also via
    # `env`) are part of what runs; only the command text counts, never this
    # process's own environment.
    assignments = [t for t in tokens[: len(tokens) - len(stripped)] if _ENV_ASSIGNMENT.match(t)]
    tokens = stripped
    if not tokens:
        return None
    program = os.path.basename(tokens[0])
    if (tool := _native_tool_name(tokens[0])) in _NATIVE_MOBILE_TOOLS:
        program = tool  # `expo@latest`, `eas-cli@12`, `@expo/cli`: strip the package spec
    args = tokens[1:]
    # pytest's `-v` is VERBOSE (its version flag is `-V`/`--version`): a bare
    # `pytest -v` is a whole-suite run and must reach the pytest rules.
    version_call = len(args) == 1 and args[0] in _VERSION_FLAGS
    if version_call and program in ("pytest", "py.test") and args[0] == "-v":
        version_call = False
    if version_call or any(a in _INFO_FLAGS_ANYWHERE for a in args):
        # `tsc --version`, `pnpm build --help`: an informational call is not a build.
        return None
    if program in _SHELLS:
        script = _shell_c_string(args)
        return _classify_command(script, cwd, depth + 1, seen) if script is not None else None
    if run_bounded_invocation(tokens) is not None:
        # The bounded runner AGENTS.md prescribes for heavy runs: `… -- <cmd>`.
        rest = args[args.index("--") + 1 :] if "--" in args else []
        # The runner passes its environment on, so the assignments ride along.
        return _classify_segment([*assignments, *rest], cwd, depth + 1, seen) if rest else None
    if program in _PACKAGE_MANAGERS:
        verdict = _classify_pm(program, args, cwd, depth, seen)
        if verdict is not None or program != "bun":
            return verdict
    if program in ("node", "bun", "deno"):
        if "--test" in args:
            return _LONG_LIVED if any(_watch_flag(a) for a in args) else f"{program} --test"
        if any(_watch_flag(a) for a in args):
            return _LONG_LIVED
        # `node node_modules/.bin/esbuild …`: the script is the tool.
        script_at = next((n for n, a in enumerate(args) if not a.startswith("-")), None)
        if script_at is not None:
            tool = re.sub(r"\.(c|m)?js$", "", os.path.basename(args[script_at]))
            if tool in _NODE_TOOLS:
                return _classify_segment([tool, *args[script_at + 1 :]], cwd, depth + 1, seen)
        return None
    first = _positionals(args)[:1]
    if program in ("vite", "electron-vite"):
        # Builds only. `vite`/`electron-vite dev|preview` is a long-lived server.
        if "build" in args and not any(_watch_flag(a) or a == "-w" for a in args):
            return f"{program} build"
        return _LONG_LIVED
    if program in ("tsc", "vue-tsc"):
        return _LONG_LIVED if any(_watch_flag(a) or a == "-w" for a in args) else program
    if program == "vitest":
        if first in (["watch"], ["dev"]) or any(_watch_flag(a) or a == "-w" for a in args):
            return _LONG_LIVED
        return program
    if program == "jest":
        return _LONG_LIVED if any(_watch_flag(a) for a in args) else program
    if program == "esbuild":
        if any(_watch_flag(a) or a == "--serve" or a.startswith("--serve=") for a in args):
            return _LONG_LIVED
        return program
    if program in ("webpack", "webpack-cli", "rollup"):
        if first in (["serve"], ["watch"]) or any(_watch_flag(a) or a == "-w" for a in args):
            return _LONG_LIVED
        return program
    if program == "webpack-dev-server":
        return _LONG_LIVED
    if program == "next":
        if first == ["build"]:
            return "next build"
        return _LONG_LIVED if first in (["dev"], ["start"]) else None
    if program in ("turbo", "nx"):
        if first == ["watch"] or any(_watch_flag(a) for a in args):
            return _LONG_LIVED
        names = _task_names(args)
        if any(_script_is_long_lived(name) for name in names):
            return _LONG_LIVED
        heavy = next((name for name in names if _PM_HEAVY_SCRIPT.match(name)), None)
        return f"{program} {heavy}" if heavy else None
    if program == "go" and args[:1] == ["test"]:
        return _classify_go_test(args[1:], assignments)
    if program in ("cargo", "go") and args[:1] and args[0] in ("build", "test"):
        return f"{program} {args[0]}"
    if program == "bundle" and args[:1] == ["exec"]:
        # `bundle exec pod install`: the Gemfile-pinned CocoaPods most iOS repos use.
        rest = [a for a in args[1:] if a != "--"]
        return _classify_segment(rest, cwd, depth + 1, seen) if rest else None
    if native := _classify_native_mobile(program, args):
        return native
    if program == "make" and any(a.startswith("test") for a in args if not a.startswith("-")):
        return "make test"
    if program == "affected_tests.py" or (
        _PYTHON.fullmatch(program) and args[:1] and os.path.basename(args[0]) == "affected_tests.py"
    ):
        # `make test-affected`'s engine: `--run`/`--evidence` run the selection
        # (node2 measured 1139 s / 6720 tests with no slot); bare, it only lists.
        return "affected_tests --run" if {"--run", "--evidence"} & set(args) else None
    pytest_args: list[str] | None = None
    if program in ("pytest", "py.test"):
        pytest_args = args
    elif _PYTHON.fullmatch(program) and args[:2] == ["-m", "pytest"]:
        pytest_args = args[2:]
    if pytest_args is not None:
        env_addopts = next(
            (t.split("=", 1)[1] for t in reversed(assignments) if t.startswith("PYTEST_ADDOPTS=")),
            "",
        )
        try:
            env_args = shlex.split(env_addopts)
        except ValueError:
            env_args = []
        return _classify_pytest(pytest_args, cwd, env_args)
    return None


def _xdist_workers(args: list[str]) -> str | None:
    """The LAST ``-n`` value in ``args`` (pytest lets the last one win), or None."""
    value: str | None = None
    for index, arg in enumerate(args):
        if arg in ("-n", "--numprocesses"):
            value = args[index + 1] if index + 1 < len(args) else ""
        elif match := re.fullmatch(r"-n(\S+)|--numprocesses=(\S+)", arg):
            # argparse reads `-n=2` as 2, like `--numprocesses=2`.
            value = match.group(1).removeprefix("=") if match.group(1) else match.group(2)
        elif arg == "-pno:xdist" or (arg == "-p" and args[index + 1 : index + 2] == ["no:xdist"]):
            return "0"
    return value


def _config_file_arg(args: list[str]) -> str | None:
    """The last ``-c FILE``/``--config-file FILE`` in ``args`` (any spelling), or None."""
    found: str | None = None
    for index, arg in enumerate(args):
        if arg in ("-c", "--config-file"):
            found = args[index + 1] if index + 1 < len(args) else None
        elif arg.startswith("--config-file="):
            found = arg.split("=", 1)[1]
        elif arg.startswith("-c") and not arg.startswith("--"):
            found = arg[2:].removeprefix("=")
    return found


def _read_pytest_config(path: Path, explicit: bool) -> list[str] | None:
    """``addopts`` from one config file; None when it is not a pytest config.

    ``explicit`` (a ``-c`` file) makes the file THE config even without a
    pytest section, as pytest does. Bounded: regular files of at most
    :data:`_PYTEST_CONFIG_MAX_BYTES`; any read/parse failure means no addopts.
    """
    try:
        if not path.is_file() or path.stat().st_size > _PYTEST_CONFIG_MAX_BYTES:
            return [] if explicit else None
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".toml":
            tool = tomllib.loads(text).get("tool", {})
            section = tool.get("pytest") if isinstance(tool, dict) else None
            if not isinstance(section, dict):
                return [] if explicit else None  # a pyproject without pytest config
            options = section.get("ini_options")
            if not isinstance(options, dict):
                # pytest 9's native `[tool.pytest]` table: options sit directly in it.
                if not (set(section) - {"ini_options"}):
                    return [] if explicit else None
                options = section
            addopts = options.get("addopts", "")
        else:
            parser = configparser.ConfigParser(interpolation=None)
            parser.read_string(text)
            section_name = next(
                (n for n in ("pytest", "tool:pytest") if parser.has_section(n)), None
            )
            if path.name == "setup.cfg" and not explicit:
                section_name = "tool:pytest" if parser.has_section("tool:pytest") else None
            elif path.name in ("tox.ini",) and not explicit:
                section_name = "pytest" if parser.has_section("pytest") else None
            if section_name is None:
                # pytest.ini is the config even when empty; tox/setup.cfg are not.
                return None if path.name in ("tox.ini", "setup.cfg") and not explicit else []
            addopts = parser.get(section_name, "addopts", fallback="")
    except (OSError, ValueError, configparser.Error, tomllib.TOMLDecodeError):
        return []
    if isinstance(addopts, list):
        return [str(item) for item in addopts]
    try:
        return shlex.split(str(addopts))
    except ValueError:
        return []


def _pytest_addopts(directory: str | None, config_file: str | None = None) -> list[str]:
    """``addopts`` from the pytest config pytest would pick at or above ``directory``.

    Why: a "serial" ``pytest tests/unit/x.py`` is not serial in a repo whose
    addopts say ``-n auto`` (local-operator's do): it forks 2..8 interpreters,
    each importing the package. Cheap by contract, like :func:`_package_scripts`:
    a few small file reads, no pytest import; any failure means "no addopts".
    ``config_file`` (``-c FILE``) replaces the search, as it does in pytest;
    a relative one needs ``directory`` to resolve against.
    """
    if config_file:
        path = Path(config_file).expanduser()
        if not path.is_absolute():
            if not directory:
                return []
            path = Path(directory).expanduser() / path
        return _read_pytest_config(path, explicit=True) or []
    if not directory:
        return []
    try:
        current = Path(directory).expanduser().resolve()
    except (OSError, RuntimeError):
        return []
    for folder in (current, *current.parents):
        for name in _PYTEST_CONFIGS:
            found = _read_pytest_config(folder / name, explicit=False)
            if found is not None:
                return found
    return []


#: Effective xdist workers above this make even a targeted pytest heavy.
#: Manager decision (79, 2026-11-18 11:52Z, PR #4227): two workers are a
#: quick iteration; ``auto`` forks 2..8 interpreters, each importing the
#: package, which is the load the slot exists to serialise.
_PYTEST_LIGHT_MAX_WORKERS = 2


def _heavy_workers(value: str | None) -> bool:
    """True when an effective ``-n`` value exceeds :data:`_PYTEST_LIGHT_MAX_WORKERS`.

    ``auto``/``logical`` count as more. A value we cannot read (``-n "$N"``)
    counts as more too: a false negative is what the lease exists to prevent.
    """
    if value is None:
        return False
    try:
        return int(value) > _PYTEST_LIGHT_MAX_WORKERS
    except ValueError:
        return True


#: Set only inside :func:`serial_pytest_skips_queue`: read every pytest
#: the line itself spells as ``-n 0``.
_ASSUME_SERIAL_PYTEST: ContextVar[bool] = ContextVar("assume_serial_pytest", default=False)


def serial_pytest_skips_queue(command: str, memory_mb: float | None, cwd: str | None) -> bool:
    """Whether this exact heavy line would need no slot if its pytest had ``-n 0``.

    The classifier answers, over the whole line, so a hint built on it cannot be
    wrong about a directory target, a second heavy command or a declared
    ``memory_mb``. ``heavy run -- pytest ...`` takes a slot whatever it wraps.
    """
    if nests_lease(command):
        return False
    token = _ASSUME_SERIAL_PYTEST.set(True)
    try:
        return is_heavy(command, memory_mb, cwd=cwd) is None
    finally:
        _ASSUME_SERIAL_PYTEST.reset(token)


def _classify_pytest(
    args: list[str], cwd: str | None, env_addopts: list[str] | None = None
) -> str | None:
    """Heavy reason for a pytest run, or None.

    Policy (AGENTS.md "To wait for heavy work"; manager decision 79,
    2026-11-18 11:52Z, PR #4227): the EFFECTIVE worker count decides. A quick
    iteration (one file or node id) stays off the slot so it never queues
    behind a long run, but only while it really is
    small: local-operator's addopts say ``-n auto``, so a bare
    ``pytest tests/unit/x.py`` there forks up to 8 interpreters and IS heavy;
    ``-n 0`` keeps it light. In order:

    * ``--collect-only``/``--fixtures``/``--markers`` never run a test: light.
    * effective workers (the last ``-n`` across config addopts, then a
      ``PYTEST_ADDOPTS=`` prefix, then argv: pytest's own precedence;
      ``-p no:xdist`` serialises) above :data:`_PYTEST_LIGHT_MAX_WORKERS`, or
      ``auto``/``logical``: heavy. ``-c FILE`` picks the config read.
    * only test files or node ids (``x.py``, ``x.py::test``): light.
    * a directory target, or no target at all (the whole ``testpaths``), is
      heavy even serially and even with ``-k`` (manager decision, PR #4227
      R3): ``-k`` deselects AFTER collection, and collecting a tree imports
      every module in it, one interpreter's worth of the suite (node2,
      2026-11-18: ``pytest -q tests/unit`` ran with no slot).
    """
    env_addopts = env_addopts or []
    if any(arg in _PYTEST_INFO_FLAGS for arg in args):
        return None
    config = _pytest_addopts(cwd, _config_file_arg([*env_addopts, *args]))
    workers = _xdist_workers([*config, *env_addopts, *args])
    if _heavy_workers(workers) and not _ASSUME_SERIAL_PYTEST.get():
        return "pytest -n"
    targets: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
        elif arg.startswith("-"):
            skip = arg in _PYTEST_VALUE_OPTS or arg in ("-n", "--numprocesses")
        elif not arg.isdigit():
            # A bare number is an unknown plugin option's value (`--foo 2`),
            # never a test path worth classifying.
            targets.append(arg)
    if not targets:
        return "pytest (whole suite)"
    if any(not (t.split("::", 1)[0].endswith(".py")) for t in targets):
        return "pytest <directory>"
    return None


def is_heavy(
    command: str, memory_mb: float | None = None, cwd: str | None = None
) -> HeavyClass | None:
    """Classify a ``bash`` command as heavy (lease it) or not (run it now).

    Deliberately conservative: a false positive only queues a command behind a
    build, while a false negative is what the lease exists to prevent, yet a
    lease that queues `ls` would be disabled by the first operator it annoys.
    So only program families that measurably spend gigabytes are matched:
    bundlers (esbuild, vite/electron-vite build, webpack, rollup, next build),
    the TypeScript compiler, JS test runners (vitest, jest, node --test),
    package-manager build/test/typecheck scripts, nx/turbo build|test targets,
    pytest with more than two effective xdist workers (command line over the
    nearest config's ``addopts`` and a ``PYTEST_ADDOPTS=`` prefix), a directory
    or whole-suite pytest (``-k`` or not),
    ``affected_tests.py --run|--evidence``, ``make test*`` and
    ``cargo``/``go`` build|test, and native iOS builds: ``xcodebuild`` (not its
    print-only ``-version``/``-list``/``-showBuildSettings`` family),
    ``expo run:ios|prebuild``, ``pod install``/``pod-install`` and ``eas build
    --local`` (also under ``npx``/``pnpm exec``/``bundle exec``/``arch``).
    ``expo run:ios`` stays attached to Metro unless ``--no-bundler`` is given, so
    it holds its slot until stopped or timed out. ``$(…)``/backtick bodies are classified too,
    and never hide the command around them.

    The line is split into simple commands at ``; & | ( )``, ``&&``/``||`` and
    unquoted newlines, and a loop/branch body (``do``/``then``/``else``/``if``
    …) is classified by the command after its reserved word.

    Classified by what actually runs: wrappers (``cd x &&``, env assignments,
    ``timeout N``, ``nice``, ``taskset``, ``chrt``, ``prlimit``, ``xvfb-run``,
    ``corepack``, ``systemd-run … --``, ``scripts/run_bounded.py … --``,
    ``uv run``, ``npx``, ``pnpm exec|dlx``) are seen through, ``bash -c '…'``
    strings are classified, ``node <path>/.bin/<tool>`` is the tool, and a
    package-manager script is resolved through the nearest package.json under
    ``cwd`` (when given and readable): its body decides, and with no script of
    that name pnpm/yarn/bun run the binary, as ``exec`` would. Without
    ``cwd`` (or package.json) the script NAME decides.

    Watchers and servers are never heavy (``--watch``, ``tsc -w``, ``vitest
    watch|dev``, ``jest --watchAll``, ``esbuild --serve``, ``vite`` dev, and
    scripts named ``dev``/``serve``/``start``/``watch``/``*:watch``): they run
    until stopped, so a lease would pin the machine's slot for hours. A line
    that runs a heavy segment AND one of those (``pnpm build && pnpm dev``) is
    heavy with ``long_lived=True``: capped, but never leased.
    ``--help``/``--version`` anywhere is informational, never heavy.

    A caller-declared ``memory_mb`` at or above :data:`HEAVY_MEMORY_MB_THRESHOLD`
    is heavy regardless.
    """
    if memory_mb is not None and memory_mb >= HEAVY_MEMORY_MB_THRESHOLD:
        return HeavyClass(
            f"memory_mb={int(memory_mb)}",
            nests_lease=nests_lease(command),
            detaches=_DETACHES.search(command) is not None,
        )
    reason, long_lived = _unpack(_classify_command(command, cwd, 0))
    if reason is None:
        return None
    return HeavyClass(
        reason,
        long_lived=long_lived,
        polls_lease=polls_lease(command),
        narrow=reason in _NARROW_REASONS,
        nests_lease=nests_lease(command),
        detaches=_DETACHES.search(command) is not None,
    )


#: Words that leave the command's process tree or usually start a browser, whose
#: launcher detaches it. The lane's cap follows a child that left the GROUP by its
#: parent link; one whose parent then exits is re-parented to pid 1 and lost, and
#: a double fork can do that between two samples. Best effort: a browser started
#: from inside a script is only covered while its parent lives.
_DETACHES = re.compile(
    r"(?<![\w-])(?:setsid|nohup|disown|daemonize|launchctl|playwright|puppeteer|cypress"
    r"|chrom(?:e|ium)|chromedriver|geckodriver|selenium)(?![\w-])",
    re.IGNORECASE,
)


#: A command that takes the lease itself, or a nested runtime whose tools do.
_NESTS_LEASE = re.compile(
    r"(?:^|[\s;&|(`'\"])(?:\S*/)?(?:lop|lo|local-operator)(?=\s)[^;&|\n]*?"
    r"(?:\bservices\s+heavy\s+run|\bexec)\b"
)


def nests_lease(command: str) -> bool:
    """Whether ``command`` visibly starts another lease taker. Best effort.

    One hidden in a script is caught later: :func:`acquire` refuses a heavy job
    whose ancestor holds only a lane slot.
    """
    return _NESTS_LEASE.search(command) is not None


#: A lease READ: ``lop|lo|local-operator [options] services [heavy] status``.
_LEASE_READ = re.compile(
    r"(?:^|[\s;&|(`'\"])(?:\S*/)?(?:lop|lo|local-operator)(?=\s)[^;&|\n]*?"
    r"\bservices\s+(?:heavy\s+)?status\b"
)
#: A shell loop keyword in command position: start of a line, or after a
#: separator, newline, brace, ``!``, quote, ``do``/``then``/``else``/``elif``,
#: so an argument that merely reads ``for`` is not one.
_SHELL_LOOP = re.compile(
    r"(?:^|[;&|(){!`'\"\n]|\b(?:do|then|else|elif)\b)[ \t]*(?:while|until|for)\s"
)


def polls_lease(command: str) -> bool:
    """Whether ``command`` reads the heavy-job lease from inside a shell loop.

    A leased command holds a slot for its whole life, so a loop that waits for
    the slot to free (``while lop services status | grep "1/1 slots held"; do
    sleep 50; done; vitest run``) waits for ITSELF. Only a loop counts: one
    status read beside a heavy command (``lop services status; pytest -n 4``)
    returns at once and is harmless, so the read must come AFTER a loop keyword.

    Best effort, not a parser: it can still refuse an unrelated loop that
    follows a loop keyword and a status read in one line (the refusal says to
    split the call), and it does not see a renamed or variable binary
    (``$LOP services status``), ``watch lop services status`` or a script that
    shells out to ``lop``.
    """
    return any(
        _LEASE_READ.search(command, loop.end() - 1) is not None
        for loop in _SHELL_LOOP.finditer(command)
    )


# -- slot sizing ------------------------------------------------------------


def auto_slot_count(total_mb: int | None, available_mb: int | None) -> int:
    """Slots for ``slots: 0``: 1 on ≤16 GB hosts, else one per 8 GB available, max 4.

    Unmeasurable memory means one slot: the safe answer, never a guess upward.
    Available (not total) memory above the small-host line, because a large
    host already crowded by other work should not admit four builds.
    """
    if total_mb is None or total_mb <= _SINGLE_SLOT_MAX_TOTAL_MB or available_mb is None:
        return 1
    return max(1, min(_MAX_SLOTS, available_mb // _MB_PER_SLOT))


def resolve_slot_count(configured: Any) -> int:
    """The slot count for a configured value; non-positive or bad means auto.

    Clamped to ``_MAX_SLOTS``: more parallel builds than the largest auto size
    is the failure this module prevents, not a tuning choice.
    """
    if isinstance(configured, int) and not isinstance(configured, bool) and configured > 0:
        return min(configured, _MAX_SLOTS)
    from local_operator import memory_guard

    return auto_slot_count(
        memory_guard._total_memory_mb(),
        memory_guard._available_memory_mb(memory_guard._default_runner),
    )


@dataclass(frozen=True)
class Settings:
    enabled: bool
    slots: int
    wait_seconds: float
    #: The queue bound of a command waiting as a background job.
    background_wait_seconds: float = BACKGROUND_WAIT_SECONDS_DEFAULT


def _env_number(name: str, default: float, low: float, high: float) -> float:
    """A finite env number in ``[low, high]``, else ``default``.

    ``inf`` once crashed every heavy call (``int(inf)`` raised OverflowError,
    PR #4104 R4), and ``nan`` compares false to everything, so both are
    rejected explicitly instead of trusting comparisons.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value) or not low <= value <= high:
        return default
    return value


def is_enabled() -> bool:
    """Read only the ``bash.heavy_jobs.enabled`` switch LIVE.

    Guards ``ConfigManager`` with ``shell_env._config_file_is_unreadable`` so
    pre-execution readers never quarantine a malformed ``config.yml`` aside
    (``config.yml.bad.<ts>``) before ``shell_env``'s strict-mode policy loader
    observes it. Never calls ``resolve_slot_count()`` (which may shell out to
    ``vm_stat`` on macOS), so callers on the event loop stay non-blocking.
    """
    enabled: Any = HEAVY_JOBS_ENABLED_DEFAULT
    try:
        from local_operator.config import CONFIG_FILE_NAME, ConfigManager
        from local_operator.paths import config_dir
        from local_operator.tools.shell_env import _config_file_is_unreadable

        if _config_file_is_unreadable(config_dir() / CONFIG_FILE_NAME):
            return HEAVY_JOBS_ENABLED_DEFAULT
        config = ConfigManager(config_dir())
        enabled = config.get_nested_value(HEAVY_JOBS_ENABLED_PATH, enabled)
    except Exception:  # noqa: BLE001 - config trouble must never block a command
        pass
    return enabled if isinstance(enabled, bool) else HEAVY_JOBS_ENABLED_DEFAULT


def configured_settings() -> Settings:
    """Read the switch LIVE (fresh ConfigManager) and the two env overrides.

    A broken ``config.yml`` or a malformed override must never stop a command,
    so any read failure or wrongly typed value falls back to the default.
    """
    enabled = is_enabled()
    # Slots: 0 = auto, 1.._MAX_SLOTS as given; anything else is auto.
    slots = int(_env_number(HEAVY_JOBS_SLOTS_ENV, HEAVY_JOBS_SLOTS_DEFAULT, 0, _MAX_SLOTS))
    wait = _env_number(
        HEAVY_JOBS_WAIT_SECONDS_ENV, HEAVY_JOBS_WAIT_SECONDS_DEFAULT, *_WAIT_SECONDS_RANGE
    )
    background = _env_number(
        HEAVY_JOBS_WAIT_SECONDS_ENV, BACKGROUND_WAIT_SECONDS_DEFAULT, *_WAIT_SECONDS_RANGE
    )
    return Settings(
        enabled=enabled,
        slots=resolve_slot_count(slots),
        wait_seconds=wait,
        background_wait_seconds=background,
    )


def lease_dir() -> Path:
    """``<config_dir>/run/heavy-jobs``: shared by every session of this config."""
    from local_operator.paths import config_dir

    return config_dir() / "run" / "heavy-jobs"


# -- the lease ----------------------------------------------------------------


def _pid_alive(pid: int) -> bool:
    from local_operator.procstate import pid_liveness

    # Doubt counts as alive: naming a holder that just died is harmless, while
    # hiding a live one would misreport who is using the machine.
    return pid_liveness(pid) is not False


def _group_alive(pgid: int) -> bool:
    if pgid <= 1:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True  # EPERM: it exists, it is just not ours to signal
    return True


#: How often :meth:`Lease.wait_unshared` re-checks who shares the lock.
_SHARERS_POLL_S = 0.2


def _fd_holds_lock(pid: int, fd_name: str) -> bool:
    """Whether ``/proc/<pid>/fd/<fd_name>`` carries a granted flock (its fdinfo says so).

    The kernel lists a lock in an fd's ``fdinfo`` only for the OPEN FILE
    DESCRIPTION that holds it, so the slot holder's duplicates (the leased
    command's, a nested ``heavy run`` payload's) show it, while a waiter's own
    probe open of the same file (no lock) does not. Unreadable means "assume
    it holds": this only ever makes a release wait, never frees a held slot.
    """
    try:
        with open(f"/proc/{pid}/fdinfo/{fd_name}", encoding="ascii", errors="replace") as fh:
            return any(line.startswith("lock:") for line in fh)
    except OSError:
        return True


def _boot_seconds() -> float | None:
    """Seconds since boot on ``CLOCK_BOOTTIME`` (the clock ``/proc/<pid>/stat``
    start times count on); None where there is no such clock (macOS)."""
    clock = getattr(time, "CLOCK_BOOTTIME", None)
    if clock is None:
        return None
    try:
        return time.clock_gettime(clock)
    except OSError:
        return None


def _unseen_may_hold(pid: int, since_boot: float | None) -> bool:
    """Whether an fd-unreadable ``pid`` must be assumed to hold the lock.

    Only this user's processes (another user's cannot have been passed this
    user's descriptor), never a zombie (it closed every fd as it exited, and
    its fd dir reads EACCES too: 282 of them on one host), and, given
    ``since_boot`` (when the lock was taken, on :func:`_boot_seconds`), never a
    process started before then: a passed-down descriptor reaches only
    processes forked after the take, and without this filter a long-lived
    non-dumpable process of the user's own (systemd's ``(sd-pam)``) would read
    as a sharer on every release. Unreadable facts answer True (fail closed).
    """
    try:
        # ``os.geteuid`` is POSIX-only; read here, inside the try, so the
        # cross-platform probe (``static.posix_attributes``) sees it guarded.
        # Only reached on the /proc branch, i.e. Linux, where it always exists.
        if os.stat(f"/proc/{pid}").st_uid != os.geteuid():
            return False
        with open(f"/proc/{pid}/stat", "rb") as fh:
            fields = fh.read().rsplit(b")", 1)[1].split()
    except FileNotFoundError:
        return False  # gone: holds nothing
    except (OSError, IndexError):
        return True
    if fields[:1] in ([b"Z"], [b"X"]):
        return False
    if since_boot is None:
        return True
    try:
        started = int(fields[19]) / os.sysconf("SC_CLK_TCK")
    except (IndexError, ValueError, OSError):
        return True
    # A second of slack, on the side of counting it: tick rounding, and the
    # Lease is built just after the flock it records.
    return started >= since_boot - 1.0


def lock_sharers(
    fd: int, path: Path, exclude: Iterable[int] = (), since_boot: float | None = None
) -> set[int] | None:
    """Pids OTHER than ``exclude`` holding the lock ``fd`` holds on ``path``; None if unknowable.

    Linux: every ``/proc/<pid>/fd`` entry on the same (device, inode) whose
    fdinfo shows the lock (:func:`_fd_holds_lock`); a name filter on the link
    target first, so the scan stats only candidate entries, not every fd on
    the host. Another user's processes are skipped: a descriptor this user's
    lease passed down stays with this user's processes (a setuid exec is the
    exception, and is not a heavy payload). A live process of THIS user whose
    fd directory cannot be read (non-dumpable: ``prctl(PR_SET_DUMPABLE, 0)``
    or a setgid exec makes it root-owned), started at or after ``since_boot``
    (the take, see :func:`_unseen_may_hold`), counts as a sharer, unseen: it
    may hold the lock, so the answer fails closed and a release waits out its
    bound rather than free the slot under it (PR #5071 S2-2). macOS:
    ``lsof -t <path>``, which lists any opener (a waiter's brief probe
    included), so the answer there can only over-count. None when neither is
    available.
    """
    skip = set(exclude)
    try:
        mine = os.fstat(fd)
    except OSError:
        return None
    key = (mine.st_dev, mine.st_ino)
    proc = Path("/proc")
    if (proc / "self" / "fd").is_dir():
        found: set[int] = set()
        try:
            entries = list(os.scandir(proc))
        except OSError:
            return None
        for entry in entries:
            if not entry.name.isdigit() or int(entry.name) in skip:
                continue
            pid = int(entry.name)
            base = f"/proc/{pid}/fd"
            try:
                names = os.listdir(base)
            except PermissionError:
                # Unreadable: ours, alive and new enough means assume it holds.
                if _unseen_may_hold(pid, since_boot):
                    found.add(pid)
                continue
            except OSError:
                continue
            for name in names:
                try:
                    if os.path.basename(os.readlink(f"{base}/{name}")) != path.name:
                        continue
                    other = os.stat(f"{base}/{name}")
                except OSError:
                    continue
                if (other.st_dev, other.st_ino) == key and _fd_holds_lock(pid, name):
                    found.add(pid)
                    break
        return found
    import shutil
    import subprocess

    # /usr/sbin is often off a launchd/agent PATH; the guardian looks there
    # too. Without lsof the answer is None, which holds the slot to the
    # bound (fail closed, but every stop then waits it out: PR #5071 S2-5).
    lsof = shutil.which("lsof") or (
        "/usr/sbin/lsof" if os.access("/usr/sbin/lsof", os.X_OK) else None
    )
    if lsof is None:
        return None
    try:
        done = subprocess.run(
            [lsof, "-t", str(path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    pids = {int(word) for word in done.stdout.split() if word.isdigit()}
    if done.returncode != 0 and not pids:
        # lsof exits 1 both for "nobody has it open" and for its own errors;
        # anything on stderr is the latter.
        return set() if not done.stderr.strip() else None
    return pids - skip


class Lease:
    """One held slot. Release exactly once; closing the fd drops the flock."""

    def __init__(
        self,
        slot: int,
        fd: int,
        record_path: Path,
        record: dict[str, Any],
        audit: dict[str, Any] | None = None,
    ):
        self.slot = slot
        #: Taken in the small-job lane: the holder must enforce ``memory_mb``.
        self.lane = slot >= _LANE_BASE
        mb = record.get("memory_mb")
        self.memory_mb: int | None = mb if isinstance(mb, int) else None
        self._fd: int | None = fd
        self._record_path = record_path
        self._record = record
        # The heavy_audit fields this lease carries into its ``release`` line
        # (pid/session/label/memory_mb), plus the monotonic take time for
        # ``held_s``. None for a Lease built without auditing (tests).
        self._audit = audit
        self._taken = time.monotonic()
        #: The take on the clock process start times use (:func:`lock_sharers`'
        #: ``since_boot``). It reaches processes that INHERITED the lock
        #: descriptor after the take: only one started after it can have. A
        #: descriptor passed deliberately to an OLDER process (``SCM_RIGHTS``,
        #: ``pidfd_getfd``) is not covered; that is accepted (PR #5071 S3-2).
        self.taken_boot = _boot_seconds()

    @property
    def held(self) -> bool:
        return self._fd is not None

    @property
    def held_seconds(self) -> float:
        return time.monotonic() - self._taken

    def fileno(self) -> int | None:
        """The lock descriptor, for the spawn's ``pass_fds`` (None once released).

        The command inherits a duplicate so the flock outlives a harness that
        dies mid-build (see the module docstring); the harness's own
        :meth:`release` still frees the slot for every duplicate.
        """
        return self._fd

    def note_pgid(self, pgid: int | None) -> None:
        """Record the spawned group once known, so status can name the command."""
        if self._fd is None or pgid is None:
            return
        self._record["pgid"] = pgid
        _write_record(self._record_path, self._record)

    def marker(self) -> str | None:
        """The :data:`HEAVY_LEASE_INHERITED_ENV` value for a child given :meth:`fileno`."""
        return None if self._fd is None else f"{self.slot}:{self._fd}"

    def wait_unshared(self, timeout: float, *, sleep: Callable[[float], Any] = time.sleep) -> bool:
        """Block until no OTHER process holds this slot's lock; False if ``timeout`` ran out.

        For a holder that must not :meth:`release` (``LOCK_UN``, which frees
        the slot for every duplicate) while something it started still runs on
        the slot: the bash tool's stop of a heavy call with no scope to kill
        (macOS, ``bash.heavy_jobs.scope=false``, a failed probe) kills only the
        shell's group, and a nested ``heavy run`` payload in its own session
        keeps going until that run's guardian stops it (up to
        :data:`heavy_scope.SIGNAL_GRACE_S` + its SIGKILL). Releasing at the
        shell's death handed the slot to the next job beside the live payload
        (PR #5071 S-1: 10.0 s of overlap). When nobody's holders can be read
        (:func:`lock_sharers` is None) it waits out the whole ``timeout``:
        the bound is the guardian's own, so the payload is gone by then.
        """
        fd = self._fd
        if fd is None:
            return True
        path = self._record_path.with_name(f"slot-{self.slot}.lock")
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            sharers = lock_sharers(fd, path, exclude=(os.getpid(),), since_boot=self.taken_boot)
            if sharers is not None and not sharers:
                return True
            if time.monotonic() >= deadline:
                return False
            sleep(min(_SHARERS_POLL_S, max(0.0, deadline - time.monotonic())))

    def __del__(self) -> None:
        # Safety net only: every caller releases explicitly. A Lease dropped on
        # an unexpected path must not keep the machine's slot until exit.
        self.release()

    def release(self, exit_code: int | None = None, extra: Mapping[str, Any] | None = None) -> None:
        """Free the slot; ``exit_code`` is the command's, for the audit line.

        A negative ``exit_code`` (asyncio/Popen's ``-N``, "killed by signal N")
        is logged as the shell's ``128 + N`` — see :func:`shell_exit_code` —
        so the trail reads the same whichever path held the slot.

        ``extra`` adds fields to the ``release`` row (``heavy run``'s scope
        evidence: unit, result, memory peak or sampled maximum with its
        ``peak_source`` (``none`` when no figure exists, so the dropped-None
        row still says so), linger, containment, whether teardown was proven —
        see :mod:`local_operator.heavy_scope`). They are
        appended as new top-level keys so existing readers, which look up the
        fields they know and render the rest generically
        (:func:`heavy_audit.describe`), keep working; a key that collides with
        a core field (``slot``, ``held_s``, ``exit``, ``pid`` …) is ignored so
        evidence can never overwrite the lease's own record.
        """
        fd, self._fd = self._fd, None
        if fd is None:
            return
        # Remove the record BEFORE dropping the lock, so the next holder's
        # fresh record can never be deleted by our late unlink.
        try:
            self._record_path.unlink()
        except OSError:
            pass
        # LOCK_UN, not just close: the command (and anything it left behind)
        # holds a duplicate of this description, and closing ours alone would
        # leave the slot locked by that copy. An explicit unlock releases the
        # lock for every duplicate at once.
        if fcntl is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass
        # Logged only AFTER the unlock: the audit append must never lengthen
        # how long the slot is held (heavy_audit "CONSTRAINTS"). The next
        # holder's ``take`` may therefore precede this line by microseconds;
        # serialization is proved by intervals (take ts + waited, release ts -
        # held_s), not by line order.
        if self._audit is not None:
            core: dict[str, Any] = {
                "slot": self.slot,
                "held_s": round(time.monotonic() - self._taken, 3),
                "exit": shell_exit_code(exit_code),
                **self._audit,
            }
            reserved = {*core, "ts", "event"}
            added = {k: v for k, v in (extra or {}).items() if k not in reserved}
            # `exit` is ALWAYS on the row: null with a reason when the caller
            # does not know it, never a missing key that reads like success.
            if core["exit"] is None and not isinstance(added.get("exit_unknown"), str):
                added["exit_unknown"] = EXIT_NOT_REPORTED
            if core["exit"] is not None:
                added.pop("exit_unknown", None)
            # A raw -N is "killed by signal N": say which, beside 128 + N.
            if isinstance(exit_code, int) and exit_code < 0 and "signal" not in added:
                added["signal"] = signal_name(-exit_code)
            keep_null = ["exit"]
            if "oom_kills" in added:
                # Same rule for an UNKNOWN oom count (the cgroup was removed
                # before memory.events was read): null plus why, not dropped.
                keep_null.append("oom_kills")
                if added["oom_kills"] is None and not isinstance(
                    added.get("oom_kills_unknown"), str
                ):
                    added["oom_kills_unknown"] = OOM_KILLS_NOT_READ
                if added["oom_kills"] is not None:
                    added.pop("oom_kills_unknown", None)
            heavy_audit.record(
                self._record_path.parent, "release", keep_null=keep_null, **core, **added
            )


class InheritedLease:
    """A slot held by an ANCESTOR, proved through the lock descriptor it passed down.

    Shaped like :class:`Lease` (``slot``, ``held``, ``fileno``, ``note_pgid``,
    ``release``, ``marker``) so the bash tool and ``heavy run`` spawn under it
    with their ordinary code, but it owns nothing. ``release`` must never
    unlock: the descriptor is the ancestor's own open file description, and
    ``LOCK_UN`` on it would free the ANCESTOR's slot while its command is still
    running. The ancestor's release (or the last copy closing) frees the slot,
    exactly as before, and its record stays the one ``status`` shows.
    """

    def __init__(self, slot: int, fd: int, holder: Holder):
        self.slot = slot
        self._fd = fd
        #: The ancestor's slot record, for the note and the audit line.
        self.holder = holder

    @property
    def held(self) -> bool:
        return True

    def fileno(self) -> int:
        """The inherited descriptor, passed on so a deeper descendant can verify too."""
        return self._fd

    def note_pgid(self, pgid: int | None) -> None:
        """No-op: the record is the ancestor's, and names the ancestor's group."""

    def release(self, exit_code: int | None = None, extra: Mapping[str, Any] | None = None) -> None:
        """No-op, deliberately (see the class docstring)."""

    def marker(self) -> str:
        return f"{self.slot}:{self._fd}"


def _slot_holder(directory: Path, slot: int) -> Holder | None:
    return next((holder for holder in read_holders(directory) if holder.slot == slot), None)


def inherited_lease(
    directory: Path, environ: Mapping[str, str] | None = None
) -> InheritedLease | None:
    """The ancestor's slot this process runs under, or None to queue normally.

    :data:`HEAVY_LEASE_INHERITED_ENV` is a claim, not a credential, so every
    step below must hold or the marker is ignored (a spoofed or stale marker
    therefore only queues, as if it were absent):

    1. it parses as ``<slot>:<fd>``;
    2. ``fstat(fd)`` is ``slot-<slot>.lock`` in ``directory`` (same device and
       inode): a closed fd, a recycled fd number, or an fd to any other file
       fails here;
    3. the slot has a live holder record: :meth:`Lease.release` unlinks the
       record BEFORE it unlocks, so a lease already released fails here
       without the lock being touched; and that record's ``pid`` is NOT this
       process. A process is never its own ancestor, but its own
       :class:`Lease` passes steps 2 and 4 (its fd is that lock, and a flock
       on its own description is a no-op). A bare marker reaches a process
       routinely (a Python or JVM runner in between keeps the environment and
       drops the fd), so once the ancestor has released and this process's
       own later lease lands on the same fd number, the marker would
       otherwise wave a second heavy job past the queue (PR #4351 R1).
       Every genuine descendant checks against someone else's record: the
       bash tool's command, or ``heavy run``'s child, has its own pid, and a
       nested runtime's record names the outer harness. Subagents share their
       runtime's pid, so a runtime whose bash tool finds its OWN pid on the
       slot is looking at a sibling session's lease, never an ancestor's;
    4. ``flock(fd, LOCK_EX | LOCK_NB)`` succeeds. flock locks belong to the
       open file DESCRIPTION, so on the holder's own description (inherited
       through fork/exec) this is a no-op that succeeds, while a description
       opened separately (a process opening the lock file itself) is refused
       by the real holder's lock. This is the step that proves the ancestor's
       lease is the one held;
    5. the same record is still there afterwards. If the ancestor released
       between 3 and 4, step 4 may have RE-TAKEN the freed lock on the shared
       description; it is unlocked again (what the ancestor's release was
       doing anyway) and the marker refused, so no slot is ever held without
       a record. The unlock happens ONLY when ``slot-<i>.json`` is provably
       gone: a mismatch can also be a failed read (``read_holders`` skips a
       file it cannot read or parse), and a record still on disk means the
       ancestor has not reached its ``LOCK_UN`` yet (release unlinks first),
       so step 4 was a no-op on a lock it still holds and unlocking would free
       its slot mid-build (PR #4351 M1). That case is refused untouched.
    """
    if fcntl is None:
        return None
    value = (os.environ if environ is None else environ).get(HEAVY_LEASE_INHERITED_ENV, "")
    match = _INHERITED_MARKER.fullmatch(value.strip())
    if match is None:
        return None
    slot, fd = int(match.group(1)), int(match.group(2))
    try:
        held = os.fstat(fd)
        lock = os.stat(directory / f"slot-{slot}.lock")
    except (OSError, OverflowError, ValueError):
        return None
    if not stat.S_ISREG(held.st_mode) or (held.st_dev, held.st_ino) != (lock.st_dev, lock.st_ino):
        return None
    before = _slot_holder(directory, slot)
    # Refused BEFORE the flock probe, so this process's own lease is never
    # touched (step 3 above).
    if before is None or before.pid == os.getpid():
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return None
    after = _slot_holder(directory, slot)
    if after is None or (after.pid, after.started_at) != (before.pid, before.started_at):
        if _record_gone(directory, slot):
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        return None
    return InheritedLease(slot, fd, after)


def _record_gone(directory: Path, slot: int) -> bool:
    """True only when ``slot-<slot>.json`` is provably absent (step 5 above).

    Any other ``lstat`` failure counts as present: the one effect of a False
    here is leaving a lock alone, and that is the safe side when the answer
    is unknown.
    """
    try:
        os.lstat(directory / f"slot-{slot}.json")
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def export_marker(env: MutableMapping[str, str], lease: Lease | InheritedLease | None) -> None:
    """Name the lock a child inherits in its ``env``; clear any marker otherwise.

    Call it only with a lease whose :meth:`~Lease.fileno` the child really gets
    (``pass_fds``). Clearing matters as much as setting: a marker inherited
    from this process's own ancestry would otherwise reach a child that does
    NOT get the descriptor, where it can only fail verification.
    """
    marker = lease.marker() if lease is not None else None
    if marker is None:
        env.pop(HEAVY_LEASE_INHERITED_ENV, None)
    else:
        env[HEAVY_LEASE_INHERITED_ENV] = marker


def record_nested(
    directory: Path, inherited: InheritedLease, *, session_id: str = "", label: str
) -> None:
    """Append the ``nested`` audit line: a descendant ran under its ancestor's slot.

    No ``take``/``release`` pair: the slot changed hands with no one, so the
    trail's serialization proof (every take released before the next) is
    unaffected; ``holder`` names the ancestor whose ``take`` covers this.
    """
    heavy_audit.record(
        directory,
        "nested",
        slot=inherited.slot,
        pid=os.getpid(),
        session=session_id or None,
        label=label,
        holder=inherited.holder.pid,
    )


def nested_line(inherited: InheritedLease) -> str:
    """The one visible note for a command that runs under an ancestor's slot."""
    return (
        f"running under heavy-job slot {inherited.slot}, already held by an ancestor"
        f" ({describe_holders([inherited.holder])}); not queueing for another"
    )


#: A session id as it may appear in a path component: the harness's ids are
#: 12 hex digits; anything else (``..``, a slash, a forged value from a
#: caller's environment) is never joined onto the sessions directory.
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
#: How many delegation hops :func:`session_owner` follows; real chains are 1-3.
_OWNER_MAX_DEPTH = 8
#: The longest subagent label kept on a holder row (one status line).
_AGENT_LABEL_MAX = 60


#: The ``origin`` of a delegated session's ``origin.json``. Only this kind of
#: ``parent`` is a delegation: a fork (``origin: fork``, including a session
#: the mesh moved, network/mobility.py) also names a ``parent`` but is its own
#: top-level session (the rule guardrails/evidence.py's subagent tree uses).
_ORIGIN_SUBAGENT = "subagent"


def _origin(config: Path, session_id: str) -> dict[str, Any]:
    """``<config>/sessions/<id>/origin.json`` as a dict; ``{}`` on any problem.

    Read through :func:`guardrails.provenance.read_origin`: ``O_NOFOLLOW``,
    ``O_NONBLOCK``, regular files only and size-capped, because a caller
    waiting for the slot reads it (PR #5071 S-4: ``read_text()`` followed a
    symlink, blocked forever on a FIFO and had no size cap). Imported lazily:
    the guardrail module is large and only this best-effort lookup needs it.
    """
    if not _SESSION_ID.fullmatch(session_id):
        return {}
    from local_operator.guardrails.provenance import read_origin

    try:
        raw = read_origin(config, session_id)
    except Exception:  # noqa: BLE001 - the owner is evidence, never a gate
        return {}
    return raw if isinstance(raw, dict) else {}


def _delegator(origin: Mapping[str, Any], session_id: str) -> str | None:
    """The session that DELEGATED ``session_id`` (``origin: subagent`` only), else None."""
    if origin.get("origin") != _ORIGIN_SUBAGENT:
        return None
    parent = origin.get("parent")
    if not isinstance(parent, str) or not _SESSION_ID.fullmatch(parent) or parent == session_id:
        return None
    return parent


def session_owner(config: Path, session_id: str) -> tuple[str, str]:
    """``(top-level session id, subagent label)`` for ``session_id``; ``("", "")`` if top-level.

    Read from the ``origin.json`` each delegated session directory carries
    (``{"origin": "subagent", "label": ..., "parent": <id>}``, see
    ``divergence.origin_parent_session_id``), following ``parent`` only while
    the hop is a delegation (``origin == "subagent"``) and stopping at the
    first session that is not one: a fork, or a session the mesh moved, names
    a ``parent`` too but is its own owner, never "subagent of" its source.
    Best-effort and bounded: an unreadable marker, a cycle or
    :data:`_OWNER_MAX_DEPTH` hops stops at the last id reached, and every
    failure means "not known", never an error on the lease path. The label is
    whitespace-collapsed and cut to :data:`_AGENT_LABEL_MAX` characters; it
    is the delegator's own short task name, not command text.
    """
    if not session_id:
        return "", ""
    first = _origin(config, session_id)
    parent = _delegator(first, session_id)
    if parent is None:
        return "", ""
    label = first.get("label")
    label = " ".join(label.split())[:_AGENT_LABEL_MAX] if isinstance(label, str) else ""
    label = "".join(ch for ch in label if ch.isprintable())
    owner, seen = parent, {session_id, parent}
    for _ in range(_OWNER_MAX_DEPTH):
        up = _delegator(_origin(config, owner), owner)
        if up is None or up in seen:
            break
        seen.add(up)
        owner = up
    return owner, label


def _owner_of(directory: Path, session_id: str) -> tuple[str, str]:
    """:func:`session_owner` for a lease ``directory``; never raises.

    The lease dir is ``<config>/run/heavy-jobs`` and the sessions it serves
    live under that same config, so the owner is read from there.
    """
    try:
        return session_owner(directory.parent.parent, session_id)
    except Exception:  # noqa: BLE001 - the owner is evidence, never a gate
        return "", ""


def _write_record(path: Path, record: dict[str, Any]) -> None:
    try:
        atomic_write_text(path, json.dumps(record))
    except OSError:
        # The record is advisory; a failed write only costs a waiter the name.
        # The writer has already removed its own temp.
        pass


def try_acquire(
    directory: Path,
    slots: int,
    *,
    session_id: str = "",
    command: str = "",
    pid: int | None = None,
    waited_s: float = 0.0,
    memory_mb: int | None = None,
    label: str | None = None,
    owner: tuple[str, str] | None = None,
    lane: bool = False,
    first: str = "",
) -> Lease | None:
    """Take a free slot without waiting, or return None when all are held.

    The raw take: it neither stands in line nor checks memory, which is
    :func:`acquire`'s job. ``lane`` tries the small-job slots instead of the
    ``slots`` full ones.

    Every take is appended to the audit trail (:mod:`local_operator.heavy_audit`)
    with ``waited_s`` (the caller's time in the queue) and the ``memory_mb``
    ceiling; a slot whose previous holder died without releasing is logged as
    ``stale-reclaim`` first. ``label`` overrides the one derived from
    ``command`` (see :meth:`HeavyClass.label`). ``owner`` is ``session_id``'s
    :func:`session_owner`, looked up here when not given (:func:`acquire`
    looks it up once for its whole wait).
    """
    if fcntl is None:
        return None
    label = label or heavy_audit.command_label(command)
    # Looked up BEFORE any slot is locked (PR #5071 S-4): this reads files
    # under the sessions directory, and no file read may lengthen how long a
    # slot is held, or hold one while it waits.
    owner_id, agent_label = owner if owner is not None else _owner_of(directory, session_id)
    directory.mkdir(parents=True, exist_ok=True)
    indexes = range(_LANE_BASE, _LANE_BASE + _LANE_SLOTS) if lane else range(max(1, slots))
    for slot in indexes:
        lock_path = directory / f"slot-{slot}.lock"
        # Read-only: flock needs no write access (Linux and macOS), and the
        # leased command inherits this descriptor, so a sandboxed read-tier
        # shell must not get a writable fd outside its sandbox (PR #4104 R2-2).
        fd = os.open(lock_path, os.O_RDONLY | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            continue
        record_path = directory / f"slot-{slot}.json"
        holder_pid = pid if pid is not None else os.getpid()
        # A record still on disk while the flock was free means its holder
        # never ran release() (which unlinks before unlocking): it was killed
        # and the kernel dropped the lock. Logged here, at the overwrite, not
        # in read_holders: that skip happens on every status read, and a
        # status read must never write.
        _audit_stale(directory, record_path, slot, holder_pid)
        record = {
            "slot": slot,
            "pid": holder_pid,
            "session_id": session_id,
            "owner_session_id": owner_id,
            "agent_label": agent_label,
            # The label, never the command line: this file is readable by the
            # user's other processes and printed by every status surface, and
            # a heavy command line routinely carries a token (PR #4264 Q3).
            "command": label[:PREVIEW_CHARS],
            "started_at": time.time(),
            "pgid": None,
            # What the lane's arithmetic charges this holder (:func:`_fits`).
            "memory_mb": memory_mb,
            "first": first,
        }
        _write_record(record_path, record)
        audit = {
            "pid": holder_pid,
            "session": session_id or None,
            "owner": owner_id or None,
            "agent_label": agent_label or None,
            "label": label,
            "memory_mb": memory_mb,
        }
        heavy_audit.record(
            directory,
            "take",
            slot=slot,
            waited_s=round(waited_s, 3),
            first=first or None,
            **audit,
        )
        return Lease(slot, fd, record_path, record, audit)
    return None


#: ``exit_unknown`` on a release row whose caller passed no exit code.
EXIT_NOT_REPORTED = "not-reported"
#: ``oom_kills_unknown`` when a caller recorded the key with no value and no reason.
OOM_KILLS_NOT_READ = "not-read"


def signal_name(signum: int) -> str:
    """``SIGKILL`` for 9; ``SIG<N>`` for a number this platform does not name."""
    import signal

    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"SIG{int(signum)}"


def shell_exit_code(returncode: int | None) -> int | None:
    """``-N`` ("killed by signal N", asyncio/Popen) as the shell's ``128 + N``.

    The audit trail's one convention for ``exit``: the ``bash`` tool hands
    ``Lease.release`` the raw asyncio returncode (``-9``) while ``heavy run``
    already converts to ``137``; normalizing at the single write site keeps
    both paths comparable (PR #4264 R3). Idempotent for non-negative codes.
    """
    if isinstance(returncode, int) and returncode < 0:
        return 128 - returncode
    return returncode


def _audit_stale(directory: Path, record_path: Path, slot: int, new_pid: int) -> None:
    """Log ``stale-reclaim`` for a dead holder's leftover record; best-effort.

    Runs AFTER the slot's flock is taken, so nothing may escape it: an
    exception here would leave ``try_acquire`` holding an fd it never wraps in
    a Lease, i.e. a slot locked until this process exits (PR #4264 R1 — a
    hand-edited or corrupt record's ``started_at: 1e999`` made ``float``
    overflow). The record is evidence, never a gate.
    """
    try:
        _audit_stale_unguarded(directory, record_path, slot, new_pid)
    except Exception:  # noqa: BLE001 - see docstring
        pass


def _audit_stale_unguarded(directory: Path, record_path: Path, slot: int, new_pid: int) -> None:
    try:
        raw = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(raw, dict):
        return
    started = raw.get("started_at")
    heavy_audit.record(
        directory,
        "stale-reclaim",
        slot=slot,
        pid=raw.get("pid") if isinstance(raw.get("pid"), int) else None,
        session=str(raw.get("session_id") or "") or None,
        label=heavy_audit.command_label(str(raw.get("command") or "")),
        held_s=(
            round(max(0.0, time.time() - float(started)), 3)
            if isinstance(started, (int, float))
            else None
        ),
        reclaimed_by=new_pid,
    )


def read_holders(directory: Path, slots: int | None = None) -> list[Holder]:
    """Live holders from the slot records; stale records are skipped.

    A record is live while its harness ``pid`` OR its command's ``pgid`` is
    alive: a harness killed mid-build leaves its record behind, and the build
    still holds the slot through its inherited descriptor, so it is still the
    holder a waiter must be told about.

    Reads JSON only and never probes the flock, so it is cheap enough for a
    status command and cannot disturb a holder.
    """
    holders: list[Holder] = []
    try:
        paths = sorted(directory.glob("slot-*.json"))
    except OSError:
        return holders
    for path in paths:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            slot = int(raw["slot"])
            pid = int(raw["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if slots is not None and slot >= slots:
            continue
        pgid = raw.get("pgid")
        memory_mb = raw.get("memory_mb")
        harness_alive = _pid_alive(pid)
        if not harness_alive and not (isinstance(pgid, int) and _group_alive(pgid)):
            continue
        holders.append(
            Holder(
                slot=slot,
                pid=pid,
                session_id=str(raw.get("session_id") or ""),
                # Re-labelled on read: a record written by an older lop holds
                # the raw 80-char preview, and a holder outlives an upgrade.
                # command_label is idempotent on labels, so new records pass
                # through unchanged.
                command=_holder_label(raw.get("command")),
                started_at=float(raw.get("started_at") or 0.0),
                pgid=pgid if isinstance(pgid, int) else None,
                harness_alive=harness_alive,
                owner_session_id=str(raw.get("owner_session_id") or ""),
                agent_label=str(raw.get("agent_label") or ""),
                memory_mb=(
                    memory_mb
                    if isinstance(memory_mb, int)
                    and not isinstance(memory_mb, bool)
                    and memory_mb > 0
                    else None
                ),
                first=str(raw.get("first") or ""),
            )
        )
    return holders


def _holder_label(command: Any) -> str:
    """A record's ``command`` as a label; ``""`` when the record named none."""
    text = str(command or "").strip()
    return heavy_audit.command_label(text) if text else ""


def describe_holders(holders: Iterable[Holder]) -> str:
    """``<session or pid N> (<command>)`` for each holder, comma-joined.

    A holder past a minute also shows its age, because whether to wait or do
    something else depends on it; past :data:`LONG_HOLD_SECONDS` it says "long".
    """
    now = time.time()
    parts = []
    for holder in holders:
        part = f"{holder.who()} ({holder.command})" if holder.command else holder.who()
        age = now - holder.started_at if holder.started_at > 0 else 0.0
        if age >= 60:
            part += f" for {int(age // 60)}m" + (" (long)" if age >= LONG_HOLD_SECONDS else "")
        parts.append(part)
    return ", ".join(parts) if parts else "an unidentified holder"


def long_hold_line(held_s: float, waiting: int) -> str | None:
    """Tell the caller of a long hold what it cost others; None when it cost nothing.

    Printed to the holder after the run, since it alone can shorten the next
    one: of 23 h held in the recorded day, about 15 h were scripts wrapped in
    ``heavy run``. The lease never shortens a hold itself.
    """
    if held_s < LONG_HOLD_SECONDS or waiting <= 0:
        return None
    return (
        f"this run held the machine's heavy-job slot for {int(held_s // 60)}m while {waiting} "
        "other job(s) waited. Wrap only the build or test step in `lop services heavy run`, "
        "not the whole script."
    )


@dataclass(frozen=True)
class Refusal:
    """The wait ran out; ``message`` is the tool error to return."""

    message: str
    holders: tuple[Holder, ...]


def refusal_message(
    holders: Iterable[Holder], waited: float, reason: str, wait_seconds: float | None = None
) -> str:
    """The refusal once the QUEUE bound ran out.

    The queue bound is the only bound that can refuse here: the command's own
    ``timeout`` starts at spawn and never caps the queue (PR #4104 Q3 found
    the old message blaming the wrong bound). So the remedy names the queue
    bound and its owner, the operator's harness environment, not a parameter
    the agent could change.
    """
    bound = f"{wait_seconds if wait_seconds is not None else waited:g}"
    return (
        f"HEAVY JOB QUEUE FULL: this command ({reason}) waited {int(waited)}s, the "
        f"queue limit ({HEAVY_JOBS_WAIT_SECONDS_ENV}={bound}s), for the machine-wide "
        "heavy-job slot and did not get it.\n"
        f"Held by: {describe_holders(holders)}.\n"
        "Heavy builds/tests share a few slots per machine (one on hosts with 16 GB "
        "or less), so parallel builds cannot OOM the host. Retry once the holder "
        "finishes (check with `lop services status`). The operator can lengthen the "
        f"queue limit with {HEAVY_JOBS_WAIT_SECONDS_ENV} in lop's environment, or turn "
        "the queue off on this machine with bash.heavy_jobs.enabled=false."
    )


def queued_line(
    holders: Iterable[Holder],
    waited: float,
    place: tuple[int, int] | None = None,
    limit_s: float | None = None,
) -> str:
    """The waiter's line; ``place`` is ``(position, line length)`` when known.

    ``limit_s`` is the whole wait allowed. Its end is on the line because it was
    invisible: a production push was 13 minutes from giving up unnoticed.
    """
    line = f"queued behind {describe_holders(holders)}, waited {int(waited)}s"
    if place is not None:
        line += f", {place[0]} of {place[1]} in line"
    if limit_s is not None:
        line += f", gives up in {short_age(limit_s - waited)}"
    return line


def short_age(seconds: float) -> str:
    """``40s`` below two minutes, else whole minutes: ``48m``."""
    seconds = max(0, int(seconds))
    return f"{seconds}s" if seconds < 120 else f"{seconds // 60}m"


# -- the line ---------------------------------------------------------------

#: ``wait-<arrival ns>-<pid>-<random>.<s|l>``: arrival order is name order, and the
#: suffix says small or large without opening the file. A job put first has
#: :data:`_FIRST_NS` taken off its arrival, which sorts it before every ordinary
#: ticket and keeps arrival order among those put first.
_TICKET_NAME = re.compile(r"wait-(\d{20})-(\d+)-([0-9a-f]{8})\.([sl])")
_FIRST_NS = 10**18
#: A name's arrival below this (2017) was shifted; true until 2049.
_FIRST_BELOW_NS = 15 * 10**17


@dataclass(frozen=True)
class Waiting:
    """One live place in line, as another waiter sees it."""

    name: str
    pid: int
    arrived_at: float
    small: bool
    first: bool = False
    #: What the ticket says about its job (:meth:`Ticket.note`); None for an empty
    #: ticket, which the build before :func:`put_first` writes. Its owner looks for
    #: itself under a fixed name, so it must never be renamed.
    info: Mapping[str, Any] | None = None

    @property
    def token(self) -> str:
        """The part of the name that never changes, unlike the arrival."""
        return self.name.split("-", 2)[2]

    @property
    def id(self) -> str:
        """The short id ``lop services heavy first`` accepts."""
        return self.token.split("-", 1)[1].split(".", 1)[0]

    def _text(self, key: str) -> str:
        return str((self.info or {}).get(key) or "")

    @property
    def label(self) -> str:
        return self._text("label")

    @property
    def reason(self) -> str:
        return self._text("reason") if self.first else ""

    @property
    def put_by(self) -> str:
        return self._text("by") if self.first else ""

    @property
    def until(self) -> float | None:
        """When its own wait limit ends, as an epoch time; None if unknown."""
        value = (self.info or {}).get("until")
        return float(value) if isinstance(value, (int, float)) else None

    def who(self) -> str:
        session = self._text("session")
        return f"{session}/{self.pid}" if session else f"pid {self.pid}"


class Ticket:
    """This waiter's place in line; close it exactly once, on every path.

    The open descriptor's ``flock`` is what says "still waiting", so nothing has
    to be cleaned up when the process dies: the next waiter to look removes the
    file (:func:`waiting_line`). It is kept while a queued call moves from the
    foreground into a background job, which is what lets it keep its place.
    """

    def __init__(self, path: Path, fd: int):
        self.path = path
        self.started = time.monotonic()
        self._fd: int | None = fd
        self._touched = self.started

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def token(self) -> str:
        return self.name.split("-", 2)[2]

    @property
    def id(self) -> str:
        return self.token.split("-", 1)[1].split(".", 1)[0]

    def locate(self) -> Path:
        """Where the ticket is now: :func:`put_first` may have renamed it."""
        if not self.path.exists():
            for found in self.path.parent.glob(f"wait-*-{self.token}"):
                self.path = found
        return self.path

    def reason(self) -> str:
        """Why it was put first; ``""`` when it was not."""
        path = self.locate()
        if not path.name.startswith("wait-") or int(path.name.split("-", 2)[1]) >= _FIRST_BELOW_NS:
            return ""
        try:
            return str(json.loads(path.read_text()).get("reason") or "")
        except (OSError, ValueError, AttributeError):
            return ""

    def note(self, **fields: Any) -> None:
        """Add ``fields`` to what the ticket tells others; best effort.

        Under :func:`put_first`'s lock, because it writes the same file: two writers
        at once left invalid JSON, which reads as an older build's ticket. Blocks
        for as long as that lock does.
        """
        with _first_lock(self.path.parent.parent) as alone:
            if alone:
                _note_ticket(self.locate(), fields)

    def touch(self) -> None:
        """Refresh the heartbeat (:data:`_TICKET_STALE_SECONDS`), at most every few seconds."""
        now = time.monotonic()
        if self._fd is None or now - self._touched < _TICKET_TOUCH_SECONDS:
            return
        self._touched = now
        try:
            os.utime(self._fd)  # the file, whatever its name is by now
        except OSError:
            pass

    def close(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            self.locate().unlink()
        except OSError:
            pass  # renamed this instant: unlocked below, so the next look removes it
        try:
            os.close(fd)
        except OSError:
            pass

    def __del__(self) -> None:
        self.close()  # a dropped waiter must not hold up the line


def _note_ticket(path: Path, fields: Mapping[str, Any]) -> bool:
    """Merge ``fields`` into the ticket at ``path``, in place.

    Never through a rename: the owner's lock is on this very file. A reader that
    meets a half-written one takes it for an empty ticket, once.
    """
    try:
        fd = os.open(path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return False
    try:
        data = json.dumps({**(_ticket_info(fd) or {}), **fields}).encode()
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, data)
        os.ftruncate(fd, len(data))
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _ticket_info(fd: int) -> dict[str, Any] | None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        info = json.loads(os.read(fd, 8192))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) else None


def join_line(directory: Path, *, small: bool = False, **info: Any) -> Ticket | None:
    """Take the last place in line; None when the directory cannot hold one.

    ``info`` is what the ticket tells others about the job (``label``,
    ``session``, ``until``). Without a ticket the caller races for a slot as
    every waiter used to, which is unfair but never wrong.
    """
    if fcntl is None:
        return None
    line = directory / "queue"
    name = f"wait-{time.time_ns():020d}-{os.getpid()}-{os.urandom(4).hex()}.{'s' if small else 'l'}"
    pending = line / f".{name}"
    fd: int | None = None
    try:
        line.mkdir(parents=True, exist_ok=True)
        # Locked BEFORE it gets a name others look for: between create and
        # flock it would read as a dead waiter's file and be removed.
        flags = os.O_RDONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(pending, flags, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _note_ticket(pending, info)
        os.rename(pending, line / name)
    except OSError:
        if fd is not None:
            os.close(fd)
        try:
            pending.unlink()
        except OSError:
            pass
        return None
    return Ticket(line / name, fd)


def _look(directory: Path, gone: set[str]) -> list[Waiting] | None:
    """One pass over the tickets in name order; None when it must be repeated.

    A listed ticket that is no longer there may have been moved by
    :func:`put_first`. Leaving it out would let the job behind it start, so its name
    goes into ``gone`` and the caller lists again.
    """
    assert fcntl is not None
    line: list[Waiting] = []
    missed = len(gone)
    try:
        names = sorted(os.listdir(directory / "queue"))
    except OSError:
        return line
    stale_before = time.time() - _TICKET_STALE_SECONDS
    for name in names:
        match = _TICKET_NAME.fullmatch(name)
        if match is None or name in gone:
            continue
        path = directory / "queue" / name
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        except FileNotFoundError:
            gone.add(name)
            continue
        except OSError:
            continue
        try:
            # LOCK_SH, so two waiters checking the same file never make each
            # other read it as alive; the owner's LOCK_EX refuses both.
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            try:
                if os.fstat(fd).st_mtime >= stale_before:
                    arrived = int(match.group(1))
                    first = arrived < _FIRST_BELOW_NS
                    line.append(
                        Waiting(
                            name,
                            int(match.group(2)),
                            (arrived + (_FIRST_NS if first else 0)) / 1e9,
                            match.group(4) == "s",
                            first,
                            _ticket_info(fd),
                        )
                    )
            except OSError:
                pass
        else:
            try:
                path.unlink()
            except OSError:
                pass
        finally:
            os.close(fd)
    return line if len(gone) == missed else None


def waiting_line(directory: Path) -> list[Waiting]:
    """Everyone still waiting, in the order they will start; removes dead waiters' files.

    Jobs put first, then the others, each by arrival. The one exception keeps the
    line fair: once :data:`FIRST_MAX` first jobs have started past the longest
    waiting ordinary job, that one is next.
    """
    if fcntl is None:
        return []
    gone: set[str] = set()
    while (line := _look(directory, gone)) is None:
        pass  # ends: each name is missed once, and names are never reused
    if line and line[0].first:
        starts = _first_starts(directory)
        owed = next((other for other in line if not other.first), None)
        # Not an empty ticket: its build keeps waiting behind the first job, which
        # would then wait for it, and neither would start.
        if owed is not None and owed.info is not None and len(starts) >= FIRST_MAX:
            if owed.arrived_at < starts[-FIRST_MAX]:
                line = [owed, *(other for other in line if other is not owed)]
    return line


# -- going first ------------------------------------------------------------


def _first_starts(directory: Path) -> list[float]:
    """When first jobs last started with no ordinary one from the line in between."""
    try:
        raw = json.loads((directory / "queue" / "first-starts").read_text())["starts"]
        return [float(value) for value in raw]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _note_start(directory: Path, first: bool) -> None:
    """Keep :func:`_first_starts` true after a start from the head of the line."""
    path = directory / "queue" / "first-starts"
    try:
        if first:
            starts = [*_first_starts(directory), time.time()][-FIRST_MAX:]
            _write_record(path, {"starts": starts})
        else:
            path.unlink()
    except OSError:
        pass


def clean_reason(reason: str) -> str:
    """``reason`` as one printable line without secrets; ``""`` when it says nothing.

    Every copy of a reason passes here: it goes to the audit log, which outlives the
    session, and to status, which any session can read. Scrubbed before the cut,
    which could leave a part of a token too short to recognise.
    """
    from local_operator.redaction_shapes import scrub_shapes

    line = " ".join(reason.split())
    line = "".join(c for c in line if c.isprintable()).strip()
    return scrub_shapes(line)[:_FIRST_REASON_CHARS]


@contextmanager
def _first_lock(directory: Path) -> Iterator[bool]:
    """Yield True as the only process that changes tickets; False if that took too long.

    Not the admission lock: that one is held through memory probes.
    """
    deadline = time.monotonic() + _FIRST_LOCK_SECONDS
    while True:
        with _admission(directory, "first.lock") as alone:
            if alone or time.monotonic() >= deadline:
                yield alone
                return
        time.sleep(0.05)


@dataclass(frozen=True)
class Moved:
    """What :func:`put_first` did; ``waiting`` are the jobs the outcome is about."""

    #: ``moved``; ``already`` first; ``none`` or ``several`` waiting jobs match;
    #: ``full``, :data:`FIRST_MAX` are first already; ``old``, its lop cannot
    #: be moved; ``busy``, the lock could not be had.
    outcome: str
    waiting: tuple[Waiting, ...] = ()

    @property
    def ok(self) -> bool:
        return self.outcome in ("moved", "already")


def put_first(directory: Path, target: str, reason: str, *, by: str = "") -> Moved:
    """Move the waiting job ``target`` (pid or ticket id) ahead of the ordinary line.

    For production fixes and incidents. It only reorders the line: a running job
    is never touched. The reason goes on the ticket, so status shows it, and on
    the audit trail (``first``), so it can be asked about later.
    """
    reason = clean_reason(reason)
    if not reason:
        raise ValueError("a job is only put first for a stated reason")
    # Locked, or two simultaneous moves could break the FIRST_MAX count.
    with _first_lock(directory) as alone:
        return _put_first(directory, target, reason, by) if alone else Moved("busy")


def _put_first(directory: Path, target: str, reason: str, by: str) -> Moved:
    line = waiting_line(directory)
    found = tuple(other for other in line if target in (str(other.pid), other.id))
    if len(found) != 1:
        return Moved("several" if found else "none", found)
    job = found[0]
    if job.first:
        return Moved("already", found)
    if job.info is None:
        return Moved("old", found)
    ahead = tuple(other for other in line if other.first)
    if len(ahead) >= FIRST_MAX:
        return Moved("full", ahead)
    path = directory / "queue" / job.name
    name = f"wait-{int(job.name.split('-', 2)[1]) - _FIRST_NS:020d}-{job.token}"
    # The reason before the name: nothing is first without one.
    if not _note_ticket(path, {"reason": reason, "by": by}):
        return Moved("none")
    try:
        os.rename(path, path.with_name(name))
    except OSError:
        return Moved("none")  # it started, or gave up, meanwhile
    heavy_audit.record(
        directory,
        "first",
        pid=job.pid,
        session=str(job.info.get("session") or "") or None,
        label=job.label or None,
        waited_s=round(max(0.0, time.time() - job.arrived_at), 3),
        reason=reason,
        by=by or None,
    )
    return Moved("moved", found)


# -- admission --------------------------------------------------------------


def _free_memory_mb() -> int | None:
    """Memory available now, by ``memory_guard``'s own rule; None if unmeasurable.

    Including its swap floor: a host that has run its swap dry has less to give
    than its file-backed pages suggest.
    """
    from local_operator import memory_guard

    available = memory_guard._available_memory_mb(memory_guard._default_runner)
    if available is None:
        return None
    swap = memory_guard._free_swap_mb(memory_guard._default_runner)
    if swap is not None and swap < memory_guard._SWAP_FLOOR_MB:
        return min(available, swap + memory_guard._SWAP_FLOOR_MB)
    return available


def _group_rss_mb(pgid: int) -> int | None:
    from local_operator import memory_guard

    rss = memory_guard.group_rss_bytes(pgid)
    return None if rss is None else rss // (1024 * 1024)


def _fits(cost_mb: int | None, holders: Sequence[Holder]) -> bool:
    """Whether ``cost_mb`` fits beside ``holders``, each grown to its full cap.

    ``available >= cost + sum(cap - rss)``. What a holder already uses is gone
    from ``available``, so only its remaining growth is charged; an unmeasured
    RSS counts as zero, which charges the whole cap. Anything unknown is "no".
    A payload in another process group (a nested ``heavy run``) is not in the
    RSS, so it is charged twice: too strict, never too loose.
    """
    if cost_mb is None or cost_mb <= 0:
        return False
    caps = [holder.memory_mb for holder in holders]
    if any(cap is None for cap in caps):
        return False
    free = _free_memory_mb()
    if free is None or free < cost_mb:
        return False
    spare = free - cost_mb
    if spare >= sum(cap or 0 for cap in caps):
        return True  # fits without a `ps`
    growth = 0
    for holder in holders:
        rss = _group_rss_mb(holder.pgid) if holder.pgid is not None else None
        growth += max(0, (holder.memory_mb or 0) - (rss or 0))
    return spare >= growth


def _slot_locked(directory: Path, slot: int) -> bool:
    """Whether someone holds ``slot``'s lock, whatever its record says."""
    if fcntl is None:
        return False
    try:
        fd = os.open(directory / f"slot-{slot}.lock", os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        # SH and released at once. An older lop polling at this very instant
        # misses one 0.25 s try; no new one can, it needs the admission lock.
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError:
        return True
    finally:
        os.close(fd)
    return False


@contextmanager
def _admission(directory: Path, lock: str = "admit.lock") -> Iterator[bool]:
    """Yield True while this process alone decides who starts, False if another does.

    Reading the holders, measuring memory and taking a slot must be one step:
    two small jobs that each saw the same free gigabyte would both take it.
    """
    if fcntl is None:
        yield False
        return
    fd: int | None = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd = os.open(
            directory / lock,
            os.O_RDONLY | os.O_CREAT | getattr(os, "O_CLOEXEC", 0),
            0o600,
        )
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held = True
    except OSError:
        held = False
    try:
        yield held
    finally:
        if fd is not None:
            os.close(fd)


@dataclass(frozen=True)
class _Try:
    """One attempt: the lease if admitted, else where the waiter stands."""

    lease: Lease | None = None
    place: tuple[int, int] | None = None
    #: The admission lock was someone else's, so nothing was decided.
    contended: bool = False
    #: Worth retrying at the fast poll: only a slot lock stood in the way.
    soon: bool = False


def _try_admit(
    directory: Path,
    slots: int,
    ticket: Ticket | None,
    take: Callable[[bool, int | None], Lease | None],
    *,
    memory_mb: int | None,
    small_mb: int | None,
    force: bool = False,
    measure_mb: Callable[[], int | None] | None = None,
) -> _Try:
    """Admit this waiter if it is its turn. Blocking (file locks, maybe ``ps``).

    ``take(lane, cap)`` performs the actual :func:`try_acquire`. In order:

    1. The first in line takes a full slot, if one is free. When small jobs are
       in the lane it must fit beside them; alone it always may, so one job can
       run however little memory is left, as before.
    2. The first SMALL job in line takes a lane slot if it fits beside every
       holder. Not while a large job at the front is only waiting for the lane
       to empty: refilling it would starve that job.

    ``force`` (:data:`_ADMISSION_STUCK_SECONDS`) goes on without the admission
    lock, for step 1 only: what is left is exactly the old slot rule.
    """
    line = waiting_line(directory)
    place: tuple[int, int] | None = None
    ahead: list[Waiting] = []
    first = False
    if ticket is not None:
        ahead, first = _ahead(line, ticket)
        place = (len(ahead) + 1, max(len(line), len(ahead) + 1))
    small_turn = small_mb is not None and not any(other.small for other in ahead)
    if ahead and not small_turn:
        return _Try(place=place)
    with _admission(directory) as alone:
        if not alone and not force:
            return _Try(place=place, contended=True, soon=True)
        holders = read_holders(directory)
        lane = [holder for holder in holders if holder.slot >= _LANE_BASE]
        # The locks are the truth and the records only describe them: a lock
        # nobody described is a holder of unknown size, beside which only an
        # otherwise empty machine's one job may start.
        described = {holder.slot for holder in holders}
        lane_locked = {
            slot
            for slot in range(_LANE_BASE, _LANE_BASE + _LANE_SLOTS)
            if _slot_locked(directory, slot)
        }
        open_slot = not all(_slot_locked(directory, slot) for slot in range(max(1, slots)))
        if measure_mb is not None and open_slot and not ahead:
            memory_mb = measure_mb()
        room = not lane_locked or (lane_locked <= described and _fits(memory_mb, lane))
        # A slot freed since `open_slot` was read waits for the next poll: taking it
        # now would run, and record, a cap measured while it was still held.
        if not ahead and room and (open_slot or measure_mb is None):
            lease = take(False, memory_mb)
            if lease is not None:
                if ticket is not None:
                    _note_start(directory, first)
                return _Try(lease=lease, place=place)
        if not small_turn or not alone:
            return _Try(place=place, soon=not ahead and room)
        if ahead and open_slot and not line[0].small:
            return _Try(place=place)
        for slot in range(_LANE_BASE + _LANE_SLOTS):
            if slot not in described and _slot_locked(directory, slot):
                return _Try(place=place)
        if not _fits(small_mb, holders):
            return _Try(place=place)
        lease = take(True, small_mb)
        if lease is not None and not ahead and not first:
            _note_start(directory, False)
        return _Try(lease=lease, place=place)


def _ahead(line: list[Waiting], ticket: Ticket) -> tuple[list[Waiting], bool]:
    """Who starts before ``ticket``, and whether it was put first.

    Found by token, not by name: :func:`put_first` renames a ticket from another
    process, and an owner comparing its old name would wait behind itself.
    """
    for index, other in enumerate(line):
        if other.token == ticket.token:
            return line[:index], other.first
    # Not in line: this process was stopped so long that its ticket went stale.
    name = ticket.locate().name
    return [other for other in line if other.name < name], False


@dataclass(frozen=True)
class Queued:
    """The foreground part of a wait ran out; ``ticket`` still holds the place."""

    ticket: Ticket
    holders: tuple[Holder, ...]
    place: tuple[int, int] | None
    #: What is left of the wait limit, in seconds.
    gives_up_in: float | None = None


def _drop_late_lease(work: Any) -> None:
    """Release a slot won by an attempt whose waiter was cancelled meanwhile."""
    if not work.cancelled() and work.exception() is None and work.result().lease is not None:
        work.result().lease.release()


async def acquire(
    directory: Path,
    slots: int,
    *,
    wait_seconds: float,
    reason: str,
    session_id: str = "",
    command: str = "",
    memory_mb: int | None = None,
    on_wait: Callable[[str], None] | None = None,
    aborted: Callable[[], bool] | None = None,
    sleep: Callable[[float], Awaitable[Any]] | None = None,
    label: str | None = None,
    environ: Mapping[str, str] | None = None,
    small_mb: int | None = None,
    ticket: Ticket | None = None,
    foreground_seconds: float | None = None,
    measure_mb: Callable[[], int | None] | None = None,
    on_joined: Callable[[Ticket | None], None] | None = None,
) -> Lease | InheritedLease | Refusal | Queued | None:
    """Wait in line, up to ``wait_seconds`` from arrival, for a slot.

    Returns the :class:`Lease`, a :class:`Refusal` when the wait ran out, or
    ``None`` when ``aborted()`` turned true (the caller handles its own abort).
    ``on_wait`` receives the visible "queued behind …" line about once a second.

    ``small_mb`` is the cap the caller will ENFORCE if it is given a lane slot
    (:meth:`HeavyClass.small_mb`); a lease with ``lane`` set must run under
    ``lease.memory_mb``. ``foreground_seconds`` returns :class:`Queued` after
    that long instead of waiting on, so the caller can carry on and resume the
    same wait later by passing its ``ticket``, with its place and its waited
    time intact. ``measure_mb`` replaces ``memory_mb`` with a cap measured when a
    full slot is free: under the admission lock, so the record other waiters
    charge is the cap the job runs with. ``on_joined`` is called on a thread
    with the new ticket (None when the line could not be joined), before the
    first attempt: ``heavy run --first`` moves itself there.

    Re-entrant: when this process verifiably runs under an ancestor's slot
    (:func:`inherited_lease`, read from ``environ``, default this process's
    environment) it returns that :class:`InheritedLease` at once, with a
    ``nested`` audit line, instead of queueing behind its own ancestor (the
    2026-11-20 deadlock, see :data:`HEAVY_LEASE_INHERITED_ENV`). A LANE slot is
    not passed on like that: it was admitted for a small cap, and the nested
    payload runs in its own process group, where that cap does not reach. It is
    refused at once, because queueing it could deadlock with its ancestor.
    """
    import asyncio

    if sleep is None:
        sleep = asyncio.sleep
    label = label or heavy_audit.command_label(command)
    inherited = inherited_lease(directory, environ)
    if inherited is not None:
        if ticket is not None:
            ticket.close()
        if inherited.slot >= _LANE_BASE:
            return Refusal(nested_in_lane_message(reason), (inherited.holder,))
        record_nested(directory, inherited, session_id=session_id, label=label)
        return inherited
    if ticket is None:
        ticket = join_line(
            directory,
            small=small_mb is not None,
            label=label[:PREVIEW_CHARS],
            session=session_id,
            until=time.time() + wait_seconds,
        )
        if on_joined is not None:
            try:
                await asyncio.to_thread(on_joined, ticket)
            except BaseException:
                if ticket is not None:
                    ticket.close()
                raise
    else:
        # A resumed wait can have another limit (every job slot was taken).
        waited = time.monotonic() - ticket.started
        try:
            # On a thread, since it can wait for a lock.
            await asyncio.to_thread(ticket.note, until=time.time() + wait_seconds - waited)
        except BaseException:
            ticket.close()
            raise
    arrived = ticket.started if ticket is not None else time.monotonic()
    resumed = time.monotonic()
    # Once per wait, not once per 0.25 s poll (see try_acquire's ``owner``).
    owner = _owner_of(directory, session_id)

    def _take(lane: bool, cap: int | None) -> Lease | None:
        return try_acquire(
            directory,
            slots,
            session_id=session_id,
            command=command,
            waited_s=time.monotonic() - arrived,
            memory_mb=cap,
            label=label,
            owner=owner,
            lane=lane,
            first=ticket.reason() if ticket is not None else "",
        )

    last_note = -1.0
    contended_since: float | None = None
    keep_place = False
    try:
        while True:
            now = time.monotonic()
            force = (
                contended_since is not None and now - contended_since >= _ADMISSION_STUCK_SECONDS
            )
            # On a thread: `vm_stat`/`ps` take seconds on a loaded host, and
            # this loop is also the one that draws the session.
            work = asyncio.ensure_future(
                asyncio.to_thread(
                    _try_admit,
                    directory,
                    slots,
                    ticket,
                    _take,
                    memory_mb=memory_mb,
                    small_mb=small_mb,
                    force=force,
                    measure_mb=measure_mb,
                )
            )
            try:
                tried = await asyncio.shield(work)
            except asyncio.CancelledError:
                work.add_done_callback(_drop_late_lease)
                raise
            if tried.lease is not None:
                return tried.lease
            if not tried.contended:
                contended_since = None
            elif contended_since is None:
                contended_since = now
            if ticket is not None:
                ticket.touch()
            waited = time.monotonic() - arrived
            if aborted is not None and aborted():
                return None
            if waited >= wait_seconds:
                holders = tuple(read_holders(directory))
                heavy_audit.record(
                    directory,
                    "timeout",
                    pid=os.getpid(),
                    session=session_id or None,
                    label=label,
                    waited_s=round(waited, 3),
                    memory_mb=memory_mb,
                    holders=[holder.pid for holder in holders],
                )
                return Refusal(refusal_message(holders, waited, reason, wait_seconds), holders)
            left = wait_seconds - waited
            if foreground_seconds is not None and ticket is not None:
                left = min(left, foreground_seconds - (time.monotonic() - resumed))
                if left <= 0:
                    keep_place = True
                    return Queued(
                        ticket,
                        tuple(read_holders(directory)),
                        tried.place,
                        wait_seconds - waited,
                    )
            if on_wait is not None and waited - last_note >= 1.0:
                last_note = waited
                on_wait(queued_line(read_holders(directory), waited, tried.place, wait_seconds))
            pause = _POLL_SECONDS if tried.soon else _IDLE_POLL_SECONDS
            await sleep(min(pause, max(0.01, left)))
    finally:
        if ticket is not None and not keep_place:
            ticket.close()


def nested_in_lane_message(reason: str) -> str:
    return (
        f"HEAVY JOB NOT STARTED: this command ({reason}) runs inside a small job, whose memory "
        f"cap ({SMALL_JOB_MB} MB or less) would not cover it. Run it as its own command, or "
        f"start the outer one without a memory_mb of {SMALL_JOB_MB} or less."
    )


def status_line(directory: Path, slots: int, now: float | None = None) -> str:
    """The ``lop services status`` row: holders with age, or the free count.

    Counts EVERY live holder, not just those below the current slot count:
    auto sizing follows MemAvailable, which falls while builds run, so a
    holder taken under a larger count must not vanish from the report (PR
    #4104 R5). When they disagree the row says so: ``2 held (1 slot now)``.
    Small jobs in the lane are counted apart, since they use up no slot. The
    line's length and its oldest wait follow when anyone is waiting, then the
    waiting jobs that were put first, and why.
    """
    now = time.time() if now is None else now
    line = waiting_line(directory)
    tail = ""
    if line:
        oldest = max(0, int((now - min(other.arrived_at for other in line)) // 60))
        tail = f"; {len(line)} waiting (longest {oldest}m)"
        for other in line:
            if other.first:
                tail += f"; first in line: {other.who()} {other.label} ({other.reason})"
    holders = read_holders(directory)
    if not holders:
        return f"heavy jobs: 0/{slots} slots in use" + tail
    parts = []
    for holder in holders:
        age = max(0.0, now - holder.started_at)
        long = ", long" if age >= LONG_HOLD_SECONDS else ""
        kind = ", small" if holder.slot >= _LANE_BASE else ""
        first = f", put first: {holder.first}" if holder.first else ""
        parts.append(f"{holder.who()} {holder.command} ({int(age // 60)}m{kind}{long}{first})")
    full = [holder for holder in holders if holder.slot < _LANE_BASE]
    small = len(holders) - len(full)
    if len(full) <= slots and all(holder.slot < slots for holder in full):
        head = f"{len(full)}/{slots} slots held"
    else:
        head = f"{len(full)} held ({slots} slot{'s' if slots != 1 else ''} now)"
    if small:
        head += f" + {small} small"
    return f"heavy jobs: {head}: " + "; ".join(parts) + tail
