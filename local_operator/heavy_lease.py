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
command pgid, command preview, start time) so a waiter can say WHO it is
queued behind. The record is advisory: a record whose ``pid`` is dead is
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

USING AND DISABLING IT
----------------------
The ``bash`` tool classifies each command with :func:`is_heavy` and, for a
heavy one, acquires a slot before spawning (see ``execute_bash``). A
non-heavy command never touches the lease. The kill switch is the config key
``bash.heavy_jobs.enabled`` (LIVE, read per heavy command; default on). Two
node tuning knobs are environment overrides: ``LOCAL_OPERATOR_HEAVY_JOB_SLOTS``
(0 = auto, see :func:`auto_slot_count`) and ``LOCAL_OPERATOR_HEAVY_JOB_WAIT_S``
(how long a heavy command queues before it is refused, default 900, separate
from and never capped by the command's own ``timeout``).
``lop services status`` prints the current holders.
"""

from __future__ import annotations

import collections
import configparser
import functools
import json
import math
import os
import re
import shlex
import stat
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    MutableMapping,
    NamedTuple,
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
#: Accepted ranges for the env overrides; a value outside (or non-finite, or
#: unparseable) falls back to the default rather than stopping a command.
_WAIT_SECONDS_RANGE = (1.0, 4 * 3600.0)

#: A caller asking for this much memory (``memory_mb``) is declaring a heavy
#: job whatever the command looks like.
HEAVY_MEMORY_MB_THRESHOLD = 1024

#: Hosts at or below this much RAM get exactly one slot. node2's 15.7 GB OOM'd
#: with three builds in parallel; one is the only count proven safe there.
_SINGLE_SLOT_MAX_TOTAL_MB = 16 * 1024
#: Above that, one slot per this much AVAILABLE memory: a node-22 build peaked
#: at ~1.5 GB RSS and chrome/esbuild siblings several more, so 8 GB per slot
#: leaves headroom for everything else on the box.
_MB_PER_SLOT = 8 * 1024
_MAX_SLOTS = 4

#: How often a waiter retries; flock(LOCK_NB) is a syscall, so this is cheap.
_POLL_SECONDS = 0.25
#: Former raw-preview length of the holder record's ``command``. The record now
#: stores :func:`heavy_audit.command_label` (argv[0] plus a filtered subcommand)
#: instead, so no argv text reaches ``slot-N.json``, the status rows or the
#: waiter messages (PR #4264 Q3); kept as an outer bound on the stored label.
PREVIEW_CHARS = 80
#: Longest ``matched:`` excerpt a refusal quotes.
MATCHED_CHARS = 120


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
    #: The segment that matched, as the classifier read it (quotes normalised,
    #: redirections dropped), clipped to :data:`MATCHED_CHARS`. The refusal
    #: quotes it so an agent can see WHICH text was the trigger: a heredoc body
    #: or a ``"$T"`` target reads as "pytest <directory>" otherwise (node2,
    #: 2026-12-10). Not part of equality: it explains the verdict, it is not one.
    #: Out of ``repr`` (agent review round 1, S-7): it is unredacted command
    #: text, and a ``%r`` in a log line must not carry it.
    matched: str = field(default="", compare=False, repr=False)
    #: :attr:`matched` UNCLIPPED. Anything shown to the agent must redact THIS
    #: and clip afterwards (``clip_matched(redact(matched_full))``): clipping
    #: first cut a registered secret at character 120, and the cut prefix no
    #: longer matched the redactor, so 19 of its 32 characters leaked (agent
    #: review round 1, S-2).
    matched_full: str = field(default="", compare=False, repr=False)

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

    def who(self) -> str:
        """``<session>/<pid>`` when the session is known, else ``pid N``.

        Adds ``(harness gone; command pgid N still running)`` when the
        orphaned command group, not the named harness, holds the slot.
        """
        who = f"{self.session_id}/{self.pid}" if self.session_id else f"pid {self.pid}"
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
    one newline. Heredoc bodies are NOT special-cased here: a DATA body was
    already removed by :func:`_strip_data_heredocs`, so what remains is a body
    a shell runs, classified as command lines. Linear, no subprocess.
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


#: Commands that read no stdin and run nothing (``; echo DATA_OK``). On a data
#: line (:func:`_data_line`) one is allowed only bare: no ``$(…)``/backtick and
#: no write other than to :data:`_NULL_TARGETS` or a ``>&2`` duplication.
_INERT_PROGRAMS = frozenset({"echo", "printf", "true", ":", "false"})
#: Env assignments allowed before a pure data program (``LC_ALL=C grep``): an
#: allowlist, since ``PATH=.``, ``LD_PRELOAD=`` or ``BASH_ENV=`` change what
#: the named program IS.
_DATA_ENV = re.compile(
    r"(?:LC_[A-Z]+|LANG|LANGUAGE|TZ|COLUMNS|NO_COLOR|POSIXLY_CORRECT|GREP_COLORS?|JQ_COLORS)="
)


class _FlagSpec(NamedTuple):
    """A data program's POSITIVE option list (:func:`_flags_ok`): any option
    not named here keeps the body. An allowlist, so a GNU long-option
    abbreviation (``--exp=`` for ``--expression=``) or a flag added by a later
    release is refused, never parsed (agent review round 2, B2)."""

    #: Short letters without a value, bundled freely (``-nv``).
    short: str = ""
    #: Short letters whose value is the rest of the bundle or the next word.
    short_value: str = ""
    #: Long options without a value.
    long: frozenset[str] = frozenset()
    #: Long options with a value (``--lines=3`` or ``--lines 3``).
    long_value: frozenset[str] = frozenset()
    #: Long options with an optional, attached value (``--color[=auto]``).
    long_optional: frozenset[str] = frozenset()
    #: ``-5`` is a count (``head -5``, ``grep -3``).
    numeric: bool = False


#: Programs that read stdin as plain DATA and can never start a process, per
#: entry with its option allowlist. Security sign-off per entry (PR #5057
#: round 2, security delta (b)). Dropped in round 2 and back to main's
#: behaviour (the body is classified as command lines): ``sed`` (``e``/``w``
#: hide in ``--expression=``/``-f`` scripts, B2), ``sort``
#: (``--compress-program`` and its abbreviations run a program, ``-o`` writes,
#: B2/S-8), ``curl`` (``-T - file://`` writes, ``-K -`` reads config, S-8) and
#: ``mail``/``mailx`` (``-E``/``--exec``, ``sendmail=`` and receive-mode ``!``
#: run commands, B2/S-10).
_PURE_DATA: dict[str, _FlagSpec] = {
    # cat: data, it copies stdin; a `>` target is a write (see _data_line).
    "cat": _FlagSpec(
        short="AbeEnstTuv",
        long=frozenset(
            {"--show-all", "--number-nonblank", "--show-ends", "--number"}
            | {"--squeeze-blank", "--show-tabs", "--show-nonprinting"}
        ),
    ),
    # tee: data, but every operand is a file it writes (see _data_line).
    "tee": _FlagSpec(
        short="aip",
        long=frozenset({"--append", "--ignore-interrupts"}),
        long_optional=frozenset({"--output-error"}),
    ),
    # wc: data, it only counts.
    "wc": _FlagSpec(
        short="cmlLw",
        long=frozenset({"--bytes", "--chars", "--lines", "--max-line-length", "--words"}),
        long_value=frozenset({"--total"}),
    ),
    # head: data, it prints a prefix.
    "head": _FlagSpec(
        short="qvz",
        short_value="nc",
        long=frozenset({"--quiet", "--silent", "--verbose", "--zero-terminated"}),
        long_value=frozenset({"--lines", "--bytes"}),
        numeric=True,
    ),
    # tail: data, it prints a suffix (`-f` is long-lived, not heavy).
    "tail": _FlagSpec(
        short="fFqvz",
        short_value="ncs",
        long=frozenset({"--quiet", "--silent", "--verbose", "--zero-terminated", "--retry"}),
        long_value=frozenset(
            {"--lines", "--bytes", "--sleep-interval", "--pid", "--max-unchanged-stats"}
        ),
        long_optional=frozenset({"--follow"}),
        numeric=True,
    ),
    # base64: data, it encodes or decodes (`-d > f` is the same write as cat's).
    "base64": _FlagSpec(
        short="di",
        short_value="w",
        long=frozenset({"--decode", "--ignore-garbage"}),
        long_value=frozenset({"--wrap"}),
    ),
    # jq: data, jq has no process-exec builtin; `-f`/`-L` only load jq code.
    "jq": _FlagSpec(
        short="rjacnesSCMR",
        short_value="fL",
        long=frozenset(
            {"--raw-output", "--raw-output0", "--join-output", "--ascii-output", "--seq"}
            | {"--compact-output", "--null-input", "--exit-status", "--slurp", "--tab"}
            | {"--sort-keys", "--color-output", "--monochrome-output", "--raw-input"}
            | {"--stream", "--stream-errors", "--unbuffered", "--args", "--jsonargs"}
        ),
        long_value=frozenset(
            {"--indent", "--from-file", "--arg", "--argjson", "--slurpfile", "--rawfile"}
        ),
    ),
}
# grep, egrep, fgrep: data, `-f -` reads patterns and GNU grep has no exec feature.
_PURE_DATA["grep"] = _PURE_DATA["egrep"] = _PURE_DATA["fgrep"] = _FlagSpec(
    short="EFGPiyvwxclLnhHoqsabIrRzUTZ",
    short_value="efABCmdD",
    long=frozenset(
        {"--extended-regexp", "--fixed-strings", "--basic-regexp", "--perl-regexp"}
        | {"--ignore-case", "--no-ignore-case", "--invert-match", "--word-regexp"}
        | {"--line-regexp", "--count", "--files-with-matches", "--files-without-match"}
        | {"--line-number", "--no-filename", "--with-filename", "--only-matching"}
        | {"--quiet", "--silent", "--no-messages", "--text", "--byte-offset", "--null"}
        | {"--recursive", "--dereference-recursive", "--null-data", "--initial-tab"}
        | {"--line-buffered"}
    ),
    long_value=frozenset(
        {"--regexp", "--file", "--after-context", "--before-context", "--context"}
        | {"--max-count", "--include", "--exclude", "--exclude-dir", "--exclude-from"}
        | {"--label", "--binary-files", "--devices", "--directories"}
    ),
    long_optional=frozenset({"--color", "--colour"}),
    numeric=True,
)

#: ``git`` subcommands that read stdin (or nothing) as DATA and never run it.
#: An allowlist: ``git <alias>`` may be a ``!sh`` alias, and ``bisect run``,
#: ``rebase --exec``, ``filter-branch``, ``submodule foreach`` and
#: ``difftool`` run commands, so any other subcommand keeps the body.
#: Hooks are not a regression for a lone ``git commit -F - <<EOF``: ``git
#: commit -m x`` is light on main whatever hooks exist, and a line that also
#: WRITES a file (a hook, ``.husky/…``, an editor script) never strips, see
#: :func:`_data_line` (agent review round 2, B1). Network and exfiltration
#: (a later push) are outside this lease's threat model.
_GIT_DATA_SUBCOMMANDS = frozenset(
    # commit, commit-tree, tag, notes: the body is a message (security: data;
    # hooks and the editor come from config, as for `-m`).
    {"commit", "commit-tree", "tag", "notes"}
    # apply, am: the body is a patch; they write worktree files, so the line
    # holds no other git/gh/interpreter stage (_GIT_WORKTREE_WRITERS).
    | {"apply", "am"}
    # add, rm, update-index, update-ref: index and ref edits (data; filters
    # and fsmonitor come from config only).
    | {"add", "rm", "update-index", "update-ref"}
    # hash-object, mktree, mktag, cat-file: object streams (data).
    | {"hash-object", "mktree", "mktag", "cat-file"}
    # check-ignore, check-attr, stripspace, mailinfo, mailsplit: text filters (data).
    | {"check-ignore", "check-attr", "stripspace", "mailinfo", "mailsplit"}
    # interpret-trailers: data; a `trailer.<t>.cmd` comes from config only.
    | {"interpret-trailers"}
    # fast-import, unpack-objects, index-pack, pack-objects: object/pack streams (data).
    | {"fast-import", "unpack-objects", "index-pack", "pack-objects"}
    # checkout-index: writes worktree files from the index (_GIT_WORKTREE_WRITERS).
    | {"checkout-index"}
)
#: Data subcommands that write worktree files a later stage could run.
_GIT_WORKTREE_WRITERS = frozenset({"apply", "am", "checkout-index"})
#: ``git`` global options allowed before the subcommand: (takes a value?).
#: Not ``-c``, ``--config-env`` or ``--exec-path``, which can point an alias,
#: hook path, pager or ``core.sshCommand`` at a program (S-1).
_GIT_GLOBAL_OPTIONS = {
    "-C": True,
    "--git-dir": True,
    "--work-tree": True,
    "--namespace": True,
    "-P": False,
    "--no-pager": False,
    "--bare": False,
    "--no-replace-objects": False,
    "--literal-pathspecs": False,
    "--glob-pathspecs": False,
    "--noglob-pathspecs": False,
    "--icase-pathspecs": False,
    "--no-optional-locks": False,
}

#: ``gh`` command groups that send stdin to GitHub as data (``pr comment
#: --body-file -``, ``api --input -``). Not ``gh alias`` (``--shell``
#: aliases), ``gh extension`` or an unknown name (an extension binary).
#: Network and exfiltration are outside this lease's threat model.
_GH_DATA_COMMANDS = frozenset(
    # pr, issue, release, gist, label, search, project, ruleset, cache,
    # variable: the body goes to GitHub (security: data; network caveat).
    {"pr", "issue", "release", "gist", "label", "search", "project", "ruleset", "cache"}
    | {"variable"}
    # api: `--input -` uploads the body (data).
    | {"api"}
    # secret: `secret set` uploads a secret from stdin (data; egress caveat).
    | {"secret"}
    # repo: data; `clone`/`sync` run git on GitHub's content, not the body.
    | {"repo"}
    # workflow, run: the run happens on GitHub, not on this machine's slot.
    | {"workflow", "run"}
)

#: Process-spawning constructs per interpreter family. A heredoc or
#: here-string an interpreter reads AS ITS PROGRAM (``python3 - <<'EOF'``,
#: ``cat <<EOF | node -``) is stripped only when its body matches none of
#: these; a match classifies the WHOLE call heavy (release owner, PR #5057
#: round 1): the classifier reads shell, so a body that starts processes is
#: the one shape it cannot see through. A deliberately loose TOKEN scan, not a
#: parse: a match inside a string or comment also counts (fail closed).
#: ``pytest.main``/``unittest.main`` run a suite IN-PROCESS, the same load
#: as spawning one, so they count as well. The
#: interpreter options that load other code (``-c``, ``-m``, ``-e``,
#: ``--require``…) are refused before this scan, see :func:`_interpreter`.
_INTERPRETER_SPAWN = {
    "python": re.compile(
        r"\b(?:subprocess|Popen|popen|os\.system|(?<![\w.])system\s*\(|os\.exec\w*|os\.spawn\w*"
        r"|posix_spawn\w*|fork\w*\s*\(|pty|runpy|multiprocessing|create_subprocess_\w+"
        r"|importlib|__import__|(?<![\w.])exec\s*\(|(?<![\w.])eval\s*\(|execfile|ctypes"
        r"|pexpect|pytest\.main|unittest\.main)"
    ),
    # No `\b` after a `\(` alternative: it demanded a WORD character after the
    # parenthesis, so `eval("…")` and `cluster.fork()` never matched (S-12).
    "node": re.compile(
        r"\b(?:child_process|execSync|execFile\w*|spawn\w*|vm|worker_threads|process\.binding"
        r"|dlopen)\b|\b(?:fork|exec|eval|Function)\s*\("
    ),
    "ruby": re.compile(
        r"`|%x|\b(?:system|exec|spawn|fork|Open3|popen\w*|PTY|eval|instance_eval"
        r"|class_eval|load|require|syscall)\b"
    ),
    "perl": re.compile(r"`|\bqx\b|\b(?:system|exec|fork|open[23]?|IPC|eval|do|require|syscall)\b"),
}

#: ``/dev/fd/N`` and ``/proc/<pid>/fd/N``: a descriptor a heredoc may be on.
_FD_PATH = re.compile(r"/dev/fd/|/proc/[^/\s]+/fd/")
#: ``{name}`` before a redirection: bash allocates a descriptor into ``name``.
_FD_VARIABLE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")
#: Write targets that store nothing a later command could run.
_NULL_TARGETS = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr"})
#: Recursion bound for the ``$(…)`` texts a data line is read through; deeper
#: is not data.
_OPAQUE_DEPTH = 8
#: Redirections whose operand is a file the stage WRITES (a script it may run).
_WRITE_REDIRECTS = frozenset({">", ">>", ">|", "&>", "&>>"})
#: Reserved words that open, continue or close a compound command.
_COMPOUND_OPEN = frozenset({"{", "if", "while", "until", "for"})
_COMPOUND_CLOSE = frozenset({"}", "fi", "done", "esac"})


def _flags_ok(args: list[str], spec: _FlagSpec) -> bool:
    """Every option in ``args`` is on ``spec``'s allowlist. Operands are not
    checked (a file read, a filter, a pattern); after ``--`` all are operands."""
    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        if arg == "--":
            return True
        if arg == "-" or not arg.startswith("-"):
            continue
        if spec.numeric and arg[1:].isdigit():
            continue
        if arg.startswith("--"):
            name, eq, _value = arg.partition("=")
            if name in spec.long_value:
                i += 0 if eq else 1
            elif not ((name in spec.long and not eq) or name in spec.long_optional):
                return False
            continue
        for at, letter in enumerate(arg[1:], 1):
            if letter in spec.short_value:
                i += 1 if at == len(arg) - 1 else 0  # the value is the next word
                break
            if letter not in spec.short:
                return False
    return True


def _git_subcommand(args: list[str]) -> str | None:
    """The data subcommand of ``git <args>``, when every global option before
    it is on :data:`_GIT_GLOBAL_OPTIONS`; else None."""
    i = 0
    while i < len(args):
        name, eq, _value = args[i].partition("=")
        if name in _GIT_GLOBAL_OPTIONS:
            takes_value = _GIT_GLOBAL_OPTIONS[name]
            if eq and not takes_value:
                return None
            i += 2 if takes_value and not eq else 1
            continue
        if args[i].startswith("-"):
            return None
        return args[i] if args[i] in _GIT_DATA_SUBCOMMANDS else None
    return None


def _gh_reads_data(args: list[str]) -> bool:
    """``gh <args>`` is a command group in :data:`_GH_DATA_COMMANDS` with no
    ``--``: after it ``gh repo clone``/``fork``/``sync`` pass options on to git
    (``-- --upload-pack=<program>``), the one gh shape that runs a program
    named on the line."""
    if "--" in args:
        return False
    i = 0
    while i < len(args):
        if args[i] in ("-R", "--repo"):
            i += 2
            continue
        if args[i].startswith("-"):
            i += 1
            continue
        return args[i] in _GH_DATA_COMMANDS
    return False


def _interpreter(program: str, args: list[str]) -> str | None:
    """The family (key of :data:`_INTERPRETER_SPAWN`) when ``program args``
    reads its PROGRAM from stdin (``python3 -``, ``python3``, ``node -``,
    ``perl``), else None. Only plain flags are accepted: an option that runs
    or loads other code (``-c``, ``-m``, ``-e``, ``-r``, ``-M``, ``--import``…)
    or a script positional (stdin is then that script's data, and the script
    is unknown) is not an interpreter-reads-heredoc shape."""
    if _PYTHON.fullmatch(program):
        family, plain, valued = "python", re.compile(r"-[uBEIsSqObv]+|-OO"), ("-X", "-W")
    elif program in ("node", "nodejs"):
        family, plain, valued = "node", re.compile(r"--no-\w[\w-]*|--input-type=\w+"), ()
    elif program == "ruby":
        family, plain, valued = "ruby", re.compile(r"-[wWvd]+"), ()
    elif program == "perl":
        family, plain, valued = "perl", re.compile(r"-[wWtTls]+"), ()
    else:
        return None
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "-":
            return family
        if arg in valued:
            i += 2
            continue
        if arg == "--" or plain.fullmatch(arg):
            i += 1
            continue
        return None
    return family


@dataclass
class _Stage:
    """One simple command of a lexed line, as the heredoc rules read it."""

    #: Word texts (a ``$(…)`` group spelled back as ``$(…)``) and whether each
    #: is dynamic: it holds a substitution or a ``$`` expansion.
    words: list[tuple[str, bool]]
    #: Its stdin is the previous stage's stdout (``a | b``).
    piped_in: bool
    #: Part of, or the opener/closer of, a group, subshell, loop or branch.
    compound: bool
    #: Files it writes through ``>``/``>>``/``&>`` redirections.
    writes: list[str]
    #: Its stdin is a file or descriptor (``sh < s.sh``, ``bash <&3``).
    reads_file: bool
    #: Its output may reach something unnamed: an output process substitution
    #: (``tee >(bash)``), a numbered descriptor (``>&3`` after ``exec 3>
    #: >(sh)``) or a variable target (``> "$f"``). Never a data stage.
    opaque_output: bool = False
    #: A word or redirection operand holds a ``$(…)``/backtick substitution.
    subst: bool = False

    @functools.cached_property
    def tokens(self) -> list[str]:
        """The words from the real program on (:func:`_strip_wrappers`)."""
        return _strip_wrappers([text for text, _dynamic in self.words])


@dataclass
class _Lexed:
    """A line split into stages, its heredoc bodies and here-strings."""

    stages: list[_Stage]
    #: (stage index, body piece) per heredoc on fd 0.
    bodies: list[tuple[int, Any]]
    #: (stage index, word text, word piece list) per here-string on fd 0.
    herestrings: list[tuple[int, str, Any]]
    #: Command texts that run inside this line: ``$(…)``/``<(…)`` groups and the
    #: expansions of unquoted heredoc bodies.
    inner: list[str]
    #: Something the rules do not model at all: a heredoc on another
    #: descriptor (``exec 3<<EOF``), a function definition, unbalanced groups.
    opaque: bool
    #: A ``#`` comment: inside a ``$(…)`` text it may have moved the group's
    #: end (``$(: # )`` ends at a LATER ``)`` in bash; S-5).
    comment: bool = False


def _lex_stages(command: str) -> _Lexed:
    """Split ``command`` (via ``secret_sinks._tokenize_shell``) into :class:`_Stage`s.

    Pipeline continuation: a newline right after ``|``/``|&``/``&&``/``||``
    does not end the stage (``cat <<EOF |`` + body + ``bash`` is ONE pipeline;
    agent review round 1, S-1). Raises what the tokenizer raises.
    """
    from local_operator.harness import secret_sinks as sinks

    items = sinks._tokenize_shell(command)
    stages: list[_Stage] = []
    bodies: list[tuple[int, Any]] = []
    herestrings: list[tuple[int, str, Any]] = []
    inner: list[str] = []
    opaque = comment = False
    words: list[tuple[str, bool]] = []
    targets: list[str] = []
    piped_in = compound = reads_file = opaque_output = subst = False
    depth = 0
    # The stage index of each `<<` still awaiting its body. A deque: a list's
    # pop(0) made N heredocs on one pipeline quadratic (S-14).
    pending: collections.deque[int] = collections.deque()
    operand_of: str | None = None
    last_op = ""

    def close(*, piped: bool = False) -> None:
        nonlocal piped_in, compound, reads_file, opaque_output, subst
        stages.append(
            _Stage(
                words[:],
                piped_in,
                compound or depth > 0,
                targets[:],
                reads_file,
                opaque_output,
                subst,
            )
        )
        words.clear()
        targets.clear()
        piped_in, compound, reads_file, opaque_output, subst = piped, False, False, False, False

    for index, item in enumerate(items):
        if isinstance(item, sinks._Body):
            bodies.append((pending.popleft() if pending else len(stages) - 1, item.piece))
            if item.piece.kind == "expand":
                inner.extend(text for text, _span in sinks._iter_expansions(item.piece.text))
            continue
        previous = items[index - 1] if index else None
        if isinstance(item, sinks._Op):
            text = item.text
            if text == "\n" and last_op in ("|", "|&", "&&", "||") and not words:
                continue  # a line continued after a pipe or list operator
            last_op = text
            if text in ("|", "|&"):
                close(piped=True)
            elif text in sinks._STAGE_ENDS:
                if text == "(":
                    following = items[index + 1] if index + 1 < len(items) else None
                    if isinstance(following, sinks._Op) and following.text == ")":
                        opaque = True  # `f() { …; }`: a function definition
                    depth += 1
                    compound = True
                close()
                if text == ")":
                    depth -= 1
                    opaque = opaque or depth < 0
                if text == ";;":
                    opaque = True
            elif text in sinks._REDIRECTS:
                operand_of = text
                fd = (
                    previous.pieces[-1].text
                    if isinstance(previous, sinks._Word) and previous.span[1] == item.span[0]
                    else ""
                )
                if text in ("<<", "<<-", "<<<") and (
                    (fd.isdigit() and fd != "0") or _FD_VARIABLE.fullmatch(fd)
                ):
                    opaque = True  # `exec 3<<EOF`, `cmd {fd}<<EOF`: not stdin
                if text in ("<<", "<<-"):
                    pending.append(len(stages))
                if text in ("<", "<&", "<>"):
                    reads_file = True
            continue
        last_op = ""
        if command.startswith("#", item.span[0]):
            comment = True
            continue  # a comment
        text = "".join(
            f"$({piece.text})" if piece.kind == "subst" else piece.text for piece in item.pieces
        )
        dynamic = any(
            piece.kind == "subst" or (piece.kind == "expand" and "$" in piece.text)
            for piece in item.pieces
        )
        if any(piece.kind == "subst" for piece in item.pieces):
            subst = True
            inner.extend(piece.text for piece in item.pieces if piece.kind == "subst")
        if _FD_PATH.search(text):
            opaque = True
        if any(
            piece.kind == "subst" and command.startswith(">(", piece.span[0])
            for piece in item.pieces
        ):
            opaque_output = True  # `tee >(bash)`, `> >(sh)`
        if operand_of is not None:
            if operand_of in _WRITE_REDIRECTS:
                targets.append(text)
                opaque_output = opaque_output or dynamic
            elif operand_of == ">&" and text not in ("1", "2", "-"):
                # `>&3`: wherever descriptor 3 points; `>&file` is a file.
                targets.append(text)
                opaque_output = opaque_output or dynamic or text.isdigit()
            elif operand_of == "<<<":
                herestrings.append((len(stages), text, item.pieces))
            operand_of = None
            continue
        following = items[index + 1] if index + 1 < len(items) else None
        if (
            isinstance(following, sinks._Op)
            and following.text in sinks._REDIRECTS
            and following.span[0] == item.span[1]
            and (text.isdigit() or text.startswith("{"))
        ):
            continue  # the `2` of `2>&1`, the `{fd}` of `{fd}<<EOF`: a descriptor
        if not words:
            if text in _COMPOUND_OPEN:
                depth += 1
            if text in _COMPOUND_CLOSE:
                depth -= 1
                opaque = opaque or depth < 0
            if text in _COMPOUND_OPEN | _COMPOUND_CLOSE | _RESERVED_WORDS:
                compound = True
        words.append((text, dynamic))
    close()
    return _Lexed(stages, bodies, herestrings, inner, opaque or depth != 0, comment)


def _inert(stage: _Stage) -> bool:
    """``stage`` is a bare :data:`_INERT_PROGRAMS` command: no substitution,
    no wrapper, and no write except to :data:`_NULL_TARGETS`."""
    tokens = stage.tokens
    return (
        bool(tokens)
        and tokens[0] in _INERT_PROGRAMS
        and len(tokens) == len(stage.words)
        and not (stage.compound or stage.opaque_output or stage.subst)
        and all(target in _NULL_TARGETS for target in stage.writes)
    )


def _stage_role(stage: _Stage) -> str | None:
    """What ``stage`` is on a data line, or None (it keeps every body):

    ``"inert"`` (:func:`_inert`), ``"data"`` (:data:`_PURE_DATA` within its
    option allowlist), ``"git"``/``"git-writer"`` (:data:`_GIT_DATA_SUBCOMMANDS`),
    ``"gh"`` (:func:`_gh_reads_data`) or an interpreter family
    (:func:`_interpreter`). A plain simple command only: a group, subshell,
    loop, branch or unnamed output is None. A wrapper prefix (``timeout``,
    ``env -S``, ``uvx``) is None; only :data:`_DATA_ENV` assignments are
    allowed, and only before a pure data program, since ``GIT_*``/``GH_*``/
    ``PYTHONPATH``/``NODE_OPTIONS`` re-point what git, gh or an interpreter runs.
    """
    if stage.compound or stage.opaque_output:
        return None
    if _inert(stage):
        return "inert"
    tokens = stage.tokens
    if not tokens:
        return None  # a bare assignment (`x=$(cat <<EOF…)`, S-9) or a reserved word
    prefix = stage.words[: len(stage.words) - len(tokens)]
    if any(dynamic or not _DATA_ENV.match(text) for text, dynamic in prefix):
        return None
    head, args = tokens[0], tokens[1:]
    if (family := _interpreter(os.path.basename(head), args)) is not None:
        # A path is allowed (`.venv/bin/python -`): a script of that name would
        # have to be written on this line, and a write keeps every body.
        return None if prefix else family
    if "/" in head:
        return None  # `./cat`, `bin/gh`: a local file named like a data program
    if head in _PURE_DATA:
        return "data" if _flags_ok(args, _PURE_DATA[head]) else None
    if prefix:
        return None
    if head == "git" and (sub := _git_subcommand(args)) is not None:
        return "git-writer" if sub in _GIT_WORKTREE_WRITERS else "git"
    if head == "gh" and _gh_reads_data(args):
        return "gh"
    return None


def _writes(stage: _Stage, role: str) -> bool:
    """Whether ``stage`` writes a file that is not a :data:`_NULL_TARGETS` sink."""
    written = [target for target in stage.writes if target not in _NULL_TARGETS]
    if role == "data" and stage.tokens[0] == "tee":
        written += [t for t in _positionals(stage.tokens[1:]) if t not in _NULL_TARGETS]
    return bool(written)


def _data_line(lexed: _Lexed) -> list[str | None] | None:
    """Per stage of ``lexed``, its :func:`_stage_role`, when the WHOLE line is
    data; else None, and every body on the line is kept.

    Closed by construction (PR #5057 round 2, manager ruling): every Wave 2
    bypass was a stripped body, or its output, meeting something on the SAME
    line that executes (a write, then ``make``/``just``/``git``/``bash``;
    ``| tee s.sh`` then ``bash``; ``x=$(cat <<EOF…)`` then a use; ``exec
    >s.sh``). So a body is stripped only when every stage of the line, at
    every ``$(…)``/backtick/``<(…)`` depth, has a role, and:

    - nothing is opaque: a heredoc on another descriptor, a function, an
      unbalanced group, a ``/dev/fd`` path, a comment inside a ``$(…)`` text
      (S-5), a here-string holding a ``$`` expansion (S-9), or nesting deeper
      than :data:`_OPAQUE_DEPTH`;
    - a line that WRITES a file (``cat > f``, ``tee f``) holds no git, gh or
      interpreter stage: a git hook or editor script, an imported module or a
      ``.husky`` file could be the body (B1);
    - an interpreter stage or a worktree-writing git stage (``apply``, ``am``,
      ``checkout-index``) is the line's only git/gh/interpreter stage.

    Raises what :func:`_lex_stages` raises.
    """
    roles: list[str | None] = []
    capable: list[str] = []
    writes = False
    pending: list[tuple[_Lexed, int]] = [(lexed, 0)]
    while pending:
        current, level = pending.pop()
        if current.opaque or (level and current.comment):
            return None
        if current.inner and level >= _OPAQUE_DEPTH:
            return None
        for _stage, _text, pieces in current.herestrings:
            if any(p.kind == "subst" or (p.kind == "expand" and "$" in p.text) for p in pieces):
                return None
        for stage in current.stages:
            role: str | None = None
            if stage.words:
                role = _stage_role(stage)
                if role is None:
                    return None
                writes = writes or _writes(stage, role)
                if role not in ("inert", "data"):
                    capable.append(role)
            elif any(target not in _NULL_TARGETS for target in stage.writes):
                return None  # `> s.sh` alone: a write with no program
            if level == 0:
                roles.append(role)
        pending.extend((_lex_stages(text), level + 1) for text in current.inner)
    if capable and writes:
        return None
    alone = [role for role in capable if role == "git-writer" or role in _INTERPRETER_SPAWN]
    if alone and len(capable) > 1:
        return None
    return roles


def _consumers(stages: list[_Stage], roles: list[str | None]) -> list[list[str]]:
    """Per stage of a data line: the interpreter families that read its stdin
    as a PROGRAM, its own and those it is piped on to (``cat <<EOF | python3
    -``). One backward pass (S-4: a per-body scan of every later stage was
    quadratic)."""
    families = [[role] if role in _INTERPRETER_SPAWN else [] for role in roles]
    result: list[list[str]] = [[] for _ in stages]
    tail: list[str] = []
    for index in range(len(stages) - 1, -1, -1):
        result[index] = families[index] + tail
        tail = result[index] if stages[index].piped_in else []
    return result


class _HeredocScan(NamedTuple):
    """What :func:`_strip_data_heredocs` found."""

    #: The line with its DATA bodies removed.
    command: str
    #: Extra command texts to classify: the ``$(…)`` groups of a stripped
    #: unquoted body and each here-string that is not data.
    extra: list[str]
    #: Nothing could be stripped safely; heredocs inside ``$(…)`` texts are
    #: kept as well (``x=$(cat <<EOF…); eval "$x"``).
    keep_nested: bool
    #: ``(reason, matched)`` when an interpreter reads a heredoc that spawns
    #: processes (:data:`_INTERPRETER_SPAWN`): the whole call is heavy.
    spawn: tuple[str, str] | None = None


#: An interpreter reading a heredoc as its program, somewhere in an unlexable line.
_INTERPRETER_HEREDOC = re.compile(r"\b(?:python[\d.]*|node|nodejs|ruby|perl)\b[^\n]*<<")


def _strip_data_heredocs(command: str) -> _HeredocScan:
    """``command`` without the heredoc bodies that are DATA, plus extra command
    texts to classify: the ``$(…)``/backtick groups of an UNQUOTED data body
    (the shell still runs those) and each here-string that is not data.

    Why (node2, 2026-12-10): heredoc bodies were classified as command lines,
    so a PR comment (``gh pr comment --body-file - <<'EOF'`` mentioning
    ``pytest tests/``), a ``python3 - <<'EOF'`` script whose string literal held
    ``affected_tests.py --evidence`` and a ``git commit -F - <<'EOF'`` message
    naming a pytest command were each refused after a 900 s queue wait.

    Rule, FAIL CLOSED: bodies are stripped only when the WHOLE line is data
    (:func:`_data_line`: every stage, at every depth, an allowlisted data
    program within its option allowlist or a bare ``echo``/``printf``/``true``/
    ``:``/``false``). On any other line every body stays and is classified as
    command lines exactly as on main. An interpreter reading the body as its
    program (``python3 - <<'EOF'``) is data unless the body matches
    :data:`_INTERPRETER_SPAWN`, which makes the whole call heavy.

    Lexing reuses :func:`local_operator.harness.secret_sinks._tokenize_shell`
    (quote-aware, yields each body with the stage that opened it), which
    RAISES on anything it cannot read; then nothing is stripped. All work is
    linear in the line (S-4). Imported lazily: only a line containing ``<<``
    pays for it.
    """
    if "<<" not in command:
        return _HeredocScan(command, [], False)
    from local_operator.harness import secret_sinks as sinks

    try:
        return _strip_lexed(command, sinks)
    except (sinks._LexFault, RecursionError):
        # Unreadable: keep everything, as main did; and an interpreter heredoc
        # that names a spawn anywhere is heavy (the body cannot be isolated).
        spawn = None
        if _INTERPRETER_HEREDOC.search(command):
            for family, pattern in _INTERPRETER_SPAWN.items():
                if found := pattern.search(command):
                    spawn = (f"{family} heredoc spawning a process", _line_at(command, found))
                    break
        return _HeredocScan(command, [], True, spawn)


def _line_at(text: str, found: re.Match[str]) -> str:
    """The line of ``text`` holding ``found``, for ``matched:``."""
    start = text.rfind("\n", 0, found.start()) + 1
    end = text.find("\n", found.end())
    return text[start : len(text) if end < 0 else end].strip()


def _strip_lexed(command: str, sinks: Any) -> _HeredocScan:
    """The body of :func:`_strip_data_heredocs`, inside its lex-fault guard."""
    lexed = _lex_stages(command)
    roles = _data_line(lexed)
    if roles is None:
        extra = [text for _stage, text, _pieces in lexed.herestrings]
        return _HeredocScan(command, extra, True)
    consumed = _consumers(lexed.stages, roles)
    spawn: tuple[str, str] | None = None

    def spawns(families: list[str], text: str) -> tuple[str, str] | None:
        for family in families:
            if found := _INTERPRETER_SPAWN[family].search(text):
                return (f"{family} heredoc spawning a process", _line_at(text, found))
        return None

    for stage, text, pieces in lexed.herestrings:
        literal = "".join(piece.text for piece in pieces if piece.kind != "subst")
        spawn = spawn or spawns(consumed[stage], literal)
    extra: list[str] = []
    drop: list[tuple[int, int]] = []
    for stage, piece in lexed.bodies:
        spawn = spawn or spawns(consumed[stage], piece.text)
        start, end = piece.span
        newline = command.find("\n", end)  # the terminator line goes with its body
        drop.append((start, len(command) if newline < 0 else newline + 1))
        if piece.kind == "expand":
            extra.extend(inner for inner, _span in sinks._iter_expansions(piece.text))
    kept: list[str] = []
    cursor = 0
    for start, end in sorted(drop):
        kept.append(command[cursor:start])
        cursor = end
    kept.append(command[cursor:])
    return _HeredocScan("".join(kept), extra, False, spawn)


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


def _segment_text(tokens: list[str]) -> str:
    """A segment as the classifier read it, for the refusal's ``matched:``."""
    return shlex.join(tokens).replace(_SUBST, "$(…)")


def _shell_c_index(args: list[str]) -> int | None:
    """The index in ``args`` of a ``bash -c`` command string, if any."""
    script = _shell_c_string(args)
    if script is None:
        return None
    flag = next(i for i, a in enumerate(args) if a[:1] == "-" and a[1:2] != "-" and "c" in a[1:])
    return flag + 1


def _executed_substitutions(segments: list[list[str]], count: int) -> list[bool]:
    """Per masked ``$(…)`` body, in order: is its OUTPUT run as shell?

    True for ``eval "$(…)"``, a ``bash -c "$(…)"`` string and a substitution
    in command position (``$(cat <<EOF…)``): there, a heredoc fed to ``cat``
    inside the substitution is the script, so its body stays classified. Any
    other argument (``git commit -m "$(cat <<'EOF'…)"``) is data. When the
    placeholders cannot be matched to the bodies one-to-one (a redirection
    operand dropped one), every body counts as executed: the old behaviour.
    """
    flags: list[bool] = []
    for segment in segments:
        stripped = _strip_wrappers(segment)
        offset = len(segment) - len(stripped)
        program = os.path.basename(stripped[0]) if stripped else ""
        c_index = _shell_c_index(stripped[1:]) if program in _SHELLS else None
        for position, token in enumerate(segment):
            local = position - offset  # index in `stripped`; negative in the wrapper prefix
            run = (
                local == 0
                or (program == "eval" and local > 0)
                or (c_index is not None and local == c_index + 1)
            )
            flags.extend([run] * token.count(_SUBST))
    return flags if len(flags) == count else [True] * count


def _classify_command(
    command: str,
    cwd: str | None,
    depth: int,
    seen: _Seen = frozenset(),
    *,
    keep_heredocs: bool = False,
    trace: list[str] | None = None,
    dry_run_ok: bool = False,
) -> str | None:
    """Heavy reason, :data:`_LONG_LIVED`, a :data:`_HEAVY_LONG_LIVED` verdict,
    or None for a whole command line.

    Every segment is classified: a long-lived segment no longer hides a heavy
    one beside it (``pnpm build && pnpm dev`` is heavy AND long-lived).
    Heredoc bodies that are data are dropped first (:func:`_strip_data_heredocs`)
    unless ``keep_heredocs``: this text is a substitution whose output is run.
    ``trace``, when given, receives the segment that produced the heavy reason
    (the innermost substitution body's own segment when that decided).
    ``dry_run_ok`` is passed to each top-level segment (:func:`_classify_segment`).
    """
    if depth > _MAX_DEPTH:
        return _shallow_guess(command)
    heavy: str | None = None
    matched = ""
    long_lived = False
    extra: list[str] = []
    if not keep_heredocs:
        command, extra, keep_nested, spawn = _strip_data_heredocs(command)
        if spawn is not None:
            # An interpreter heredoc that starts processes: heavy as a whole.
            heavy, matched = spawn
    else:
        keep_nested = True
    command, bodies = _mask_substitutions(command)
    segments = _segments(command)
    executed = _executed_substitutions(segments, len(bodies)) if bodies else []
    # `keep_nested`: the line was opaque or unreadable, so a heredoc inside a
    # substitution is kept too (`x=$(cat <<EOF…); eval "$x"`).
    nested = [(body, run or keep_nested) for body, run in zip(bodies, executed)]
    nested += [(text, keep_nested) for text in extra]
    for body, run in nested:
        # `$(pnpm build)` still runs the build; only its heaviness counts, since
        # a watcher's output can never be substituted (it would never end).
        sub: list[str] = []
        reason = _unpack(
            _classify_command(body, cwd, depth + 1, seen, keep_heredocs=run, trace=sub)
        )[0]
        if heavy is None and reason is not None:
            heavy, matched = reason, (sub[0] if sub else body)
    for segment in segments:
        if segment[0] in ("cd", "pushd"):
            cwd = _cd(cwd, segment[1:])
            continue
        reason, lived = _unpack(_classify_segment(segment, cwd, depth, seen, dry_run_ok=dry_run_ok))
        long_lived = long_lived or lived
        if heavy is None and reason is not None:
            heavy, matched = reason, _segment_text(segment)
    if trace is not None and heavy is not None:
        trace.append(matched)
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
        verdict = _classify_command(body, pkg_dir, depth + 1, seen | {(pkg_dir, script)})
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


#: ``make`` options that take a separate value (``-C dir``, ``-j 4``): inside
#: a bundle of short flags, the rest of the bundle is that value. ``O`` takes
#: an attached one (``-Onone`` is ``--output-sync=none``, which runs recipes;
#: agent review round 1, m4).
_MAKE_VALUE_FLAGS = frozenset("CfIoWjlEO")
_MAKE_DRY_RUN_LONG = frozenset({"--dry-run", "--just-print", "--recon", "--question"})


def _make_dry_run(args: list[str]) -> bool:
    """``make -n|-q|--dry-run|--just-print|--recon|--question``: nothing runs.

    Why (node2, 2026-12-10): ``make -n test`` only PRINTS the recipe, yet was
    classed ``make test`` and queued. ``-n`` may sit in a bundle (``-nk``,
    ``-kn``); a bundle letter that takes a value ends the bundle (``-C n`` /
    ``-Cn`` is the directory ``n``, ``-j4`` four jobs).

    Limit (agent review round 1, S-6): even under ``-n`` GNU make RUNS every
    recipe line that is ``+``-prefixed or contains ``$(MAKE)``/``${MAKE}``, so
    ``$(MAKE) -C sub && pytest tests/`` in a recipe really runs pytest. This
    flag test alone cannot see that; the caller also reads the makefile, see
    :func:`_makefile_recurses`, and keeps such a dry run heavy.
    """
    for arg in args:
        if arg == "--":
            return False
        if arg in _MAKE_DRY_RUN_LONG:
            return True
        if arg.startswith("-") and not arg.startswith("--"):
            for letter in arg[1:]:
                if letter in ("n", "q"):
                    return True
                if letter in _MAKE_VALUE_FLAGS:
                    break
    return False


#: A recipe line GNU make runs even under ``-n``: ``+``-prefixed (after any
#: ``@``/``-``) or naming ``$(MAKE)``/``${MAKE}``.
_MAKE_RUNS_UNDER_DRY_RUN = re.compile(r"^\t(?:[@\-\s]*\+|.*\$[({]MAKE[)}])", re.MULTILINE)


def _makefile_recurses(args: list[str], cwd: str | None) -> bool:
    """Whether the makefile ``make <args>`` reads (``-f``/``--file``, else the
    first of ``GNUmakefile``/``makefile``/``Makefile`` in ``-C`` dir or
    ``cwd``) has a recipe line that runs under ``-n``
    (:data:`_MAKE_RUNS_UNDER_DRY_RUN`). Cheap by contract, like
    :func:`_package_scripts`: one bounded read, no ``make`` subprocess. Not
    followed: ``include``d files and a custom ``.RECIPEPREFIX``. A makefile too
    large to read counts as recursing (fail closed); none at all, as not (make
    then fails before any recipe).
    """
    directory = Path(cwd or ".").expanduser()
    files: list[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        value = args[i + 1] if i + 1 < len(args) else ""
        if arg in ("-C", "--directory"):
            directory, i = directory / value, i + 2
            continue
        if arg in ("-f", "--file", "--makefile"):
            files.append(value)
            i += 2
            continue
        if arg.startswith("--directory="):
            directory = directory / arg.split("=", 1)[1]
        elif arg.startswith(("--file=", "--makefile=")):
            files.append(arg.split("=", 1)[1])
        elif arg.startswith("-C") and len(arg) > 2:
            directory = directory / arg[2:]
        elif arg.startswith("-f") and len(arg) > 2:
            files.append(arg[2:])
        i += 1
    names = files or ["GNUmakefile", "makefile", "Makefile"]
    for name in names:
        path = directory / name
        try:
            if not path.is_file():
                continue
            if path.stat().st_size > _PACKAGE_JSON_MAX_BYTES:
                return True
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if _MAKE_RUNS_UNDER_DRY_RUN.search(text):
            return True
        if not files:
            break  # make reads only the first default name that exists
    return False


def _lone_make_dry_run(command: str) -> bool:
    """Whether ``command`` is ONE ``make`` dry run plus bare inert commands
    (:func:`_inert`: ``echo``/``printf``/``true``/``:``/``false``) and nothing
    else: the only line whose ``make -n`` is light.

    Why (agent review round 2, B1; manager ruling): the makefile is read when
    the line is CLASSIFIED, before anything on it runs, so a stage that writes
    or fetches one (``cat > Makefile <<EOF…; make -n all``, ``printf … >
    Makefile && make -n test``) defeats :func:`_makefile_recurses`. Also
    refused: ``--eval``/``-E`` (adds makefile text, and ``$(shell …)`` runs
    under ``-n``), an expansion in the make words, an env prefix
    (``MAKEFLAGS=``) or wrapper, and make reading stdin. Any of those keeps
    main's verdict (``make test`` heavy). Lexing is paid only by a line that
    mentions ``make``.
    """
    if "make" not in command:
        return False
    from local_operator.harness import secret_sinks as sinks

    try:
        lexed = _lex_stages(command)
    except (sinks._LexFault, RecursionError):
        return False
    if lexed.opaque or lexed.inner or lexed.bodies or lexed.herestrings:
        return False
    makes = 0
    for stage in lexed.stages:
        if not stage.words:
            if any(target not in _NULL_TARGETS for target in stage.writes):
                return False
            continue
        if _inert(stage):
            continue
        words = [text for text, _dynamic in stage.words]
        if (
            words[0] != "make"
            or stage.compound
            or stage.opaque_output
            or stage.subst
            or stage.piped_in
            or stage.reads_file
            or any(dynamic for _text, dynamic in stage.words)
            or any(target not in _NULL_TARGETS for target in stage.writes)
            or any(
                w.startswith("--eval") or (w[:1] == "-" and w[1:2] != "-" and "E" in w)
                for w in words[1:]
            )
        ):
            return False
        makes += 1
    return makes == 1


def _classify_segment(
    tokens: list[str],
    cwd: str | None,
    depth: int = 0,
    seen: _Seen = frozenset(),
    *,
    dry_run_ok: bool = False,
) -> str | None:
    """Heavy reason (or a long-lived marker) for one simple command.

    ``dry_run_ok``: the whole line is a lone ``make`` dry run
    (:func:`_lone_make_dry_run`), so ``make -n`` may be light.
    """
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
        # A shell or `eval` string is a line of its own, and its bodies are
        # KEPT: judged alone, `bash -c "cat > s.sh <<EOF…" && bash s.sh` would
        # strip a body the outer line runs (agent review round 2, found while
        # checking this fix). A shell keeps every body anyway (_data_line).
        if script is None:
            return None
        return _classify_command(script, cwd, depth + 1, seen, keep_heredocs=True)
    if program == "eval":
        # `eval "pnpm build"` runs its words joined by spaces, as `bash -c` does.
        if not args:
            return None
        return _classify_command(" ".join(args), cwd, depth + 1, seen, keep_heredocs=True)
    if program == "run_bounded.py" or (
        _PYTHON.fullmatch(program) and args[:1] and os.path.basename(args[0]) == "run_bounded.py"
    ):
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
    if program in ("cargo", "go") and args[:1] and args[0] in ("build", "test"):
        return f"{program} {args[0]}"
    if program == "bundle" and args[:1] == ["exec"]:
        # `bundle exec pod install`: the Gemfile-pinned CocoaPods most iOS repos use.
        rest = [a for a in args[1:] if a != "--"]
        return _classify_segment(rest, cwd, depth + 1, seen) if rest else None
    if native := _classify_native_mobile(program, args):
        return native
    if dry_run_ok and program == "make" and _make_dry_run(args):
        if not _makefile_recurses(args, cwd):
            return None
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
    if _heavy_workers(_xdist_workers([*config, *env_addopts, *args])):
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

    Text that is DATA is not a command: heredoc bodies and here-strings on a
    line that is data END TO END (``gh pr comment --body-file - <<'EOF'``,
    ``git commit -F -``, ``cat > notes.md``; :func:`_data_line`) and a quoted
    argument (``git commit -m "…make test…"``) stay light. On any other line
    every body is classified as command lines, as before (fail closed). An
    interpreter reading its program from a heredoc (``python3 - <<'EOF'``) is
    light unless the body names a process-spawning construct
    (:data:`_INTERPRETER_SPAWN`), which makes the call heavy. ``make -n|-q``
    (dry run) is light only as the line's one non-inert command
    (:func:`_lone_make_dry_run`) and when its makefile runs nothing under
    ``-n`` (:func:`_makefile_recurses`); a pytest target held in a variable
    (``pytest "$T"``) is unknowable, so it stays heavy. The result's
    ``matched``/``matched_full`` name the segment that decided.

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
        return HeavyClass(f"memory_mb={int(memory_mb)}")
    trace: list[str] = []
    reason, long_lived = _unpack(
        _classify_command(command, cwd, 0, trace=trace, dry_run_ok=_lone_make_dry_run(command))
    )
    if reason is None:
        return None
    return HeavyClass(
        reason,
        long_lived=long_lived,
        polls_lease=polls_lease(command),
        matched=clip_matched(trace[0] if trace else ""),
        matched_full=trace[0] if trace else "",
    )


def clip_matched(text: str) -> str:
    """``text`` on one line, clipped to :data:`MATCHED_CHARS` with an ellipsis."""
    flat = text.replace("\r", "").replace("\n", "\\n").strip()
    return flat if len(flat) <= MATCHED_CHARS else flat[: MATCHED_CHARS - 1] + "…"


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


def configured_settings() -> Settings:
    """Read the switch LIVE (fresh ConfigManager) and the two env overrides.

    A broken ``config.yml`` or a malformed override must never stop a command,
    so any read failure or wrongly typed value falls back to the default.
    """
    enabled: Any = HEAVY_JOBS_ENABLED_DEFAULT
    try:
        from local_operator.config import ConfigManager
        from local_operator.paths import config_dir

        config = ConfigManager(config_dir())
        enabled = config.get_nested_value(HEAVY_JOBS_ENABLED_PATH, enabled)
    except Exception:  # noqa: BLE001 - config trouble must never block a command
        pass
    if not isinstance(enabled, bool):
        enabled = HEAVY_JOBS_ENABLED_DEFAULT
    # Slots: 0 = auto, 1.._MAX_SLOTS as given; anything else is auto.
    slots = int(_env_number(HEAVY_JOBS_SLOTS_ENV, HEAVY_JOBS_SLOTS_DEFAULT, 0, _MAX_SLOTS))
    wait = _env_number(
        HEAVY_JOBS_WAIT_SECONDS_ENV, HEAVY_JOBS_WAIT_SECONDS_DEFAULT, *_WAIT_SECONDS_RANGE
    )
    return Settings(enabled=enabled, slots=resolve_slot_count(slots), wait_seconds=wait)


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
        self._fd: int | None = fd
        self._record_path = record_path
        self._record = record
        # The heavy_audit fields this lease carries into its ``release`` line
        # (pid/session/label/memory_mb), plus the monotonic take time for
        # ``held_s``. None for a Lease built without auditing (tests).
        self._audit = audit
        self._taken = time.monotonic()

    @property
    def held(self) -> bool:
        return self._fd is not None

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
            heavy_audit.record(self._record_path.parent, "release", **core, **added)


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
) -> Lease | None:
    """Take a free slot without waiting, or return None when all are held.

    Every take is appended to the audit trail (:mod:`local_operator.heavy_audit`)
    with ``waited_s`` (the caller's time in the queue) and the ``memory_mb``
    ceiling; a slot whose previous holder died without releasing is logged as
    ``stale-reclaim`` first. ``label`` overrides the one derived from
    ``command`` (see :meth:`HeavyClass.label`).
    """
    if fcntl is None:
        return None
    label = label or heavy_audit.command_label(command)
    directory.mkdir(parents=True, exist_ok=True)
    for slot in range(max(1, slots)):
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
            # The label, never the command line: this file is readable by the
            # user's other processes and printed by every status surface, and
            # a heavy command line routinely carries a token (PR #4264 Q3).
            "command": label[:PREVIEW_CHARS],
            "started_at": time.time(),
            "pgid": None,
        }
        _write_record(record_path, record)
        audit = {
            "pid": holder_pid,
            "session": session_id or None,
            "label": label,
            "memory_mb": memory_mb,
        }
        heavy_audit.record(directory, "take", slot=slot, waited_s=round(waited_s, 3), **audit)
        return Lease(slot, fd, record_path, record, audit)
    return None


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
            )
        )
    return holders


def _holder_label(command: Any) -> str:
    """A record's ``command`` as a label; ``""`` when the record named none."""
    text = str(command or "").strip()
    return heavy_audit.command_label(text) if text else ""


def describe_holders(holders: Iterable[Holder]) -> str:
    """``<session or pid N> (<command>)`` for each holder, comma-joined."""
    parts = [f"{h.who()} ({h.command})" if h.command else h.who() for h in holders]
    return ", ".join(parts) if parts else "an unidentified holder"


@dataclass(frozen=True)
class Refusal:
    """The wait ran out; ``message`` is the tool error to return."""

    message: str
    holders: tuple[Holder, ...]


def refusal_message(
    holders: Iterable[Holder],
    waited: float,
    reason: str,
    wait_seconds: float | None = None,
    matched: str = "",
) -> str:
    """The refusal once the QUEUE bound ran out.

    The queue bound is the only bound that can refuse here: the command's own
    ``timeout`` starts at spawn and never caps the queue (PR #4104 Q3 found
    the old message blaming the wrong bound). So the remedy names the queue
    bound and its owner, the operator's harness environment, not a parameter
    the agent could change.

    ``matched`` (:attr:`HeavyClass.matched`) quotes the segment that made the
    line heavy: "pytest <directory>" alone did not show that a heredoc body or
    a ``"$T"`` target was the trigger (node2, 2026-12-10).
    """
    bound = f"{wait_seconds if wait_seconds is not None else waited:g}"
    named = f"{reason}; matched: {clip_matched(matched)}" if matched.strip() else reason
    return (
        f"HEAVY JOB QUEUE FULL: this command ({named}) waited {int(waited)}s, the "
        f"queue limit ({HEAVY_JOBS_WAIT_SECONDS_ENV}={bound}s), for the machine-wide "
        "heavy-job slot and did not get it.\n"
        f"Held by: {describe_holders(holders)}.\n"
        "Heavy builds/tests share a few slots per machine (one on hosts with 16 GB "
        "or less), so parallel builds cannot OOM the host. Retry once the holder "
        "finishes (check with `lop services status`). The operator can lengthen the "
        f"queue limit with {HEAVY_JOBS_WAIT_SECONDS_ENV} in lop's environment, or turn "
        "the queue off on this machine with bash.heavy_jobs.enabled=false."
    )


def queued_line(holders: Iterable[Holder], waited: float) -> str:
    return f"queued behind {describe_holders(holders)}, waited {int(waited)}s"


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
    matched: str = "",
) -> Lease | InheritedLease | Refusal | None:
    """Wait up to ``wait_seconds`` for a slot.

    Returns the :class:`Lease`, a :class:`Refusal` when the wait ran out, or
    ``None`` when ``aborted()`` turned true (the caller handles its own abort).
    ``on_wait`` receives the visible "queued behind …" line about once a second.

    Re-entrant: when this process verifiably runs under an ancestor's slot
    (:func:`inherited_lease`, read from ``environ``, default this process's
    environment) it returns that :class:`InheritedLease` at once, with a
    ``nested`` audit line, instead of queueing behind its own ancestor (the
    2026-11-20 deadlock, see :data:`HEAVY_LEASE_INHERITED_ENV`). ``matched``
    is the heavy segment the refusal quotes (:attr:`HeavyClass.matched`).
    """
    if sleep is None:
        import asyncio

        sleep = asyncio.sleep
    label = label or heavy_audit.command_label(command)
    inherited = inherited_lease(directory, environ)
    if inherited is not None:
        record_nested(directory, inherited, session_id=session_id, label=label)
        return inherited
    started = time.monotonic()
    last_note = -1.0
    while True:
        lease = try_acquire(
            directory,
            slots,
            session_id=session_id,
            command=command,
            waited_s=time.monotonic() - started,
            memory_mb=memory_mb,
            label=label,
        )
        if lease is not None:
            return lease
        waited = time.monotonic() - started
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
            return Refusal(refusal_message(holders, waited, reason, wait_seconds, matched), holders)
        if on_wait is not None and waited - last_note >= 1.0:
            last_note = waited
            on_wait(queued_line(read_holders(directory), waited))
        await sleep(min(_POLL_SECONDS, max(0.01, wait_seconds - waited)))


def status_line(directory: Path, slots: int, now: float | None = None) -> str:
    """The ``lop services status`` row: holders with age, or the free count.

    Counts EVERY live holder, not just those below the current slot count:
    auto sizing follows MemAvailable, which falls while builds run, so a
    holder taken under a larger count must not vanish from the report (PR
    #4104 R5). When they disagree the row says so: ``2 held (1 slot now)``.
    """
    holders = read_holders(directory)
    if not holders:
        return f"heavy jobs: 0/{slots} slots in use"
    now = time.time() if now is None else now
    parts = []
    for holder in holders:
        minutes = max(0, int((now - holder.started_at) // 60))
        parts.append(f"{holder.who()} {holder.command} ({minutes}m)")
    if len(holders) <= slots and all(holder.slot < slots for holder in holders):
        head = f"{len(holders)}/{slots} slots held"
    else:
        head = f"{len(holders)} held ({slots} slot{'s' if slots != 1 else ''} now)"
    return f"heavy jobs: {head}: " + "; ".join(parts)
