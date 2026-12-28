"""Reap orphaned process groups whose owning ``lop`` process died hard.

Every shell command the bash tool runs is detached into its own session +
process group on POSIX (``procstate.detached_popen_kwargs``), and
``execute_bash`` kills that group on every in-process stop path via ``_kill()``
-> ``procstate.terminate_process_tree``. Those paths — foreground timeout, real
abort, steering-detach, background-job cleanup, the final reap after a normal
exit — are complete and correct for any death the owning process is alive to
observe.

The one leak they cannot cover is a **HARD death of the owning ``lop``
process**: a SIGKILL when cmux replaces a session, an OOM kill, a crash. No
in-process code runs, so ``_kill()`` never fires. Because ``start_new_session``
already detached the group from the controlling terminal, the group receives no
SIGHUP either; it reparents to launchd/init (pid 1) and runs forever. This was
observed in the wild as a ``pyright`` group still alive ten hours after its
owner died.

This module closes that hole the same way :mod:`local_operator.session.retention`
closes the analogous "hard-killed session left an empty directory behind" hole
one level up: a liveness marker written at spawn, swept at the next startup, and
reaped **only when the OWNER is provably dead**.

The whole point — the invariant every line here defends — is in
:mod:`retention` too, and it is worth restating because a mistake here KILLS a
process rather than removing an empty directory:

    Reap ONLY genuine waste; NEVER a legitimate long-running command whose
    owning session is still alive.

A ten-hour ML trainer and a ten-hour stuck ``pyright`` are **identical** by
runtime, CPU%, and idle time, so those signals are BANNED as inputs to the
decision (see the ``ts`` field, which is diagnostics-only and which no branch in
this module may read). The one reliable signal is **owner liveness**: a group is
waste iff the ``lop`` process that spawned it is dead. That check delegates to
:func:`retention._process_alive` verbatim — the liveness probe is shared truth,
and a second copy could drift from the one retention already trusts.

Deliberately NOT folded into :mod:`retention`: retention's contract is "never
delete a transcript"; this module's contract is "kill a process group". Merging
a killer into the never-delete module would blur the single guarantee that file
exists to make. This module imports ``_process_alive`` from retention and
nothing else.

POSIX-only by nature. The leak is POSIX-specific (a new session orphaning the
group); ``os.killpg`` / ``os.getpgid`` do not exist on Windows, and
``_process_alive`` cannot probe there, so every entry point early-returns a
no-op on win32 and nothing is ever registered or reaped.

WHAT WINDOWS DOES INSTEAD, so the gap is not mistaken for an oversight: a
command killed while the owner is ALIVE still dies correctly there, because
``terminate_process_tree`` walks the tree with ``taskkill /T /F`` — the rungs
this module does not replace. What is missing is only the HARD-death reclaim,
and the platform has no equivalent to substitute silently: the native mechanism
is a kill-on-close Job Object per child, whose ``KILL_ON_JOB_CLOSE`` limit the
kernel fires when the LAST handle closes — which is not only the owner's death
but also a clean exit, so it would kill a deliberately detached survivor (a
``start``-ed server) that POSIX leaves running. Choosing between those two is a
product decision, not a port, so nothing here pretends to have made it:
:func:`_note_unsupported_platform_once` says so once, on the path where a user
would otherwise be told nothing.

SECOND LEAK, SAME LEDGER: a *surviving member* of a group whose leader exited.
``pnpm storybook & echo $!`` returns, the shell leader exits, and the dev server
stays in the SAME process group (reparented to launchd) for hours. The old
normal-exit path unregistered the ledger line unconditionally, so nothing — not
the owner's ``atexit`` reap, not the hard-death sweep (which reads a dead leader
as "group already dead") — ever saw it again. Measured: Storybook servers alive
10.5 h after the lane that started them finished, and a finished subagent child
shares its parent's ``lop`` process, so no process-exit hook fires for it either.

The contract added for that, and its limits:

- ``settle_group`` replaces the unconditional unregister. It probes the group
  with ``killpg(pgid, 0)`` (no fork on the hot path); only when members remain
  does it spend one ``ps`` to record them as ``survivors`` ``[{pid, start}]``.
- ``reap_session_groups`` ends what a SESSION started: it reads only this
  process's own ledger, only lines tagged with that ``session_id``. It is wired
  into ``Session`` disposal, which both a top-level session end and a finished
  subagent child pass through. It operates on ledger lines, never on pgids alone:
  a pgid may recur across lines of one ledger once its first group is gone.
- A survivor-bearing line is "still ours" iff a RECORDED ``(pid, start)`` member
  is alive in the same pgid (``_survivor_verdict``) — no pattern or name
  matching ever decides a kill.
- An explicit detach (``nohup``/``setsid``/``disown`` in the command) is honoured:
  the line is ``detached`` and the new paths never reap it. Pattern matching is
  permitted ONLY to SPARE, never to kill. Asymmetry, deliberate: session end
  spares every ``detached`` line, while process exit / the hard-death sweep spare
  one only once it has ``survivors`` (a live-leader ``nohup x`` keeps its
  pre-existing owner-death reap, since the owner's sink for it is gone).

Out of scope, on purpose: ``exec_mode --background`` workers. Those spawn
``python -m local_operator.exec_worker`` as a SEPARATE detached process (not via
``execute_bash``), so they never get a ledger line — and they should not: they
are deliberate fire-and-forget workers with their own SIGTERM lifecycle and
their own log file. AsyncJobManager-owned background bash jobs, by contrast, DO
go through ``execute_bash`` and so are registered like any command, keyed by the
same owner (the ``lop`` process); they are reaped only when that owner dies,
which is exactly correct — a detached background job outliving its owner is
waste, because the sink its output and completion were destined for died with
the owner.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from local_operator import procstate
from local_operator.proc_env import strip_run_credentials
from local_operator.session.retention import _process_alive

logger = logging.getLogger(__name__)

#: Directory under the config dir holding the per-owner ledgers. 0700 like the
#: rest of the config dir's private state; created lazily on first register.
PROC_GROUPS_DIRNAME = "proc-groups"

#: This module's view of the platform, a module-local copy for the same reason
#: retention keeps one (``_PLATFORM``): a test steers the Windows branch by
#: patching THIS name rather than the global ``sys.platform``, which would tell
#: every other thread in the process it is on Windows for the duration — and
#: this suite runs with threads.
_PLATFORM = sys.platform

#: Whether this platform can spawn/kill process groups at all. ``os.killpg`` and
#: ``os.getpgid`` are POSIX-only, and ``_process_alive`` cannot probe on
#: Windows, so the whole mechanism no-ops there (mirrors retention's
#: ``_LIVENESS_IS_VERIFIABLE``). Named rather than inlined so every entry point
#: reads the same decision.
_REAPING_IS_SUPPORTED = _PLATFORM != "win32"

#: Latched so the platform notice below is emitted at most once per process:
#: ``register_group`` runs on EVERY shell command, and a warning per command
#: would be noise the reader learns to skip.
_unsupported_notice_logged = False


def _note_unsupported_platform_once() -> None:
    """Say once that orphan reaping does not exist on this platform.

    WHY A LOG LINE AT ALL: the early returns below are the one part of this
    mechanism that is a SILENT no-op, and "silent" is the property that makes a
    missing safety net indistinguishable from a working one. It names the OS
    and the consequence because the reader of a session log is usually the one
    deciding whether a leaked process on a hard kill matters here. Once per
    process, on the first registration attempt — the moment the mechanism would
    have been used.
    """
    global _unsupported_notice_logged
    if _unsupported_notice_logged:
        return
    _unsupported_notice_logged = True
    logger.warning(
        "group reaper: process-group ledgers are POSIX-only, so on %s a shell "
        "command that outlives a HARD death of this process (Task Manager, "
        "console close, crash) is NOT reclaimed at the next startup; a command "
        "stopped while this process is alive is killed normally. The platform "
        "mechanism would be a kill-on-close Job Object, which also kills "
        "deliberately detached children on a clean exit — a product decision, "
        "not yet made (see local_operator/tools/group_reaper.py).",
        _PLATFORM,
    )


#: First N chars of the command, stored for the LOG LINE only. Never a decision
#: input. Bounded so a pathological one-line command cannot bloat the ledger.
_CMD_LOG_CHARS = 120

#: Hard bound on how long a ledger-lock acquire may retry before degrading to
#: running unlocked. Deliberately SHORT: this is a best-effort hygiene lock, not
#: a correctness-critical one (losing it costs at worst the pre-existing
#: lost-append, never a wrong kill — see ``_ledger_lock``).
#:
#: The contender worth sizing for is a LIVE peer that is itself wedged, holding
#: the lock while parked. Note it is NOT a lock leaked by a dead process:
#: ``flock`` is dropped by the kernel when the last fd on the open-file
#: description closes, and that includes a ``SIGKILL`` (measured — after killing
#: the holder the lock is granted in 0.000s). What a hard death leaks is the
#: ``.lock`` FILE, which ``_sweep_orphan_locks`` cleans; the LOCK itself is
#: already gone. A wedged live holder is the case that never releases, and it
#: was observed on this machine: 3 of 14 live ``lop`` processes parked in
#: ``flock``+``close``, two burning ~149% CPU for 800+ minutes. One wedged
#: process parks the next, and the freeze propagates between sessions.
#:
#: A generous timeout would not fix that, it would only move the freeze, so the
#: bound is sized off the HONEST contender instead: a sub-``PIPE_BUF`` append or
#: a small read-filter-rewrite, microseconds to low milliseconds. 0.3s sits two
#: orders of magnitude past the SLOW end of that range (100x a 3 ms rewrite, and
#: far more against the microsecond case), so an honest contender degrades only
#: long after it should have finished, while staying imperceptible to a user.
#: This deliberately diverges from ``auth.LOCK_ACQUIRE_TIMEOUT_S`` (15s): that
#: lock guards a destructive rotating-token double-spend, this one guards an
#: append whose loss is benign.
_LOCK_ACQUIRE_TIMEOUT_S = 0.3

#: Retry cadence for the non-blocking acquire: fast pickup for the common
#: released-in-a-moment case, then fewer wakeups once the holder is evidently
#: not finishing within our bound.
#:
#: Same SHAPE as the MCP OAuth refresh lock (geometric, 1.5x growth) but
#: deliberately re-tuned, and the values must NOT be "restored to parity" with
#: ``auth``'s 0.05/0.25 — that would silently break this bound. auth retries
#: against a 15s timeout; we retry against 0.3s, so its 0.25s ceiling is 83% of
#: our ENTIRE budget. Measured: this cadence gets 10 attempts inside 0.3s where
#: auth's would get 5, and a single 0.25s sleep step would mean one late attempt
#: and a bound that is a coin flip rather than a schedule. The cadence is
#: proportional to the timeout it serves; change one and re-derive the other.
_LOCK_RETRY_SLEEP_S = 0.01
_LOCK_RETRY_SLEEP_MAX_S = 0.05


#: An explicit, deliberate detach in the command text. The ONLY place this
#: module pattern-matches a command, and only to SPARE: a line carrying it is
#: never reaped by the survivor paths (session end, process exit, hard-death
#: sweep), because the operator asked for the process to outlive the call. A
#: false positive (the word inside a quoted string) merely leaks the way every
#: group leaked before this existed; a false negative is the case the reaper is
#: for. Never use a match to decide a KILL.
_DETACH_RE = re.compile(r"\b(?:nohup|setsid|disown)\b")

#: Longest SIGTERM->SIGKILL grace for one reaped group. Short on purpose: the
#: callers are session disposal and process exit, which must not stall; a dev
#: server that has not stopped in 2 s will not stop politely.
_TERM_GRACE_S = 2.0
_TERM_POLL_S = 0.05

#: Bounds the ``ps`` forks of the rare survivor paths so a wedged ``ps`` (it has
#: measured 0.4-13.6 s under fleet load) cannot stall a bash call or a dispose.
_PS_TIMEOUT_S = 5.0

#: Cap on recorded survivors per line (a build can leave dozens of workers); the
#: ownership check needs only ONE live recorded member, so more is wasted bytes.
_MAX_SURVIVORS = 16


@dataclass(frozen=True)
class ReaperSweepResult:
    """What one hard-death sweep did.

    Returned rather than only logged so a test (and a future benchmark) can
    assert the outcome without scraping log output, exactly as retention's
    ``SweepResult`` is used.
    """

    scanned_ledgers: int = 0
    reaped_groups: int = 0
    skipped_live_owners: int = 0
    errors: int = 0


def _owner_start_token(pid: int) -> str | None:
    """The opaque process-start token for ``pid``, or ``None`` if unreadable.

    ``ps -o lstart=`` prints a process's start time in a fixed, locale-stable
    form under ``LC_ALL=C`` (verified identical on macOS and Linux, e.g.
    ``Wed Aug 26 11:38:17 2026``). It needs no ``/proc`` (macOS has none) and no
    psutil (not installed), which is why it is used here instead of a
    platform-specific probe.

    The token is treated as **opaque**: stored and compared as a raw string,
    NEVER parsed into a datetime. That is a safety property, not laziness — a
    locale quirk or a ``ps`` format surprise can then only make two tokens
    *differ* (which errs toward NOT reaping, the safe direction), never make two
    genuinely-different processes' tokens falsely *match* (which could reap a
    live victim).

    Returns ``None`` when the pid is gone or ``ps`` fails for any reason; every
    caller treats ``None`` as "cannot establish identity" and refuses to reap.
    """
    if pid <= 0:
        return None
    try:
        # LC_ALL=C pins the month/day names so the token is byte-stable across
        # machines and users; text mode + explicit decode keeps it a str.
        completed = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            env={**strip_run_credentials(os.environ), "LC_ALL": "C"},
            check=False,
        )
    except (OSError, ValueError) as exc:  # ps missing, or bad argv
        logger.debug("group reaper: ps lstart failed for pid %s: %s", pid, exc)
        return None
    if completed.returncode != 0:
        # Non-zero almost always means "no such process" — the pid is gone.
        return None
    token = completed.stdout.strip()
    return token or None


def _own_start_token(pid: int) -> str | None:
    """:func:`_owner_start_token` for this process or a child it just started.

    Same text, read from the kernel on macOS: the ``ps`` it replaces ran after every
    bash command and cost ~260 ms each on the operator's Mac. Only the tokens this
    process RECORDS come from here. The sweeps, which decide from another process's
    token whether to kill a group, still ask ``ps``.
    """
    token = procstate.native_local_lstart(pid) if pid > 0 else None
    return _owner_start_token(pid) if token is None else token or None


#: Memoized start token for THIS process. The owner's own start token is
#: immutable for the life of the process, so the ``ps -o lstart=`` fork it costs
#: need only be paid once rather than on every register/unregister/kill of the
#: bash hot path (a session that spawns many short commands otherwise pays a
#: ``ps`` fork/exec per command just to re-derive a constant). ``None`` means
#: "not yet resolved" — a transient ``ps`` failure is NOT cached, so a later
#: call retries rather than poisoning the process with a permanent ``None``.
#:
#: Fork-staleness assumption: this memo is process-global, so a
#: fork-WITHOUT-exec child would inherit the PARENT's token under its own
#: (different) pid and read a stale identity. That is latent only and
#: unreachable on the install path — the reaper installs solely on the
#: interactive TUI / headless entry, which never forks without a following exec
#: (a fork+exec child re-imports this module and starts again at ``None``). If a
#: future entry point ever forks without exec, reset this in the child.
_SELF_START_TOKEN: str | None = None


def _self_start_token(pid: int) -> str | None:
    """The current process's own start token, cached; live probe for any other.

    Only ``os.getpid()``'s token is safe to memoize: it cannot change under a
    fixed pid. Any OTHER pid could be recycled between calls, so it must always
    be probed live (and no foreign value is ever stored here). This is the hot
    path — register/unregister/kill all call it — which is the whole reason the
    self case is cached rather than re-forking ``ps`` each time.
    """
    if pid != os.getpid():
        return _owner_start_token(pid)
    global _SELF_START_TOKEN
    if _SELF_START_TOKEN is None:
        _SELF_START_TOKEN = _own_start_token(pid)
    return _SELF_START_TOKEN


def _ledger_path(config_dir: Path, owner_pid: int, owner_start: str) -> Path:
    """Path to the ledger for the owner identified by ``(pid, start)``.

    One file per OWNER (the ``lop`` process), keyed by its two-factor identity
    so the soft-death handler and the sweep can both answer "which groups belong
    to owner P?" with a single stat, and a dead owner's whole ledger can be
    removed in one unlink after its groups are handled. The start token is
    sanitised into the filename (spaces/colons -> ``-``) so it is a legal,
    single-path-segment name on every filesystem while staying unique per owner.
    """
    safe_start = "".join(c if c.isalnum() else "-" for c in owner_start)
    return config_dir / PROC_GROUPS_DIRNAME / f"{owner_pid}-{safe_start}.jsonl"


#: Suffix appended to a ledger's name to form its advisory-lock sidecar. A
#: single named constant so the lock CREATOR (``_ledger_lock``) and the lock
#: HUSK reaper (the startup sweep) can never disagree on the name and leave a
#: file one of them cannot see.
_LOCK_SUFFIX = ".lock"


def _lock_path(ledger_path: Path) -> Path:
    """The advisory-lock sidecar path for ``ledger_path``.

    ``_ledger_lock`` creates ``<ledger>.lock`` next to the ledger; the sweep
    removes that husk when the owner is proven dead. Both go through here so the
    name is defined in exactly one place.
    """
    return ledger_path.parent / (ledger_path.name + _LOCK_SUFFIX)


def _owner_pid_from_lock(lock_path: Path) -> int | None:
    """Parse the owner pid out of a ``<pid>-<start>.jsonl.lock`` husk name.

    The sweep needs the owner pid to ask ``_process_alive`` before removing an
    ORPHAN lock (one with no surviving ledger to read the identity from). Only
    the pid is recoverable: the start token was sanitised into the filename
    (non-alphanumerics collapsed to ``-``), so it cannot be reversed — which is
    exactly why the orphan-lock pass reaps ONLY on the pid-gone row of the owner
    truth table (no token needed) and never on the recycle row. ``None`` for any
    name whose leading segment is not an integer, so an unexpected file is left
    alone rather than guessed at.
    """
    prefix = lock_path.name.split("-", 1)[0]
    try:
        return int(prefix)
    except ValueError:
        return None


def _resolve_config_dir(config_dir: Path | None) -> Path | None:
    """Resolve the config dir, ``None`` when the helper itself fails.

    ``config_dir=None`` means "ask :func:`paths.config_dir`", imported lazily so
    this module stays import-light and so a test that patched the env var is
    honoured on every call (the helper re-reads it each time).
    """
    if config_dir is not None:
        return config_dir
    try:
        from local_operator.paths import config_dir as app_config_dir

        return app_config_dir()
    except Exception as exc:  # noqa: BLE001 — best-effort; never break a command
        logger.debug("group reaper: cannot resolve config dir: %s", exc)
        return None


def register_group(
    pgid: int,
    cmd: str,
    *,
    config_dir: Path | None = None,
    owner_pid: int | None = None,
    session_id: str = "",
) -> None:
    """Append this group to the owner's ledger. Best-effort; never raises.

    ``session_id`` tags the line with the session whose tool call started the
    group, so :func:`reap_session_groups` can end exactly what one session
    started and nothing a sibling session did. Empty means "unattributed": such
    a line is only ever reaped by the owner-wide paths, never by a session end.

    Called at spawn, immediately after the pgid is known. Records the
    two-factor OWNER identity (this ``lop`` process's pid + start token) that
    the reap gate keys on, and the group leader's start token (the pgid-reuse
    defence — see :func:`sweep_orphan_groups`).

    Best-effort by design, exactly like ``retention.claim_session``: a marker
    that cannot be written (disk full, permission) must NEVER stop a command
    from running. The worst case of a missed marker is the pre-existing
    behaviour — one leaked group on a hard owner death.
    """
    if not _REAPING_IS_SUPPORTED:
        _note_unsupported_platform_once()
        return
    resolved = _resolve_config_dir(config_dir)
    if resolved is None:
        return
    pid = os.getpid() if owner_pid is None else owner_pid
    owner_start = _self_start_token(pid)
    if owner_start is None:
        # Cannot establish our own identity -> a ledger keyed by it would be
        # un-reapable (the sweep needs the start token to disambiguate reuse).
        # Skip rather than write an unusable line.
        logger.debug("group reaper: no start token for self (pid %s); skip register", pid)
        return
    # The leader pid IS the pgid for a group created by start_new_session; its
    # start token is the pgid-reuse defence recorded at the one moment we know
    # the group is genuinely ours.
    grp_leader_start = _own_start_token(pgid)
    entry = {
        "pgid": pgid,
        # Stage-4 rename of the ledger identity keys to ``runtime_pid`` /
        # ``runtime_start``: the sweep dual-reads them with the old
        # ``owner_pid``/``owner_start`` keys (``_entry_owner_identity``), and
        # ledgers are per-process and short-lived, so this write-new-only +
        # dual-read-for-one-release shape is ample (stage4-owner-retirement
        # §3). TODO: stop reading the old keys in the release that follows
        # this change.
        "runtime_pid": pid,
        "runtime_start": owner_start,
        "grp_leader_start": grp_leader_start,
        "cmd": cmd[:_CMD_LOG_CHARS],
        # Written only when set, keeping the common line as small as before.
        **({"session_id": session_id} if session_id else {}),
        # Decided on the FULL command (the stored ``cmd`` is truncated, so a
        # trailing ``& disown`` would be lost). SPARE-only signal: see
        # ``_DETACH_RE``.
        **({"detached": True} if _DETACH_RE.search(cmd) else {}),
        # Diagnostics ONLY. BANNED as a decision input (§2 of the design): a
        # stuck pyright and a live trainer are indistinguishable by age. No
        # branch in this module may read this field.
        "ts": _now(),
    }
    path = _ledger_path(resolved, pid, owner_start)
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Single append write of one JSON line. A POSIX append under PIPE_BUF
        # (this line is well under 512 bytes) is atomic, so parallel bash calls
        # from the same owner interleave cleanly at line boundaries without
        # rewriting the file — which is why the ledger is JSONL, not a
        # read-modify-write document. The SHARED ledger lock lets concurrent
        # appends still run together but blocks while a compacting unregister
        # holds the file EXCLUSIVE, so an append can never land inside (and be
        # lost by) that read-modify-rewrite window. See ``_ledger_lock``.
        with _ledger_lock(path, exclusive=False):
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
    except OSError as exc:
        logger.debug("group reaper: cannot register pgid %s: %s", pgid, exc)


def unregister_group(
    pgid: int,
    *,
    config_dir: Path | None = None,
    owner_pid: int | None = None,
) -> None:
    """Drop one pgid from THIS owner's ledger after a clean group death.

    Called on the normal-exit reap and the detached-job cleanup once the group
    is confirmed dead. Keeps a long host session's ledger from growing without
    bound and means a clean run leaves nothing for the sweep to consider.

    Best-effort: a missed unregister is harmless — the group is already dead, so
    both the soft-death and sweep paths find the leader gone and simply drop the
    line without killing anything.
    """
    if not _REAPING_IS_SUPPORTED:
        return
    resolved = _resolve_config_dir(config_dir)
    if resolved is None:
        return
    pid = os.getpid() if owner_pid is None else owner_pid
    owner_start = _self_start_token(pid)
    if owner_start is None:
        return
    path = _ledger_path(resolved, pid, owner_start)
    _rewrite_without_pgid(path, pgid)


def _group_has_members(pgid: int) -> bool:
    """Whether ANY process is still in group ``pgid`` — zero-fork.

    ``killpg(pgid, 0)`` delivers no signal and only reports whether the group
    exists. ``EPERM`` means a group exists that we may not signal: it cannot be
    one this process spawned (we spawned it under our own uid), so it is reported
    as "no members of ours" and the ledger line is dropped rather than kept.
    """
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return False
    return True


def _run_ps(argv: list[str]) -> subprocess.CompletedProcess[str] | None:
    """One bounded ``ps`` read under ``LC_ALL=C``; ``None`` when it cannot answer.

    ``None`` (missing binary, timeout) is the AMBIGUOUS outcome every caller
    must treat as "do not kill". A non-zero exit WITH output is still returned:
    ``ps -p a,b`` exits 1 when only some of the pids exist.
    """
    try:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            env={**strip_run_credentials(os.environ), "LC_ALL": "C"},
            check=False,
            timeout=_PS_TIMEOUT_S,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.debug("group reaper: %s failed: %s", argv[:3], exc)
        return None


def _parse_ps_rows(stdout: str, *, fields: int) -> list[list[str]]:
    """Split ``ps`` rows into ``fields`` leading tokens + the opaque ``lstart``.

    ``lstart`` contains spaces (``Wed Aug 26 11:38:17 2026``) and is kept
    verbatim as the LAST element, exactly like :func:`_owner_start_token` keeps
    it opaque: equality is the only operation ever performed on it.
    """
    rows: list[list[str]] = []
    for line in stdout.splitlines():
        parts = line.split(None, fields)
        if len(parts) == fields + 1:
            rows.append([*parts[:fields], parts[fields].strip()])
    return rows


def _group_pids_fork_free(pgid: int) -> list[int] | None:
    """Members of ``pgid`` by a kernel read with NO fork, or ``None`` = unknown.

    ``ps -axo`` measured 0.42-13.6 s on this fleet and its 5 s bound turned the
    settle snapshot into ``None`` under ordinary four-worker test load — measured
    here as ``TimeoutExpired`` on 3 of 9 settles, which is exactly how a survivor
    line lost its members and then read as "leader gone, group dead". The kernel
    listing answers in microseconds and needs no fork at all
    (``proc_listpids(PROC_PGRP_ONLY)`` / a ``/proc`` scan, see
    :func:`local_operator.mobile.resources.direct_group_pids`). ``[]`` is an
    ANSWER (group empty) and ``None`` is not one — callers must not conflate them.

    Imported lazily: this module is on the bash hot path and must not drag the
    mobile package into every session boot.
    """
    try:
        from local_operator.mobile.resources import direct_group_pids
    except Exception:  # noqa: BLE001 — an unimportable listing is "unknown"
        return None
    try:
        return direct_group_pids(pgid)
    except Exception:  # noqa: BLE001 — unknown never kills
        return None


def _start_tokens(pids: list[int]) -> dict[int, str]:
    """Start tokens for ``pids`` from ONE bounded ``ps -p``; empty when unreadable.

    Tokens are a best-effort EXTRA on top of the fork-free pid listing, so a
    failed read degrades to pid-only survivors rather than to no survivors at all
    (see :func:`_survivor_verdict` for what each form proves).
    """
    if not pids:
        return {}
    completed = _run_ps(["ps", "-o", "pid=,lstart=", "-p", ",".join(str(p) for p in pids)])
    if completed is None or (completed.returncode != 0 and not completed.stdout):
        return {}
    rows = _parse_ps_rows(completed.stdout, fields=1)
    return {int(pid_s): token for pid_s, token in rows if pid_s.isdigit()}


def _group_survivors(pgid: int) -> list[dict[str, object]] | None:
    """Snapshot ``[{pid, start}]`` of the processes now in group ``pgid``.

    Membership comes from the fork-free kernel listing; the start tokens are one
    bounded ``ps -p`` over just those pids, and a survivor whose token could not
    be read is still recorded (``start: ""``). ``None`` when even the membership
    is unknowable. Only called on the rare path where a group outlived its
    leader; a clean exit never reaches it.
    """
    pids = _group_pids_fork_free(pgid)
    if pids is None:
        return None
    mine = [pid for pid in pids if pid != os.getpid()][:_MAX_SURVIVORS]
    if not mine:
        return []
    tokens = _start_tokens(mine)
    return [{"pid": pid, "start": tokens.get(pid, "")} for pid in mine]


def _annotate_entry(path: Path, pgid: int, updates: dict[str, object]) -> None:
    """Merge ``updates`` into the NEWEST ledger line for ``pgid``. Best-effort.

    ONLY the last matching line: ``settle_group`` annotates the line its own
    command just registered, and register appends. A survivor-bearing line now
    outlives its command, so an older line with the same pgid can still be in the
    file (the pid/pgid wrapped and was handed to a later command, possibly of
    another session). Stamping that stale line with the new command's survivors
    would let the old session's dispose pass the ownership check against the new
    session's live group and kill it. Pgid uniqueness among the lines of one
    ledger is therefore NOT assumed here; only "last appended = ours" is.

    Same read-modify-rewrite discipline (and EXCLUSIVE lock) as
    :func:`_rewrite_without_pgid`; unreadable lines are kept verbatim.
    """
    with _ledger_lock(path, exclusive=True):
        try:
            raw_lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            logger.debug("group reaper: cannot read ledger %s: %s", path, exc)
            return
        parsed: list[object] = []
        newest = -1
        for index, line in enumerate(raw_lines):
            try:
                obj: object = json.loads(line)
            except (ValueError, TypeError):
                obj = None
            parsed.append(obj)
            if isinstance(obj, dict) and obj.get("pgid") == pgid:
                newest = index
        if newest < 0:
            return
        target = parsed[newest]
        assert isinstance(target, dict)
        target.update(updates)
        raw_lines[newest] = json.dumps(target)
        try:
            path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
        except OSError as exc:
            logger.debug("group reaper: cannot rewrite ledger %s: %s", path, exc)


def settle_group(
    pgid: int,
    *,
    config_dir: Path | None = None,
    owner_pid: int | None = None,
) -> None:
    """Close out a finished command's ledger line — unless members outlived it.

    Replaces the unconditional :func:`unregister_group` on ``execute_bash``'s
    normal-exit paths. The distinction is the whole fix: ``cmd & echo $!``
    returns, the shell LEADER exits, and the backgrounded process stays in the
    same group. Unregistering then erased the only record that something of
    ours was still running, and every later reaper reads a dead leader as "group
    already dead".

    HOT PATH IS FORK-FREE: ``killpg(pgid, 0)`` answers "any member left?" with a
    syscall. Nothing left (the overwhelmingly common case) -> unregister exactly
    as before. Members left -> the group's members are snapshotted into
    ``survivors`` so the ownership check can later prove the group is the
    original one (see :func:`_survivor_verdict`) and the line stays.

    The snapshot's MEMBERSHIP comes from the fork-free kernel listing, never from
    ``ps``: ``ps`` measured 0.42-13.6 s here and its 5 s bound was producing
    ``None`` snapshots under four-worker test load, which silently left lines
    with no members recorded. Start tokens are the one ``ps -p`` left on this
    path and are optional (a survivor with no token is still recorded). An
    unreadable membership keeps the line with no survivors, and such a line is
    then AMBIGUOUS to :func:`_leader_verdict` (a freed pgid can be taken by
    another session's group), so it is kept unkilled rather than reaped blind.
    """
    if not _REAPING_IS_SUPPORTED:
        return
    if not _group_has_members(pgid):
        unregister_group(pgid, config_dir=config_dir, owner_pid=owner_pid)
        return
    survivors = _group_survivors(pgid)
    if survivors is not None and not survivors:
        # The listing says the group is empty although the probe just saw a
        # member: a race, or an unreliable read. Re-probe rather than trusting
        # one answer — trusting it here is what deleted a live group's record.
        if not _group_has_members(pgid):
            unregister_group(pgid, config_dir=config_dir, owner_pid=owner_pid)
        return
    resolved = _resolve_config_dir(config_dir)
    pid = os.getpid() if owner_pid is None else owner_pid
    owner_start = _self_start_token(pid)
    if resolved is None or owner_start is None or survivors is None:
        return
    _annotate_entry(_ledger_path(resolved, pid, owner_start), pgid, {"survivors": survivors})


def _try_lock_ledger(fd: int, *, exclusive: bool) -> bool:
    """ONE non-blocking attempt at the ledger lock. True when taken.

    Mirrors :func:`local_operator.mcp.auth._try_lock_exclusive` — the same idiom
    for the same reason — but keeps this module's readers/writer distinction:
    ``exclusive`` selects ``LOCK_EX`` for a compacting rewrite and ``LOCK_SH``
    for an append, so concurrent appends still proceed together.

    Non-blocking is REQUIRED here, not a style choice. ``LOCK_NB`` is what keeps
    the caller off the kernel wait queue, and on macOS/BSD a thread parked in
    ``flock(fd)`` blocks any other thread's ``os.close(fd)`` until that
    ``flock()`` returns — which, against a live peer that is itself wedged while
    holding the lock, is never (see ``_LOCK_ACQUIRE_TIMEOUT_S`` for why a wedged
    LIVE holder, and not a dead one, is the contender that matters).

    The callers that reach this are ``register_group`` (SHARED) and
    ``_rewrite_without_pgid`` via ``unregister_group`` (EXCLUSIVE) — the BASH
    path, which runs them on asyncio worker threads. ``kill_own_groups`` does NOT
    take this lock; it is only where the damage becomes visible, because
    ``concurrent.futures`` joins those worker threads at interpreter shutdown, so
    one parked worker means the process never exits. On ``/reload`` that lands
    after the TUI has restored the terminal and before ``replace_self()``: a
    shell prompt, a process that never dies, and a Ctrl+C that cannot help (the
    soft-death handler deliberately spares SIGINT, and the parked thread is
    inside a C syscall where no Python handler runs). Same bug shape as #401 in
    the MCP OAuth refresh lock. Retrying a non-blocking attempt is strictly
    weaker than blocking and is the only shape that cannot hang, so do NOT
    "simplify" this back into ``fcntl.flock(fd, fcntl.LOCK_EX)``.

    Contention is the expected outcome and returns False, letting the caller
    degrade to running unlocked. Anything else is a real fault that retrying
    cannot fix, so it is raised for the caller's existing degrade path.
    """
    import errno
    import fcntl

    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        return True
    except OSError as lock_err:
        if lock_err.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
            return False
        raise


def _acquire_ledger_lock(fd: int, *, exclusive: bool) -> bool:
    """Retry the non-blocking acquire to ``_LOCK_ACQUIRE_TIMEOUT_S``. Worker-safe.

    Returns True with the lock held, or False when the bound elapsed under
    contention — the caller then runs unlocked, which is the documented degrade
    (see :func:`_ledger_lock`). A real fault propagates as ``OSError`` into the
    caller's existing degrade path; retrying could not fix it.

    Every attempt is non-blocking, so this function can be abandoned by nothing
    worse than the bound: unlike a blocking acquire it never parks a thread in
    the kernel, and therefore never makes a sibling's ``os.close()`` of this fd
    hang on macOS.
    """
    deadline = time.monotonic() + _LOCK_ACQUIRE_TIMEOUT_S
    sleep_s = _LOCK_RETRY_SLEEP_S
    while True:
        if _try_lock_ledger(fd, exclusive=exclusive):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(sleep_s)
        sleep_s = min(sleep_s * 1.5, _LOCK_RETRY_SLEEP_MAX_S)


@contextlib.contextmanager
def _ledger_lock(path: Path, *, exclusive: bool) -> Iterator[None]:
    """Advisory ``flock`` serialising ledger COMPACTION against APPENDS.

    Registration is a lock-free atomic append and unregistration a
    read-filter-truncate-rewrite. Without coordination a register append that
    lands between an unregister's read and its truncating write is silently
    lost, so that group never enters the ledger and a later hard owner-death
    never reaps it. The window is real here because parallel bash + background
    jobs from one owner is a first-class feature.

    The fix is a classic readers/writer lock keyed per owner ledger (each owner
    has its own file, so owners never contend): appends take it SHARED so they
    still proceed concurrently with each other (a POSIX sub-``PIPE_BUF`` append
    is already atomic between appenders and must not be serialised on the hot
    path), while the compacting unregister takes it EXCLUSIVE so no append is
    in flight while it truncates and rewrites.

    Best-effort: if the lock itself cannot be taken (permissions, an exotic FS
    without ``flock``, or simply CONTENTION) we DEGRADE to running unlocked
    rather than block or fail a command — the worst case is the pre-existing
    lost-append behaviour, never a wrong kill. POSIX only; reached solely after
    the ``_REAPING_IS_SUPPORTED`` guard, so ``fcntl`` (absent on Windows) is
    imported lazily here.

    The acquire is BOUNDED and NON-BLOCKING, which is what makes that promise
    true rather than aspirational. It once was not: a bare blocking ``flock``
    here honoured the docstring only when the lock happened to be free, so a
    live peer wedged while holding it parked the acquiring worker thread for
    good and the process could no longer exit on ``/reload``.
    :func:`_try_lock_ledger` carries the full reasoning — which callers actually
    reach this, and why macOS turns a parked acquire into a dead event loop. Do
    not reintroduce a blocking acquire, and do not stretch
    ``_LOCK_ACQUIRE_TIMEOUT_S`` into a long wait — that only relocates the hang.

    The fd is opened, retried on, and closed all on the CALLING thread, so no
    other thread can ever close a descriptor this one is inside a lock call on
    (the fd-ownership rule from ``auth._acquire_locked_fd``). Here that holds by
    construction: the acquire never blocks, so the descriptor is never left with
    an outstanding lock syscall on it.
    """
    fd: int | None = None
    try:
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            lock_path = _lock_path(path)
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            if not _acquire_ledger_lock(fd, exclusive=exclusive):
                # Contended past the bound: run unlocked. Debug, not warning —
                # this is a tolerated outcome on a best-effort hygiene lock, and
                # the teardown path must stay silent on a restored terminal.
                logger.debug(
                    "group reaper: ledger lock contended for %s after %.2fs; proceeding unlocked",
                    path,
                    _LOCK_ACQUIRE_TIMEOUT_S,
                )
                with contextlib.suppress(OSError):
                    os.close(fd)
                fd = None
        except (OSError, ImportError) as exc:
            # Degrade to unlocked: never block or break a command over the lock.
            logger.debug("group reaper: ledger lock unavailable for %s: %s", path, exc)
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
                fd = None
        yield
    finally:
        if fd is not None:
            with contextlib.suppress(OSError, ImportError):
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)


def _rewrite_without_pgid(path: Path, pgid: int, session_id: str | None = None) -> None:
    """Rewrite ``path`` keeping every line whose ``pgid`` differs. Best-effort.

    Reads the whole ledger, filters the one pgid, and writes it back under an
    EXCLUSIVE ledger lock so a concurrent register append cannot be lost between
    this read and this truncating write (see :func:`_ledger_lock`). Torn or
    unparseable lines are KEPT verbatim (never silently dropped by a filter that
    could not read them). If nothing remains, the file is unlinked so the
    owner's ledger disappears once its last group is accounted for.
    """
    with _ledger_lock(path, exclusive=True):
        _rewrite_without_pgid_locked(path, pgid, session_id)


def _rewrite_without_pgid_locked(path: Path, pgid: int, session_id: str | None = None) -> None:
    """The read-filter-rewrite body of :func:`_rewrite_without_pgid`.

    Split out so the exclusive-lock scope in the caller stays a thin wrapper and
    the filtering logic is testable directly. Callers MUST hold the ledger lock.
    """
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return
    except OSError as exc:
        logger.debug("group reaper: cannot read ledger %s: %s", path, exc)
        return
    kept: list[str] = []
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except (ValueError, TypeError):
            # Unparseable (possibly a torn concurrent append): keep it, since
            # dropping a line we could not read would lose a sibling's group.
            kept.append(line)
            continue
        if (
            isinstance(obj, dict)
            and obj.get("pgid") == pgid
            # A session-scoped removal must not take a same-pgid line that
            # belongs to another session (recycled pgid), see _annotate_entry.
            and (session_id is None or obj.get("session_id") == session_id)
        ):
            continue
        kept.append(line)
    try:
        if kept:
            path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        else:
            path.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("group reaper: cannot rewrite ledger %s: %s", path, exc)


def kill_own_groups(
    *,
    config_dir: Path | None = None,
    owner_pid: int | None = None,
) -> None:
    """SOFT-DEATH path: reap every still-live group THIS owner registered.

    Wired at the TUI/headless entry via ``atexit`` + a SIGTERM handler +
    the teardown ``finally``, so a catchable stop (the polite cmux stop, a
    launchd stop, a clean quit) reaps this process's groups precisely and
    instantly instead of waiting for the next process's startup sweep. NOT
    wired on SIGINT: a headless-REPL Ctrl-C is a turn abort that spares live
    ``background=true`` jobs, so reaping there would kill a live owner's groups
    (see ``_install_group_reaper_soft_death`` in ``cli.py``).

    **Scope guarantee**: this reads ONLY the current process's own ledger
    (``<config_dir>/proc-groups/<self_pid>-<self_start>.jsonl``). It never scans
    another owner's ledger, so a sibling ``lop``'s live groups are untouchable by
    construction — this can only ever kill groups THIS process spawned.

    Idempotent: a second call finds the ledger already unlinked and does
    nothing; a ``killpg`` on an already-dead group raises ``ProcessLookupError``,
    which is suppressed. POSIX only.
    """
    if not _REAPING_IS_SUPPORTED:
        return
    resolved = _resolve_config_dir(config_dir)
    if resolved is None:
        return
    pid = os.getpid() if owner_pid is None else owner_pid
    owner_start = _self_start_token(pid)
    if owner_start is None:
        return
    path = _ledger_path(resolved, pid, owner_start)
    try:
        entries = _read_ledger(path)
    except OSError:
        return
    for entry in entries:
        # This IS our own ledger, so the owner check is moot — but the
        # pgid-reuse (victim) gate still applies: between a group's death and
        # this call the pgid may have been recycled onto an unrelated live
        # group, and killing that would murder an innocent. Same guard as the
        # sweep.
        _reap_if_still_ours(entry)
    # Drop the whole ledger: this process is going away, so nothing more will be
    # appended to it, and everything in it has now been handled.
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def sweep_orphan_groups(
    config_dir: Path,
    *,
    self_pid: int | None = None,
) -> ReaperSweepResult:
    """HARD-DEATH path: reap groups whose owning ``lop`` process is provably dead.

    Runs at startup beside the retention sweep, off-loop, best-effort. Scans
    every owner's ledger under ``proc-groups/``; for each whose owner is dead
    (two-factor identity, below), kills every still-live registered group whose
    leader identity still matches, then unlinks the ledger. A LIVE owner's
    ledger is never touched — that is the live-trainer guarantee.

    OWNER identity is two-factor (``runtime_pid`` + ``runtime_start``; the
    pre-rename ``owner_pid``/``owner_start`` keys are still accepted, see
    ``_entry_owner_identity``), because a bare pid is forgeable: after the OS
    recycles a dead ``lop``'s pid onto an unrelated live process, a bare-pid
    probe reads "alive" and the sweep would refuse to reap a
    genuinely-orphaned group forever. The truth table:

        _process_alive(owner_pid) | start token | verdict
        --------------------------|-------------|--------------------------------
        False (pid gone)          | —           | owner dead        -> reap
        True                      | matches     | owner ALIVE       -> NEVER reap
        True                      | differs     | pid recycled/dead -> reap
        True                      | unreadable  | ambiguous         -> NEVER reap

    Every ambiguous cell resolves to NOT reaping.

    POSIX only; on Windows returns an empty result and reaps nothing (mirrors
    retention). Best-effort: a scan error is counted and swallowed so a sweep
    failure never blocks session start.
    """
    result = ReaperSweepResult()
    if not _REAPING_IS_SUPPORTED:
        _note_unsupported_platform_once()
        return result
    me = os.getpid() if self_pid is None else self_pid
    groups_dir = config_dir / PROC_GROUPS_DIRNAME
    try:
        ledgers = sorted(groups_dir.glob("*.jsonl"))
    except OSError as exc:
        logger.debug("group reaper: cannot list %s: %s", groups_dir, exc)
        return result
    scanned = 0
    reaped = 0
    skipped_live = 0
    errors = 0
    for ledger in ledgers:
        scanned += 1
        try:
            entries = _read_ledger(ledger)
        except OSError as exc:
            # A wholly-unreadable ledger is left in place (err toward keeping
            # evidence), never blindly unlinked.
            logger.debug("group reaper: cannot read ledger %s: %s", ledger, exc)
            errors += 1
            continue
        if not entries:
            # Empty or all-torn ledger with nothing actionable: remove the shell
            # so the directory does not accumulate husks. Safe — no pgid to act
            # on.
            _safe_unlink(ledger)
            continue
        # Owner identity is taken from the FILE's first readable entry: every
        # line in one ledger shares the same owner by construction (it is keyed
        # by owner). If the owner is our own live pid, this is a sibling-safe
        # skip — but that only happens if a stale ledger from a PRIOR process
        # reused our pid, which the start-token check below still resolves
        # correctly.
        identity = _entry_owner_identity(entries[0])
        if identity is None:
            errors += 1
            continue
        owner_pid, owner_start = identity
        if owner_pid == me:
            # Never reap groups attributed to the sweeping process itself; the
            # soft-death path owns those.
            skipped_live += 1
            continue
        verdict = _owner_is_dead(owner_pid, owner_start)
        if verdict is None:
            # Ambiguous (pid alive, token unreadable) -> never reap.
            skipped_live += 1
            continue
        if not verdict:
            # Owner alive, token matches -> the live-trainer case. Leave the
            # ledger entirely untouched; it belongs to a running session.
            skipped_live += 1
            continue
        # Owner is provably dead: reap each still-ours group, then drop the
        # ledger AND its lock husk. Removing the lock here (rather than via a
        # separate liveness check) ties husk cleanup to the exact moment this
        # sweep has already PROVEN the owner dead — no new liveness logic, and
        # never a live owner's lock, since a live owner's ledger is skipped
        # above before this point is reached.
        for entry in entries:
            if _reap_if_still_ours(entry):
                reaped += 1
        _safe_unlink(ledger)
        _safe_unlink(_lock_path(ledger))
    # Second pass: reap ORPHAN lock husks — ``*.jsonl.lock`` files whose ledger
    # was already unlinked by a clean-exit compaction (unregister/kill_own_groups
    # remove the ledger but leave the lock sidecar behind) or by the loop above.
    # This is the husk source that actually accumulates: the common path is a
    # graceful shutdown, which never leaves a ledger for the loop above to key
    # on. Guarded on the SINGLE unambiguous owner-death signal recoverable from a
    # lock name alone — the pid is gone (``_process_alive`` false) — because the
    # start token cannot be reversed out of the sanitised filename. A lock whose
    # pid is still alive, or whose name is not pid-parseable, is left untouched:
    # every ambiguous case errs toward NOT touching a possibly-live owner's lock.
    errors += _sweep_orphan_locks(groups_dir)
    return ReaperSweepResult(
        scanned_ledgers=scanned,
        reaped_groups=reaped,
        skipped_live_owners=skipped_live,
        errors=errors,
    )


def _sweep_orphan_locks(groups_dir: Path) -> int:
    """Unlink ``*.jsonl.lock`` husks whose owner pid is provably gone.

    Called after the ledger loop so any lock paired with a still-present ledger
    has already been handled (a live owner's ledger — and thus its lock — was
    skipped; a dead owner's ledger and lock were removed together). What remains
    are ORPHAN locks: sidecars left behind when a clean shutdown compacted the
    ledger away but not its lock file. Reap one ONLY when its parsed owner pid is
    no longer a live process; a pid still alive, or a name that does not start
    with an integer, is left in place. Returns the count of errors swallowed so
    the caller can fold them into the sweep result. Best-effort throughout: a
    stray husk is cosmetic, never worth failing a session start over.
    """
    errors = 0
    try:
        locks = sorted(groups_dir.glob("*" + _LOCK_SUFFIX))
    except OSError as exc:
        logger.debug("group reaper: cannot list locks in %s: %s", groups_dir, exc)
        return errors
    for lock in locks:
        owner_pid = _owner_pid_from_lock(lock)
        if owner_pid is None:
            # Unparseable name — not ours to guess at. Leave it.
            continue
        if _process_alive(owner_pid):
            # Owner pid still live: this lock may belong to a running session's
            # ledger that simply has no groups registered right now. Never touch
            # a possibly-live owner's lock.
            continue
        _safe_unlink(lock)
    return errors


def _entry_owner_identity(entry: dict[str, object]) -> tuple[int, str] | None:
    """Resolve an entry's two-factor owner identity, tolerating old ledgers.

    The Stage-4 owner->runtime rename changed the ledger keys written by
    ``register_group`` to ``runtime_pid``/``runtime_start``, but a ledger
    written by an older binary still carries ``owner_pid``/``owner_start``. A
    sweep that read only the new keys would fail the type check on those old
    ledgers, count them as errors, and leave them in place forever — meaning a
    hard-killed older build's groups are never reaped, the exact bug class
    this module exists to close (stage4-owner-retirement §3). Dual-read is
    safe because ledgers are per-process and short-lived, so one release of
    it is ample. New key wins when both are present; ``None`` when neither
    yields a well-typed pair.

    TODO: drop the old-key fallback in the release that follows this change.
    """
    pid = entry.get("runtime_pid")
    start = entry.get("runtime_start")
    if isinstance(pid, int) and isinstance(start, str):
        return pid, start
    old_pid = entry.get("owner_pid")
    old_start = entry.get("owner_start")
    if isinstance(old_pid, int) and isinstance(old_start, str):
        return old_pid, old_start
    return None


def _owner_is_dead(owner_pid: int, owner_start: str) -> bool | None:
    """Is the ledger's owner provably dead? ``None`` when it cannot be decided.

    Implements the owner-side truth table. Returns ``True`` (reap) only when the
    pid is gone OR the pid is alive but its start token differs (pid recycled
    onto a different process). Returns ``False`` (never reap) when the original
    owner is provably still alive. Returns ``None`` (never reap, ambiguous) when
    the pid is alive but its current start token is unreadable.
    """
    if not _process_alive(owner_pid):
        return True  # pid gone -> owner dead -> reap
    current = _owner_start_token(owner_pid)
    if current is None:
        return None  # alive but unreadable -> ambiguous -> never reap
    if current != owner_start:
        return True  # pid recycled onto a different process -> owner dead -> reap
    return False  # same pid, same start -> original owner ALIVE -> never reap


def _entry_survivors(entry: dict[str, object]) -> list[tuple[int, str]]:
    """The well-formed ``(pid, start)`` survivors recorded on a ledger line."""
    raw = entry.get("survivors")
    out: list[tuple[int, str]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and isinstance(item.get("pid"), int):
                start = item.get("start")
                out.append((item["pid"], start if isinstance(start, str) else ""))
    return out


def _survivor_verdict(pgid: int, survivors: list[tuple[int, str]]) -> bool | None:
    """Is group ``pgid`` still the ORIGINAL group? ``None`` when unknowable.

    True iff at least one RECORDED member is alive, still in ``pgid``, and either
    has no recorded start token or one that matches. WHY this is sufficient: the
    kernel cannot hand a pgid to a new group while any member of the old one
    lives, and a recycled member PID would carry a different start token. So one
    recorded member still inside the group proves nobody else owns that pgid,
    which the leader-based check cannot say once the leader has exited.

    Membership is read FORK-FREE first (``ps`` has measured 0.42-13.6 s here, and
    its timeout is what emptied this record in the first place); a recorded start
    token is verified by one bounded ``ps -p``. ``ps`` unreadable for a
    token-bearing record leaves it unverifiable: if no recorded pid is in the
    group at all -> ``False``; otherwise ``None`` (ambiguous -> kill nothing, keep
    the line). No recorded member present means the group we saw is gone (the
    pgid may now be anyone's) -> ``False``.
    """
    members = _group_pids_fork_free(pgid)
    if members is None:
        # No fork-free listing on this host: fall back to the table read, and an
        # unreadable table stays AMBIGUOUS rather than becoming "not ours".
        completed = _run_ps(
            ["ps", "-o", "pid=,pgid=,lstart=", "-p", ",".join(str(pid) for pid, _ in survivors)]
        )
        if completed is None:
            return None
        recorded = dict(survivors)
        for pid_s, pgid_s, start in _parse_ps_rows(completed.stdout, fields=2):
            if pid_s.isdigit() and pgid_s == str(pgid) and recorded.get(int(pid_s)) == start:
                return True
        return False
    present = [(pid, start) for pid, start in survivors if pid in members]
    if not present:
        return False  # none of the recorded members is left in the group
    if any(not start for _, start in present):
        # A recorded pid still in the group IS the proof; its token was only ever
        # an extra check on pid reuse, unavailable when the settle-time ps failed.
        return True
    tokens = _start_tokens([pid for pid, _ in present])
    if not tokens:
        return None  # recorded tokens exist but cannot be verified -> ambiguous
    return any(tokens.get(pid) == start for pid, start in present)


def _leader_verdict(entry: dict[str, object]) -> bool | None:
    """The leader-based gate: is the group's CREATOR pid still our leader?"""
    pgid = entry.get("pgid")
    if not isinstance(pgid, int) or pgid <= 0:
        return False
    if not _process_alive(pgid):
        # The creator pid is gone, so the recorded leader token has nothing left
        # to be compared against, and a pgid is a free number once the group that
        # held it is EMPTY — another session's group can hold it now. Nothing in
        # this line's own fields can tell those apart, so the answer is AMBIGUOUS,
        # never "ours": an earlier version of this branch inferred ownership from
        # "creator pid dead + members alive" and that inference was wrong (review
        # round 4, B1 — it killed a third-party orphaned group in a head-vs-base
        # probe). A group whose leader exited first (``server & echo $!``) gets its
        # identity from the ``survivors`` recorded at settle instead, and that is
        # the only proof this function accepts. Keeping the line costs a retry.
        return None
    current_leader = _owner_start_token(pgid)
    if current_leader is None:
        # Alive but the leader's identity is unreadable -> ambiguous -> do NOT
        # kill (err toward not killing an innocent).
        return None
    # Differs -> pgid recycled onto a new leader; the original group is gone.
    return current_leader == entry.get("grp_leader_start")


def _ownership_verdict(entry: dict[str, object]) -> bool | None:
    """Is this ledger line a group that is still genuinely ours?

    The pgid-reuse (victim) gate. A line carrying ``survivors`` is a group whose
    leader already exited, so the leader token proves nothing and the
    survivor-aware check decides; any other line keeps the leader check.
    ``True`` -> ours, may be signalled; ``False`` -> gone/recycled, drop the
    line; ``None`` -> ambiguous, signal nothing.
    """
    pgid = entry.get("pgid")
    if not isinstance(pgid, int) or pgid <= 0:
        return False
    survivors = _entry_survivors(entry)
    if survivors:
        return _survivor_verdict(pgid, survivors)
    return _leader_verdict(entry)


def _terminate_groups(entries: list[dict[str, object]]) -> int:
    """SIGTERM every group, wait <= ``_TERM_GRACE_S`` TOTAL, SIGKILL the rest.

    Total (not per-group) so a session ending with several leftover servers
    stalls its dispose once, briefly. Returns how many groups were signalled.
    Logs one INFO line per group. Callers have ALREADY passed the ownership gate.
    """
    import signal

    live: list[dict[str, object]] = []
    for entry in entries:
        pgid = entry["pgid"]
        assert isinstance(pgid, int)
        try:
            os.killpg(pgid, signal.SIGTERM)
        except OSError as exc:  # already gone, or not ours to signal
            logger.debug("group reaper: SIGTERM %s failed: %s", pgid, exc)
            continue
        live.append(entry)
        logger.info(
            "group reaper: reaped group pgid=%s session=%s cmd=%r",
            pgid,
            entry.get("session_id", ""),
            entry.get("cmd", ""),
        )
    deadline = time.monotonic() + _TERM_GRACE_S
    pending = [int(e["pgid"]) for e in live if isinstance(e["pgid"], int)]
    while pending and time.monotonic() < deadline:
        pending = [g for g in pending if _group_has_members(g)]
        if pending:
            time.sleep(_TERM_POLL_S)
    for pgid in pending:
        try:
            os.killpg(pgid, _sigkill())
        except OSError:  # died during the grace, or not ours to signal
            pass
    return len(live)


def _reap_if_still_ours(entry: dict[str, object]) -> bool:
    """killpg one registered group, but ONLY if it is still genuinely ours.

    Gate: :func:`_ownership_verdict` (leader token for live-leader groups,
    recorded-survivor proof for groups that outlived their leader). A
    survivor-bearing line is ``detached`` (explicit ``nohup``/``setsid``/
    ``disown``) -> spared. Live-leader groups keep their original SIGKILL;
    survivor groups get SIGTERM + a short grace, since they are dev servers that
    deserve to flush before dying.

    Returns ``True`` only when a live, still-ours group was actually signalled.
    """
    pgid = entry.get("pgid")
    if not isinstance(pgid, int) or pgid <= 0:
        return False
    survivors = _entry_survivors(entry)
    if survivors and entry.get("detached"):
        return False
    if _ownership_verdict(entry) is not True:
        return False
    if survivors:
        return _terminate_groups([entry]) == 1
    try:
        os.killpg(pgid, _sigkill())
    except ProcessLookupError:
        # Died between the liveness check and the kill: idempotent, fine.
        return False
    except OSError as exc:
        logger.debug("group reaper: killpg %s failed: %s", pgid, exc)
        return False
    logger.info(
        "group reaper: reaped orphaned group pgid=%s cmd=%r",
        pgid,
        entry.get("cmd", ""),
    )
    return True


def reap_session_groups(
    session_id: str,
    *,
    config_dir: Path | None = None,
    owner_pid: int | None = None,
) -> int:
    """End what ONE session started: its still-ours, non-detached groups.

    Called from ``Session`` disposal, which both a top-level session end and a
    finished subagent child go through. A child shares its parent's ``lop``
    process, so the process-exit reaper (:func:`kill_own_groups`) never fires for
    it — this is the hook that does. Scope is the intersection of THIS process's
    own ledger and lines tagged with ``session_id``: a sibling session's server,
    another process's ledger and unattributed lines are untouchable by
    construction. ``detached`` lines are skipped (an explicit ``nohup`` is
    honoured), a line failing :func:`_ownership_verdict` is dropped without a
    signal, and an ambiguous one is kept for a later attempt.

    Idempotent, never raises, returns the number of groups signalled. Blocks at
    most ``_TERM_GRACE_S`` plus a couple of bounded ``ps`` reads; callers on an
    event loop should run it in a thread.
    """
    if not session_id or not _REAPING_IS_SUPPORTED:
        return 0
    try:
        resolved = _resolve_config_dir(config_dir)
        pid = os.getpid() if owner_pid is None else owner_pid
        owner_start = _self_start_token(pid)
        if resolved is None or owner_start is None:
            return 0
        path = _ledger_path(resolved, pid, owner_start)
        mine = [
            e
            for e in _read_ledger(path)
            if e.get("session_id") == session_id
            and not e.get("detached")
            and isinstance(e.get("pgid"), int)
        ]
        ours: list[dict[str, object]] = []
        settled: list[int] = []
        for entry in mine:
            verdict = _ownership_verdict(entry)
            if verdict is True:
                ours.append(entry)
            if verdict is not None:
                settled.append(int(entry["pgid"]))  # type: ignore[call-overload]
        signalled = _terminate_groups(ours) if ours else 0
        for pgid in settled:
            _rewrite_without_pgid(path, pgid, session_id)
        return signalled
    except Exception:  # noqa: BLE001 — a reaper fault must never break disposal
        logger.debug("group reaper: reap_session_groups failed", exc_info=True)
        return 0


def _read_ledger(path: Path) -> list[dict[str, object]]:
    """Parse a ledger into a list of entry dicts, skipping torn/corrupt lines.

    A torn final line (a concurrent append still mid-write) or any otherwise
    unparseable line is SKIPPED, not fatal — the same posture retention takes
    with a bad claim marker. Raises ``OSError`` only when the file itself cannot
    be read (a missing file is not an error: returns ``[]``).
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    entries: list[dict[str, object]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except (ValueError, TypeError):
            continue  # torn or corrupt line: skip, keep processing the rest
        if isinstance(obj, dict):
            entries.append(obj)
    return entries


def _safe_unlink(path: Path) -> None:
    """Unlink ``path`` tolerating a concurrent sweep that already removed it."""
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("group reaper: cannot unlink ledger %s: %s", path, exc)


def _sigkill() -> int:
    """``signal.SIGKILL``, imported lazily to keep this module import-light."""
    import signal

    return signal.SIGKILL


def _now() -> float:
    """Wall clock for the diagnostics-only ``ts`` field. Never a decision input."""
    import time

    return time.time()
