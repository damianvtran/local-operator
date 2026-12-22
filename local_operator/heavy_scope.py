"""Contain one ``lop services heavy run`` payload and hold its lease until the run is over.

WHY THIS EXISTS
---------------
``heavy_cli.run_command`` used to wait for the payload's LEADER only and then
release the machine's heavy-job slot. A payload whose leader exits while its
children keep running (``sh -c 'pytest -n 3 & exit 0'``, a build that leaves a
compiler server behind) freed the slot while the work went on, so the next
heavy job started beside it: on node-2 five of nine measured cohort runs still
had a live scope after the payload returned (architect note, slice 3). The
slot also put no ceiling of its own on memory, which is how node-2 OOM'd.

WHAT IT DOES
------------
On Linux with a usable systemd user session the payload runs as::

    systemd-run --user --scope --unit=lop-heavy-<slot>-<pid>-<ms>.scope \\
        -p MemoryMax=<M>M -p MemorySwapMax=0 -p RuntimeMaxSec=<R> \\
        -p TimeoutStopSec=<T> -- <python> -I -S -c <trampoline> <fd> <unit> <argv...>

and the lease is held until the scope's cgroup directory is ABSENT. cgroup
membership is inherited at fork and is not PID-based, so a double fork, a
``setsid`` or a re-parented daemon cannot leave it (only a same-uid process
writing ``cgroup.procs`` elsewhere can, deliberately); its absence is the
proof the run is over (``teardown_proven``). The hold has its own bound
(``RuntimeMaxSec`` + :data:`HOLD_GRACE_S`): past it the scope is SIGKILLed and
stopped, and only then is the lease released.

CEILING, NOT BOUNDARY
---------------------
The scope is a ceiling against ACCIDENTAL memory spikes, never a boundary
against a payload that sets out to escape it: the payload runs as the user
that owns the scope, and ``systemctl --user set-property --runtime <unit>
MemoryMax=infinity``, a direct ``echo max > memory.max`` (the scope's
``memory.max`` is owned by the user), a nested ``systemd-run --user --scope``,
or writing its pid into a sibling cgroup's ``cgroup.procs`` each lifts or
leaves it (all measured). What the bash tool's watch can and cannot observe of
that is listed at :class:`BashScopeWatch`. Its MemoryMax is
:func:`scope_ceiling` of the stated budget, never above half of physical RAM
(that cap wins): x1.25, at least +512 MiB, where a userspace guard owns the
budget (run_bounded as the program the scope runs, the bash tool's guard),
and the budget itself where nothing does (a bare ``heavy run``, a command
that merely names run_bounded; see :func:`resolve_limits`).

Without a scope (macOS, CI runners and containers with no user bus,
``systemd-run`` missing or failing to start, ``LOCAL_OPERATOR_HEAVY_SCOPE=off``)
the payload runs as before in its own process group and the hold waits for
the GROUP to empty, not just the leader. That is all that is provable there:
a ``setsid`` escape leaves the group, so an empty group is recorded as
``group_empty`` and never as ``teardown_proven``, and the audit row records
``contained=uncontained`` with its reason. stderr says so, before the payload
starts and whether or not a slot is held, wherever a scope was expected (Linux
without a usable user session, a failed start, and every ``off`` run); on
macOS, where uncontained is normal, nothing new is printed.
``--require-scope`` / ``LOCAL_OPERATOR_HEAVY_SCOPE=require`` refuse with
:data:`EXIT_NO_SCOPE` instead of degrading.

The trampoline exists because ``systemd-run --scope`` registers the scope and
then ``exec``s the command in the SAME process: its exit code alone cannot say
whether the scope never started (systemd-run's own failure, exit 1) or the
payload ran and returned 1. The trampoline runs inside the scope, writes its
cgroup path down a pipe and ``exec``s the payload with that pipe close-on-exec,
so the parent learns exactly: scope started (and where its cgroup is), exec
succeeded or failed with errno, or the scope never started (EOF, nothing
written) — in which case the payload never ran and falling back is safe.
The trampoline is also told the unit name and execs ONLY when its own cgroup
is that unit's (PR #5071 S5-2): anything else (another scope, an unreadable
``/proc/self/cgroup``) is reported as ``M<cgroup>`` and it exits without
exec, so a mismatch is a proven not-started state, never a payload already
running outside the ceiling it was promised.

CRASHED HOLDER
--------------
If the ``lop`` holding the lease is SIGKILLed, nothing here runs, and no slot
leaks forever: the lock descriptor was passed to the payload (``pass_fds``) so
the flock stays held exactly as long as some process of the run keeps it open,
and the kernel drops it when the last one exits. Inside a scope that is
bounded by systemd itself (``RuntimeMaxSec``), independent of the dead holder.
The next ``heavy_lease.try_acquire`` then finds the slot's record still on disk
with the flock free and logs ``stale-reclaim`` before overwriting it (the
existing stale-lease path). Residual: a lingering daemon that closes all its
inherited descriptors stops holding the flock, so after a holder crash the
slot can free while that daemon still runs (it is still capped by the scope).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import os
import re
import select
import selectors
import shutil
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Callable, Mapping, NoReturn, Sequence

from local_operator import heavy_lease, procstate

#: ``LOCAL_OPERATOR_HEAVY_SCOPE``: ``require`` refuses to run uncontained
#: (exit :data:`EXIT_NO_SCOPE`); ``off`` skips the scope on purpose, for
#: diagnosing the scope itself. ``off`` is disclosed on stderr on EVERY run and
#: recorded as ``uncontained_reason=off-by-env``; it removes the memory
#: ceiling, so it is never a way around a memory refusal. ``require`` and
#: ``--require-scope`` still refuse (69) under ``off``. Anything else is the
#: default: contain when possible, otherwise disclose and degrade.
SCOPE_ENV = "LOCAL_OPERATOR_HEAVY_SCOPE"

#: ``EX_UNAVAILABLE`` from sysexits.h: the service a ``--require-scope`` run
#: needs (a systemd user scope) does not exist here; distinct from the 75 of
#: a full queue and the 79 of a late start.
EXIT_NO_SCOPE = 69

#: The run hit its RuntimeMaxSec and systemd stopped it (unit Result=timeout).
#: Returned instead of the leader's own status, which after systemd's SIGTERM
#: is 143, or 0 when the leader had already exited and only its leftovers
#: were stopped: neither says "your run was cut off". 80-82 sit above the
#: late-start 79 and below run_bounded's 124 (timeout(1)) and the 128+N signal
#: range (137 SIGKILL, 143 SIGTERM), so no shell or runner convention collides.
#: Audit ``result=runtime-exceeded``; stderr names the limit and how to raise it.
EXIT_RUNTIME_EXCEEDED = 80

#: systemd had NOT ended the run by RuntimeMaxSec + :data:`HOLD_GRACE_S` (or,
#: without a scope, a lingering group outlived its bound), so the holder's own
#: backstop SIGKILLed it and the run then ended. Audit ``result=backstop-killed``.
EXIT_BACKSTOP_KILLED = 81

#: The holder SIGKILLed the run and it was STILL present :data:`KILL_WAIT_S`
#: later; the slot is released anyway (never held forever on an unkillable
#: process) and the run's end is unproven. Audit ``result=teardown-unproven``.
EXIT_TEARDOWN_UNPROVEN = 82

#: The start timed out, the attempt was SIGKILLed, and whether the payload
#: began is unknown (:data:`SCOPE_START_UNCONFIRMED`). Returned instead of the
#: held group's own status, which can be 0 and would then read as success
#: (review round 7 S6-3). No existing code means "killed during the start":
#: 79 (:data:`bounded_contract.EXIT_LATE_START`) asserts "never spawned" and
#: 81 a RuntimeMaxSec backstop, both untrue here. 137 is the shell's 128 +
#: SIGKILL, which is what the attempt received, so a script reads "killed",
#: never "ran and succeeded"; stderr and ``exit_unknown=start-unconfirmed``
#: on the row tell it apart from a payload's own 137.
EXIT_START_UNCONFIRMED = 137

#: The budget when the caller stated no ceiling at all. 6000 MiB is the ceiling
#: node-2's cohort runs used (peaks 1.66-4.68 GB for <=235 files; 243 files
#: hit oom-kill at 6000M, which is the point of a ceiling). No guard owns it,
#: so it IS the scope's MemoryMax (no headroom, still capped at half of
#: physical RAM): see :func:`resolve_limits`.
DEFAULT_MEMORY_MAX_MB = 6000

#: RuntimeMaxSec when the caller states neither ``--runtime-max`` nor a
#: run_bounded ``--timeout``. Measured lease hold times (n=1246): p99 861 s,
#: max 2938 s; two hours keeps more than 2x headroom over the observed max
#: (programme disposition 2) while still ending a wedged run the same day.
DEFAULT_RUNTIME_MAX_S = 7200

#: Accepted ``--runtime-max`` values, in seconds: at least one second, at most
#: a week. Checked before the value reaches the systemd-run argv, so a typo or
#: a hostile value is a usage error (exit 2), never a malformed unit property.
RUNTIME_MAX_MIN_S = 1
RUNTIME_MAX_MAX_S = 7 * 24 * 3600

#: The only spelling ``--runtime-max`` accepts: see :func:`parse_runtime_max`.
_RUNTIME_MAX_SHAPE = re.compile(r"[1-9][0-9]*")

#: Slack above a run_bounded ``--timeout`` + ``--grace``: the runner's own
#: SIGTERM/SIGKILL and its cleanup census must finish before systemd's bound.
RUN_BOUNDED_MARGIN_S = 120

#: run_bounded's own ``--grace`` default (scripts/run_bounded.py
#: DEFAULT_GRACE_SECONDS), used when the caller's argv sets ``--timeout`` only.
RUN_BOUNDED_DEFAULT_GRACE_S = 10.0

#: systemd's SIGTERM -> SIGKILL wait when it stops the scope at RuntimeMaxSec.
#: systemd's default is 90 s; it must sit well inside HOLD_GRACE_S so systemd
#: itself (not our backstop) normally finishes the teardown.
SCOPE_STOP_TIMEOUT_S = 15

#: How long past RuntimeMaxSec the holder waits before killing the scope
#: itself. It covers TimeoutStopSec plus cgroup removal; it is a teardown
#: margin, not a workload cap.
HOLD_GRACE_S = 30.0

#: After a SIGINT/SIGTERM to ``heavy run`` is forwarded, how long the run may
#: take to exit cleanly before the holder SIGKILLs what is left.
SIGNAL_GRACE_S = 10.0

#: After a SIGKILL, how long to wait for the cgroup / group to vanish before
#: giving up and releasing with ``teardown_proven`` false.
KILL_WAIT_S = 10.0

#: How long processes the leader left behind may keep the run (and so the
#: machine's slot) after the leader exited, before ``heavy run`` sends them
#: SIGTERM (then SIGKILL after :data:`SIGNAL_GRACE_S`) and releases.
#:
#: WHY: the slot used to be held until the scope's cgroup emptied on its own,
#: bounded only by RuntimeMaxSec (7200 s by default). On 2026-12-09 a
#: ``heavy run -- make test-affected`` leader exited with code 2 and its
#: leftovers held the only slot for another 573.8 s (``linger_s``), while three
#: other sessions' heavy commands were refused at their 900 s queue bound.
#: MEASURED: every other ``heavy run`` release on that host (n=21 of 22) had a
#: ``linger_s`` of at most 0.1 s, so a leader's normal teardown is done well
#: inside this bound; 5 s is 50x that maximum. A leftover still running past it
#: is not the command's work any more, and the command is over.
LINGER_GRACE_S = 5.0

#: ``oom_kills_unknown`` reasons. A scope whose cgroup systemd removed before
#: ``memory.events`` was read has no count; a run with no cgroup of its own
#: (the process-group fallback) never had one.
OOM_UNKNOWN_COLLECTED = "cgroup-collected-before-read"
OOM_UNKNOWN_NO_CGROUP = "no-cgroup"

#: ``leftovers`` on the release row when :data:`LINGER_GRACE_S` ran out and
#: the holder stopped what the leader left behind.
LEFTOVERS_STOPPED = "stopped"

#: ``killed`` on the release row: why the holder SIGKILLed the run. Always a
#: reason string, never a bool, like the bash tool's own stop reasons
#: (``timeout``, ``abort``, ``memory-limit`` …). ``cancelled``: still present
#: :data:`SIGNAL_GRACE_S` after a forwarded SIGINT/SIGTERM/SIGHUP.
#: ``leftovers``: what the leader left behind outlived the linger SIGTERM.
#: ``runtime-max``: the holder's backstop past RuntimeMaxSec + HOLD_GRACE_S.
KILLED_CANCELLED = "cancelled"
KILLED_LEFTOVERS = "leftovers"
KILLED_RUNTIME_MAX = "runtime-max"

#: How long ``systemd-run`` may take to start the scope and exec the payload.
SCOPE_START_TIMEOUT_S = 30.0

#: The hold loop's poll: how fast a vanished cgroup frees the slot.
POLL_S = 0.1

#: memory.peak sampling cadence while the run is live. A sampled value is only
#: a LOWER BOUND on the peak: the kernel can OOM-kill the payload between two
#: reads (hosted CI recorded 3.2 MiB for a run killed at its 64 MiB ceiling),
#: and systemd removes the cgroup, counters and all, the moment the scope
#: stops. The peak the audit row calls a peak is instead the kernel's own
#: ``memory.peak`` read once ``cgroup.events`` says the cgroup is empty (no
#: process left to charge it, so the high-water mark is final) and before
#: systemd removes it; the tracker wakes on that transition (EPOLLPRI on
#: ``cgroup.events``) rather than waiting for the next poll, which is what
#: wins the race with systemd's rmdir. See :meth:`_ScopeTracker.memory_peak`.
SAMPLE_EVERY_S = POLL_S

#: ``peak_source`` values on the audit row. ``kernel``: ``memory.peak`` read
#: after the cgroup emptied (final). ``systemd``: the unit's own MemoryPeak
#: property (systemd >= 255), read while the failed unit is still loaded,
#: before ``reset-failed``. ``sampled``: neither was available, so only the
#: highest polled value exists; it is recorded as ``memory_sampled_max_bytes``
#: and never as ``memory_peak_bytes``. ``none``: no figure at all (the
#: process-group fallback, or a kernel < 5.19 with no ``memory.peak``); neither
#: figure is set. It is an explicit value, never a missing key or a zero: the
#: audit log drops None fields, so a None source would vanish from the row and
#: ``heavy status``, and an absent peak must read as absent, not as unrecorded.
PEAK_KERNEL = "kernel"
PEAK_SYSTEMD = "systemd"
PEAK_SAMPLED = "sampled"
PEAK_NONE = "none"

#: systemd's "no value" for a uint64 property (``[not set]`` is the text form).
_UINT64_UNSET = 2**64 - 1

#: How long to wait for systemd to settle a scope whose cgroup is already gone.
RESULT_SETTLE_S = 3.0

#: ``uncontained_reason`` (and the disclosure) when ``LOCAL_OPERATOR_HEAVY_SCOPE=off``.
OFF_BY_ENV = "off-by-env"

#: Audit ``result`` values for an end the holder decided (see the EXIT_* codes).
RESULT_RUNTIME_EXCEEDED = "runtime-exceeded"
RESULT_BACKSTOP_KILLED = "backstop-killed"
RESULT_TEARDOWN_UNPROVEN = "teardown-unproven"

#: Every heavy scope's unit-name prefix (slice 4's stray-scope check keys on it).
UNIT_PREFIX = "lop-heavy-"

#: Each systemctl/systemd-run probe call's own bound.
_SYSTEMCTL_TIMEOUT_S = 5.0

_CGROUP_ROOT = Path("/sys/fs/cgroup")

#: Runs INSIDE the scope (see the module docstring): check that its own cgroup
#: is the requested unit's, report it, then exec the payload with the report
#: pipe closed on exec. Fixed code; the unit and the payload arrive as argv
#: entries, never through a shell. ``sys.argv``: ``[-c, fd, unit, payload...]``.
#:
#: The unit check is HERE, before the exec (PR #5071 S5-2), not only in the
#: parent: once the payload has exec'd in the wrong cgroup it is already
#: running without its ceiling, and under ``--require-scope`` that is exactly
#: what must never happen. A mismatch (or an unreadable ``/proc/self/cgroup``,
#: which cannot prove the unit) writes ``M<cgroup>`` and exits WITHOUT exec,
#: so the parent knows for certain that nothing ran.
_TRAMPOLINE = (
    "import os,sys\n"
    "fd=int(sys.argv[1])\n"
    "unit=sys.argv[2]\n"
    "try:\n"
    "    cg=open('/proc/self/cgroup').read().splitlines()[-1].split(':',2)[2]\n"
    "except (OSError,IndexError):\n"
    "    cg=''\n"
    "if not cg.endswith('/'+unit):\n"
    "    os.write(fd,('M'+cg+'\\n').encode())\n"
    "    os._exit(125)\n"
    "os.write(fd,('S'+cg+'\\n').encode())\n"
    "os.set_inheritable(fd,False)\n"
    "try:\n"
    "    os.execvp(sys.argv[3],sys.argv[3:])\n"
    "except OSError as e:\n"
    "    os.write(fd,('E%d\\n'%(e.errno or 0)).encode())\n"
    "    os._exit(127 if isinstance(e,FileNotFoundError) else 126)\n"
)

#: How long the guardian sleeps between checks: while it waits on the pipe
#: (each armed group's ``killpg(g, 0)``, see :data:`_GUARDIAN`) and while it
#: waits out the grace. A reused group id is only possible after a gap of this
#: length in which the run's group was entirely gone.
_GUARDIAN_POLL_S = 0.2

#: A process's start time, as SOURCE: ``heavy run`` execs it to arm the
#: guardian (:meth:`_Guardian.arm_group`) and the guardian embeds the same
#: bytes to compare, so both readings come from one reader and only ever
#: compare like with like. Linux: ``/proc/<pid>/stat`` field 22 (clock ticks
#: since boot, never repeated for a pid within one boot). Elsewhere (macOS):
#: ``ps -o lstart=``, one-second resolution, which is enough here: it only
#: backs up the continuity check. ``lstart`` is rendered in the local time
#: zone and locale, so ``ps`` runs under ``TZ=UTC0 LC_ALL=C`` on both sides
#: (arming and checking): a time-zone or locale change between the two cannot
#: turn the same process into a different string (PR #5071 S3-4). ``''``
#: means unknown or gone, which never matches.
_START_TIME = (
    "def start_time(pid):\n"
    "    try:\n"
    "        with open('/proc/%d/stat'%pid,'rb') as f:\n"
    "            return f.read().rsplit(b')',1)[1].split()[19].decode()\n"
    "    except (OSError,IndexError):\n"
    "        if os.path.isdir('/proc/self'):\n"
    "            return ''\n"
    "    try:\n"
    "        out=subprocess.run(['/bin/ps','-o','lstart=','-p',str(pid)],"
    "stdin=subprocess.DEVNULL,capture_output=True,timeout=5,"
    "env={**os.environ,'TZ':'UTC0','LC_ALL':'C'}).stdout\n"
    "    except Exception:\n"
    "        return ''\n"
    "    return ' '.join(out.decode(errors='replace').split())\n"
)
_start_time_ns: dict[str, Any] = {"os": os, "subprocess": subprocess}
exec(_START_TIME, _start_time_ns)  # fixed source above; see _START_TIME
_start_time: Callable[[int], str] = _start_time_ns["start_time"]

#: The guardian: a tiny process OUTSIDE the run (its own session, not in the
#: scope, no lock descriptor) that stops the run if ``heavy run`` dies without
#: saying it is done.
#:
#: WHY: ``heavy run``'s own signal handling covers SIGINT/SIGTERM/SIGHUP, but
#: not SIGKILL, and SIGKILL is exactly what the bash tool's timeout/cancel
#: sends to its shell's process group, ``heavy run`` included. The payload runs
#: in its OWN session (and scope), so it survived that kill, kept running with
#: nobody waiting for it, and held the slot through its inherited lock
#: descriptor until it finished on its own (reproduced: a ``sleep 40`` payload
#: ran its whole 38 s on after ``heavy run`` was SIGKILLed).
#:
#: PROTOCOL on the pipe from ``heavy run`` (whose write end only ``heavy run``
#: holds, close-on-exec): ``u<unit>`` / ``g<pgid>:<leader start time>`` name
#: what to stop, ``d<pgid>`` disarms a group again (``_hold`` saw it empty),
#: and ``x`` stands the guardian down (the run is over). EOF without ``x``
#: means the holder died: SIGTERM the run (``systemctl --user kill`` for a
#: scope, so setsid'd children are reached; ``killpg`` for a group), wait up
#: to the grace for it to go, then SIGKILL. It never touches the lease: the
#: payload's own lock descriptor frees the slot when its last holder exits, so
#: the slot is released only once the run is gone. Fixed code, argv-only input.
#:
#: A GROUP is the run's by CONTINUITY (PR #5071 S-2, W2-1/S2-1). A process
#: group's id is never handed out again while any member of it lives (the
#: kernel keeps the number in use), so a group the guardian has seen alive
#: without a break since ``heavy run`` armed it is still the run's. The
#: guardian polls ``killpg(g, 0)`` every :data:`_GUARDIAN_POLL_S` while it
#: waits on the pipe and drops a group for good on its first ESRCH: once gone,
#: the number may go to anyone. At EOF a group is confirmed if it is still
#: alive AND its leader is either gone (a live group with a dead leader still
#: holds the number) or the same process (its start time matches the one
#: armed); a group confirmed for the SIGTERM stays confirmed for the SIGKILL,
#: still dropped on ESRCH. The residual: the run's group vanishes, its number
#: is reused as a new group's id, and that group's leader dies, all inside one
#: poll interval. An earlier check (a member must hold the slot's lock fd)
#: spared the run's own members that do not visibly hold it (``close_fds``
#: children, non-dumpable processes, the queue off) without limit, so lock
#: possession is not the run's identity. A unit name is unique per run, so a
#: scope needs no such check.
#:
#: It waits on the pipe with ``selectors``, never ``select.select``: the read
#: end keeps ``heavy run``'s descriptor number (``pass_fds``), which can sit at
#: or above FD_SETSIZE (1024) in a process with many open descriptors, where
#: ``select()`` raises ValueError and the guardian would die unarmed
#: (``tests/unit/test_no_select_select.py``).
_GUARDIAN = (
    "import os,selectors,signal,subprocess,sys,time\n"
    "for s in (signal.SIGINT,signal.SIGHUP):\n"
    "    signal.signal(s,signal.SIG_IGN)\n"
    "fd,grace,ctl,poll=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3],float(sys.argv[4])\n"
    + _START_TIME
    + "units=[]\n"
    "armed={}\n"
    "def gone(g):\n"
    "    try:\n"
    "        os.killpg(g,0)\n"
    "    except ProcessLookupError:\n"
    "        return True\n"
    "    except OSError:\n"
    "        pass\n"
    "    return False\n"
    "def take(l):\n"
    "    if l=='x':\n"
    "        sys.exit(0)\n"
    "    k,v=l[:1],l[1:]\n"
    "    if k=='u' and v:\n"
    "        units.append(v)\n"
    "    elif k in ('g','d'):\n"
    "        p=v.split(':',1)\n"
    "        if p[0].isdigit():\n"
    "            g=int(p[0])\n"
    "            armed.pop(g,None)\n"
    "            if k=='g' and g>1 and not gone(g):\n"
    "                armed[g]=p[1] if len(p)>1 else ''\n"
    "buf=b''\n"
    "sel=selectors.DefaultSelector()\n"
    "sel.register(fd,selectors.EVENT_READ)\n"
    "while True:\n"
    "    try:\n"
    "        ready=sel.select(poll)\n"
    "        c=os.read(fd,4096) if ready else None\n"
    "    except InterruptedError:\n"
    "        continue\n"
    "    if c==b'':\n"
    "        break\n"
    "    if c:\n"
    "        buf+=c\n"
    "        *done,buf=buf.split(b'\\n')\n"
    "        for l in done:\n"
    "            take(l.decode(errors='replace'))\n"
    "    for g in [g for g in armed if gone(g)]:\n"
    "        del armed[g]\n"
    "if buf:\n"
    "    take(buf.decode(errors='replace'))\n"
    "def ours(g,s):\n"
    "    if gone(g):\n"
    "        return False\n"
    "    try:\n"
    "        os.kill(g,0)\n"
    "    except ProcessLookupError:\n"
    "        return True\n"
    "    except OSError:\n"
    "        return False\n"
    "    return bool(s) and start_time(g)==s\n"
    "groups=[g for g,s in armed.items() if ours(g,s)]\n"
    "def q(*a):\n"
    "    try:\n"
    "        return subprocess.run([ctl,'--user',*a],stdin=subprocess.DEVNULL,"
    "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5).returncode\n"
    "    except Exception:\n"
    "        return 1\n"
    "def hit(sig):\n"
    "    for u in units:\n"
    "        q('kill','--signal=%d'%sig,u)\n"
    "    for g in groups:\n"
    "        try:\n"
    "            os.killpg(g,sig)\n"
    "        except OSError:\n"
    "            pass\n"
    "def alive():\n"
    "    for u in units:\n"
    "        if ctl and q('is-active','--quiet',u)==0:\n"
    "            return True\n"
    "    for g in list(groups):\n"
    "        try:\n"
    "            os.killpg(g,0)\n"
    "        except ProcessLookupError:\n"
    "            groups.remove(g)\n"
    "            continue\n"
    "        except OSError:\n"
    "            pass\n"
    "        return True\n"
    "    return False\n"
    "hit(signal.SIGTERM)\n"
    "end=time.monotonic()+grace\n"
    "while alive() and time.monotonic()<end:\n"
    "    time.sleep(poll)\n"
    "if alive():\n"
    "    hit(signal.SIGKILL)\n"
    "for u in units:\n"
    "    q('reset-failed',u)\n"
)


class _Guardian:
    """``heavy run``'s side of :data:`_GUARDIAN`: arm it, then stand it down.

    Best-effort by design: a guardian that cannot start (no ``killpg``, a
    spawn failure) leaves the run exactly as it was before this existed, and
    every method swallows OS errors, because the run itself must never fail
    over its safety net. The residual window: a ``heavy run`` SIGKILLed
    between spawning the payload and arming the guardian with its group
    (microseconds, group path only; a scope's unit is armed before spawn).
    """

    def __init__(self) -> None:
        self._fd: int | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        if not hasattr(os, "killpg"):
            return
        read_fd, write_fd = os.pipe()
        try:
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-c",
                    _GUARDIAN,
                    str(read_fd),
                    f"{SIGNAL_GRACE_S:g}",
                    system_binary("systemctl") or "",
                    f"{_GUARDIAN_POLL_S:g}",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(read_fd,),
                start_new_session=True,
            )
        except OSError:
            os.close(write_fd)
            return
        finally:
            os.close(read_fd)
        os.set_inheritable(write_fd, False)
        self._fd = write_fd

    def _say(self, line: str) -> None:
        if self._fd is None:
            return
        try:
            os.write(self._fd, (line + "\n").encode())
        except OSError:
            pass

    def arm_unit(self, unit: str) -> None:
        self._say("u" + unit)

    def arm_group(self, pgid: int, start: str | None = None) -> None:
        """Name the run's process group, with its leader's start time.

        Called right after the spawn, while the leader is still this
        process's unreaped child (so its pid, and the group's, cannot have
        been reused yet). ``start`` overrides the reading, for tests.
        """
        if self._fd is None:
            return  # no guardian: skip the start-time read (a ps call on macOS)
        pgid = int(pgid)
        self._say(f"g{pgid}:{_start_time(pgid) if start is None else start}")

    def disarm_group(self, pgid: int) -> None:
        """The group is empty: its number may be reused, so never signal it now.

        The guardian also notices on its own (its poll sees ESRCH); this says
        so at once, without waiting for the next poll.
        """
        self._say(f"d{int(pgid)}")

    def stand_down(self) -> None:
        """The run is over: tell the guardian so, close the pipe and reap it."""
        self._say("x")
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout=_SYSTEMCTL_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


# -- limits ---------------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    """The scope's ceilings and where the memory one came from (for the audit)."""

    #: MiB; None means the caller's environment disabled the memory guard
    #: (``LOCAL_OPERATOR_RESOLVED_MEMORY_MB=0``) -> MemoryMax=infinity.
    memory_max_mb: int | None
    runtime_max_s: int
    memory_source: str
    #: MiB; the stated budget ``memory_max_mb`` was derived from (equal to it
    #: where no userspace guard owns the budget, see :func:`resolve_limits`).
    #: None when unknown (a hand-built ``Limits``), the guard is disabled, or
    #: the budget is run_bounded's own auto figure (``run_bounded-auto``): its
    #: guard measures host memory when IT starts, so the scope cannot know it.
    memory_budget_mb: int | None = None


#: The release owner's ceiling rule (PR #5026), in ONE place for ``heavy run``
#: and the bash tool: where a userspace guard owns the budget (run_bounded, the
#: bash tool's; :func:`resolve_limits` says which routes) the scope's MemoryMax
#: is the BUDGET x 1.25, at least the
#: budget + 512 MiB, and NEVER above half of this host's physical RAM. The
#: half-RAM cap wins over the headroom: a budget past it gets a scope BELOW the
#: budget (the call is clamped and its result says so). The headroom exists
#: because the kernel limit also charges page cache and tmpfs/shm writes that
#: the sampled RSS guard never sees, so a scope AT the budget killed commands
#: the guard would have let finish. The budget itself (worker sizing, the
#: sampled guard, ``LOCAL_OPERATOR_RESOLVED_MEMORY_MB``) is never changed here.
SCOPE_HEADROOM_FACTOR = 1.25
SCOPE_HEADROOM_MIN_MB = 512
SCOPE_RAM_FRACTION = 0.5


@dataclass(frozen=True)
class ScopeCeiling:
    """A budget and the kernel limit :func:`scope_ceiling` derived from it (MiB)."""

    budget_mb: int
    limit_mb: int
    #: Half of physical RAM; None when the host's RAM could not be measured.
    cap_mb: int | None

    @property
    def clamped(self) -> bool:
        """The budget itself was above the half-RAM cap, so the limit is below it."""
        return self.cap_mb is not None and self.budget_mb > self.cap_mb


def _host_total_mb() -> int | None:
    """Physical RAM in MiB (``memory_guard``'s sysconf measurement); a test seam."""
    from local_operator.memory_guard import _total_memory_mb

    return _total_memory_mb()


def scope_ceiling(
    budget_mb: float, *, total_mb: int | None | bool = True, headroom: bool = True
) -> ScopeCeiling:
    """The scope MemoryMax for ``budget_mb``: see :data:`SCOPE_HEADROOM_FACTOR`.

    ``headroom=False`` is for a budget no userspace guard owns (a bare ``heavy
    run``, see :func:`resolve_limits`): the limit is then the budget itself,
    still never above half of RAM.

    ``total_mb=True`` (the default) measures the host; an int is a measured
    total; None means unmeasurable, and the limit is then the headroom alone
    (``cap_mb`` None, so a caller that must never exceed half of RAM can refuse).
    A non-finite, non-numeric or non-positive budget is a ``ValueError``: it
    must never reach a ``systemd-run`` argv (``inf`` overflowed ``int()``, and
    ``1e15`` asked systemd for an exabyte-scale limit, PR #5026 S-1).
    """
    import math

    if isinstance(budget_mb, bool) or not isinstance(budget_mb, (int, float)):
        raise ValueError(f"budget must be a number of MiB, got {budget_mb!r}")
    if not math.isfinite(budget_mb) or budget_mb <= 0:
        raise ValueError(f"budget must be finite and positive, got {budget_mb!r}")
    budget = max(1, int(budget_mb))
    widened = (
        max(math.ceil(budget * SCOPE_HEADROOM_FACTOR), budget + SCOPE_HEADROOM_MIN_MB)
        if headroom
        else budget
    )
    total = _host_total_mb() if total_mb is True else total_mb
    cap = int(total * SCOPE_RAM_FRACTION) if isinstance(total, int) and total > 0 else None
    limit = widened if cap is None else max(1, min(widened, cap))
    return ScopeCeiling(budget_mb=budget, limit_mb=limit, cap_mb=cap)


class _RunnerArgsRefused(Exception):
    """run_bounded's parser would have refused these args (it exits 2, runs nothing)."""


class _RunBoundedArgs(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _RunnerArgsRefused(message)

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        raise _RunnerArgsRefused(message or str(status))


def _run_bounded_parser() -> argparse.ArgumentParser:
    """A mirror of ``scripts/run_bounded.py`` ``build_parser()``, minus help text.

    The scope's memory figure must be the one run_bounded's guard enforces, so
    its options are read the way ITS argparse reads them (S-2): the same
    option names and value types, the same ``allow_abbrev`` (argparse's
    default, on: ``--mem 0`` IS ``--memory-mb 0``), the last occurrence wins,
    and the command is the REMAINDER from the first positional or ``--``.
    Enumerating spellings by hand missed both the abbreviations and
    ``--memory-mb 100 --memory-mb 0`` (guard off, scope widened). The script
    is not importable from the installed package (``scripts/`` is not in the
    wheel), hence the mirror; tests/unit/test_heavy_scope.py pins it to the
    real parser so the two cannot drift silently.
    """
    from local_operator.bounded_contract import CONTRACTS

    parser = _RunBoundedArgs(prog="run_bounded.py", add_help=False, allow_abbrev=True)
    # The real parser's -h/--help prints and exits 0: nothing runs. A flag here,
    # so `--he` abbreviates exactly as it does there.
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--contract", choices=CONTRACTS, default="cleanup-required")
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--start-by", default=None)
    parser.add_argument("--memory-mb", type=int, default=None)
    parser.add_argument("--grace", type=float, default=RUN_BOUNDED_DEFAULT_GRACE_S)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


@dataclass(frozen=True)
class _Runner:
    """run_bounded's own options, as its parser reads them."""

    memory_mb: int | None
    timeout: float | None
    grace: float | None


def _is_checkout_run_bounded(
    script: str, direct: bool, environ: Mapping[str, str], cwd: str
) -> bool:
    """Whether ``script`` resolves to a lop checkout's ``scripts/run_bounded.py``.

    ACCIDENT HYGIENE, NOT A SECURITY BOUNDARY: it stops a stray file or symlink
    that merely shares the name (``/tmp/x/run_bounded.py``, a
    ``./run_bounded.py`` symlink to ``/bin/sh``) from being credited with a
    guard it does not have. It cannot stop a process running as the same user
    from building a fake checkout or editing the real script, and it does not
    need to: such a process can lift its own scope's ``memory.max`` anyway
    (security review S-6). Any checkout or worktree passes, because
    ``affected_tests`` deliberately runs the INSTALLED ``lop`` with the
    WORKTREE's ``scripts/run_bounded.py`` (so "the running lop's own copy"
    would refuse it). One ``realpath`` and a few ``stat`` calls.
    """
    if direct and os.sep not in script:
        # exec looks a bare program name up on PATH; python resolves its
        # script argument against the cwd (below).
        found = shutil.which(script, path=environ.get("PATH", os.defpath))
        if found is None:
            return False
        script = found
    path = os.path.realpath(os.path.join(cwd, script))
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return False
    except OSError:
        return False
    scripts_dir = os.path.dirname(path)
    if os.path.basename(path) != heavy_lease.RUN_BOUNDED_SCRIPT:
        return False
    if os.path.basename(scripts_dir) != "scripts":
        return False
    package = os.path.join(os.path.dirname(scripts_dir), "local_operator")
    return any(
        os.path.isfile(os.path.join(package, name))
        for name in ("memory_guard.py", "heavy_scope.py")
    )


def _run_bounded_runner(
    argv: Sequence[str], environ: Mapping[str, str], cwd: str
) -> _Runner | None:
    """run_bounded's options when it is the program this scope EXECS, else None.

    None means no run_bounded guard wraps the payload: argv does not exec it
    (heavy_lease.run_bounded_invocation), the script is not a checkout's, or
    its parser would refuse the args or print help (so nothing runs).
    """
    found = heavy_lease.run_bounded_invocation(argv)
    if found is None:
        return None
    script, runner_args = found
    direct = os.path.basename(argv[0]) == heavy_lease.RUN_BOUNDED_SCRIPT
    if not _is_checkout_run_bounded(script, direct, environ, cwd):
        return None
    try:
        parsed = _run_bounded_parser().parse_args(runner_args)
    except _RunnerArgsRefused:
        return None
    command = list(parsed.command)
    if command[:1] == ["--"]:
        command = command[1:]
    if parsed.help or not command:
        return None  # help, or "no command was given": run_bounded runs nothing
    return _Runner(memory_mb=parsed.memory_mb, timeout=parsed.timeout, grace=parsed.grace)


def _nonnegative_int(text: str | None) -> int | None:
    try:
        value = int(str(text).strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _nonnegative_float(text: str | None) -> float | None:
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 0 and value == value and value != float("inf") else None


def parse_runtime_max(text: str) -> int:
    """``--runtime-max`` as whole seconds in the accepted range, else ``ValueError``.

    Plain ASCII digits only, no leading zero. ``int()`` alone is far wider than
    "a whole number of seconds": it strips whitespace (`` 5``, ``5\\n``), takes a
    sign (``+5``), digit-group underscores (``5_000``), leading zeros (``007``)
    and any Unicode decimal digit (fullwidth ``５``, Arabic-Indic ``٥``). Each of
    those is a typo or a disguise, not a duration, so the shape is checked
    first; ``[0-9]`` (not ``\\d``) keeps the class ASCII.
    """
    if not _RUNTIME_MAX_SHAPE.fullmatch(text):
        raise ValueError(text)
    value = int(text, 10)
    if not RUNTIME_MAX_MIN_S <= value <= RUNTIME_MAX_MAX_S:
        raise ValueError(text)
    return value


def resolve_limits(
    argv: Sequence[str],
    environ: Mapping[str, str] | None = None,
    *,
    runtime_max: int | None = None,
    cwd: str | None = None,
) -> Limits:
    """MemoryMax/RuntimeMaxSec for ``argv``, from the ceilings the caller already states.

    Callers already bound heavy payloads with ``scripts/run_bounded.py
    --memory-mb N`` as the wrapped command (``heavy run -- .venv/bin/python
    scripts/run_bounded.py --memory-mb 6800 ... -- pytest``), and the bash tool
    exports its granted ceiling as ``LOCAL_OPERATOR_RESOLVED_MEMORY_MB``. The
    scope reuses those with run_bounded's own precedence (an explicit flag may
    tighten, never widen or disable, a positive inherited ceiling); only when
    neither is stated does :data:`DEFAULT_MEMORY_MAX_MB` apply. run_bounded
    counts only where it is the program the scope EXECS (argv[0], or a python
    interpreter's script argument; :func:`_run_bounded_runner`); a mention
    anywhere else (``echo run_bounded.py``, ``sh -c '…' run_bounded.py``, a
    runner nested in a shell string or driver script) is not a guard. The
    figure found is the BUDGET; the returned ``memory_max_mb`` is
    :func:`scope_ceiling` of it, with headroom only where run_bounded's guard
    owns that budget (``memory_source`` ``run_bounded*``) and the budget
    itself otherwise (``inherited``, ``default``), never above half of
    physical RAM; an environment that disabled the guard (``…_MB=0``) stays
    None.

    This is a resource-safety ceiling against ACCIDENTS (a runaway test
    suite, a mis-sized budget), not a boundary against a process that lifts
    its own limit: anything running as the same user can rewrite its scope's
    ``memory.max`` (security review S-6).

    RuntimeMaxSec: an explicit caller bound always wins, in either direction.
    ``runtime_max`` (``heavy run --runtime-max``) first; else the executed
    run_bounded's ``--timeout`` + ``--grace`` + margin, so the scope never
    kills a run its own runner would still allow, and a short runner timeout
    gets a short scope; else :data:`DEFAULT_RUNTIME_MAX_S`.

    ``cwd`` is where the payload starts (heavy run passes none: the payload
    inherits this process's cwd), used to resolve a relative script path.
    """
    from local_operator.memory_guard import (
        BASH_MEMORY_PHYSICAL_CAP_FRACTION_DEFAULT,
        RESOLVED_MEMORY_MB_ENV,
    )

    environ = os.environ if environ is None else environ
    runner = _run_bounded_runner(argv, environ, os.getcwd() if cwd is None else cwd)
    explicit = runner.memory_mb if runner is not None else None
    inherited = _nonnegative_int(environ.get(RESOLVED_MEMORY_MB_ENV))
    # Each branch mirrors scripts/run_bounded.py `_memory_budget` for the
    # figure its guard will enforce. Headroom (`guarded`) only where that guard
    # is the program the scope runs AND enforces exactly `budget`; anything
    # run_bounded refuses (exit 125, nothing runs), disables, or that its
    # parser reads differently falls through to the plain budget (S-1, S-2).
    guarded = False
    budget: int | None
    limit: int | None = None
    if inherited:
        if runner is not None and (explicit is None or 0 < explicit <= inherited):
            budget, source, guarded = explicit or inherited, "run_bounded+inherited", True
        else:
            # No runner, or one that refuses to disable/widen the inherited
            # ceiling: no guard runs, the inherited budget is the limit.
            budget, source = inherited, "inherited"
    elif runner is not None and explicit is not None and explicit > 0:
        budget, source, guarded = explicit, "run_bounded", True
    elif runner is not None and explicit is None and inherited is None:
        # run_bounded on its AUTO budget (no flag, no env): its guard computes
        # memory_guard.compute_budget() from host memory AVAILABLE when it
        # starts, so the figure is the guard's own and unknown to the scope
        # (the row says so: budget None, source run_bounded-auto; never
        # "default 6000"). It never exceeds RAM x the physical-cap fraction
        # (compute_budget's third bound, floors included), so the scope gives
        # that bound the shared headroom: never below what the guard enforces.
        budget, source = None, "run_bounded-auto"
        total = _host_total_mb()
        if total:
            bound = max(1, int(total * BASH_MEMORY_PHYSICAL_CAP_FRACTION_DEFAULT))
            limit = scope_ceiling(bound, total_mb=total, headroom=True).limit_mb
        else:
            # Unmeasurable host: run_bounded's auto budget is "disabled" and it
            # refuses to run; the default is a harmless backstop.
            limit = scope_ceiling(DEFAULT_MEMORY_MAX_MB, headroom=False).limit_mb
    elif inherited == 0:
        # The environment disabled the guard (pre-existing, S-5: deferred).
        budget, source = None, "inherited"
    else:
        # Nothing stated, or a run_bounded whose guard is off (`--memory-mb 0`
        # in any spelling argparse accepts) or refused: no guard owns a budget.
        budget, source = DEFAULT_MEMORY_MAX_MB, "default"
    if budget is not None:
        # The stated figure is the run's BUDGET. Headroom over it (the shared
        # ceiling rule) is right ONLY where a userspace guard owns that budget
        # and the kernel limit is its backstop for what the sampler cannot see
        # (page cache, tmpfs/shm). Release owner's ruling (#5026 follow-up):
        # where nothing owns the budget, the kernel limit IS the budget.
        # Measured on 0.118.44 before this: a bare `heavy run` with a 300 MiB
        # env budget let a 420 MiB allocation finish and OOM-killed a 900 MiB
        # one only at 812 MiB; the 6000 MiB default became 7500 on a 16 GiB
        # node with no swap, i.e. the caller's number was silently widened.
        #
        # Which routes are guarded, and how this function can tell:
        # * run_bounded as the executed program (`run_bounded*` sources): its
        #   sampled guard IS the payload heavy run execs inside the scope, so
        #   it wraps everything the scope contains. Headroom. A token that
        #   merely names it (#5059 review M1/S-1) is not that program.
        # * The bash tool's guard: that route never comes through here; the
        #   bash tool builds its own Limits from the Budget it enforces
        #   (tools/builtin.py `_plan_bash_scope`, source "bash-budget").
        #   Headroom there, unchanged.
        # * LOCAL_OPERATOR_RESOLVED_MEMORY_MB alone ("inherited"): the bash
        #   guard exports it, but every descendant inherits it, including a
        #   detached `heavy run` the guard no longer samples, and any agent
        #   can set it. It says how much, never who enforces it, so it must
        #   not grant MORE than itself. No headroom. A heavy run the bash
        #   guard does still wrap gets the stricter limit: the safe direction.
        # * Nothing stated ("default"): no guard at all. No headroom.
        limit = scope_ceiling(budget, headroom=guarded).limit_mb
    runtime = DEFAULT_RUNTIME_MAX_S
    timeout = _nonnegative_float(_text(runner.timeout)) if runner is not None else None
    if runtime_max is not None:
        # Re-checked for a programmatic caller; the CLI already refused it (2).
        runtime = parse_runtime_max(str(runtime_max))
    elif timeout and runner is not None:
        grace = _nonnegative_float(_text(runner.grace))
        grace = RUN_BOUNDED_DEFAULT_GRACE_S if grace is None else grace
        runtime = int(timeout + grace + RUN_BOUNDED_MARGIN_S + 0.999)
    return Limits(
        memory_max_mb=limit,
        runtime_max_s=runtime,
        memory_source=source,
        memory_budget_mb=budget,
    )


def _text(value: float | None) -> str | None:
    return None if value is None else str(value)


# -- probe ----------------------------------------------------------------------


@dataclass(frozen=True)
class Probe:
    """Whether a transient user scope can contain a run here, and if not why.

    ``reason`` is a short technical identifier (``no-systemd-run``,
    ``user-session-offline`` …) for the audit row and the disclosure line.
    ``nested`` means this process already runs inside a ``lop-heavy-*``
    scope: the outer one contains the run, and a second scope would move the
    payload out from under the outer ceiling, so none is created.

    ``systemd_version`` is ``systemd-run --version``'s major number, read once
    here so :func:`scope_argv` can decide ``--expand-environment=`` without a
    subprocess per run. An AVAILABLE probe always carries it: an unknown
    version is reported as not capable (:data:`VERSION_UNKNOWN`), because the
    flag can neither be guessed (pre-254 rejects it) nor left out (from 258
    systemd-run then rewrites the payload's argv).
    """

    available: bool
    reason: str = ""
    nested: bool = False
    systemd_version: int | None = None
    #: The resolved ``systemd-run`` the probe read ``--version`` from and
    #: trialled, and its :func:`launcher_identity` at that time (PR #5071
    #: S5-1). Not part of equality: they describe WHICH file answered, not
    #: what the answer was. None on probes that never reached the launcher.
    launcher: str | None = field(default=None, compare=False)
    launcher_id: tuple[int, int, int, int, int] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.available and self.systemd_version is None:
            raise ValueError("an available scope probe must carry the systemd-run version")


_PROBE_CACHE: list[Probe] = []

#: The first systemd whose ``systemd-run`` accepts ``--expand-environment=``.
#: The flag is accepted since 254; it is ON by default for ``--scope`` from 258
#: (v258 NEWS), when ``$VAR``/``${VAR}`` and ``$$`` -> ``$`` in the command
#: argv are expanded by systemd-run, from its own environment, before the
#: payload runs. We pass ``=no`` whenever the flag is accepted, so the answer
#: never depends on which default a 254-257 build shipped. Earlier versions
#: neither expand nor accept the flag.
EXPAND_ENVIRONMENT_SINCE = 254
#: Probe reason when ``systemd-run --version`` fails or does not parse.
VERSION_UNKNOWN = "systemd-run-version-unknown"
#: Probe reason when the throwaway trial scope (run's launcher options) fails.
SCOPE_TRIAL_FAILED = "scope-trial-failed"
#: ``heavy run``'s start-failure reason when ``systemd-run`` is no longer in
#: :data:`SYSTEM_BIN_DIRS` at launch (PR #5071 S-1): never fall back to PATH.
#: The bash path records the same ``<name>-not-in-system-dirs`` shape.
LAUNCHER_NOT_IN_SYSTEM_DIRS = "systemd-run-not-in-system-dirs"
_VERSION_LINE = re.compile(r"systemd (\d+)\b")


def parse_systemd_version(text: str) -> int | None:
    """The major number from ``systemd-run --version`` (``systemd 252 (252.23-…)``), else None."""
    lines = text.splitlines()
    found = _VERSION_LINE.match(lines[0].strip()) if lines else None
    return int(found.group(1)) if found else None


def _own_cgroup(path: Path = Path("/proc/self/cgroup")) -> str:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return ""
    for line in lines:
        if line.startswith("0::"):
            return line[3:]
    return ""


def _run_quiet(argv: Sequence[str], timeout: float = _SYSTEMCTL_TIMEOUT_S) -> tuple[int, str]:
    """``(returncode, stdout)``; ``(-1, "")`` when it cannot run or overruns.

    A bare program name (every ``systemctl`` call, the probe's ``systemd-run``)
    is resolved with :func:`system_binary`, NEVER ``PATH`` (PR #5026 S-5a): a
    ``systemctl`` earlier on the PATH the runtime inherited must not be the one
    that answers for, stops or unloads a unit. Not found there: ``(-1, "")``,
    exactly like a call that failed, which every caller already handles.
    """
    command = list(argv)
    if command and os.sep not in command[0]:
        found = system_binary(command[0])
        if found is None:
            return -1, ""
        command[0] = found
    try:
        done = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return -1, ""
    return done.returncode, done.stdout


def probe(*, refresh: bool = False) -> Probe:
    """Probe once per process (cached): every check the scope path relies on.

    Each check names its own failure so the disclosure says what to fix. The
    last check starts a real throwaway scope with a memory ceiling, because a
    session can pass every static check and still refuse transient units.
    """
    if _PROBE_CACHE and not refresh:
        return _PROBE_CACHE[0]
    result = _probe()
    _PROBE_CACHE[:] = [result]
    return result


def _probe() -> Probe:
    if not sys.platform.startswith("linux"):
        return Probe(False, f"platform-{sys.platform}")
    if not (_CGROUP_ROOT / "cgroup.controllers").exists():
        return Probe(False, "no-cgroup2")
    own = _own_cgroup()
    if any(p.startswith(UNIT_PREFIX) and p.endswith(".scope") for p in own.split("/")):
        return Probe(False, "nested-in-heavy-scope", nested=True)
    # System directories only, never PATH (S-5a): the same lookup _run_quiet
    # uses, so "found" here means the binary every later call will run. The
    # resolved path itself answers --version AND runs the trial, and is
    # recorded on the Probe, which _run_scoped and the bash path then launch
    # (probed_launcher; PR #5071 S-1, release condition 3, review round 7
    # S6-6): one resolved path from probe to launch; a stat change re-probes
    # (revalidate). The file executed at that path is not pinned.
    launcher = system_binary("systemd-run")
    if launcher is None:
        return Probe(False, "no-systemd-run")
    if system_binary("systemctl") is None:
        return Probe(False, "no-systemctl")
    # Stat BEFORE --version: if the file changes during the probe, the recorded
    # identity is the older one, so the next launch sees a difference and
    # re-probes (S5-1) rather than trusting answers from a mix of two files.
    identity = launcher_identity(launcher)
    # Read once per process, here, so scope_argv knows whether this systemd-run
    # rewrites argv ($VAR, $$) and must be told not to. Unknown fails closed:
    # the existing disclosed no-scope path, never a guessed flag.
    code, text = _run_quiet([launcher, "--version"], timeout=2.0)
    version = parse_systemd_version(text) if code == 0 else None
    if version is None:
        return Probe(False, VERSION_UNKNOWN)
    code, state = _run_quiet(["systemctl", "--user", "is-system-running"], timeout=2.0)
    if state.strip() not in ("running", "degraded"):
        return Probe(False, f"user-session-{state.strip() or 'unreachable'}")
    uid = os.getuid()
    control = (
        _CGROUP_ROOT
        / "user.slice"
        / f"user-{uid}.slice"
        / f"user@{uid}.service"
        / "cgroup.subtree_control"
    )
    try:
        delegated = control.read_text().split()
    except OSError:
        return Probe(False, "no-user-cgroup")
    if "memory" not in delegated:
        return Probe(False, "memory-not-delegated")
    # The trial carries the SAME launcher options every run will (PR #5071
    # S-2), --expand-environment=no included at >= 254: a systemd-run that
    # reports 254+ but rejects the flag then fails HERE, once, with a named
    # reason, instead of failing every run's scope start.
    code, _ = _run_quiet(
        [
            launcher,
            *_launcher_options(version),
            "-p",
            "MemoryMax=64M",
            "-p",
            "MemorySwapMax=0",
            "--",
            "/bin/true",
        ],
        timeout=10.0,
    )
    if code != 0:
        return Probe(False, SCOPE_TRIAL_FAILED)
    return Probe(True, systemd_version=version, launcher=launcher, launcher_id=identity)


def launcher_identity(path: str) -> tuple[int, int, int, int, int] | None:
    """``(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)`` of ``path``; None if unstat-able.

    A file replaced in place (package upgrade, ``cp`` over it) changes at
    least the ctime; a rename-over changes the inode. Followed through
    symlinks: what matters is the file that would be executed.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def revalidate(found: Probe) -> Probe:
    """``found``, or a fresh probe when its launcher changed since it was probed.

    WHY (PR #5071 S5-1): :func:`probe` is cached per process, and a bash
    runtime lives for days. A ``systemd-run`` upgraded in place under it (252
    -> 258, say) would still be launched with the options decided for the OLD
    binary, i.e. without ``--expand-environment=no``, and 258 then rewrites the
    payload's ``$VAR``/``$$``. Called right before each launch (``heavy run``
    and the bash path), this detects a launcher changed since the probe (a
    different resolved path, or any difference in :func:`launcher_identity`)
    and re-probes (``refresh=True``) before the argv is built.

    What it does NOT do: pin the file that is then executed. The launch still
    goes through the path, so a change between this stat and the exec is not
    detected here; the trusted-system-dirs contract (:data:`SYSTEM_BIN_DIRS`)
    is what governs that window. A probe with no recorded identity (not
    available, nested, or a caller-supplied probe) is returned unchanged.
    """
    if not found.available or found.launcher is None:
        return found
    if (
        system_binary("systemd-run") == found.launcher
        and launcher_identity(found.launcher) == found.launcher_id
    ):
        return found
    return probe(refresh=True)


def probed_launcher(found: Probe) -> str | None:
    """The ``systemd-run`` path to launch for ``found`` (call after :func:`revalidate`).

    WHY (review round 7 S6-6): the launch uses the path the (re)validated
    probe recorded, so the path that answered ``--version`` and ran the trial
    is the one launched, rather than a second lookup that could resolve
    differently: one resolved path from probe to launch; a stat change
    re-probes. Like :func:`revalidate`, it does NOT pin the file executed at
    that path. A probe that recorded no launcher (caller-supplied, e.g.
    ``run(scope_probe=...)``) falls back to :func:`system_binary`: still the
    system dirs, never PATH; None when it is gone from them.
    """
    return found.launcher if found.launcher is not None else system_binary("systemd-run")


def mode(environ: Mapping[str, str] | None = None) -> str:
    """``require``, ``off`` or ``auto`` from :data:`SCOPE_ENV`."""
    raw = (os.environ if environ is None else environ).get(SCOPE_ENV, "").strip().lower()
    return raw if raw in ("require", "off") else "auto"


# -- naming and argv ------------------------------------------------------------


def unit_name(slot: int | None, pid: int, now: float) -> str:
    """``lop-heavy-<slot>-<pid>-<epoch ms>.scope``, built ONLY from integers.

    No caller-controlled text (command, label, session id) reaches the unit
    name: a unit name is parsed by systemd, logged by journald and matched by
    the stray-scope check, so it stays a closed alphabet. ``n`` when no slot is
    held (queue off). The pid + millisecond pair is unique on one host.
    """
    slot_part = "n" if slot is None else str(int(slot))
    return f"{UNIT_PREFIX}{slot_part}-{int(pid)}-{int(now * 1000)}.scope"


def _launcher_options(systemd_version: int | None) -> list[str]:
    """The ``systemd-run`` options shared by every scope AND the probe's trial.

    One helper so the trial exercises exactly what a run will pass (S-2). An
    unknown version raises: see :func:`scope_argv`.
    """
    if systemd_version is None:
        raise ValueError("systemd-run version unknown: --expand-environment= cannot be decided")
    literal = ["--expand-environment=no"] if systemd_version >= EXPAND_ENVIRONMENT_SINCE else []
    return ["--user", "--scope", "--quiet", *literal]


def scope_argv(
    unit: str,
    limits: Limits,
    report_fd: int,
    argv: Sequence[str],
    *,
    systemd_version: int | None,
) -> list[str]:
    """The ``systemd-run`` command line; ``argv`` only ever follows ``--``.

    MemorySwapMax=0 always: this host's swap is zram (RAM-backed, ~7.7 GiB),
    so swap is not extra memory — a scope spilling into it still consumes RAM
    (compressed) and pushes the rest of the machine toward a global OOM while
    hiding the payload's real footprint from MemoryMax. The ceiling must mean
    RAM, so the scope may not swap at all.

    ``--expand-environment=no`` whenever ``systemd_version`` (from the probe)
    accepts it: the flag is accepted since 254; it is on by default for
    ``--scope`` from 258, when ``$VAR``, ``${VAR}`` and ``$$`` in the command
    argv are expanded by systemd-run before the payload starts, so
    ``sh -c 'echo $$'`` ran as ``sh -c 'echo $'`` (hosted gate 48581746478).
    We pass ``=no`` whenever accepted. A heavy payload's ``$VAR`` must come
    from its own shell and env, not from systemd-run, so the argv stays
    literal. Older versions do not expand and reject the flag, so it is never
    passed there. An unknown version raises rather than guess: the probe
    already reports such a host as not capable, so this is a programming error.

    ``argv[0]`` is the bare name; every caller replaces it with
    :func:`system_binary`'s answer (the binary the probe read), never PATH.
    """
    memory = "infinity" if limits.memory_max_mb is None else f"{int(limits.memory_max_mb)}M"
    return [
        "systemd-run",
        *_launcher_options(systemd_version),
        f"--unit={unit}",
        "-p",
        f"MemoryMax={memory}",
        "-p",
        "MemorySwapMax=0",
        "-p",
        f"RuntimeMaxSec={int(limits.runtime_max_s)}",
        "-p",
        f"TimeoutStopSec={SCOPE_STOP_TIMEOUT_S}",
        "--",
        sys.executable,
        "-I",
        "-S",
        "-c",
        _TRAMPOLINE,
        str(int(report_fd)),
        # The trampoline execs only inside this unit's cgroup (S5-2).
        unit,
        *list(argv),
    ]


# -- trackers -------------------------------------------------------------------

#: The scope cgroup's files read for the memory figures (see SAMPLE_EVERY_S).
_CGROUP_COUNTERS = ("cgroup.events", "memory.events", "memory.peak")


def _counter(text: str | None, key: str | None) -> int | None:
    """The integer under ``key`` in a ``key value`` cgroup file, or the whole file's (``None``)."""
    if text is None:
        return None
    if key is None:
        value = text.strip()
    else:
        value = next(
            (v for k, _, v in (line.partition(" ") for line in text.splitlines()) if k == key),
            "",
        ).strip()
    return int(value) if value.isascii() and value.isdigit() else None


class _ScopeTracker:
    """The run is over when the scope's cgroup directory is gone."""

    contained = "scope"

    def __init__(self, unit: str, cgroup_dir: Path):
        self.unit = unit
        self.cgroup_dir = cgroup_dir
        #: Highest ``memory.peak`` read while processes were still in the
        #: cgroup: a lower bound, never reported as the peak.
        self.sampled_max: int | None = None
        #: ``memory.peak`` read after ``cgroup.events`` said ``populated 0``.
        self.final_peak: int | None = None
        #: ``memory.events`` ``oom_kill`` from that same final read; None when
        #: there was no final read (a live count could still grow).
        self.oom_kills: int | None = None
        #: The unit's MemoryPeak property, if this systemd records one.
        self.unit_peak: int | None = None
        self._fds: dict[str, int] = {}
        self._epoll: Any = None
        self._open()

    def _open(self) -> None:
        """Open the counters once and wake on ``cgroup.events`` changes.

        The descriptors are opened up front because the read that matters
        races systemd: between the cgroup emptying and systemd removing it
        there are milliseconds, and a ``pread`` on an open descriptor skips
        the path walk and open. (They do NOT outlive the cgroup: kernfs
        answers ENODEV once it is removed.)

        kernfs signals a ``cgroup.events`` change as EPOLLPRI, which
        ``selectors`` cannot register (a kernfs file is always EPOLLIN-ready),
        so this uses ``select.epoll`` directly; it has no FD_SETSIZE ceiling.
        Without it (not Linux; a plain directory in tests, which epoll refuses
        with EPERM) the hold loop polls, and only a poll that lands in the
        empty-but-present window yields a final peak.
        """
        for name in _CGROUP_COUNTERS:
            try:
                self._fds[name] = os.open(self.cgroup_dir / name, os.O_RDONLY | os.O_CLOEXEC)
            except OSError:
                pass
        events_fd = self._fds.get("cgroup.events")
        if events_fd is None or not hasattr(select, "epoll"):
            return
        try:
            epoll = select.epoll()
        except OSError:
            return
        try:
            epoll.register(events_fd, select.EPOLLPRI | select.EPOLLERR)
        except OSError:
            epoll.close()
            return
        self._epoll = epoll

    def _close(self) -> None:
        """Drop the watch and the descriptors (a removed cgroup's would wake every poll)."""
        if self._epoll is not None:
            self._epoll.close()
            self._epoll = None
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def _read(self, name: str) -> str | None:
        fd = self._fds.get(name)
        try:
            if fd is not None:
                # Through the watched descriptor this also re-arms EPOLLPRI.
                return os.pread(fd, 4096, 0).decode(errors="replace")
            return (self.cgroup_dir / name).read_text()
        except OSError:
            if fd is not None:
                self._close()  # ENODEV: the cgroup is gone
            return None

    def present(self) -> bool:
        return self.cgroup_dir.exists()

    def wait(self, timeout: float) -> bool:
        """Block up to ``timeout`` for a cgroup change; False when there is no watch.

        On a change, read the counters AT ONCE: the gap between the cgroup
        emptying and systemd removing it is the only time the final
        ``memory.peak`` can be read.
        """
        if self._epoll is None:
            return False
        try:
            ready = self._epoll.poll(timeout)
        except OSError:
            self._close()
            return False
        if ready:
            self.sample()
        return True

    def sample(self) -> None:
        """Read ``memory.peak``; final when the cgroup was already empty before the read."""
        if self.final_peak is not None:
            return
        populated = _counter(self._read("cgroup.events"), "populated")
        if populated == 0:
            # Empty: nothing is left to charge the cgroup, so what is read
            # from here on is final. memory.events BEFORE memory.peak: removal
            # is permanent, so a peak that was read always has its oom_kill
            # count beside it.
            oom_kills = _counter(self._read("memory.events"), "oom_kill")
            peak = _counter(self._read("memory.peak"), None)
            if peak is not None:
                self.final_peak, self.oom_kills = peak, oom_kills
                self._close()
            return
        peak = _counter(self._read("memory.peak"), None)
        if peak is not None:
            self.sampled_max = max(self.sampled_max or 0, peak)

    def memory_peak(self) -> tuple[int | None, str]:
        """``(bytes, peak_source)``; the source says whether it is a peak at all.

        Only ``kernel`` and ``systemd`` values are peaks. ``sampled`` is the
        highest value polled while the run was live, a lower bound (see
        :data:`SAMPLE_EVERY_S`). ``none`` (bytes None): nothing was readable.
        """
        if self.final_peak is not None:
            return self.final_peak, PEAK_KERNEL
        if self.unit_peak is not None:
            return self.unit_peak, PEAK_SYSTEMD
        if self.sampled_max is not None:
            return self.sampled_max, PEAK_SAMPLED
        return None, PEAK_NONE

    def signal(self, signum: int) -> None:
        # Every process in the scope, not only the leader's group: a setsid'd
        # child is still in the cgroup and must see the operator's Ctrl-C too.
        _run_quiet(["systemctl", "--user", "kill", f"--signal={int(signum)}", self.unit])

    def kill(self) -> None:
        _run_quiet(["systemctl", "--user", "kill", "--signal=SIGKILL", self.unit])
        _run_quiet(["systemctl", "--user", "stop", self.unit])

    def forget(self) -> None:
        """Unload the unit if it ended failed, so a give-up leaves no failed unit behind."""
        _run_quiet(["systemctl", "--user", "reset-failed", self.unit])

    def result(self) -> str:
        """systemd's verdict, read while the unit may still be loaded.

        A successful scope is garbage-collected at once, and ``show`` then
        reports ``LoadState=not-found`` with ``Result=success`` — just the
        default value, not evidence — so that case is recorded as
        ``collected``. A failed scope stays loaded with its real Result
        (``oom-kill``, ``timeout``, ``signal``); it is read, then cleared with
        ``reset-failed`` so the unit does not pile up.

        The cgroup can vanish a moment BEFORE systemd settles the unit (still
        ``deactivating``); a ``reset-failed`` then is a no-op and the failed
        unit stayed loaded (seen once on the SIGTERM cell), so the state is
        re-read for up to :data:`RESULT_SETTLE_S` until it is final.

        This is the tracker's last use, so it closes the counter descriptors
        on EVERY path: the ``unknown``/``collected`` returns are the common
        ones (a successful scope), and without the watch (no epoll, or a
        plain directory) nothing else ever closes them.
        """
        return self.result_polled(POLL_S)

    def result_polled(self, poll_s: float) -> str:
        """:meth:`result` with its own settle poll (the bash watch uses :data:`SETTLE_POLL_S`)."""
        try:
            return self._settle(poll_s)
        finally:
            self._close()

    def _settle(self, poll_s: float = POLL_S) -> str:
        deadline = time.monotonic() + RESULT_SETTLE_S
        while True:
            fields = self._show()
            if fields is None:
                return "unknown"
            if fields.get("LoadState") == "not-found":
                return "collected"
            state = fields.get("ActiveState", "")
            if state in ("failed", "inactive") or time.monotonic() >= deadline:
                break
            time.sleep(poll_s)
        # A failed unit is still loaded here: take systemd's own MemoryPeak
        # (systemd >= 255; 252 omits the property) before reset-failed unloads it.
        raw_peak = fields.get("MemoryPeak", "")
        if raw_peak.isascii() and raw_peak.isdigit() and int(raw_peak) < _UINT64_UNSET:
            self.unit_peak = int(raw_peak)
        if state == "failed":
            _run_quiet(["systemctl", "--user", "reset-failed", self.unit])
        return fields.get("Result") or "unknown"

    def _show(self) -> dict[str, str] | None:
        code, text = _run_quiet(
            ["systemctl", "--user", "show", self.unit]
            + ["-p", "Result", "-p", "LoadState", "-p", "ActiveState", "-p", "MemoryPeak"]
        )
        if code != 0:
            return None
        fields: dict[str, str] = {}
        for line in text.splitlines():
            key, _, value = line.partition("=")
            fields[key] = value
        return fields


class _GroupTracker:
    """No scope: the run is over (as far as provable) when its process group is empty."""

    contained = "uncontained"

    def __init__(self, pgid: int):
        self.pgid = pgid
        self.oom_kills: int | None = None

    def present(self) -> bool:
        if not hasattr(os, "killpg"):
            # Windows: no process groups to wait on (heavy_cli's _FORWARDED is
            # empty there for the same reason); the leader's exit is all that
            # can be observed, exactly the behaviour before this module.
            return False
        try:
            os.killpg(self.pgid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True  # EPERM: a member exists, just not ours to signal
        return True

    def sample(self) -> None:
        """No cgroup to read: the peak is not knowable here."""

    def wait(self, timeout: float) -> bool:
        """Nothing to wake on: the hold loop sleeps instead."""
        return False

    def memory_peak(self) -> tuple[int | None, str]:
        """No cgroup, so no figure of any kind: ``(None, "none")``."""
        return None, PEAK_NONE

    def signal(self, signum: int) -> None:
        if not hasattr(os, "killpg"):
            return
        try:
            os.killpg(self.pgid, signum)
        except OSError:
            pass

    def kill(self) -> None:
        if not hasattr(os, "killpg"):
            # Windows: there is no SIGKILL to name. This is the run that outlived
            # its bound, so it must really stop, children included.
            procstate.terminate_process_tree(self.pgid, force=True)
            return
        self.signal(signal.SIGKILL)

    def forget(self) -> None:
        """No unit to unload."""

    def result(self) -> str:
        return "group-empty"


# -- the run --------------------------------------------------------------------


@dataclass
class Outcome:
    """What ``heavy run`` returns and what its lease release records."""

    #: The process's exit status in shell form (``128 + N`` for signal N).
    returncode: int
    #: False unless the payload is KNOWN to have run: it never ran (exec
    #: failure, scope refused), or its start could not be confirmed (the
    #: audit then says ``contained=start-unconfirmed``). The audit's ``exit``
    #: is then None, as before this module existed.
    ran: bool
    audit: dict[str, Any] = field(default_factory=dict)


def _read_report(fd: int, timeout: float) -> tuple[str | None, int | None, bool, str | None]:
    """``(cgroup or None, exec errno or None, timed_out, mismatch or None)`` from the pipe.

    Reads to EOF: the write end closes either on a successful exec (it is
    close-on-exec by then) or when the process exits, whichever comes first.
    A complete ``M`` line ends the read at once: the trampoline wrote it and
    exits without exec, so it is definitive even if a launcher still holds
    the write end (``mismatch`` is then the cgroup it reported, maybe ``''``).
    ``selectors``, not ``select.select``: a long-lived ``lop`` (or an xdist
    worker) can hold descriptors above FD_SETSIZE, where select() raises.
    """
    deadline = time.monotonic() + timeout
    data = b""
    eof = False
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while not eof:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if selector.select(min(remaining, 0.5)):
                chunk = os.read(fd, 4096)
                eof = not chunk
                data += chunk
                if _has_line(data, b"M"):
                    break
    cgroup, errno, mismatch = _parse_report(data)
    timed_out = not eof and mismatch is None
    if cgroup is not None and errno is None:
        timed_out = False  # started; a slow exec is still the payload's own time
    return cgroup, errno, timed_out, mismatch


def _has_line(data: bytes, tag: bytes) -> bool:
    """A COMPLETE line (its newline read) starting with ``tag``: a partial one may be truncated."""
    return any(line.startswith(tag) for line in data.split(b"\n")[:-1])


def _parse_report(data: bytes) -> tuple[str | None, int | None, str | None]:
    """``(cgroup or None, exec errno or None, mismatch or None)`` from ``S``/``E``/``M`` lines.

    An ``M`` line wins over any ``S`` line: only the trampoline's own check
    decides whether the payload was exec'd, and it writes ``M`` exactly when
    it was NOT. A launcher that wrote an ``S`` of its own before running the
    trampoline cannot turn that into a start (``cgroup`` is then None).
    """
    cgroup: str | None = None
    errno: int | None = None
    mismatch: str | None = None
    for line in data.decode(errors="replace").splitlines():
        if line.startswith("S"):
            cgroup = line[1:]
        elif line.startswith("M"):
            mismatch = line[1:]
        elif line.startswith("E"):
            try:
                errno = int(line[1:])
            except ValueError:
                errno = 0
    if mismatch is not None:
        cgroup = None
    return cgroup, errno, mismatch


# -- the bash tool's heavy calls ------------------------------------------------
#
# The bash tool contains its HEAVY calls with the same scope ``heavy run`` uses
# (probe, mode, unit_name, scope_argv, the trampoline, the tracker), but not
# ``run``/``_hold``: the bash tool already owns its process (pid == pgid == sid
# survive ``systemd-run --scope``'s exec, so its memory guard, group reaper,
# timeout/abort kill and lease watcher are unchanged) and releases its slot when
# the shell exits. It needs only the start confirmation and, once the shell has
# exited, a verdict on the scope (:class:`BashScopeWatch`).
#
# WHAT THE SCOPE IS, AND IS NOT: a ceiling against ACCIDENTAL memory spikes (a
# test fan-out, a runaway build), so one command is stopped instead of the
# node. It is NOT a security boundary against a command that sets out to
# escape it: the command runs as the same user that owns the scope, and each of
# these lifts or leaves it (measured on systemd 252):
# ``systemctl --user set-property --runtime <unit> MemoryMax=infinity``, a
# direct ``echo max > memory.max``, a nested ``systemd-run --user --scope``
# (or ``exec`` of one), or writing its pid into a sibling cgroup's
# ``cgroup.procs``. The watch records what it can OBSERVE of that (any
# ``memory.max`` value other than the one asked for, seen at any point; the
# shell alive outside the cgroup) and the row then says ``uncontained``; it
# does not chase escapes. What it does NOT observe is listed at
# :class:`BashScopeWatch`, and is never called an escape it saw.

#: ``scope_result`` when the shell exited but its scope still holds processes
#: (a ``cmd &`` leftover). They stay capped in the scope; the call's
#: :class:`BashScopeWatch` keeps watching them (bounded by the scope's own
#: RuntimeMaxSec) and unloads the unit if it ends failed.
SCOPE_POPULATED = "populated"

#: ``scope_result`` for systemd's ``Result=timeout`` on a bash scope: the only
#: timeout a scope carries is RuntimeMaxSec (the 7-day backstop), so the row
#: names the backstop rather than a generic ``timeout``.
SCOPE_RUNTIME_MAX = "runtime-max"

#: ``scope_result`` when the call was aborted during the start AFTER the
#: command had begun inside its scope (it was killed with the attempt and the
#: unit stopped): the call ran contained, and ended aborted (PR #5026 N-a).
SCOPE_ABORTED = "aborted"

#: systemd's Result for a kernel OOM kill inside the unit, and what
#: ``scope_result`` says whenever ``memory.events`` counted one.
SCOPE_OOM_KILL = "oom-kill"

#: ``bash.heavy_jobs.scope`` (LIVE, read on every heavy bash call; default on):
#: the operator's node-wide, no-restart switch for the bash tool's scope. Off,
#: a heavy call still takes the slot but runs unscoped (``off-by-config``).
#: :data:`SCOPE_ENV` (``off``) also still works, but only for runtimes started
#: with it, since a running process's environment cannot be changed from
#: outside. Neither touches ``heavy run`` beyond what :data:`SCOPE_ENV` already
#: did, nor any non-heavy call. ``settings_io`` pins its row to this path.
BASH_SCOPE_ENABLED_PATH: tuple[str, ...] = ("bash", "heavy_jobs", "scope")
BASH_SCOPE_ENABLED_DEFAULT = True
OFF_BY_CONFIG = "off-by-config"

#: ``uncontained_reason`` values only the bash path records.
MEMORY_CAP_OFF = "memory-cap-off"
OUTER_SCOPE = "outer-scope"
SCOPE_START_FAILED = "scope-start-failed"
SCOPE_START_TIMEOUT = "scope-start-timeout"
SCOPE_SPAWN_FAILED = "scope-spawn-failed"
#: Start timed out, the attempt was killed, and whether the trampoline had
#: started the payload could not be proven (:attr:`StartReport.unconfirmed`):
#: never a fallback run, which could run the payload twice.
SCOPE_START_UNCONFIRMED = "scope-start-unconfirmed"
#: The trampoline found itself outside the requested unit and did not exec
#: (S5-2): proven not started. ``heavy run``: refused under ``require``,
#: disclosed fallback in ``auto``; the bash path refuses (R1). Also the
#: reason recorded when a launcher reports a started payload in a cgroup
#: other than the unit's (only a launcher bypassing the trampoline can).
SCOPE_CGROUP_MISMATCH = "scope-cgroup-mismatch"
#: ``contained`` when nothing ran: cancelled during the start, or a bash call
#: refused because the scope the plan relied on could not be started (R1).
CONTAINED_NOT_STARTED = "not-started"
#: ``contained`` when the start could not be confirmed either way
#: (:data:`SCOPE_START_UNCONFIRMED`): neither ``scope`` nor ``uncontained``
#: nor ``not-started`` would be true (PR #5071 S5-4). New value.
CONTAINED_START_UNCONFIRMED = "start-unconfirmed"
#: Recorded when the host's RAM is unmeasurable: no half-RAM cap can be set,
#: and the rule is that a scope is never above it, so none is made.
HOST_MEMORY_UNKNOWN = "host-memory-unknown"
#: The scope ran, but its ceiling was seen at some point to be other than the
#: one asked for (``memory.max`` changed, even if restored later), or the shell
#: was seen alive outside the scope's cgroup.
CEILING_LIFTED = "ceiling-lifted"
LEFT_SCOPE = "left-scope"

#: Where the bash path looks for ``systemd-run`` and ``env``: fixed system
#: directories, NEVER ``PATH`` (PR #5026 S-5), so a ``systemd-run`` or ``env``
#: earlier on a PATH cannot stand in for the launcher. ``/run/current-system/
#: sw/bin`` is NixOS's system profile; ``/usr/local/bin`` an admin install.
#: Not found: the call runs uncontained with ``<name>-not-in-system-dirs``.
SYSTEM_BIN_DIRS: tuple[str, ...] = (
    "/usr/bin",
    "/bin",
    "/usr/local/bin",
    "/run/current-system/sw/bin",
)


def system_binary(name: str) -> str | None:
    """``name`` as an executable file in :data:`SYSTEM_BIN_DIRS` (read at call time), else None."""
    for directory in SYSTEM_BIN_DIRS:
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


#: Variables the LAUNCHER (``systemd-run`` and the trampoline's interpreter)
#: needs or rewrites, which the command must never see changed:
#: ``XDG_RUNTIME_DIR``/``DBUS_SESSION_BUS_ADDRESS`` locate the user bus (the
#: allowlist env policy drops them, and ``systemd-run`` then fails "Failed to
#: connect to bus"); ``INVOCATION_ID`` is overwritten by ``systemd-run`` with
#: the scope's own id; ``LC_CTYPE`` is set to ``C.UTF-8`` by the interpreter's
#: PEP 538 locale coercion when the locale is C/POSIX (both measured on
#: systemd 252 / CPython 3.14, each rewritten IN PLACE, so restoring the value
#: restores the byte order too). See :func:`restore_env_prefix`.
BUS_ENV = ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
_REWRITTEN_ENV = ("INVOCATION_ID", "LC_CTYPE")

_UNIT_STAMP_LOCK = threading.Lock()
_LAST_UNIT_MS = [0]


def bash_scope_enabled() -> bool:
    """``bash.heavy_jobs.scope``, read LIVE (a fresh ConfigManager per call).

    A broken ``config.yml`` or a non-boolean value means the default (on), the
    same rule ``heavy_lease.configured_settings`` applies to its own switch.
    """
    enabled: Any = BASH_SCOPE_ENABLED_DEFAULT
    try:
        from local_operator.config import ConfigManager
        from local_operator.paths import config_dir

        enabled = ConfigManager(config_dir()).get_nested_value(BASH_SCOPE_ENABLED_PATH, enabled)
    except Exception:  # noqa: BLE001 - config trouble must never block a command
        pass
    return enabled if isinstance(enabled, bool) else BASH_SCOPE_ENABLED_DEFAULT


def bash_unit_name(slot: int | None, pid: int | None = None) -> str:
    """:func:`unit_name` with a per-process strictly increasing millisecond stamp.

    Two heavy bash calls from one runtime in the same millisecond (a fan-out
    of subagents shares the pid) would otherwise ask systemd for the same unit
    name, and the second ``systemd-run`` fails. The stamp is passed as
    ``(ms + 0.5) / 1000`` so ``unit_name``'s ``int(now * 1000)`` floors back to
    exactly ``ms`` despite binary float rounding.
    """
    with _UNIT_STAMP_LOCK:
        ms = max(int(time.time() * 1000), _LAST_UNIT_MS[0] + 1)
        _LAST_UNIT_MS[0] = ms
    return unit_name(slot, os.getpid() if pid is None else pid, (ms + 0.5) / 1000)


def launcher_environment(
    command_env: Mapping[str, str], source: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The environment ``systemd-run`` starts with: the command's own plus the bus vars.

    Only bus variables the command's env LACKS are added, from ``source`` (the
    runtime's own environment); one the command already has keeps its value.
    """
    source = os.environ if source is None else source
    env = dict(command_env)
    for name in BUS_ENV:
        if name not in env and name in source:
            env[name] = source[name]
    return env


def restore_env_prefix(command_env: Mapping[str, str], env_path: str) -> list[str]:
    """``env -u NAME … NAME=VALUE …``: undo what the launcher did to the environment.

    Runs between the trampoline and the command, so the command's environment
    is byte-identical to an unscoped spawn of ``command_env``: a variable the
    launcher added is unset, one it rewrote is set back to the command's own
    value. Only the fixed :data:`BUS_ENV` / :data:`_REWRITTEN_ENV` names can
    appear, and only rewritten ones carry a value (a run id and a locale name,
    never a credential: no secret ever reaches an argv here).
    """
    prefix = [env_path]
    for name in (*BUS_ENV, *_REWRITTEN_ENV):
        if name not in command_env:
            prefix += ["-u", name]
    for name in _REWRITTEN_ENV:
        if name in command_env:
            prefix.append(f"{name}={command_env[name]}")
    return prefix


@dataclass(frozen=True)
class StartReport:
    """What the trampoline said about one start attempt.

    ``started_late``: nothing arrived before the timeout, the attempt was then
    killed, and the drain found an ``S`` line after all: the command DID start
    (and was killed), so it must never be spawned again uncontained.

    ``unconfirmed``: timed out, killed, and the drain saw neither an ``S`` line
    nor EOF within :data:`KILL_WAIT_S` (some process still holds the write
    end). Whether the command started cannot be proven either way, so it is
    never spawned again either (PR #5071 release condition 1). Only a timed-out
    report with no ``S`` line AND a drain that reached EOF proves "never
    started": every writer is then dead, and the trampoline writes ``S`` before
    it execs the command.
    """

    cgroup: str | None
    errno: int | None
    timed_out: bool
    started_late: bool = False
    unconfirmed: bool = False
    #: The trampoline found itself outside the requested unit (``M`` line) and
    #: exited without exec: PROVEN not started (S5-2). The cgroup it saw, or
    #: ``''`` when ``/proc/self/cgroup`` was unreadable.
    mismatch: str | None = None


def read_report(
    fd: int,
    timeout: float | None = None,
    *,
    on_timeout: Callable[[], None] | None = None,
) -> StartReport:
    """The start report from ``fd``; ``timeout`` defaults to :data:`SCOPE_START_TIMEOUT_S`.

    On a timeout ``on_timeout`` (the caller's kill of the attempt) runs FIRST,
    and only then is the pipe drained: a trampoline that wrote ``S`` between
    the deadline and the kill is seen, so its command is not run a second time
    (PR #5026 m3). The drain returns at once on an ``S`` line (started: that
    is definitive), else waits for EOF, which a SIGKILLed writer gives as it
    dies, for at most :data:`KILL_WAIT_S` (the bound already allowed for a
    SIGKILLed group to vanish). No ``S`` and no EOF by then: ``unconfirmed``.
    """
    cgroup, errno, timed_out, mismatch = _read_report(
        fd, SCOPE_START_TIMEOUT_S if timeout is None else timeout
    )
    if not timed_out:
        return StartReport(cgroup, errno, False, mismatch=mismatch)
    if on_timeout is not None:
        on_timeout()
    late, eof = _drain_after_kill(fd, KILL_WAIT_S)
    late_cgroup, late_errno, late_mismatch = _parse_report(late)
    if late_mismatch is not None:
        # The trampoline refused to exec after the deadline: nothing ran.
        return StartReport(None, errno, True, mismatch=late_mismatch)
    started_late = late_cgroup is not None and cgroup is None
    return StartReport(
        late_cgroup if cgroup is None else cgroup,
        errno if errno is not None else late_errno,
        True,
        started_late=started_late,
        unconfirmed=cgroup is None and late_cgroup is None and not eof,
    )


def _drain_after_kill(fd: int, bound: float) -> tuple[bytes, bool]:
    """``(bytes read, reached EOF)``: stop at EOF, at the first ``S`` line, or at ``bound``."""
    deadline = time.monotonic() + bound
    data = b""
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while True:
            # A COMPLETE S or M line (its newline read): a partial one could be
            # a truncated cgroup path, so keep reading until the line ends.
            if _has_line(data, b"S") or _has_line(data, b"M"):
                return data, False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return data, False
            if not selector.select(min(remaining, 0.5)):
                continue
            try:
                chunk = os.read(fd, 4096)
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                return data, False
            if not chunk:
                return data, True
            data += chunk


def reset_failed(unit: str) -> None:
    """Unload ``unit`` if it ended failed (a no-op when systemd never created it).

    Only this, never ``stop``, after ``systemd-run`` exited on its own: a
    failure there can be a unit-name collision, and a ``stop`` would then end
    someone else's unit.
    """
    _run_quiet(["systemctl", "--user", "reset-failed", unit])


def stop_own_unit(unit: str) -> None:
    """Bounded ``stop`` then ``reset-failed`` of a unit THIS call started and then killed.

    For the kill-during-start paths only (abort, cancel, start timeout): a
    scope registered for a ``systemd-run`` that was SIGKILLed before the
    payload ran can stay loaded and ``active`` with an empty cgroup forever
    (measured 3/3 through the tool, 15/20 with a direct ``systemd-run``;
    PR #5026 M2). Each call is bounded by :data:`_SYSTEMCTL_TIMEOUT_S`.
    """
    _run_quiet(["systemctl", "--user", "stop", unit])
    _run_quiet(["systemctl", "--user", "reset-failed", unit])


@dataclass(frozen=True)
class Verdict:
    """How a bash call's scope ended (or stood, when the shell exited)."""

    #: ``collected`` (emptied, no OOM kill: systemd needs no asking),
    #: :data:`SCOPE_OOM_KILL`, systemd's own Result once settled (``signal``
    #: …), :data:`SCOPE_RUNTIME_MAX`, :data:`SCOPE_POPULATED`, or ``unknown``.
    scope_result: str
    #: ``memory.events`` ``oom_kill`` when it was readable, else None.
    oom_kills: int | None = None
    #: Processes were still in the scope when the shell exited.
    populated: bool = False
    memory_peak_bytes: int | None = None
    peak_source: str = PEAK_NONE
    #: ``memory.max`` as last read while the cgroup existed (``max`` or bytes).
    memory_max_at_exit: str | None = None
    #: ``memory.max`` was seen, at ANY read while the scope was watched, to be
    #: other than the limit asked for (sticky: a lift restored later still
    #: counts), or it changed and could no longer be read to prove otherwise.
    ceiling_lifted: bool = False
    #: The shell was seen alive (not exiting) in another cgroup, or alive while
    #: its scope was already empty or gone.
    left_scope: bool = False

    @property
    def oom_killed(self) -> bool:
        return self.scope_result == SCOPE_OOM_KILL

    @property
    def escaped(self) -> str | None:
        """Why the call cannot be called contained after all, or None."""
        if self.left_scope:
            return LEFT_SCOPE
        if self.ceiling_lifted:
            return CEILING_LIFTED
        return None


#: Settle poll for a unit whose state systemd still has to decide: short,
#: because the measured gap between an emptied cgroup and a settled unit is a
#: few milliseconds; the whole wait stays capped at :data:`RESULT_SETTLE_S`.
SETTLE_POLL_S = 0.02

#: How often the watch re-reads a populated scope with nothing to wake it
#: (the shell's cgroup, ``memory.max``); epoll wakes it on every emptying.
_WATCH_IDLE_S = 1.0

#: How long :meth:`BashScopeWatch.quick` waits for the watch thread. Above the
#: settle cap, so only a wedged thread ever hits it.
_QUICK_WAIT_S = RESULT_SETTLE_S + 2.0


#: ``<linux/inotify.h>``: the one event the ``memory.max`` watch asks for.
_IN_MODIFY = 0x00000002
_INOTIFY_EVENT = struct.Struct("iIII")  # wd, mask, cookie, len (+ len name bytes)

#: ``PF_EXITING`` in ``/proc/<pid>/stat`` field 9: set at the top of
#: ``do_exit``, BEFORE the task leaves its cgroup, and stays set until it is a
#: zombie. A task with it is exiting, never "alive outside the scope".
_PF_EXITING = 0x00000004


def _inotify_modify(path: Path) -> int | None:
    """A non-blocking inotify descriptor watching ``path`` for ``IN_MODIFY``, or None.

    ``memory.max`` sends no EPOLLPRI, so a lift followed within the 1 s idle
    re-read by an exit or a restore was never seen (S-2a). inotify fires for
    systemd's ``set-property`` write and for a direct write alike (measured on
    systemd 252, kernel 6.18). Python has no inotify binding, hence libc.
    """
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        # IN_NONBLOCK / IN_CLOEXEC are O_NONBLOCK / O_CLOEXEC by definition.
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            return None
        if libc.inotify_add_watch(fd, os.fsencode(path), _IN_MODIFY) < 0:
            os.close(fd)
            return None
    except (OSError, AttributeError):  # not Linux, or no libc symbol
        return None
    return int(fd)


def _cgroup_path(cgroup: str | Path) -> Path:
    path = Path(cgroup)
    if not str(cgroup).startswith(str(_CGROUP_ROOT)):
        path = _CGROUP_ROOT / str(cgroup).lstrip("/")
    return path


class BashScopeWatch:
    """One heavy bash call's scope, watched from its ``S`` report to systemd's last word.

    Opened when the trampoline reports the scope (PR #5026 m2, as ``heavy run``
    opens its tracker): the counters are open and EPOLLPRI on ``cgroup.events``
    wakes a daemon thread the moment the scope empties, so the kernel's final
    ``memory.peak`` and ``oom_kill`` are read before systemd removes the cgroup
    (an OOM-killed scope used to record ``peak_source=none``).

    The thread is the ONLY owner of the descriptors. :meth:`quick` (the tool
    result) nudges it and returns as soon as the oom flag is known: an emptied
    cgroup with ``oom_kill 0`` is ``collected`` with NO systemctl call (the
    old settle slept a full 100 ms poll on 13-53% of calls, PR #5026 M1). Only an
    OOM kill, a cgroup gone before it was read, or a scope old enough for
    systemd's RuntimeMaxSec to have ended it is settled with systemd, in
    :data:`SETTLE_POLL_S` polls capped at :data:`RESULT_SETTLE_S`, and a failed
    unit is then ``reset-failed`` at once. Leftovers (``cmd &``) keep the thread
    watching until the scope empties, bounded by ``bound_s`` (RuntimeMaxSec plus
    :data:`HOLD_GRACE_S`; systemd ends the scope by then), so a leftover later
    OOM-killed does not leave a failed unit loaded forever (m1).

    ESCAPES IT OBSERVES (PR #5026 S-2a): an inotify ``IN_MODIFY`` watch on
    ``memory.max`` sits in the same epoll, so a lift by ``set-property`` or a
    direct write wakes the thread at once and is recorded even when the shell
    restores it or exits a moment later (``ceiling_lifted`` is sticky); and the
    shell is checked BEFORE an empty or vanished cgroup is taken as the end, so a
    shell that moved out (``exec systemd-run --scope``, a ``cgroup.procs``
    write) and is still running is ``left_scope``.

    WHAT IT DOES NOT OBSERVE, so the row may still say ``scope`` after it: a
    CHILD process that leaves the scope (only the shell is followed; the
    child is then outside the ceiling, the shell's call is not); a shell that
    moves out and exits before the thread reads it (its pid is then gone); and
    a lift undone within microseconds of the write, before the woken thread
    reads ``memory.max`` (two back-to-back direct writes).
    """

    def __init__(
        self,
        unit: str,
        cgroup: str | Path,
        *,
        pid: int | None,
        limit_mb: int | None,
        runtime_max_s: int = RUNTIME_MAX_MAX_S,
        start: bool = True,
    ) -> None:
        self.unit = unit
        self.pid = pid
        self.cgroup_rel = "/" + str(_cgroup_path(cgroup).relative_to(_CGROUP_ROOT))
        self.limit_bytes = None if limit_mb is None else int(limit_mb) * 1024 * 1024
        self.runtime_max_s = runtime_max_s
        self.tracker = _ScopeTracker(unit, _cgroup_path(cgroup))
        self.oom_kills: int | None = None
        self.memory_max: str | None = None
        self.left_scope = False
        #: Sticky: a ``memory.max`` other than the limit was read at least once.
        self.ceiling_lifted = False
        self._started = time.monotonic()
        self._deadline = self._started + runtime_max_s + HOLD_GRACE_S
        self._max_fd: int | None = None
        try:
            self._max_fd = os.open(
                self.tracker.cgroup_dir / "memory.max", os.O_RDONLY | os.O_CLOEXEC
            )
        except OSError:
            pass
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        #: Guards the wake pipe's write end against the thread closing it: a
        #: write to a closed (and possibly reused) descriptor must never happen.
        self._wake_lock = threading.Lock()
        self._wake_open = True
        # The memory.max watch is drained by _look even without an epoll (a
        # plain directory in tests): a change it saw then still counts.
        self._inotify = (
            _inotify_modify(self.tracker.cgroup_dir / "memory.max")
            if self._max_fd is not None
            else None
        )
        if self.tracker._epoll is not None:
            for fd in (self._wake_r, self._inotify):
                if fd is None:
                    continue
                try:
                    self.tracker._epoll.register(fd, select.EPOLLIN)
                except OSError:
                    pass
        # Re-read once AFTER the watch is armed: a lift between the scope's
        # start and here sent its event to nobody (S-2a).
        self._read_max()
        self._exited = threading.Event()
        self._quick: Verdict | None = None
        self._quick_ready = threading.Event()
        self._final: Verdict | None = None
        self._final_ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"lop-watch-{unit}", daemon=True)
        if start:
            self._thread.start()

    # -- the caller's side ---------------------------------------------------

    def quick(self, timeout: float = _QUICK_WAIT_S) -> Verdict:
        """The verdict the tool result needs (the oom flag), once the shell has exited."""
        self._exited.set()
        with self._wake_lock:
            if self._wake_open:
                try:
                    os.write(self._wake_w, b"x")
                except OSError:
                    pass
        if self._quick_ready.wait(timeout) and self._quick is not None:
            return self._quick
        return Verdict("unknown")

    def final(self, timeout: float) -> Verdict | None:
        """The settled verdict (after any systemd settle and ``reset-failed``), or None."""
        if self._final_ready.wait(timeout):
            return self._final
        return None

    def kill_all(self) -> threading.Thread:
        """SIGKILL every process in the scope, setsid'd descendants included.

        For the bash tool's own stops (timeout, abort, a guard). Its group
        kill reaches only the shell's process group, so a ``lop services heavy
        run`` inside the line died while the payload it had started in its own
        session ran on inside this scope, and the call's slot was released
        under it. ``systemctl --user kill`` reaches the whole cgroup. Runs on a
        daemon thread (bounded by :data:`_SYSTEMCTL_TIMEOUT_S`) so the caller,
        on the event loop, never blocks; :meth:`wait_gone` is the wait.
        """
        worker = threading.Thread(
            target=_run_quiet,
            args=(["systemctl", "--user", "kill", "--signal=SIGKILL", self.unit],),
            name=f"lop-kill-{self.unit}",
            daemon=True,
        )
        worker.start()
        return worker

    def wait_gone(self, timeout: float) -> bool:
        """Block up to ``timeout`` until the scope has no process left; True once empty.

        Reads ``cgroup.events`` by path (the thread owns the open descriptors),
        so a removed cgroup, an unreadable one or ``populated 0`` all count as
        empty: only a cgroup still reporting members keeps the wait going.
        """
        deadline = time.monotonic() + timeout
        events = self.tracker.cgroup_dir / "cgroup.events"
        while True:
            try:
                populated = _counter(events.read_text(), "populated")
            except OSError:
                return True
            if populated != 1:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(SETTLE_POLL_S)

    # -- the thread ------------------------------------------------------------

    def _run(self) -> None:
        state = "unknown"
        try:
            try:
                while True:
                    state = self._look()
                    if state != "populated":
                        break
                    if self._exited.is_set() and not self._quick_ready.is_set():
                        self._publish_quick(self._populated_verdict())
                    if time.monotonic() >= self._deadline:
                        break
                    if not self.tracker.wait(_WATCH_IDLE_S):
                        # No epoll (a plain directory in tests): poll. Before the
                        # exit the nudge ends the wait early; after it, sleep (an
                        # already-set Event would return at once and spin).
                        if self._exited.is_set():
                            time.sleep(POLL_S)
                        else:
                            self._exited.wait(POLL_S)
                    self._drain_wake()
                final = self._end(state)
            except Exception:  # noqa: BLE001 - a watch must never take the runtime down
                final = Verdict("unknown")
            # Both verdicts BEFORE the close: closing the inotify descriptor
            # waits out an fsnotify SRCU grace period (measured 40-55 ms on a
            # third of calls), which the tool result must never wait for.
            if not self._quick_ready.is_set():
                self._publish_quick(final)
            self._final = final
            self._final_ready.set()
        finally:
            self._close()

    def _publish_quick(self, verdict: Verdict) -> None:
        self._quick = verdict
        self._quick_ready.set()

    def _drain_wake(self) -> None:
        try:
            while os.read(self._wake_r, 64):
                pass
        except OSError:  # EAGAIN: drained
            pass

    def _look(self) -> str:
        """``populated``, ``empty`` (final figures read) or ``gone``.

        Order matters (S-2a, mA). ``memory.max`` is read first, while the
        cgroup may still exist. The end state comes next: figures the epoll
        wake already read through :meth:`_ScopeTracker.sample` ARE the end
        (re-reading ``cgroup.events`` by path then found it removed and cost a
        ``systemctl show`` while the result waited). Only THEN is the shell
        checked, and before any return: a scope seen empty or gone while the
        shell is still alive means the shell left it (checked after, never
        before, the emptiness, so a shell exiting in between is not flagged).
        """
        modified = self._drain_inotify()
        if not self._read_max() and modified and self.limit_bytes is not None:
            # It changed and can no longer be read: never call it contained.
            self.ceiling_lifted = True
        if self.tracker.final_peak is not None:
            self.oom_kills = self.tracker.oom_kills
            state = "empty"
        else:
            populated = _counter(self.tracker._read("cgroup.events"), "populated")
            if populated:
                state = "populated"
                self.tracker.sample()
            elif populated is None:
                state = "gone"
            else:
                state = "empty"
                # memory.events first (sample() keeps it only when memory.peak
                # exists, i.e. kernel >= 5.19), then the final peak.
                oom = _counter(self.tracker._read("memory.events"), "oom_kill")
                self.oom_kills = oom if oom is not None else self.oom_kills
                self.tracker.sample()
                if self.tracker.oom_kills is not None:
                    self.oom_kills = self.tracker.oom_kills
        if not self._exited.is_set() and self._check_shell() and state != "populated":
            self.left_scope = True
        return state

    def _check_shell(self) -> bool:
        """Whether the shell is still running (not exiting); flags it if in another cgroup.

        Only before the caller says the shell exited (after the reap its pid
        can be reused) and only for a LIVE process: an exiting or exited, not
        yet reaped shell no longer reads the scope's path (measured: the
        lifted-ceiling cell flagged its own zombie), so it is never "left".
        """
        if self.pid is None:
            return False
        proc = Path(f"/proc/{int(self.pid)}")
        try:
            stat = (proc / "stat").read_text()
        except OSError:
            return False
        # ``pid (comm) S ppid pgrp session tty tpgid flags …``: the fields
        # follow the LAST ``)`` (comm may hold one).
        fields = stat.rpartition(")")[2].split()
        if len(fields) < 7 or fields[0] in ("Z", "X", "x"):
            return False
        if not fields[6].isdigit() or int(fields[6]) & _PF_EXITING:
            return False
        # Read here, not through ``_own_cgroup`` (the probe's seam, which tests
        # strip of ``lop-heavy-*`` parts to hide an outer scope).
        try:
            lines = (proc / "cgroup").read_text().splitlines()
        except OSError:
            return False
        own = next((line[3:] for line in lines if line.startswith("0::")), "")
        if own and own != self.cgroup_rel and not own.endswith(" (deleted)"):
            self.left_scope = True
        return True

    def _drain_inotify(self) -> bool:
        """Empty the ``memory.max`` watch; whether it reported a write."""
        modified = False
        while self._inotify is not None:
            try:
                data = os.read(self._inotify, 4096)
            except OSError:  # EAGAIN: drained
                break
            if not data:
                break
            offset = 0
            while offset + _INOTIFY_EVENT.size <= len(data):
                _wd, mask, _cookie, length = _INOTIFY_EVENT.unpack_from(data, offset)
                modified = modified or bool(mask & _IN_MODIFY)
                offset += _INOTIFY_EVENT.size + length
        return modified

    def _read_max(self) -> bool:
        """Read ``memory.max`` (sticky ``ceiling_lifted``); False when it is unreadable."""
        if self._max_fd is None:
            return False
        try:
            raw = os.pread(self._max_fd, 64, 0).decode(errors="replace").strip()
        except OSError:
            os.close(self._max_fd)
            self._max_fd = None
            return False
        if not raw:
            return False
        self.memory_max = raw
        if self.limit_bytes is not None and raw != str(self.limit_bytes):
            self.ceiling_lifted = True
        return True

    def _lifted(self) -> bool:
        return self.ceiling_lifted

    def _populated_verdict(self) -> Verdict:
        oom = _counter(self.tracker._read("memory.events"), "oom_kill")
        peak, source = self.tracker.memory_peak()
        return Verdict(
            SCOPE_OOM_KILL if oom else SCOPE_POPULATED,
            oom_kills=oom,
            populated=True,
            # A live cgroup's memory.peak can still grow: a lower bound.
            memory_peak_bytes=peak,
            peak_source=source,
            memory_max_at_exit=self.memory_max,
            ceiling_lifted=self._lifted(),
            left_scope=self.left_scope,
        )

    def _end(self, state: str) -> Verdict:
        """The scope emptied (or vanished): publish the oom flag, then settle if needed."""
        aged = time.monotonic() - self._started >= self.runtime_max_s
        if state == "empty" and not self.oom_kills and not aged:
            # The common case: no systemctl at all (M1).
            return self._verdict("collected")
        if state == "empty" and self.oom_kills and not self._quick_ready.is_set():
            # The result needs only the flag; systemd is settled after it.
            self._publish_quick(self._verdict(SCOPE_OOM_KILL))
        raw = self.tracker.result_polled(SETTLE_POLL_S)
        result = SCOPE_RUNTIME_MAX if raw == "timeout" else raw
        if self.oom_kills and result in ("collected", "unknown", "success"):
            result = SCOPE_OOM_KILL
        return self._verdict(result)

    def _verdict(self, result: str) -> Verdict:
        peak, source = self.tracker.memory_peak()
        return Verdict(
            result,
            oom_kills=self.oom_kills,
            memory_peak_bytes=peak,
            peak_source=source,
            memory_max_at_exit=self.memory_max,
            ceiling_lifted=self._lifted(),
            left_scope=self.left_scope,
        )

    def _close(self) -> None:
        self.tracker._close()
        for fd in (self._max_fd, self._inotify):
            if fd is not None:
                os.close(fd)
        self._max_fd = self._inotify = None
        with self._wake_lock:
            if self._wake_open:
                self._wake_open = False
                os.close(self._wake_r)
                os.close(self._wake_w)


def watch_bash_scope(
    unit: str,
    cgroup: str | Path,
    *,
    pid: int | None,
    limit_mb: int | None,
    runtime_max_s: int = RUNTIME_MAX_MAX_S,
) -> BashScopeWatch:
    """Open the watch for a bash call's scope the moment it reported (the tool's seam)."""
    return BashScopeWatch(unit, cgroup, pid=pid, limit_mb=limit_mb, runtime_max_s=runtime_max_s)


def run(
    argv: Sequence[str],
    *,
    slot: int | None,
    env: Mapping[str, str],
    stdin: Any,
    pass_fds: Sequence[int],
    received: Sequence[int],
    on_spawn: Callable[[subprocess.Popen[bytes]], None],
    out: IO[str],
    limits: Limits | None = None,
    scope_probe: Probe | None = None,
    require: bool = False,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = time.sleep,
) -> Outcome:
    """Run ``argv`` contained when possible; return once the run is provably over.

    ``received`` is the caller's live list of signals delivered to ``heavy
    run``, which only RECORDS them: the hold loop here is the one path that
    forwards each of them, once, to the whole run (the scope, or the process
    group), and kills what is left after :data:`SIGNAL_GRACE_S`. A second
    path (the caller's handler signalling the leader's group as well) made
    one Ctrl-C reach the leader twice. ``on_spawn`` is called with each
    process as soon as it exists so the caller can record its group on the
    lease.

    The caller is expected to have refused ``require`` already (before taking
    a slot); here ``require`` refuses again (defence in depth) and also covers
    a scope that passed the probe but then provably failed to start: both
    return :data:`EXIT_NO_SCOPE` without running the payload.
    """
    limits = limits if limits is not None else resolve_limits(argv, env)
    found = scope_probe if scope_probe is not None else probe()
    base: dict[str, Any] = {
        "memory_max_mb": limits.memory_max_mb,
        "memory_budget_mb": limits.memory_budget_mb,
        "memory_source": limits.memory_source,
    }
    if received:
        # Cancelled after the caller's last check, before anything spawned.
        return Outcome(128 + received[0], False, {**base, "result": "cancelled"})
    # Started before anything is spawned and stood down only once the run is
    # provably over (see _GUARDIAN): a SIGKILL to this process anywhere in
    # between leaves the guardian to stop the payload, never an orphan.
    guardian = _Guardian()
    try:
        return _run_guarded(
            argv,
            slot=slot,
            env=env,
            stdin=stdin,
            pass_fds=pass_fds,
            received=received,
            on_spawn=on_spawn,
            out=out,
            limits=limits,
            found=found,
            base=base,
            require=require,
            clock=clock,
            sleep=sleep,
            guardian=guardian,
        )
    finally:
        guardian.stand_down()


def _run_guarded(
    argv: Sequence[str],
    *,
    slot: int | None,
    env: Mapping[str, str],
    stdin: Any,
    pass_fds: Sequence[int],
    received: Sequence[int],
    on_spawn: Callable[[subprocess.Popen[bytes]], None],
    out: IO[str],
    limits: Limits,
    found: Probe,
    base: dict[str, Any],
    require: bool,
    clock: Callable[[], float],
    sleep: Callable[[float], Any],
    guardian: _Guardian,
) -> Outcome:
    """:func:`run`'s body once the guardian is up (split out so it is stood down on every path)."""
    if mode(env) == "off":
        found = Probe(False, OFF_BY_ENV)
    else:
        # A systemd-run changed since the (cached) probe is probed again before
        # anything is built from that probe (S5-1); a failing re-probe takes
        # the normal unavailable path below (refused under require).
        found = revalidate(found)
    reason = found.reason
    if require and not found.available and not found.nested:
        # The CLI refuses this before taking a slot (refuse_if_required); kept
        # here too so no caller can reach an uncontained payload under
        # ``require`` (release condition 2): refused, nothing spawned.
        _disclose_refusal(out, reason)
        refused = {**base, "contained": "refused", "uncontained_reason": reason}
        return Outcome(EXIT_NO_SCOPE, False, refused)
    if found.available:
        outcome = _run_scoped(
            argv,
            slot=slot,
            env=env,
            stdin=stdin,
            pass_fds=pass_fds,
            received=received,
            on_spawn=on_spawn,
            out=out,
            limits=limits,
            systemd_version=found.systemd_version,
            clock=clock,
            sleep=sleep,
            guardian=guardian,
            launcher=probed_launcher(found),
        )
        if isinstance(outcome, Outcome):
            outcome.audit = {**base, **outcome.audit}
            _report_end(out, outcome, limits)
            return outcome
        if received:
            # Cancelled while the scope was starting, and it never started:
            # the payload never ran, and the operator asked for it NOT to,
            # so it is not started uncontained now either.
            cancelled = {
                **base,
                "contained": "not-started",
                "result": "cancelled",
                "start_failure": outcome,
            }
            return Outcome(128 + received[0], False, cancelled)
        # The scope never started, so the payload never ran: degrading is safe.
        reason = outcome
        if require:
            _disclose_refusal(out, reason)
            refused = {**base, "contained": "refused", "uncontained_reason": reason}
            return Outcome(EXIT_NO_SCOPE, False, refused)
    if _discloses(found, reason):
        _disclose_uncontained(out, reason, slot)
    outcome = _run_group(
        argv,
        env=env,
        stdin=stdin,
        pass_fds=pass_fds,
        received=received,
        on_spawn=on_spawn,
        out=out,
        limits=limits,
        clock=clock,
        sleep=sleep,
        guardian=guardian,
    )
    # No MemoryMax/RuntimeMaxSec applied here, so none is recorded: a ceiling
    # on the row would read as enforced.
    outcome.audit = {
        **outcome.audit,
        "runtime_max_s": None,
        "contained": "outer-scope" if found.nested else "uncontained",
        "uncontained_reason": None if found.nested else reason,
    }
    if not _expected_uncontained(reason):
        _report_end(out, outcome, limits)
    return outcome


def _expected_uncontained(reason: str) -> bool:
    """A platform with no systemd at all (macOS): uncontained is its normal state.

    Programme disposition 1: such a run prints nothing it did not print
    before this module existed. The audit row still records
    ``uncontained_reason=platform-darwin`` (``heavy status`` shows it).
    """
    return reason.startswith("platform-")


def _discloses(found: Probe, reason: str) -> bool:
    """Whether ``uncontained: <reason>`` goes to stderr for this run.

    Wherever containment was expected and is missing, slot or not (PR #5071
    S-4 / release condition 2: an uncontained run is never silent, and the
    line is printed BEFORE the payload starts). ``off`` by env included. A
    platform without systemd (macOS): never (see :func:`_expected_uncontained`).
    Nested in an outer heavy scope: never, it IS contained. Whether a slot is
    held only picks the wording (see :func:`_disclose_uncontained`): the line
    used to be withheld with no slot because it promised a held slot.
    """
    if reason == OFF_BY_ENV:
        return True
    return not (found.nested or _expected_uncontained(reason))


def _report_end(out: IO[str], outcome: Outcome, limits: Limits) -> None:
    """One stderr line when the holder, not the payload, decided how the run ended.

    A runtime stop or a kill must be unmistakable from the exit status alone
    AND from the terminal: say which limit was hit and how to raise it.
    """
    from local_operator.i18n.keys import cli_services_heavy as copy
    from local_operator.i18n.text import tr

    result = outcome.audit.get("result")
    if outcome.audit.get("leftovers") == LEFTOVERS_STOPPED and result != RESULT_TEARDOWN_UNPROVEN:
        # Said beside (not instead of) any limit line below: the operator's
        # `cmd &` was stopped by the holder, not by the command.
        from local_operator.i18n.keys import cli_heavy_runner as runner_copy

        line = runner_copy.leftovers_stopped(grace=f"{LINGER_GRACE_S:g}")
        print(tr("cli.heavy_runner")(line), file=out, flush=True)
    if result in (RESULT_RUNTIME_EXCEEDED, RESULT_BACKSTOP_KILLED):
        line = copy.runtime_exceeded(limit=str(limits.runtime_max_s), code=str(outcome.returncode))
    elif result == RESULT_TEARDOWN_UNPROVEN:
        line = copy.teardown_unproven(wait=f"{KILL_WAIT_S:g}", code=str(outcome.returncode))
    else:
        return
    print(tr("cli.services_heavy")(line), file=out, flush=True)


def _disclose_uncontained(out: IO[str], reason: str, slot: int | None) -> None:
    """``uncontained: <reason>``; the "slot is held" clause only when one IS held."""
    from local_operator.i18n.keys import cli_services_heavy as copy
    from local_operator.i18n.text import tr

    if slot is None:
        line = copy.uncontained_no_slot(reason=reason)
    else:
        line = copy.uncontained(reason=reason)
    print(tr("cli.services_heavy")(line), file=out, flush=True)


def _disclose_unconfirmed(out: IO[str], reason: str) -> None:
    """The one line for a start that could not be confirmed (S5-4): stopped, not rerun."""
    from local_operator.i18n.keys import cli_services_heavy as copy
    from local_operator.i18n.text import tr

    line = copy.start_unconfirmed(reason=reason)
    print(tr("cli.services_heavy")(line), file=out, flush=True)


def _disclose_refusal(out: IO[str], reason: str) -> None:
    from local_operator.i18n.keys import cli_services_heavy as copy
    from local_operator.i18n.text import tr

    line = copy.scope_required(reason=reason, env_name=SCOPE_ENV)
    print(tr("cli.services_heavy")(line), file=out, flush=True)


def refuse_if_required(
    require: bool, out: IO[str], environ: Mapping[str, str] | None = None
) -> int | None:
    """:data:`EXIT_NO_SCOPE` (after saying why) when a scope is required but impossible.

    Called BEFORE the lease is taken: a slot held for a run that will be
    refused would make every other heavy job on the machine wait for nothing.
    A run nested in an outer heavy scope satisfies ``require`` (the outer scope
    contains it); ``LOCAL_OPERATOR_HEAVY_SCOPE=off`` with ``require`` refuses.
    """
    environ = os.environ if environ is None else environ
    if not (require or mode(environ) == "require"):
        return None
    if mode(environ) == "off":
        reason = OFF_BY_ENV
    else:
        found = probe()
        if found.available or found.nested:
            return None
        reason = found.reason
    _disclose_refusal(out, reason)
    return EXIT_NO_SCOPE


def _spawn_error(out: IO[str], argv0: str, errno: int) -> int:
    print(f"{argv0}: {os.strerror(errno)}", file=out)  # i18n: ignore OS error text
    import errno as errno_mod

    return 127 if errno == errno_mod.ENOENT else 126


def _run_scoped(
    argv: Sequence[str],
    *,
    slot: int | None,
    env: Mapping[str, str],
    stdin: Any,
    pass_fds: Sequence[int],
    received: Sequence[int],
    on_spawn: Callable[[subprocess.Popen[bytes]], None],
    out: IO[str],
    limits: Limits,
    systemd_version: int | None,
    clock: Callable[[], float],
    sleep: Callable[[float], Any],
    guardian: _Guardian | None = None,
    launcher: str | None = None,
) -> Outcome | str:
    """The scope path; a ``str`` (the reason) when the scope never started."""
    # The launcher is the system-dir path the probe read --version from and
    # trialled (``launcher``, from probed_launcher), by absolute path, exactly
    # like the bash path (PR #5071 S-1, review round 7 S6-6): a bare
    # "systemd-run" would resolve through the PATH in ``env``, so a
    # PATH-planted systemd-run (one that ignores --expand-environment=no, say)
    # would run the scope instead. A caller passing none gets the system-dir
    # lookup. Gone: the existing start-failure path (disclosed in auto,
    # refused under require), never PATH.
    if launcher is None:
        launcher = system_binary("systemd-run")
    if launcher is None:
        return LAUNCHER_NOT_IN_SYSTEM_DIRS
    unit = unit_name(slot, os.getpid(), time.time())
    if guardian is not None:
        # Armed BEFORE the spawn: the unit name is all the guardian needs, so
        # no window exists in which the payload runs unguarded.
        guardian.arm_unit(unit)
    read_fd, write_fd = os.pipe()
    try:
        try:
            command = scope_argv(unit, limits, write_fd, argv, systemd_version=systemd_version)
            command[0] = launcher
            proc = subprocess.Popen(
                command,
                stdin=stdin,
                pass_fds=(*pass_fds, write_fd),
                start_new_session=True,
                env=dict(env),
            )
        except OSError:
            return SCOPE_SPAWN_FAILED
        finally:
            os.close(write_fd)
        on_spawn(proc)

        def kill_attempt() -> None:
            # FIRST the kill, THEN read_report drains the pipe: an S line the
            # trampoline wrote between the deadline and the kill is still seen
            # (the bash path's PR #5026 m3, now shared by heavy run).
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass

        report = read_report(read_fd, SCOPE_START_TIMEOUT_S, on_timeout=kill_attempt)
    finally:
        os.close(read_fd)
    cgroup, errno = report.cgroup, report.errno
    if report.mismatch is not None:
        # The trampoline ran outside the requested unit and did NOT exec the
        # payload (S5-2): proven not started, exactly like a failed start, so
        # the caller refuses under require or falls back, disclosed, in auto.
        # The M line ends the read at once, so the launcher may still be
        # exiting (systemd-run --scope IS the trampoline's process by then);
        # bounded, and a launcher that lingers is killed with its group.
        try:
            proc.wait(timeout=KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            kill_attempt()
            proc.wait()
        if report.timed_out:
            stop_own_unit(unit)  # we killed it during the start (M2)
        else:
            _run_quiet(["systemctl", "--user", "reset-failed", unit])
        return SCOPE_CGROUP_MISMATCH
    if cgroup is None and not report.unconfirmed:
        # PROVEN never started: no S line, and the pipe reached EOF, so every
        # writer is gone, and the trampoline writes S before it execs the
        # payload. Only this case returns a reason, i.e. may fall back and run
        # the payload uncontained (PR #5071 release condition 1).
        proc.wait()
        # A scope systemd registered but whose process died before reporting
        # ends as a FAILED unit that stays loaded (and piles up across runs);
        # clear it. A no-op when systemd never created the unit.
        _run_quiet(["systemctl", "--user", "reset-failed", unit])
        return SCOPE_START_TIMEOUT if report.timed_out else SCOPE_START_FAILED
    # Started (S line), possibly only after the start timeout killed it, or
    # unconfirmed (timed out, killed, no S and no EOF): never run the payload
    # a second time. Hold what is left like any started run; the row names
    # the start failure, if any, that ended it.
    start_failure: str | None = None
    if report.unconfirmed:
        start_failure = SCOPE_START_UNCONFIRMED
    elif report.started_late:
        start_failure = SCOPE_START_TIMEOUT
    on_empty: Callable[[], None] | None = None
    if not cgroup or not cgroup.endswith("/" + unit):
        # Unconfirmed, or an S line naming another cgroup. The trampoline
        # never writes the latter (it reports M and does not exec, S5-2), so
        # only a launcher that bypassed it can: the payload is then already
        # running and is never respawned. Nothing about that cgroup is ours
        # to trust, so hold on the process group instead and say so.
        # Only THEN is the group the guardian's to stop (armed here, not for
        # every scope: PR #5071 S-2), and disarmed once _hold sees it empty.
        tracker: _ScopeTracker | _GroupTracker = _GroupTracker(proc.pid)
        reason: str | None = start_failure if report.unconfirmed else SCOPE_CGROUP_MISMATCH
        if guardian is not None:
            guardian.arm_group(proc.pid)
            on_empty = functools.partial(guardian.disarm_group, proc.pid)
    else:
        tracker = _ScopeTracker(unit, _CGROUP_ROOT / cgroup.lstrip("/"))
        reason = None
    held = _hold(
        proc,
        tracker,
        limits,
        received,
        bounded=True,
        clock=clock,
        sleep=sleep,
        on_empty=on_empty,
    )
    audit = {"unit": unit, **held.audit}
    if reason is not None:
        audit.update(contained="uncontained", uncontained_reason=reason)
    if start_failure is not None:
        audit["start_failure"] = start_failure
    if report.unconfirmed:
        # PR #5071 S5-4: the attempt was killed at the start timeout and it
        # is unknown whether the payload began. Stop our own unit (as the bash
        # path does: a killed systemd-run can leave it loaded and active),
        # say so on stderr, and do not claim a run: ``ran`` is False and the
        # row says the start is unconfirmed, never ``not-started``. The
        # payload is never run again here (release condition 1).
        stop_own_unit(unit)
        _disclose_unconfirmed(out, SCOPE_START_UNCONFIRMED)
        audit.update(
            contained=CONTAINED_START_UNCONFIRMED,
            exit_unknown=CONTAINED_START_UNCONFIRMED,
        )
        # Never ``held.returncode`` (review round 7 S6-3): that is the killed
        # launcher's group as _hold saw it end, and can be 0, which would read
        # as "your command succeeded" for a run that may never have begun.
        return Outcome(EXIT_START_UNCONFIRMED, False, audit)
    if errno is not None:
        return Outcome(_spawn_error(out, argv[0], errno), False, audit)
    return Outcome(held.returncode, True, audit)


def _run_group(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    stdin: Any,
    pass_fds: Sequence[int],
    received: Sequence[int],
    on_spawn: Callable[[subprocess.Popen[bytes]], None],
    out: IO[str],
    limits: Limits,
    clock: Callable[[], float],
    sleep: Callable[[float], Any],
    guardian: _Guardian | None = None,
) -> Outcome:
    """No scope: the payload's own group (``start_new_session``), held until empty."""
    try:
        proc = subprocess.Popen(
            list(argv),
            stdin=stdin,
            pass_fds=tuple(pass_fds),
            start_new_session=True,
            env=dict(env),
        )
    except OSError as exc:
        # The shell's own codes: 127 "not found", 126 "found, not runnable".
        print(f"{argv[0]}: {exc.strerror}", file=out)  # i18n: ignore OS error text
        return Outcome(127 if isinstance(exc, FileNotFoundError) else 126, False)
    on_empty: Callable[[], None] | None = None
    if guardian is not None:
        guardian.arm_group(proc.pid)
        on_empty = functools.partial(guardian.disarm_group, proc.pid)
    on_spawn(proc)
    held = _hold(
        proc,
        _GroupTracker(proc.pid),
        limits,
        received,
        bounded=False,
        clock=clock,
        sleep=sleep,
        on_empty=on_empty,
    )
    return held


def _hold(
    proc: subprocess.Popen[bytes],
    tracker: _ScopeTracker | _GroupTracker,
    limits: Limits,
    received: Sequence[int],
    *,
    bounded: bool,
    clock: Callable[[], float],
    sleep: Callable[[float], Any],
    on_empty: Callable[[], None] | None = None,
) -> Outcome:
    """Wait for the leader AND for the tracker to report the run gone.

    ``bounded`` (a scope): the whole run is past its bound at RuntimeMaxSec +
    :data:`HOLD_GRACE_S` from spawn — systemd should have stopped it by then;
    if it has not, kill it here. Unbounded (no scope): the leader keeps its
    old, unlimited lifetime (no new runtime cap where nothing enforced one
    before). Either way the LINGER after the leader exits is bounded by
    :data:`LINGER_GRACE_S`: leftovers still present then get SIGTERM (the
    whole scope, or the group), SIGKILL after :data:`SIGNAL_GRACE_S`, and the
    row says ``leftovers=stopped`` beside the leader's own exit status.

    The exit status is the leader's own, EXCEPT when the holder or systemd
    decided the end: a RuntimeMaxSec stop (:data:`EXIT_RUNTIME_EXCEEDED`), the
    holder's backstop kill (:data:`EXIT_BACKSTOP_KILLED`), or a run still
    present after that kill (:data:`EXIT_TEARDOWN_UNPROVEN`). The leader's
    status then reads as an ordinary 143, or 0 when only its leftovers were
    stopped, so it is kept on the audit row as ``leader_exit`` instead.

    ``on_empty`` is called once, the first time the tracker reports the run
    gone (the guardian's ``d<pgid>``: an empty group's number may be handed
    to an unrelated group, which the guardian must then never signal).
    """
    started = clock()
    span = limits.runtime_max_s + HOLD_GRACE_S
    leader: int | None = None
    leader_at: float | None = None
    #: How many of ``received`` were forwarded: each signal exactly once.
    forwarded = 0
    signalled_at: float | None = None
    killed_at: float | None = None
    overrun = False
    #: Set when LINGER_GRACE_S ran out with the leader gone and the run still
    #: present: the holder, not the payload, ended those leftovers.
    leftovers_stopped = False
    #: Why the holder SIGKILLed the run (a KILLED_* reason), None if it did not.
    killed: str | None = None
    next_sample = started
    present = True
    while True:
        now = clock()
        if leader is None:
            code = proc.poll()
            if code is not None:
                leader, leader_at = code, now
                next_sample = now  # sample at once: a fast teardown may follow
        present = tracker.present()
        if not present and on_empty is not None:
            with contextlib.suppress(Exception):
                on_empty()
            on_empty = None
        if present and now >= next_sample:
            tracker.sample()
            next_sample = now + SAMPLE_EVERY_S
        if leader is not None and not present:
            break
        if len(received) > forwarded:
            # The ONE forwarding path: heavy_cli's handler only records. Each
            # signal heavy run receives reaches the run once (the whole scope,
            # setsid'd children included, or the process group), as one Ctrl-C
            # did before this module; a second press is forwarded too.
            batch = list(received[forwarded:])
            forwarded += len(batch)
            for signum in batch:
                tracker.signal(signum)
            if signalled_at is None:
                signalled_at = now
        if (
            leader_at is not None
            and signalled_at is None
            and killed_at is None
            and now - leader_at >= LINGER_GRACE_S
        ):
            # The leader is done and what it left behind is still running:
            # stop it the way a Ctrl-C would (SIGTERM to the whole scope or
            # group, SIGKILL after SIGNAL_GRACE_S below) instead of holding
            # the machine's slot for leftovers until RuntimeMaxSec (the
            # 573.8 s linger, see LINGER_GRACE_S). The leader's own status
            # stands: it finished; only its leftovers were stopped.
            leftovers_stopped = True
            tracker.signal(signal.SIGTERM)
            signalled_at = now
        if killed_at is None:
            if signalled_at is not None and now - signalled_at >= SIGNAL_GRACE_S:
                tracker.kill()
                killed_at = now
                killed = KILLED_LEFTOVERS if leftovers_stopped else KILLED_CANCELLED
            elif bounded and now - started >= span:
                overrun = True
                tracker.kill()
                killed_at = now
                killed = KILLED_RUNTIME_MAX
        elif now - killed_at >= KILL_WAIT_S:
            break  # gave up: released below with teardown unproven
        # Wake early when the scope's cgroup changes (it emptied: read the
        # final memory.peak before systemd removes it); otherwise one poll.
        if not tracker.wait(POLL_S):
            sleep(POLL_S)
    if leader is None:
        # Only reachable after a kill whose wait ran out with the leader alive
        # (unkillable, D state): never block the release on it forever.
        try:
            leader = proc.wait(timeout=KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            leader = None
        leader_at = clock()
    end = clock()
    # systemd's verdict (settles for up to RESULT_SETTLE_S and clears a failed
    # unit); read on give-up too, then unload whatever is left of the unit so
    # a give-up never leaves a failed lop-heavy-* unit loaded.
    verdict = tracker.result()
    gave_up = present or leader is None
    if gave_up:
        tracker.forget()
    # Precedence: an unproven end outranks everything (nothing about the run is
    # certain); then our own backstop kill; then systemd's RuntimeMaxSec stop
    # (Result=timeout, unless the operator's signal started that stop). Each
    # replaces the leader's status, which would read as success or a SIGTERM.
    leader_code = heavy_lease.shell_exit_code(leader) if leader is not None else None
    if gave_up:
        result, returncode = RESULT_TEARDOWN_UNPROVEN, EXIT_TEARDOWN_UNPROVEN
    elif overrun:
        result, returncode = RESULT_BACKSTOP_KILLED, EXIT_BACKSTOP_KILLED
    elif (
        verdict == "timeout"
        and (signalled_at is None or leftovers_stopped)
        and isinstance(tracker, _ScopeTracker)
    ):
        result, returncode = RESULT_RUNTIME_EXCEEDED, EXIT_RUNTIME_EXCEEDED
    else:
        result, returncode = verdict, leader_code if leader_code is not None else 0
    overridden = result != verdict
    peak, peak_source = tracker.memory_peak()
    sampled = peak_source == PEAK_SAMPLED
    audit: dict[str, Any] = {
        "result": result,
        # The raw evidence behind a holder-decided result, kept beside it.
        "systemd_result": verdict if overridden and tracker.contained == "scope" else None,
        "leader_exit": leader_code if overridden else None,
        "contained": tracker.contained,
        # A polled maximum is a lower bound, so it never sits under the
        # peak's name: at most one of these two is set, and peak_source says
        # where the figure came from (see SAMPLE_EVERY_S). peak_source is
        # always a string, ``none`` when neither is set, so the audit row
        # (which drops None fields) still states that the peak is absent.
        "memory_peak_bytes": None if sampled else peak,
        "memory_sampled_max_bytes": peak if sampled else None,
        "peak_source": peak_source,
        "oom_kills": tracker.oom_kills,
        # Unknown is written as null WITH its reason (heavy_lease keeps the
        # key), never dropped: a missing count read as "no OOM kill".
        "oom_kills_unknown": (
            None
            if tracker.oom_kills is not None
            else (
                OOM_UNKNOWN_COLLECTED
                if isinstance(tracker, _ScopeTracker)
                else OOM_UNKNOWN_NO_CGROUP
            )
        ),
        "linger_s": round(end - leader_at, 3) if leader_at is not None else None,
        "runtime_max_s": limits.runtime_max_s,
        "overrun": overrun or None,
        # WHY the holder SIGKILLed the run, as a reason string: the same type
        # the bash tool writes for its own stops (``timeout``, ``abort`` …),
        # so one reader serves both kinds of row (PR #5071 F4).
        "killed": killed,
        "leftovers": LEFTOVERS_STOPPED if leftovers_stopped else None,
        # The signal that ended the leader itself, by name: its shell-form
        # exit (128 + N) alone cannot be told from a program that exits 143.
        "signal": heavy_lease.signal_name(-leader) if leader is not None and leader < 0 else None,
    }
    if isinstance(tracker, _ScopeTracker):
        audit["teardown_proven"] = not present
    else:
        # An empty group is not a certificate: a setsid'd descendant left it.
        audit["teardown_proven"] = False
        audit["group_empty"] = not present
    return Outcome(returncode, True, audit)
