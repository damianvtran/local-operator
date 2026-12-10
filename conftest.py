"""Root conftest: cap xdist's ``-n auto`` worker count, and guard the
operator's real session store against the suite.

Two unrelated jobs live here because both need the **rootdir**:

1. ``pytest_xdist_auto_num_workers`` is consulted while the controller is
   deciding how many workers to spawn, which happens before the ``tests/``
   package conftest is loaded, so a copy under ``tests/`` is never called.
2. The real-store guard (:func:`_guard_real_session_store`) has to capture
   the developer's ORIGINAL ``HOME`` before any fixture redirects it, and has
   to be installed before any test module is imported — a test that sets its
   own ``HOME=`` or bypasses ``isolate_environment`` is exactly the case it
   exists for.

THE REAL-STORE GUARD
--------------------
225 of an operator's 244 named sessions vanished from ``~/.local-operator/
sessions`` during a period when several whole-suite ``pytest tests/unit``
runs were executing session-retention tests under heavy load. No
local-operator reaper could account for the loss, and the suite's own
isolation (``tests/conftest.py::isolate_environment``) redirects ``HOME``
per test — but a redirect is only as good as the test that honours it, and
nothing verified afterwards that the real store was untouched. So, from the
original ``HOME`` captured at import:

* ``shutil.rmtree``, ``os.rmdir``, ``os.removedirs``, ``os.rename``,
  ``os.replace``, ``os.renames``, ``shutil.move``, ``pathlib.Path.rmdir``,
  ``pathlib.Path.rename``, ``pathlib.Path.replace``, and the file removers
  ``os.unlink``, ``os.remove``, ``pathlib.Path.unlink`` are WRAPPED for the
  whole session to raise :class:`RealStoreTouched` on any argument that
  resolves under the real store, whatever ``HOME`` says at the time.
* At session start the store's entry NAMES are snapshotted (read-only, one
  ``scandir``); at session end the snapshot must still be a subset of the
  live listing. Entries may be ADDED by the operator's own sessions running
  alongside; none may vanish. A shrink fails the run with the missing ids.
* If the real store does not exist (CI, a fresh machine) both are no-ops.

This is defence against ANY actor in the process — a fixture teardown, a
``tmp_path`` computed from a stale ``HOME``, a test's own ``rmtree`` — not
only against the harness's own code, which the AST test in
``tests/unit/session/test_no_session_deletion.py`` covers separately.

WHY A CAP AT ALL
----------------
``addopts`` asks for ``-n auto``. With ``psutil`` absent (it is deliberately not
a dependency here), xdist falls through its provider chain to ``os.cpu_count()``,
which on this class of machine means **one worker per core** — 14 on a 14-core
box. That is a fine default for a single checkout on an idle machine and a bad
one here, because this repo is worked through many concurrent git worktrees and
several agent sessions run suites at the same time.

Measured on a 14-core / 36 GB host, all numbers from real runs of
``pytest tests/unit``:

* ``-n auto`` resolves to 14 workers. Measuring the xdist workers themselves
  (matched by their execnet command line, on a subset that forks no children of
  its own, so the numbers describe workers and nothing else), 3 interleaved
  rounds: **14 workers = 3,661 MB** of worker RSS, **7 workers = 1,579 MB** -
  57% less, with per-worker RSS flat at 226-262 MB across both. Whole-tree peak
  figures are deliberately not quoted here: they conflate workers with
  subprocesses the tests themselves spawn and are not a function of ``-n``.
* Three suites running concurrently drove load average to **98-128** on 14 cores
  and consumed **6.1 GB of 7.2 GB** of swap. At that point everything on the
  machine is slower, not just the tests.
* Interleaved A/B on ``tests/unit/server`` under that contention, 3 rounds:
  ``-n 14`` took 11.3s / 8.5s / 7.8s, ``-n 4`` took 5.3s / 5.4s / 5.9s. **Fewer
  workers were faster and far more stable.** The suite is dominated by Textual
  pilot tests that wait on the event loop rather than burning CPU, so extra
  workers past a handful buy no throughput and only add context-switch and swap
  pressure.

So the cap is derived from two independent constraints and takes the smaller:
a CPU share that leaves headroom for the rest of the machine, and a memory
budget computed from **available** (not total) memory, so a host already under
pressure from sibling worktrees backs off on its own instead of adding to the
pile-up.

WHAT THIS SUITE REPORTS, AND WHY IT DOES NOT DIVIDE BY THE FLEET
---------------------------------------------------------------
Each of the two arms above is a statement about ONE suite - "half the cores",
"half of what remains" - so N sibling suites claim N x 50% and the fleet's total
claim is unbounded by either. Dividing both arms by the number of live sibling
suites is the obvious fix, and it WAS IMPLEMENTED AND MEASURED on 2026-09-13 and
is deliberately NOT what this file does. Recorded here so nobody re-tries it
without the data:

* **It cannot help on this host.** ``available`` memory has been 4,700-6,100 MB
  for hours, where the memory arm alone already resolves 2-4 workers; the
  divisor resolved **2, the floor**, for every instance - it removes parallelism
  the memory arm says is affordable without removing any fleet total.
* **It costs wall time.** Interleaved A/B at real fleet depth (3 concurrent
  instances of ``tests/unit/tui/test_slash_echo.py``, a boot-bound slice, with 11
  sibling suites live): at 3 workers per instance the instances took 219.8 /
  216.3 / 209.8 s; at 2 workers - what the divisor resolves - 338.4 / 314.5 /
  308.1 s. **+45% wall time for the same work**, at effectively identical CPU
  (sum 105.7 s vs 103.1 s) and with the swap counter flat (13,432.6 -> 13,441.1
  MB across the wave). The suite is wait-bound, so fewer workers means less
  latency hiding, not less contention.
* **Fleet depth is not what makes these suites slow.** The same slice took 176.8 s
  at 1 instance / 4 workers against ~207 s per instance at 3 instances / 3
  workers each: three concurrent suites cost each instance ~10-15% while
  tripling aggregate throughput. What turns a ~57-minute suite into hours is the
  per-suite worker count, not the number of suites.

So nothing here divides. What the file does instead is REPORT the resolution,
one line on stderr, because the terms behind a count are otherwise invisible
from outside the process and a session can spend hours guessing which one bound:

    pytest worker cap: 4 (bound by memory, cpu arm 7, memory arm 4,
    available 5,313 MB, reserve 2,048 MB, siblings 11)

That line, and the read-only sibling probe it uses, are part of the change from
that investigation. The count is computed as it always was; of the constants
below, only the reserve cap moved, and it moved because the A/B says the
reserve was the term doing the binding (see THE TITRATION and
``_MEMORY_RESERVE_CAP_MB``).

THE TITRATION
-------------
If the cap is what binds, the next question is which count this slice actually
wants - because "3 workers" on a 14-core box at 0-2.5% CPU is a memory verdict,
not a compute one. Measured 2026-09-13/14 with interleaved waves of 3 concurrent
instances of ``tests/unit/tui/test_slash_echo.py`` (71 tests, ~58 Textual app
boots, the boot-bound shape the whole suite is 82% of), staged 25 s apart, at
real fleet depth - 11-13 sibling suites live throughout. Per-instance wall time,
and the three instances' total CPU:

* cap 3 (what this host resolved): 313.3 s, 225.2 s over two rounds; 118.4 s and
  107.8 s of CPU.
* cap 6: 188.9 s, 161.6 s, 188.7 s over three rounds; 129.2 s, 123.9 s, 129.5 s.
  Faster per instance in that run at ~12% MORE CPU. No speedup percentage from
  these waves is CLAIMED: their deltas are quoted as this run's own numbers (the
  PR body carries them), the independent A/B below measured 15-16% for the same
  comparison against a different baseline without reproducing the magnitude, and
  the direction is what is claimed. The CPU deltas and the cap-8-vs-6 9% below
  were never withdrawn and stay as measured.
* cap 8: 171.3 s (one paired round); 150.2 s of CPU. 9% faster than cap 6 for
  16% more CPU - it does NOT clear the >=15% bar that would justify a wider run,
  so the 2..8 clamp and the 0.5 CPU share are untouched.

**The DIRECTION is what reproduces; the MAGNITUDE is host-dependent, and the
smaller figure is the one to plan with.** An independent A/B (review round 1,
2026-09-14) ran fresh interleaved waves on a host carrying 24-36 sibling pytest
processes. It reproduced the ordering - cap 6 was never worse than cap 3, pooled
per-instance medians 139.3 s against 165.9 s - but at **15-16%**, and against a
different baseline (its cap-3 arm measured 157-182 s where the waves above
measured 225-313 s). Absolute wall times taken minutes apart on a box with a
live fleet of unknown depth are not comparable, which is why the waves above
produced no reproducible magnitude: **the cap-6-over-cap-3 speedup from those
waves is withdrawn as a claim** (their own deltas stay, quoted as this run's
numbers), and the figure to quote in its place is the independent run's 15-16%,
carried as one measurement rather than as a headline. What both runs agree on,
and all that is claimed here: 6 beats 3 on
this host, and the CPU the raised arm spends is real - ~11% more in the waves
above, ~33% more in the independent one. The mechanism is the reason to believe
it at all: the suite is wait-bound, so extra workers hide latency until the
machine stops absorbing them.

**What ships is the reserve cap alone - one more worker at 4,964-5,313 MB and two
more at 4,848 MB - not the 3 -> 6 raise an earlier revision bought.** The
titration above shows the OLD resolution was too tight and that more workers pay
on this wait-bound suite; it does not measure 4. An earlier revision bought the
count 6 by halving ``_MB_PER_WORKER``, which the per-worker RSS measurement then
refused - the charge would have sat BELOW the peak tree it has to cover - so the
whole raise comes from the reserve cap instead, and where it lands is the
per-availability table above. Stated plainly because the smaller step is the
honest one: the measurement supports 6 workers being faster than 3, and it
supports the reserve cap having been the binding term; it does not support a
400 MB charge, so the charge did not move.

Swap and free memory are NOT the discriminator, and are no longer quoted as one.
``vm.swapusage``'s counter moves GIGABYTES in either direction on its own under
this fleet - the same file calls that counter unusable as a pressure signal
below, and a paragraph quoting ``+480`` / ``-2,173`` MB deltas next to it cannot
stand. So the deltas are dropped, and what is claimed is only what the arms
actually showed: no wave collapsed free memory (the lowest reading, 17 MB,
recovered within the next wave), and in the independent run the raised arm's
free-memory minima were not lower than the current arm's (4,499 / 4,595 MB at cap
6 against 4,518 / 4,160 MB at cap 3). CPU time and the free-memory minima carry
the decision; the raised arm is bounded, not proven harmless.

Across this host's chronic 4,522-5,555 MB of available memory the shipped
constants resolve **3 / 4 / 4 / 4 / 4 / 4** where the released ones gave
**2 / 2 / 3 / 3 / 3 / 4** (4,522 / 4,848 / 4,964 / 5,140 / 5,313 / 5,555 MB): the
raise is **two** workers at 4,848 MB, one at 4,522 MB and at 4,964-5,313 MB, and
none at 5,555 MB, where both constant sets resolve 4.
Only the reserve CAP moved (3,072 -> 2,048 MB;
the 1/8 fraction is unchanged, so every small-host floor is exactly what it was);
``_MB_PER_WORKER`` stays at 600 because the measurement says it must. See their
own comments, and `_MB_PER_WORKER`'s for what bounds the ~1,090 MB outlier.

WHAT THIS DOES NOT AFFECT
-------------------------
* ``-n0`` and an explicit ``-n N`` **bypass this hook entirely** — xdist only
  consults it when ``-n`` is ``auto`` or ``logical``. Serialising for a debugger
  (``-n0 --pdb -s``) and forcing a wide run (``-n 12``) both behave exactly as
  before.
* ``PYTEST_XDIST_AUTO_NUM_WORKERS`` still wins, see below.
* **CI keeps every core.** A hosted runner is a dedicated, single-purpose box:
  nothing else competes for it, there are no sibling worktrees, and it is torn
  down after the job. The entire reason for the CPU share is contention that
  does not exist there, and applying it anyway measurably HALVED CI parallelism
  (a 4-vCPU runner resolved to 2 workers instead of 4) - a regression paid on
  every PR. So the share is skipped when ``CI`` is set; the memory budget and
  the 2..8 clamp still apply, because a runner that runs out of memory fails
  exactly the way a laptop does.

  **One exception, and it is our own doing.** local-operator's bash tool sets
  ``CI=1`` on every agent-run command so CLIs behave non-interactively. That
  made every agent-run suite on the operator's own laptop look like a
  dedicated runner and take all 14 cores - disabling the share exactly where
  it was needed. The tool now also sets ``LOCAL_OPERATOR_AGENT_SHELL=1`` and
  this hook denies on it, so ``CI`` keeps meaning "dedicated runner" for every
  real provider while the harness stops lying to itself. Deliberately a
  denylist: an allowlist of provider variables would silently halve
  parallelism on every provider nobody remembered to add.

* **A memory reserve is held back** on top of the fraction, scaled per host
  (``min(2048, total // 8)`` MB). It exists because the fraction claims a share
  of what REMAINS, so sibling suites converge toward zero free memory rather
  than toward a floor. Note its real reach before tuning it: because the shape
  is ``min(share, available - reserve)``, it binds only below twice itself (~4 GB
  free on a 36 GB box) and is invisible above that - and this host has been
  BELOW that boundary for hours at a time, which is why the reserve, not the
  share, is the term to look at when a suite feels slow.
"""

from __future__ import annotations

import functools
import json
import os
import pathlib
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator

import pytest

from tests import (
    real_store_attribution,
    shard_memory_dump,
    shard_stall_watchdog,
    tree_identity,
)

# ---------------------------------------------------------------------------
# Real-store guard
# ---------------------------------------------------------------------------

#: The developer's real store, resolved from the ORIGINAL environment at
#: import time — before ``isolate_environment`` or any test can move HOME.
#: ``LOCAL_OPERATOR_CONFIG_DIR`` is honoured if the developer runs with one;
#: otherwise ``~/.local-operator``. ``None`` when there is no such store.
_REAL_STORE: pathlib.Path | None = None
_REAL_STORE_ENTRIES: frozenset[str] | None = None
#: The operator's real ``config.yml``, byte-for-byte at session start. A test
#: process rewrote it once — the cleanup migration ran from ConfigManager's
#: load path, and an un-isolated probe constructed one on the real dir (PR
#: #645, round 5) — so a changed config at session end fails the run the same
#: way a shrunken store does.
_REAL_CONFIG: pathlib.Path | None = None
_REAL_CONFIG_BYTES: bytes | None = None
#: Evidence for ATTRIBUTING a shrink, taken with the entry snapshot: when it was
#: taken and where the store's cleanup log stood. Only an explanation source —
#: ``tests/real_store_attribution.py`` says why every gap in it fails closed.
_REAL_STORE_SNAPSHOT_AT: float | None = None
_REAL_STORE_LOG_MARK: real_store_attribution.LogMark | None = None


def _resolve_real_store() -> pathlib.Path | None:
    override = os.environ.get("LOCAL_OPERATOR_CONFIG_DIR")
    base = (
        pathlib.Path(override)
        if override
        else pathlib.Path(os.path.expanduser("~")) / ".local-operator"
    )
    store = base / "sessions"
    try:
        return store.resolve(strict=True) if store.is_dir() else None
    except OSError:
        return None


class RealStoreTouched(RuntimeError):
    """A test tried to remove, rename or replace something under the real store."""


def _under_real_store(candidate: object, *, descriptor_relative: bool = False) -> bool:
    if _REAL_STORE is None:
        return False
    try:
        if not isinstance(candidate, (str, bytes, os.PathLike)):
            return False
        # Resolve through ``os.path.realpath`` on the decoded string, NEVER
        # ``Path.resolve()``: on the Pythons we run, ``Path.resolve`` ends with a
        # ``Path.stat()`` call, and a test that monkeypatches ``Path.stat`` to do
        # a guarded op (``test_indexed_source_prototype``'s
        # ``replace_at_path_check`` calls ``.replace``) re-entered this guard
        # from inside its own resolution — guard → resolve → patched stat →
        # replace → guard … — until the stack blew and the run hung (measured:
        # 195 frames, then rc=124). Only hosts with a real
        # ``~/.local-operator/sessions`` install the guard, so CI never saw it.
        # ``realpath`` touches only ``os.lstat``/``os.readlink``, which tests do
        # not patch to perform file ops, and it keeps the check fully active
        # (no re-entry pass-through that could let a nested write slip by).
        path = os.fsdecode(candidate)
        resolved = pathlib.Path(os.path.realpath(path))
        if resolved == _REAL_STORE or _REAL_STORE in resolved.parents:
            return True
        if descriptor_relative and os.path.islink(path):
            # A descriptor-relative unlink or rename may mutate the symlink
            # entry itself, not the unrelated destination it points to.
            parent = pathlib.Path(os.path.realpath(os.path.dirname(path)))
            return parent == _REAL_STORE or _REAL_STORE in parent.parents
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        if descriptor_relative:
            raise RealStoreTouched(
                f"refusing an unverified descriptor-relative target: {candidate!s}"
            ) from exc
        # ``RuntimeError`` is what ``Path.resolve`` raises for a symlink LOOP,
        # and this guard is deciding whether a path is the real store — a
        # question it must answer rather than raise on. Without this, a test that
        # hands a looping link to ``shutil.rmtree`` dies inside the guard with a
        # traceback about the harness, not the behaviour under test (found while
        # covering ``update._remove_tree``'s own loop case, review round 5 R5-2).
        return False
    return False


#: Marker attribute set on every wrapper :func:`_guarded` installs. It is what
#: makes ``_install_real_store_guard`` idempotent: this module is executed twice
#: in one process (pytest loads the root conftest as a plugin, and
#: ``tests/unit/test_xdist_worker_budget.py`` imports a private copy to reach the
#: hook), and an unconditional install wrapped the PREVIOUS wrapper, so every
#: later ``os.remove``/``unlink``/``rmtree`` in that worker ran N stacked
#: ``Path.resolve()`` checks - N reaching ~28 before this marker existed, on a
#: suite whose subject is wall time.
_GUARD_MARKER = "_local_operator_real_store_guard"


def _descriptor_guard_path(path: str, fd: int) -> str:
    """Get a verified directory name for a relative mutation, or refuse it."""
    from tests.ci_test_cache import _resolve_fd_path

    try:
        base = _resolve_fd_path(fd)
        if base is not None and os.path.isabs(base):
            named = os.stat(base)
            if stat.S_ISDIR(named.st_mode) and os.path.samestat(named, os.fstat(fd)):
                return os.path.join(base, path)
    except (OSError, TypeError, ValueError, OverflowError):
        pass
    # An unnameable, stale or replaced directory cannot be classified by
    # checking the same relative spelling against cwd.
    raise RealStoreTouched(f"refusing {path!r}: cannot verify directory descriptor {fd!r}")


def _guarded(original, *, paths: tuple[str, ...], dir_fds: tuple[str, ...] = ()):
    """Check each leading path operand, in the namespace the call will use."""
    assert not dir_fds or len(dir_fds) == len(paths)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        for index, name in enumerate(paths):
            path = args[index] if index < len(args) else kwargs.get(name)
            candidate = path
            scoped = False
            fd = kwargs.get(dir_fds[index]) if dir_fds else None
            if (
                _REAL_STORE is not None
                and fd is not None
                and isinstance(path, (str, bytes, os.PathLike))
            ):
                decoded = os.fsdecode(path)
                scoped = not os.path.isabs(decoded)
                if scoped:
                    candidate = _descriptor_guard_path(decoded, fd)
            if _under_real_store(candidate, descriptor_relative=scoped):
                raise RealStoreTouched(
                    f"refusing {original.__module__}.{original.__name__} on {candidate!s}: "
                    f"it is under the operator's real session store {_REAL_STORE}. "
                    "Tests must never touch it; fix the test's isolation."
                )
        return original(*args, **kwargs)

    setattr(wrapper, _GUARD_MARKER, True)
    # os.supports_dir_fd is keyed by callable identity. Preserve native entries
    # and advertise only wrappers with both native and descriptor-path support
    # (procfs on Linux, F_GETPATH on macOS).
    if dir_fds and sys.platform in {"linux", "darwin"} and original in os.supports_dir_fd:
        os.supports_dir_fd.add(wrapper)
    return wrapper


def _install_real_store_guard() -> None:
    global _REAL_STORE, _REAL_STORE_ENTRIES, _REAL_CONFIG, _REAL_CONFIG_BYTES
    global _REAL_STORE_SNAPSHOT_AT, _REAL_STORE_LOG_MARK
    _REAL_STORE = _resolve_real_store()
    if _REAL_STORE is None:
        return
    config = _REAL_STORE.parent / "config.yml"
    try:
        _REAL_CONFIG_BYTES = config.read_bytes()
        _REAL_CONFIG = config
    except OSError:
        _REAL_CONFIG = None
    # ORDER MATTERS: time, then log mark, then the entry listing. A removal that
    # lands between the mark and the listing is simply not in the snapshot; one
    # whose row predates the mark would be missing with no appended row and so
    # fail — never the reverse, an entry excused by a row the run did not see.
    real_store_attribution.record_root()
    _REAL_STORE_SNAPSHOT_AT = time.time()
    _REAL_STORE_LOG_MARK = real_store_attribution.mark_log(_REAL_STORE)
    try:
        with os.scandir(_REAL_STORE) as entries:
            _REAL_STORE_ENTRIES = frozenset(entry.name for entry in entries)
    except OSError:
        _REAL_STORE_ENTRIES = None
    if getattr(shutil.rmtree, _GUARD_MARKER, False):
        # The wrappers are already in place, installed by an earlier execution of
        # this module in this process. Installing again would only add a layer:
        # ``_guarded`` closes over _REAL_STORE and the real store cannot have
        # moved within the process, so the layer already there is the whole
        # guard. This early return is why the ~28 module loads the worker-budget
        # tests perform cost 28 snapshot reads and zero extra wrapper layers.
        return
    # Both the source (a session directory being moved away) and the target
    # (something being moved onto it) are checked for the two-argument forms.
    shutil.rmtree = _guarded(shutil.rmtree, paths=("path",), dir_fds=("dir_fd",))
    shutil.move = _guarded(shutil.move, paths=("src", "dst"))
    os.rmdir = _guarded(os.rmdir, paths=("path",), dir_fds=("dir_fd",))
    os.removedirs = _guarded(os.removedirs, paths=("name",))
    os.rename = _guarded(os.rename, paths=("src", "dst"), dir_fds=("src_dir_fd", "dst_dir_fd"))
    os.replace = _guarded(os.replace, paths=("src", "dst"), dir_fds=("src_dir_fd", "dst_dir_fd"))
    os.renames = _guarded(os.renames, paths=("old", "new"))
    pathlib.Path.rmdir = _guarded(pathlib.Path.rmdir, paths=("self",))
    pathlib.Path.rename = _guarded(pathlib.Path.rename, paths=("self", "target"))
    pathlib.Path.replace = _guarded(pathlib.Path.replace, paths=("self", "target"))
    # File removers too (QA round 1, Q5): a test that unlinks a transcript
    # inside a real session directory empties the session without changing
    # the entry count, so the tripwire below would never notice.
    os.unlink = _guarded(os.unlink, paths=("path",), dir_fds=("dir_fd",))
    os.remove = _guarded(os.remove, paths=("path",), dir_fds=("dir_fd",))
    pathlib.Path.unlink = _guarded(pathlib.Path.unlink, paths=("self",))


_install_real_store_guard()


# ---------------------------------------------------------------------------
# Shard stall watchdog
# ---------------------------------------------------------------------------
# Four `test (3.12, N)` jobs have been CANCELLED at the workflow's 20-minute cap
# after a silent ~6-minute tail, which fails the PR. That tail is invisible in
# the log by construction: pytest prints one progress line per 72 completed
# tests, so the final partial line is withheld until its slowest item finishes
# and a single stuck test is indistinguishable from a uniformly slow batch. The
# only way to recover the culpable test is to watch from inside the run, so this
# records in-flight node ids on the controller and dumps worker stacks with the
# C-level timer. Inert unless LOCAL_OPERATOR_SHARD_STALL_SECONDS is set, which
# only the shard job in ci.yml does; tests/shard_stall_watchdog.py carries the
# reasoning, the safety argument and the measurement behind the design.


def pytest_configure(config: pytest.Config) -> None:
    _refuse_a_split_tree(config)
    shard_stall_watchdog.install(config, on_ci=_on_ci_host())
    # Report-only means COLLECTION safe too: if this ever raises, the run it was
    # supposed to observe must still start (every other entry point swallows).
    try:
        _install_thread_leak_report(config)
    except Exception:
        _thread_leak_stand_down()
    _install_fd_growth_report(config)
    shard_memory_dump.install()


def _refuse_a_split_tree(config: pytest.Config) -> None:
    """Stop before collection when children would import a different tree than the tests.

    Controller only: an xdist worker is started by the controller with the same
    interpreter, so asking again per worker would cost an interpreter start each for
    the same answer. ``tests/tree_identity.py`` carries the incident and the reasoning.
    """
    if hasattr(config, "workerinput"):
        return
    refusal = tree_identity.mismatch(pathlib.Path(str(config.rootpath)))
    if refusal is not None:
        raise pytest.UsageError(refusal)


def _on_ci_host() -> bool:
    """Is this a dedicated CI runner, as opposed to an agent shell on a laptop?

    ONE predicate, used by the worker-cap hook and by the stall reporter, because
    the two must agree about the kind of machine they are on: the cap takes every
    core on CI and a share locally, and the reporter keeps the shard bound only on
    CI. They disagreed by construction before -- the cap denied our own bash
    tool's ``CI=1`` while the reporter would have believed it -- which is how a
    subagent running the suite on the operator's laptop would have been told
    "dedicated runner" twice over.
    """
    return bool(os.environ.get("CI")) and not _in_agent_shell()


def pytest_runtest_logstart(nodeid: str, location: tuple[str, int | None, str]) -> None:
    shard_stall_watchdog.note_start(nodeid)
    _thread_leak_start(nodeid)
    _fd_growth_start(nodeid)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    shard_stall_watchdog.note_report(report)
    if report.when == "teardown":
        # The teardown report is emitted after the teardown phase has finished,
        # which is the "end of teardown" reading the guard reports on. The
        # setup/call reports are progress for the watchdog above, not a boundary.
        _thread_leak_finish(report.nodeid)
        _fd_growth_finish(report.nodeid)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Iterator[None]:
    """Capture the shard's memory state when a test dies of ENOMEM.

    A hookwrapper rather than a plain implementation, because
    ``pytest_runtest_makereport`` is ``firstresult``: a plain observation hook
    that returns ``None`` is only reached if pluggy happens to call it before
    the runner's implementation returns the report. A wrapper always runs
    around that result, and it runs in the xdist worker that holds the failing
    test. ``tests/shard_memory_dump.py`` owns the trigger and the safety rules.
    """
    outcome = yield
    shard_memory_dump.note_failure(item, call)
    outcome.get_result()


# ---------------------------------------------------------------------------
# Dead xdist workers
# ---------------------------------------------------------------------------
# xdist's own line for this is `[gw1] node down: Not properly terminated`, and it
# is easy to read past -- it is one line among the progress dots, and it says
# nothing about WHY the worker went (a kill and a lost channel print the same
# words). Measured 2026-09-24 by killing every worker of a live run: xdist
# replaced them (`replacing crashed worker gw0`), the run continued, and the item
# each dead worker had been running was reported as a FAILED crash item
# (`worker 'gw2' crashed while running '<nodeid>'`) -- so the exit status was
# non-zero THERE, because an item happened to be in flight. Nothing reports the
# case this guard exists for, and the exit status cannot be depended on for it: a
# worker killed with NOTHING in flight -- between two dispatches, before xdist has
# ordered its shutdown -- reaches xdist as `Not properly terminated` with no
# failing item at all, which is what `_fail_on_dead_workers` refuses to let pass.
#
# What separates those two is what the worker was doing, not who killed it: an item
# in flight produces the crash item and a red run by itself, while an empty dispatch
# queue produces no item to fail.
#
# The third case is why the window for the second is narrow, and this is measured
# rather than assumed -- an idle worker is idle only between its last report and its
# next dispatch, and xdist has usually already ordered its clean shutdown by then. A
# worker that had emitted `workerfinished` is reported with
# `pytest_testnodedown(error=None)`; SIGKILLing one (three repeats on a `-n 3` run
# with an empty dispatch queue) produced rc=0, `2 passed`, and no diagnostic -- the
# kill landing on a worker xdist had already finished with. That is the correct
# reading, not a hole: the tests that worker owned really had completed.
#
# The other half of that measurement is what a reader needs in order NOT to
# misread the artifact. A 37-minute run whose controller had 6.56 s of CPU across
# the whole window is that case: its log ends with a `PluggyTeardownRaisedWarning`
# over an xdist plugin and `OSError: cannot send (already closed?)`, which reads
# like a worker death. It is not: those lines are written by WORKER processes whose
# controller had already been killed by the operator 9 s earlier (their
# `pytest_sessionfinish` tried to send `workerfinished` on a dead channel), and
# the controller's own process had 6.56 s of CPU because its workers were already
# gone. That shape -- workers gone, controller parked, no line naming either -- is
# what this block exists to replace.
_DEAD_WORKERS: list[tuple[str, str]] = []

# How long the exit-status probe waits for a dead worker's process to be
# reportable, and how often it looks while waiting. Both are measured rather than
# guessed: on a worker that called ``os._exit(7)`` under ``-n1
# --max-worker-restart=0``, this hook fires while ``Popen.returncode`` is still
# ``None`` AND ``Popen.poll()`` returns ``None`` -- the worker's channel is already
# closed, but its process has not been reaped yet. A single read would therefore
# answer "alive" for every real death, which is the one result this diagnostic
# exists to avoid reporting. The wait is bounded and only runs on the dead-worker
# path, which is already failing the run.
_EXIT_STATUS_DEADLINE_S = 0.5
_EXIT_STATUS_INTERVAL_S = 0.02


def _worker_process(node: object) -> object | None:
    """The controller's ``subprocess.Popen`` for a local worker, or ``None``.

    The attribute path is proved against the INSTALLED source, not guessed:
    ``xdist/workermanage.py`` keeps the execnet gateway on ``node.gateway``;
    ``execnet/gateway.py`` keeps its IO object on ``gateway._io``; and for a
    worker running on this machine that IO is
    ``execnet.gateway_io.Popen2IOMaster``, whose ``popen`` attribute is the
    ``subprocess.Popen`` the controller itself started. Checked in execnet 2.1.2
    in this repo's venv and in 1.9.0 upstream -- both spell it ``popen``, and
    that is the only name assumed here: if a future release renames it the probe
    degrades to ``unknown`` (the required answer) instead of lying.

    A remote worker (``--tx ssh=``/``socket=``, or a proxy gateway) has no local
    process at all, so any step above can be missing. ``None`` means "cannot
    tell" and the caller reports it as ``unknown`` rather than dropping the
    field: the difference between "no exit status" and "no such process" is
    exactly what a reader of a dead-worker log needs to tell apart.

    The ``spec.popen`` gate is not decoration. ``execnet.gateway_io.create_io``
    gives an ``ssh``/``vagrant_ssh`` gateway the SAME ``Popen2IOMaster`` class, so
    ``_io.popen`` there is the local ``ssh`` CLIENT -- reporting its exit status
    as the worker's would be a confident lie, and the one thing worse than
    ``unknown`` in a post-mortem is a wrong cause. Only a gateway whose spec says
    it is a local popen has a process whose exit code is the worker's.
    """
    gateway = getattr(node, "gateway", None)
    spec = getattr(gateway, "spec", None)
    if not getattr(spec, "popen", False):
        return None
    return getattr(getattr(gateway, "_io", None), "popen", None)


def _returncode_text(returncode: object) -> str:
    """Render an exit status, naming the signal behind a signal death.

    ``Popen`` reports a killed child as a negative return code (``-9``, ``-15``),
    which is the shape an OOM kill or a process-group kill arrives in -- the two
    cases this diagnostic exists for -- so the signal's name is spelled out
    beside the number. An unexpected non-integer is rendered verbatim rather
    than compared: a fake or a future Popen must not be able to make this raise.
    """
    if not isinstance(returncode, int):
        return f"rc={returncode!r}"
    if returncode < 0:
        number = -returncode
        try:
            name = signal.Signals(number).name
        except (ValueError, AttributeError):  # a signal this platform does not name
            return f"rc={returncode} (signal {number})"
        return f"rc={returncode} ({name})"
    return f"rc={returncode}"


def _await_exit_status(process: subprocess.Popen[bytes]) -> str:
    """Best-effort exit status for a worker's process, bounded in time.

    ``poll()`` reaps the child once it has exited, which is the controller's own
    bookkeeping: execnet's ``Popen2IOMaster.wait`` reads the same ``Popen`` at
    group termination and then returns the cached code, so nothing downstream can
    observe a difference -- and the run's pass/fail is decided by
    ``_fail_on_dead_workers`` from ``_DEAD_WORKERS``, never from this value.

    ``alive`` after the deadline is an honest answer rather than a failure: a
    worker whose channel closed while its process still runs (a hang, a wedged
    child) is a real state, and naming it is what stops the line from implying an
    exit code was ever seen.

    Typed as a real ``subprocess.Popen`` on purpose, and the caller enforces it:
    the deadline only bounds the LOOP, because it is checked between iterations.
    It cannot bound a single ``poll()`` call, so an object whose ``poll`` blocks
    would hold the controller for as long as it liked -- a review round measured
    0.753 s from a process-shaped stub under a 0.5 s deadline. ``Popen.poll``
    itself is documented and implemented as a non-blocking ``waitpid`` with
    ``WNOHANG``, which is the property this wait relies on; no other object shape
    gets to be polled, however plausible it looks.
    """
    deadline = time.monotonic() + _EXIT_STATUS_DEADLINE_S
    while True:
        returncode = process.returncode
        if returncode is None:
            returncode = process.poll()
        if returncode is not None:
            return f"exited {_returncode_text(returncode)}"
        if time.monotonic() >= deadline:
            return "alive"
        time.sleep(_EXIT_STATUS_INTERVAL_S)


def _dead_worker_exit_line(node: object) -> str:
    """The ``DEAD WORKER EXIT:`` line, which NEVER raises and never decides.

    Every failure mode collapses to ``unknown`` with its reason in parentheses: a
    diagnostic that can fail the run it is diagnosing is worse than no diagnostic
    at all, and a hook that raised here would change the exit status of a suite
    it was only supposed to describe. The existing ``DEAD WORKER:`` message is
    untouched and printed first, so greps and log expectations built on it keep
    matching; this line sits beside it as the extra evidence.
    """
    worker = getattr(getattr(node, "gateway", None), "id", None) or "unknown worker"
    try:
        process = _worker_process(node)
        if process is None:
            return f"DEAD WORKER EXIT: {worker} unknown (no local process object)"
        if not isinstance(process, subprocess.Popen):
            # The deadline bounds the wait LOOP, not one call: a process-shaped
            # object whose poll() blocks cannot be interrupted by it (review round
            # 1 measured 0.753 s from a stub under a 0.5 s deadline). Only a real
            # Popen has the non-blocking poll this probe is allowed to rely on, so
            # anything else is reported without ever calling it.
            kind = type(process).__name__
            return (
                f"DEAD WORKER EXIT: {worker} unknown "
                f"(process object is {kind}, not a subprocess.Popen; not polled)"
            )
        return f"DEAD WORKER EXIT: {worker} pid {process.pid} {_await_exit_status(process)}"
    except Exception as exc:  # see the docstring: unknown, never raise
        reason = " ".join(str(exc).split()) or type(exc).__name__
        return (
            f"DEAD WORKER EXIT: {worker} unknown " f"(probe raised {type(exc).__name__}: {reason})"
        )


def _dead_worker_cgroup_line() -> str | None:
    """Linux-only: the controller's cgroup OOM counters, or ``None``.

    A worker is forked by the controller, so it inherits the controller's cgroup;
    ``oom_kill`` and ``oom`` in that cgroup's ``memory.events`` are therefore the
    counters an OOM kill of a worker would have incremented. They are cumulative
    for the whole cgroup (on CI, the job), not per worker, which is why the line
    names the file it read instead of implying a per-worker number.

    Deliberately optional and silent on failure: there is no ``/proc`` on macOS, a
    cgroup v1 host has no ``memory.events``, and a container may not expose it.
    Unreadable means no line at all rather than an ``unknown`` one, because there
    is nothing a reader could act on -- this line adds evidence where evidence is
    available and stays quiet where it is not.
    """
    try:
        cgroup = pathlib.Path("/proc/self/cgroup")
        path: str | None = None
        for line in cgroup.read_text(encoding="utf-8").splitlines():
            if line.startswith("0::"):  # the cgroup v2 unified hierarchy
                path = line.split("::", 1)[1].strip()
                break
        if not path:
            return None
        events = pathlib.Path("/sys/fs/cgroup", path.lstrip("/"), "memory.events")
        counters: dict[str, int] = {}
        for line in events.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition(" ")
            if name in {"oom", "oom_kill"}:
                counters[name] = int(value)
        if "oom_kill" not in counters or "oom" not in counters:
            return None
        return (
            f"DEAD WORKER CGROUP: oom_kill={counters['oom_kill']} "
            f"oom={counters['oom']} ({events})"
        )
    except Exception:  # optional evidence: absent is a valid answer
        return None


def _print_dead_worker_postmortem(node: object) -> None:
    """Print the extra lines after the ``DEAD WORKER:`` message. Never raises.

    Guarded step by step rather than once: the exit line is the load-bearing
    evidence, so a cgroup read that fails must not be able to take it down, and a
    failure building the exit line still has to leave an explicit ``unknown``
    behind. The outer guard exists for the one thing none of them cover -- a
    broken stderr -- and stays silent, because a diagnostic must never decide
    anything.
    """
    try:
        try:
            exit_line = _dead_worker_exit_line(node)
        except Exception as exc:  # the helper guards itself; this is belt and braces
            exit_line = f"DEAD WORKER EXIT: unknown (reporter raised {type(exc).__name__})"
        print(exit_line, file=sys.stderr, flush=True)
        try:
            cgroup_line = _dead_worker_cgroup_line()
        except Exception:  # optional evidence: absent is a valid answer
            cgroup_line = None
        if cgroup_line is not None:
            print(cgroup_line, file=sys.stderr, flush=True)
    except Exception:  # a broken stderr must not become a broken run
        return


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: object, error: object | None) -> None:
    """Name a worker that went down with an error, and never let that be a pass.

    ``error is None`` is the CLEAN path -- xdist fires this for a worker that
    finished its session normally -- so it is ignored here, deliberately and only
    there. Anything else is a worker that did not finish its session: a kill
    (``Not properly terminated``), a remote exception, or a channel that closed.

    ``optionalhook=True`` because xdist defines this hook, not pytest: without it
    a conftest imported by an environment that has no xdist raises on the unknown
    hook name, i.e. the diagnostic would take out the run it is watching.

    This is the CLEAN path's mirror image, so be precise about what it covers: the
    hook fires for a worker that did not emit ``workerfinished`` -- killed while
    holding an item, or while waiting between dispatches for work it never got. A
    worker killed AFTER its clean finish reaches here as ``error is None`` and is
    invisible to everything on this side, which is also correct, because its tests
    had completed.
    """
    if error is None:
        return
    worker = getattr(getattr(node, "gateway", None), "id", None) or repr(node)
    cause = f"{type(error).__name__}: {error}" if not isinstance(error, str) else error
    _DEAD_WORKERS.append((worker, cause))
    position = "" if len(_DEAD_WORKERS) == 1 else f" ({len(_DEAD_WORKERS)} so far)"
    print(
        f"\nDEAD WORKER: {worker} did not finish its session{position}: {cause}. "
        "A worker that is killed (OOM, a process-group memory cap, a fired "
        "per-test bound) or that dies inside a syscall reaches xdist as a closed "
        "channel, which is what this message replaces.",
        file=sys.stderr,
        flush=True,
    )
    _print_dead_worker_postmortem(node)


def _fail_on_dead_workers(session: pytest.Session, exitstatus: int) -> None:
    """Turn a run that lost a worker while passing into a failing one.

    Only when the run would otherwise PASS: if anything already failed, the
    status is the failure and this would only relabel it. The point is the case
    xdist leaves silent -- a worker replaced mid-run, the crash item reported as a
    failed item, and (with nothing in flight) an exit status of 0 for a suite that
    did not actually run the way it says it did. A suite whose result cannot be
    trusted is not a pass, which is the same rule as "a run that STOPS EARLY with
    exit 0 is not a pass" in AGENTS.md, arriving through xdist's door instead of
    pytest's.
    """
    if not _DEAD_WORKERS or exitstatus != 0:
        return
    workers = ", ".join(f"{worker} ({cause})" for worker, cause in _DEAD_WORKERS)
    message = (
        f"DEAD WORKER(S) DURING A PASSING RUN: {workers}. The run's exit status "
        "would have been 0, which is not a result anything can be read from -- "
        "tests the dead worker owned may not have run at all."
    )
    print(f"\n{message}", file=sys.stderr, flush=True)
    session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Fail the run if any pre-existing entry of the real store is gone."""
    shard_stall_watchdog.shutdown()
    _fail_on_dead_workers(session, exitstatus)
    if _REAL_STORE is None or _REAL_STORE_ENTRIES is None:
        return
    try:
        with os.scandir(_REAL_STORE) as entries:
            now = frozenset(entry.name for entry in entries)
    except OSError as exc:
        # The store became unreadable during the run. Loud, not silent — but
        # a directory that cannot be listed is not proof of loss, so warn.
        warnings.warn(f"real-store tripwire: cannot re-list {_REAL_STORE}: {exc}", stacklevel=1)
        return
    if _REAL_CONFIG is not None and _REAL_CONFIG_BYTES is not None:
        try:
            after = _REAL_CONFIG.read_bytes()
        except OSError:
            after = None
        if after != _REAL_CONFIG_BYTES:
            message = (
                f"REAL CONFIG CHANGED DURING THIS TEST RUN: {_REAL_CONFIG} is not byte-identical "
                "to its session-start snapshot. Something in this run (or running alongside "
                "it) rewrote the operator's config; a test must never construct a "
                "ConfigManager on the real dir, and loading must never write."
            )
            print(f"\n{message}", file=sys.stderr)
            pytest.exit(message, returncode=pytest.ExitCode.TESTS_FAILED)
    _check_real_store_shrink(session, now)


def _check_real_store_shrink(session: pytest.Session, now: frozenset[str]) -> None:
    """Fail on any vanished entry an independent retention sweep does not explain.

    Explained removals are printed, never dropped: a live ``lop`` reaping its
    own stale sessions mid-run is expected, but the operator should still see
    that the store moved under the run (test run ebc3f4ee0319 was failed for 24
    such removals by pid 34093). The full list and each verdict also go to the
    run's basetemp, because the message truncates and the real store is never a
    place to write evidence.
    """
    assert _REAL_STORE is not None and _REAL_STORE_ENTRIES is not None
    missing = sorted(_REAL_STORE_ENTRIES - now)
    if not missing:
        return
    verdict = real_store_attribution.attribute(
        missing,
        store=_REAL_STORE,
        mark=_REAL_STORE_LOG_MARK,
        started_at=_REAL_STORE_SNAPSHOT_AT,
        root=real_store_attribution.establish_root(),
    )
    evidence = _save_shrink_evidence(session, missing, verdict)
    for name, row in verdict.explained.items():
        print(
            f"\nreal-store tripwire: {name} was removed by an INDEPENDENT retention sweep "
            f"(pid {row.get('pid')}, actor={row.get('actor')}, policy={row.get('policy')}, "
            f"at {row.get('at')}), not by this run.",
            file=sys.stderr,
        )
    if verdict.unexplained:
        unexplained = sorted(verdict.unexplained)
        first = unexplained[0]
        message = (
            f"REAL SESSION STORE SHRANK DURING THIS TEST RUN: {len(unexplained)} entr"
            f"{'y' if len(unexplained) == 1 else 'ies'} of {_REAL_STORE} vanished with no "
            f"proof of an independent remover: "
            f"{', '.join(unexplained[:20])}{' ...' if len(unexplained) > 20 else ''} "
            f"(first: {verdict.unexplained[first]}). "
            f"{len(verdict.explained)} other(s) were explained by an independent sweep. "
            "Something in this run (or running alongside it) removed them. "
            f"Evidence: {evidence or 'not saved (no basetemp yet)'}."
        )
        # ``pytest.exit`` is the one exception ``wrap_session`` catches around
        # this hook and turns into the exit status; anything else is reported
        # as an internal error and the message is buried. Runs on the xdist
        # controller AND every worker (each imports this conftest), so a
        # shrink is reported by whichever process notices it first.
        print(f"\n{message}", file=sys.stderr)
        pytest.exit(message, returncode=pytest.ExitCode.TESTS_FAILED)


def _save_shrink_evidence(
    session: pytest.Session,
    missing: list[str],
    verdict: real_store_attribution.Attribution,
) -> str | None:
    """Write every missing id and its verdict under this run's basetemp.

    Reads the basetemp the factory ALREADY computed and never calls
    ``getbasetemp()``: on a factory that has not resolved one yet that call can
    delete and recreate a directory (see ``_capture_session_basetemp`` in
    ``tests/conftest.py``), which a session-end hook must not do. No basetemp
    means no file, said so in the message; never a fallback into the store.
    """
    factory = getattr(session.config, "_tmp_path_factory", None)
    basetemp = getattr(factory, "_basetemp", None)
    if not isinstance(basetemp, pathlib.Path):
        return None
    worker = os.environ.get("PYTEST_XDIST_WORKER", "controller")
    target = basetemp / f"real-store-shrink-{worker}.json"
    record = {
        "store": str(_REAL_STORE),
        "snapshot_at": _REAL_STORE_SNAPSHOT_AT,
        "pid": os.getpid(),
        "missing": missing,
        "explained": verdict.explained,
        "unexplained": verdict.unexplained,
    }
    try:
        target.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    except OSError:
        return None
    return os.fspath(target)


#: Divisor for the memory budget. This is a deliberately CONSERVATIVE ENVELOPE,
#: not the measured per-worker RSS - do not "correct" it to the measured figure.
#: Cleanly measured xdist workers (matched by their execnet command line, on a
#: subset that spawns no subprocesses of its own) sit at 226-262 MB, and a
#: worker's RSS depends on which tests it draws, so the constant has to cover a
#: draw, not an average. Measured 2026-09-14 (review round 1) on the suite's
#: known heavy corner - ``tests/unit/tools/test_eval_tool.py`` (real kernel
#: subprocesses), ``tests/unit/evaluation/adapters/osworld`` (builds the shipped
#: adapter wheel once, then a real copied interpreter per spawn),
#: ``runner/test_episode_subprocess.py``, ``adapters/test_supervisor.py`` and the
#: boot-bound ``tests/unit/tui/test_slash_echo.py``, 685 tests at ``-n 6``, 120 s,
#: sampling every worker's whole process tree with ``ps`` every 1.5 s:
#:
#:   * peak per-worker process tree: **441.5 MB** (269.9 MB of it the worker
#:     itself, 171.6 MB its descendants); the next two peaked at 405.3 and
#:     360.7 MB. Peak per-worker RSS alone was 302.5 MB.
#:   * peak aggregate across all 6 workers: **1,647.3 MB**, including the
#:     children and app processes the suite spawns.
#:   * a narrower run of the same spawn-heavy files without the TUI slice peaked
#:     at 284 MB per worker and 1,240 MB aggregate. An independent re-measurement
#:     (QA, review round 2) did NOT reproduce that ordering - its no-TUI peak sat
#:     above its own full-corner passes - so this run claims no cause for the
#:     peak, and nothing here depends on one either way.
#:
#: 600 is therefore **1.36x over the heaviest draw observed** (600 / 441.5),
#: which is the margin to reason about - NOT the 2.5x a "226-262 MB clean worker"
#: figure suggests, because that figure excludes exactly the draws this constant
#: has to survive. Scope, because the number invites the wrong reading: 441.5 MB
#: is the peak of ONE heavy corner (3.4% of the tree) sampled every 1.5 s, so it
#: refutes a 400 MB charge - three workers in that run peaked at or above 400 -
#: without calibrating the suite. It is not the envelope's denominator.
#:
#: WHY IT IS 600 AND NOT 400 (review round 1). An earlier revision of this change
#: lowered it to 400 on evidence that measured a 137 MB/worker average from ONE
#: boot-bound 71-test file - a slice lighter than the 226-262 MB the envelope was
#: built on - with the A/B arms pinning the worker count through
#: ``PYTEST_XDIST_AUTO_NUM_WORKERS``, so neither this constant nor the reserve was
#: exercised by the measurement at all. 400 is BELOW the peak this constant has
#: to cover (441.5 MB; two further workers peaked above 400 as well), i.e. it
#: stops bounding the common case and starts under-charging for it. The raise to
#: a wider run is now taken from the reserve cap alone (see
#: `_MEMORY_RESERVE_CAP_MB`), which is the term that was actually binding on this
#: host, and this constant is left where it was.
#:
#: THE ~1,090 MB OUTLIER, and what protects the host when it is drawn. This
#: constant does not cover it and never did; what bounds the run is the aggregate.
#: A count of N is only ever produced on a host with **at least 1,200 x N MB of
#: available memory** - the budget is ``min(0.5*available, available - reserve)``,
#: so ``budget >= 600N`` forces ``available >= 1,200N`` - which is >= 9,600 MB at
#: the 2..8 clamp's ceiling of 8 workers. Read the inequality for what it bounds:
#: the memory the host had FREE when it chose N, not what N workers then claim
#: (eight workers each drawing a ~1,090 MB case is ~8.7 GB of worker RSS against
#: a 4.8 GB budget at that crossover). One worker drawing the 1,090 MB case at 8
#: workers puts ~1,090 + 7 x 250 MB of worker RSS on a host that had >= 9.6 GB
#: free when it chose 8, and the memory arm is recomputed per run from *current*
#: pressure, so a shrinking host hands out fewer workers instead of more - which
#: is the bound that actually holds. What is NOT claimed is that the charge
#: covers that case.
#:
#: The asymmetry is what keeps the envelope where it is: under-provisioning costs
#: wall time on a wait-bound suite, over-provisioning costs the whole machine a
#: swap storm.
_MB_PER_WORKER = 600

#: Fraction of available memory the suite may claim. The rest is left for the
#: editor, the agent sessions and the OS page cache that are the reason this
#: machine is contended in the first place.
_MEMORY_SHARE = 0.5

#: Fraction of cores to claim on a developer machine. Leaving half idle is what
#: keeps a second worktree's suite from turning into a swap storm; the A/B above
#: shows we lose nothing. Deliberately NOT applied on CI - see the module
#: docstring: a dedicated runner has no contention to protect against, and
#: halving its workers only makes every PR slower.
_CPU_SHARE = 0.5

#: Environment marker set by local-operator's own bash tool
#: (``local_operator/tools/builtin.py``, ``NON_INTERACTIVE_ENV``) on every
#: agent-run command. Its presence means ``CI`` below is NOT trustworthy as a
#: "dedicated runner" signal: the harness sets ``CI=1`` to make CLIs
#: non-interactive, on a shared laptop that may be running several agent
#: sessions and their suites at once.
#:
#: Measured 2026-09-08 on the 14-core / 36 GB host: six concurrent agent-run
#: suites resolved to 8/6/5/4/4/2 = 29 workers, ~11.2 GB of worker RSS, load
#: average 220, 8.67 of 10 GB swap consumed, 448 MB free. The leading ``8`` is
#: how the inversion was found - it is unreachable with the share applied
#: (``int(14 * 0.5) = 7``), so only a lifted CPU arm can produce it.
#:
#: Denylist, not allowlist, and the distinction is load-bearing: narrowing the
#: check to ``GITHUB_ACTIONS`` and friends would silently drop every provider
#: not on the list (Jenkins, Azure, Travis, self-hosted runners that set only
#: ``CI``) to the developer share - the measured 4-vCPU-resolves-to-2 halving
#: this file already documents as an unacceptable regression. The set of CI
#: providers is open; the set of harnesses lying about ``CI`` on this machine
#: is closed and ours.
_AGENT_SHELL_ENV = "LOCAL_OPERATOR_AGENT_SHELL"


def _in_agent_shell() -> bool:
    """The production predicate, so the hook and the guard cannot disagree.

    The hook tested mere PRESENCE of the variable while
    ``agent_shell.in_agent_shell`` reads ``1``/``true``/``yes``/``on`` — so
    ``LOCAL_OPERATOR_AGENT_SHELL=0`` denied the CI core grab here and allowed
    the run in the guard: one variable, two answers (review round 1, F4).

    Guarded because this runs at COLLECTION, where a conftest that raises takes
    the whole suite with it; falling back to the old presence test is strictly
    better than that. The module it imports is stdlib-only, so the cost is one
    import of os/pathlib/typing.
    """
    try:
        from local_operator.agent_shell import in_agent_shell
    except Exception:  # noqa: BLE001 — collection must not fail on this import
        # LOUD, not silent (review round 2, N1): the fallback reads the variable
        # the old way, so it restores exactly the presence-vs-truthiness drift
        # this function exists to remove. Losing a worker or two is survivable;
        # losing it without a word is not, because the next reader concludes the
        # hook and the guard still agree.
        import sys as _sys

        print(
            f"pytest worker cap: {_AGENT_SHELL_ENV} could not import "
            "local_operator.agent_shell; falling back to a PRESENCE test, which "
            f"reads any non-empty value (including '0') as ON",
            file=_sys.stderr,
        )
        return bool(os.environ.get(_AGENT_SHELL_ENV))
    return in_agent_shell()


#: Memory held back from the budget entirely, in MB, computed per host.
#:
#: WHY: ``_MEMORY_SHARE`` claims a fraction of what REMAINS, so N sibling
#: suites each halve the remainder - 1 suite leaves 50% free, 3 leave 12.5%,
#: 6 leave 1.6%. Every suite is individually polite and the fleet still walks
#: into swap. Holding an absolute floor out of the budget first is what stops
#: the walk being purely geometric.
#:
#: SHAPE - ``min(share, available - reserve)``, NOT ``(available - reserve) *
#: share``. Subtracting first then halving charges two independent politeness
#: terms to the same memory, costing several workers even when this suite is the
#: ONLY one running: a solo developer at 6 GB free would drop 7 workers to 4.
#: The ``min`` form expresses "leave the reserve free" without that penalty.
#:
#: THE CONSEQUENCE, which is the single most useful thing to know before
#: tuning these constants: ``min(a * 0.5, a - reserve) == a * 0.5`` for all
#: ``a >= 2 * reserve``. So this term BINDS ONLY BELOW ~2x itself (4,096 MB
#: here) and is invisible above that. It is a floor under a single suite's
#: appetite when memory is genuinely short - NOT a fleet-total lever. An
#: earlier draft claimed a ~3.1 GB fleet reclaim, but that reclaim came
#: entirely FROM the double-charge removed above; the two corrections cancel.
#: READ THIS BEFORE TUNING IT AGAIN: this host spends hours at a time BELOW
#: that 4 GB boundary, so the reserve is not a rarely-armed safety net here - it
#: is the ordinary binding term, and its size is the common-case worker count.
#:
#: DELIBERATELY NOT CALLED AN ASYMPTOTE, because it is not one.
#: ``_MIN_WORKERS`` keeps charging a flat ~2-worker tax once the memory arm is
#: exhausted, so a deep enough fleet still walks to zero; the reserve
#: DISPLACES that point rather than preventing it. Modelled at 395 MB/worker
#: from 12.4 GB available, the trough improves by ~395 MB at every fleet depth
#: (n=6: 1,735 -> 2,130 MB) and n=10 still goes negative. Six simultaneous
#: suites remain unbounded by this term - and dividing the budget by the live
#: fleet size was implemented and REJECTED as the fix, because on this host it
#: resolves to the 2-worker floor and costs ~45% wall time for the same work
#: (the module docstring carries the measurement). The tension this leaves is
#: recorded rather than solved: under chronic pressure these constants, not the
#: fleet size, are what bind, and they are the lever a future titration has to
#: move. A cross-process budget would be a truer lever for the fleet total,
#: deliberately not built - see ``local_operator/harness/group_reaper.py`` on
#: wedged ``flock`` holders propagating a freeze between sessions, which is not a
#: hazard worth importing into every ``pytest`` startup.
#:
#: SCALED, not flat: a flat 2 GB would reserve most of a 4 GB CI container.
#: ``total // 8`` gives 512 MB on a 4 GB runner, 1,024 MB on an 8 GB one and
#: 2,048 MB on this 36 GB laptop, where the 2048 cap then binds. Traced on the
#: runners that matter, all unchanged: 2 vCPU/4 GB -> 2, 2 vCPU/8 GB -> 2,
#: 4 vCPU/16 GB -> 4, 8 vCPU/32 GB -> 8. The memory arm and the 2..8 clamp apply
#: on CI (see the module docstring), so the reserve applies there too -
#: intentionally, because a runner that runs out of memory fails exactly the way
#: a laptop does, and the scaling is what makes that safe.
#:
#: WHY THE FRACTION IS 8 AND NOT 18 (review round 1). An earlier revision of this
#: change cut the fraction to 1/18, which silently cut the anti-swap floor on the
#: hosts with the least headroom by ~2.25x - 4 GB: 512 -> 227 MB, 8 GB: 1,024 ->
#: 455 MB, 16 GB: 2,048 -> 910 MB - while ``min(2048, ...)`` held this laptop's own
#: floor at 2,048 MB. Two constants moving in the same direction compounded on
#: exactly the hosts that cannot absorb it, and no traced host showed it, because
#: the four documented CI shapes above are CPU-bound and the reserve's net effect
#: on them is ZERO by construction: their worker count is set by the CPU arm
#: either way, so the trace cannot see a reserve change at all. 1/8 restores every
#: small-host floor to exactly what it was, and this host still resolves 2,048 MB,
#: so the titration below is untouched. What actually changed versus the released
#: file is the CAP only (3,072 -> 2,048 MB), which binds wherever ``total // 8``
#: exceeds it, i.e. on hosts with more than 16 GB of RAM; the fraction - and
#: therefore the proportional protection a CI container gets - is the same 1/8 it
#: always was.
#:
#: WHY THE CAP MOVED FROM 3,072 MB (2026-09-14): on this host total // 8 exceeds
#: the cap either way, so the suite held a flat 3,072 MB per process out of a
#: budget that is 50% of *available* memory - and with `available` chronically at
#: 4,500-5,500 MB the reserve was binding on every single run (the crossover is
#: 2x the reserve = 6,144 MB, and this host lives below it). What it resolved
#: across that band was 2 workers at 4,500-4,848 MB, 3 at 4,964-5,313 MB and 4
#: above ~5,472 MB - too tight exactly where the fleet spends its time, which is
#: what the titration measured. That is how 5,140 MB of
#: free memory became `min(2,570, 2,068)` = 2,068 MB = 3 workers. 2,048 MB still
#: holds a real floor out of the budget - it is 1/18 of this host's 36 GB, i.e.
#: about 2 GB, NOT the "18 GB" an earlier revision of this comment claimed (the
#: 2,048 in ``min(2048, total // 8)`` is a megabyte figure, and 2,048 MB is 1/18
#: OF 36 GB; reading it as "18 GB" was a 9x overstatement) - while letting the
#: share be the binding term in the regime the fleet actually runs in.
#:
#: THE RESOLUTION IT BUYS, stated so nobody over-claims it: with the cap at 2,048
#: MB and ``_MB_PER_WORKER`` left at 600, the measured 5,313 MB of available
#: memory resolves **4** workers (``min(2,656, 3,265) // 600``), where the
#: released cap of 3,072 gave 3. One worker, from this term alone - the term that
#: was binding on every run in this regime. Getting to 6 needed the per-worker
#: charge to drop too, and the per-worker RSS measurement refused that (see
#: `_MB_PER_WORKER`: 400 would sit below the measured 441.5 MB peak tree).
#:
#: SOFTER THAN IT READS on macOS: ``_available_memory_mb`` counts file-backed
#: page cache, which the kernel would evict under pressure anyway, so this
#: reserves some memory that was never really at risk.
_MEMORY_RESERVE_CAP_MB = 2048
_MEMORY_RESERVE_FRACTION = 8

#: Hard bounds. Below 2 the suite stops being parallel at all (and a one-worker
#: xdist run is strictly worse than ``-n0``); above 8 buys nothing measurable on
#: a wait-bound suite and is precisely what produced the load-128 thrash.
_MIN_WORKERS = 2
_MAX_WORKERS = 8

#: Safe answer for any path that cannot measure the machine. Small enough to be
#: harmless on a laptop already under load, large enough to keep the suite
#: parallel.
_FALLBACK_WORKERS = 4

# ---------------------------------------------------------------------------
# The live fleet (REPORTED, never used to budget)
# ---------------------------------------------------------------------------
# Everything below answers one question, once per ``pytest`` process: how many
# OTHER pytest suites are running on this machine right now? The answer goes in
# the one-line decision report (see `_report_worker_cap`) and NOWHERE else - the
# divisor that would have used it to shrink this suite's cap was implemented,
# measured and rejected (module docstring). It is a READ of the machine, never a
# claim on shared state, and it must never be able to break a run: every failure
# path returns ``None``, i.e. "unknown", which is reported as unknown rather than
# as a comforting zero.

#: Sibling suites as first observed: a count, or ``None`` when the probe failed.
#: Cached for the process lifetime because the hook is consulted once, right
#: before workers spawn, and a fleet's depth moves on a scale of minutes; a second
#: probe could only disagree with the first about a suite that is still starting
#: up. The cache is also what makes the visibility line cheap enough to leave on
#: by default.
_SIBLING_SUITES: int | None = None

#: Distinguishes "not probed yet" from "probed, unknown" - `None` alone cannot,
#: and conflating the two would report a failed probe as zero siblings.
_SIBLING_PROBED = False

#: Set this to suppress the one-line decision report (see
#: `_report_worker_cap`). Cheap enough to be worth having: a CI log or a
#: transcript being parsed for output wants to opt out, and a one-line rule is
#: easier to trust than a "comment it out" convention.
#:
#: Read as a flag, not as "set at all": ``PYTEST_QUIET_WORKER_CAP=0`` (or
#: ``false``/``no``/``off``, any case) leaves the line ON, matching the
#: documented ``=1`` and every other env flag in this tree. The earlier
#: any-non-empty test made ``=0`` silence it, which is the one value a reader is
#: most likely to reach for when they want the opposite.
_QUIET_ENV = "PYTEST_QUIET_WORKER_CAP"

#: Values of an env flag that mean "not set". A flag is ON for any other
#: non-empty string, so `PYTEST_QUIET_WORKER_CAP=true` still silences.
_FALSY_ENV_VALUES = frozenset({"0", "false", "no", "off"})


#: Env var that replaces the whole calculation with a typed-in number
#: (documented in AGENTS.md, honoured unclamped).
_OVERRIDE_ENV = "PYTEST_XDIST_AUTO_NUM_WORKERS"


def _env_flag(name: str) -> bool:
    """True when ``name`` holds a value that means ON (see `_FALSY_ENV_VALUES`)."""
    return os.environ.get(name, "").strip().lower() not in (_FALSY_ENV_VALUES | {""})


#: An interpreter name as ``ps`` renders it: ``python``, ``python3``,
#: ``python3.12``, ``python3.12t``. Used to separate a pytest run from a shell
#: whose command line merely MENTIONS pytest - the distinction matters because a
#: ``bash -c "... python -m pytest ... | tail"`` wrapper is not a suite, and
#: treating it as one would make its child look like a nested run.
#:
#: Case-sensitive on purpose, and that is a known false negative: a macOS
#: framework/Xcode interpreter renders its ``comm`` as ``Python3.12``, so a
#: controller running from one of those is invisible to the probe and the fleet
#: count is low by that many suites. Left as-is because the field is reporting
#: only - a low count never changes a worker cap, and widening the pattern to
#: ``re.IGNORECASE`` would also start matching shell aliases and wrapper names
#: that merely capitalise the word.
_PYTHON_EXECUTABLE = re.compile(r"python[0-9.]*[a-z]?")

#: ``env`` flags that consume the following token. Needed because the documented
#: way to run a TUI test here starts ``env -u NO_COLOR TERM=xterm-256color
#: .venv/bin/python -m pytest``, and the executable is then two to four tokens in.
_ENV_VALUE_FLAGS = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"})

#: A controller's own request for xdist workers, or for none. ``-n0`` and
#: ``-n 0`` mean "serialise for a debugger": that run occupies one process and
#: claims no worker share, so it must not shrink every other suite on the box.
_NUMPROCESSES = re.compile(r"(?:^|\s)(?:-n|--numprocesses)(?:=|\s*)([^\s]+)")

#: What an xdist worker looks like in ``ps``. xdist spawns each worker through
#: execnet as ``python -u -c "import sys; exec(eval(sys.stdin.readline()))"`` -
#: matched on the bootstrap rather than on the word "execnet" because that word
#: does not appear in the command line at all (measured on macOS and, for the
#: procps form of the same call, on Linux).
_XDIST_WORKER = re.compile(r"execnet|exec\(eval\(sys\.stdin\.readline\(\)\)\)")


def _is_pytest_controller(command: str) -> bool:
    """Is ``command``, as ``ps`` renders it, a pytest CONTROLLER?

    Two shapes count: an interpreter invoked with ``-m pytest``, and a ``pytest``
    executable. Both are matched on the EXECUTABLE position, after skipping a
    leading ``env`` and its arguments, because the string  ``pytest`` appears as
    an ARGUMENT in every shell wrapper that launches a suite here
    (``bash -c "cd X && ... python -m pytest ... | tail"``). Matching the string
    anywhere would make those wrappers controllers, and the real controller a
    "nested" run of its own wrapper - which would hide every suite on the box.
    """
    tokens = command.split()
    index = 0
    if tokens and tokens[0].rsplit("/", 1)[-1] == "env":
        index = 1
        while index < len(tokens):
            token = tokens[index]
            if "=" in token and not token.startswith("-"):
                index += 1  # NAME=value
            elif token in _ENV_VALUE_FLAGS:
                index += 2  # the flag and the argument it consumes
            elif token.startswith("-"):
                index += 1  # a valueless flag such as -i
            else:
                break
    if index >= len(tokens):
        return False
    executable = tokens[index].rsplit("/", 1)[-1]
    rest = tokens[index + 1 :]
    if _PYTHON_EXECUTABLE.fullmatch(executable):
        return any(
            token == "-m" and rest[position + 1] == "pytest"
            for position, token in enumerate(rest[:-1])
        )
    return executable == "pytest"


def _asks_for_serial_run(command: str) -> bool:
    """Does this controller's own command line ask for a serial (``-n0``) run?

    Only the explicitly-serialised form is recognised. A run that says ``auto``
    or ``N >= 2`` is a fleet member whether or not it has spawned its workers
    yet, and that matters because the hook runs 1-3 s into the process: without
    this arm a burst of suites launched together would each REPORT a fleet of
    one, which is exactly the reading a person cannot correct by hand later.
    A ``-n0`` peer is excluded on the other side because it occupies one process
    rather than a share of the machine, and the measured fleet is full of them
    (a QA session running three directories at ``-n0`` is one of the loads that
    prompted this work).
    """
    match = _NUMPROCESSES.search(command)
    return match is not None and match.group(1) == "0"


def _count_live_sibling_suites() -> int | None:
    """How many OTHER pytest suites are live on this machine, ``None`` if unknown.

    One read-only ``ps``, one pass over its output, no lock, no file, no shared
    state: a probe that cannot block and cannot wedge another session.

    COST, because it runs before any test in every suite: one ``ps -A -w -w``
    over a full process table, measured 64-430 ms here (median 90 ms across 15
    runs, 973 processes on the box at load ~140), 0.42-1.36 s in review round 1's
    heavier stretch, and 1.570 s at load 84 in round 2 - higher than that stretch,
    on a lighter fleet. So the range to plan with is **0.1-1.6 s** on a loaded
    machine, a few hundred ms in the typical case, NOT the sub-100 ms an idle host
    suggests - and it is why the answer is cached per process rather than
    recomputed, and why the probe failure path degrades to ``unknown`` instead of
    retrying.

    A process counts when ALL of these hold:

    1. Its command line is a pytest controller (see `_is_pytest_controller`).
    2. It is not this process.
    3. No ancestor of it is also a controller. This is what excludes the nested
       ``pytest`` runs the suite itself spawns (they are descendants of our own
       controller, through its workers), and it does so as a PROPERTY rather
       than as a guess about age - the suggested shape for this probe was "ignore
       controllers younger than ~15 s", which would also discard the genuine peer
       started 5 s ago, and it would discard it for the whole run because the
       answer is cached. A nested run that double-forks and loses its ancestry is
       counted, which over-reports the fleet rather than flattering it.
    4. It either has an xdist worker child already, or its command line does not
       ask for a serial run. The second half is the burst case explained in
       `_asks_for_serial_run`.

    Any failure - no ``ps``, unparsable output, a timeout, an exception anywhere
    - returns ``None``, and the report then says ``siblings unknown``. It is
    never rounded to zero: a fleet the probe could not count is the last thing
    that should look like an empty machine.
    """
    try:
        dump = subprocess.run(
            # `-w -w` for unlimited width: macOS truncates `command` to the
            # window width otherwise, and a worker's bootstrap is ~88 characters
            # in, so a truncated line would look like a controller with no
            # workers. `pid=,ppid=,command=` suppresses the header, and the form
            # is accepted by both BSD and procps `ps`.
            ["ps", "-A", "-w", "-w", "-o", "pid=,ppid=,command="],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except Exception:
        return None

    if not dump.strip():
        # `ps -A` always lists this process at least, so an empty table is a
        # broken probe rather than an empty machine. Reporting 0 here would be a
        # lie in exactly the direction that wastes a session's time.
        return None

    try:
        parents: dict[int, int] = {}
        commands: dict[int, str] = {}
        for line in dump.splitlines():
            pid_text, ppid_text, command = line.split(None, 2)
            parents[int(pid_text)] = int(ppid_text)
            commands[int(pid_text)] = command
        me = os.getpid()
        controllers = {pid for pid, command in commands.items() if _is_pytest_controller(command)}
        children: dict[int, list[int]] = {}
        for pid, ppid in parents.items():
            children.setdefault(ppid, []).append(pid)

        def _is_nested(pid: int) -> bool:
            seen = {pid}
            parent = parents.get(pid)
            while parent is not None and parent not in seen and parent > 1:
                seen.add(parent)
                if parent in controllers:
                    return True
                parent = parents.get(parent)
            return False

        def _has_worker_child(pid: int) -> bool:
            return any(
                _XDIST_WORKER.search(commands.get(child, "")) for child in children.get(pid, ())
            )

        return sum(
            1
            for pid in controllers
            if pid != me
            and not _is_nested(pid)
            and (_has_worker_child(pid) or not _asks_for_serial_run(commands[pid]))
        )
    except Exception:
        return None


def _live_sibling_suites() -> int | None:
    """Sibling suites for this process, probed once and cached."""
    global _SIBLING_SUITES, _SIBLING_PROBED
    if not _SIBLING_PROBED:
        _SIBLING_SUITES = _count_live_sibling_suites()
        _SIBLING_PROBED = True
    return _SIBLING_SUITES


def _report_worker_cap(
    *,
    workers: int,
    bound: str,
    cpu_arm: int,
    memory_arm: int | None,
    available_mb: int | None,
    reserve_mb: int | None,
    sibling_count: int | None,
    on_ci: bool,
) -> None:
    """Print ONE stderr line saying how this run's worker count was decided.

    WHY: the number is a product of four inputs the process never shows anyone,
    and the failure mode of that opacity is expensive in a way this repo has
    already paid for - AGENTS.md records a session bisecting a
    parallelism-sensitive failure without knowing what parallelism the run
    actually had, and a cap of 3 on a 14-core machine looks like a bug to the
    reader who has to guess which term produced it. This line also records the
    fleet size, which is the one number that has to be gathered by hand
    otherwise (a live `ps` audit is how the fleet evidence behind this change was
    built).

    One line, on stderr so it cannot be confused with test output (``-q`` parses
    stdout), and never more than one. Suppressed by ``PYTEST_QUIET_WORKER_CAP``.
    Wrapped so that a broken stream cannot decide a worker count: the caller has
    already computed `workers`, and this function is only allowed to describe it.
    """
    memory = "unmeasurable" if memory_arm is None else str(memory_arm)
    available = "unknown" if available_mb is None else f"{available_mb:,} MB"
    reserve = "not applied" if reserve_mb is None else f"{reserve_mb:,} MB"
    siblings = "unknown" if sibling_count is None else str(sibling_count)
    ci = ", CI" if on_ci else ""
    _emit_worker_cap_line(
        f"pytest worker cap: {workers} "
        f"(bound by {bound}, cpu arm {cpu_arm}, memory arm {memory}, "
        f"available {available}, reserve {reserve}, siblings {siblings}{ci})"
    )


def _report_worker_override(workers: int) -> None:
    """Report a cap chosen by the operator via ``PYTEST_XDIST_AUTO_NUM_WORKERS``.

    WHY this exists separately: the override returns before the calculation, so
    it used to print NOTHING - and the run it printed nothing on is the one where
    the number is hardest to explain, because the hook did not choose it. A
    silent 12-worker run is also indistinguishable from a ``-n0``/explicit-``-n``
    run, where the silence is honest (the hook genuinely never ran and has
    nothing to say). Naming the override as the binding term is the whole line:
    the arms, the reserve and the fleet have no say in this number, so reporting
    them here would misrepresent it.
    """
    _emit_worker_cap_line(f"pytest worker cap: {workers} (bound by {_OVERRIDE_ENV}, unclamped)")


def _emit_worker_cap_line(line: str) -> None:
    """Write `line` to stderr unless silenced. A broken stream changes nothing.

    The only place either report reaches the terminal, so the quiet flag and the
    never-raise guarantee are stated once and cannot drift apart between the two
    callers. The count is already computed by the time this runs; a diagnostic
    that raised here would be caught by the hook's outer ``except`` and turn a
    good resolution into ``_FALLBACK_WORKERS``.
    """
    if _env_flag(_QUIET_ENV):
        return
    try:
        print(line, file=sys.stderr)
    except Exception:  # a diagnostic must never decide anything
        return


def _total_memory_mb() -> int | None:
    """Physical RAM in MB, or ``None`` when it cannot be measured.

    Used only to SCALE the reserve, so an unmeasurable host degrades to no
    reserve at all rather than to a guess - the pre-existing budget, which is
    the behaviour this file shipped with. ``os.sysconf`` answers this on both
    macOS and Linux without a subprocess, unlike the ``vm_stat`` probe below;
    ``psutil`` remains deliberately not a dependency.
    """
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):  # not POSIX, or name absent
        return None
    if not isinstance(pages, int) or not isinstance(page_size, int):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return (pages * page_size) // (1024 * 1024)


def _available_memory_mb() -> int | None:
    """Memory the suite can take without pushing the machine into swap, in MB.

    ``None`` when it cannot be measured; the caller then degrades to the
    CPU-only cap rather than guessing. ``psutil`` would answer this in one call
    and is intentionally NOT a dependency, so each platform is probed through
    what ships with the OS.

    The macOS arm is ``free + speculative + file-backed``, and each of those two
    design choices was made against a measured failure of the obvious
    alternative. Both alternatives are recorded because each looks correct until
    it is measured, and a future reader will otherwise re-introduce one:

    * **Not ``Pages inactive``.** Counting it as available reported 8,137 MB of
      headroom on this host at the exact moment it had 452 MB genuinely free and
      6.1 GB of 7.2 GB of swap consumed, so the arm never bound under the
      pressure it exists to detect. On macOS ``inactive`` is not Linux's
      ``MemAvailable``: much of it is dirty and compressor-backed, reclaimable
      only by paging, which is the cost being avoided. ``File-backed pages`` is
      the subset vm_stat itself identifies as clean and cheaply reclaimable
      (page cache, backed by a file, droppable without a write), so it needs no
      invented discount fraction - an earlier revision multiplied ``inactive``
      by an asserted 0.25, which was a guess dressed as a measurement.
    * **Not consumed swap as a pressure term.** Subtracting
      ``vm.swapusage``'s ``used`` looks like the natural way to notice a machine
      that is paging, but that counter is CUMULATIVE - macOS does not decrement
      it when pressure clears, since pages stay in the swap file until faulted
      back in or the machine reboots. It therefore reads "this host swapped at
      some point since boot", not "this host is swapping now". Measured: with
      the OS reporting 78% free and load down from 155 to 21, a stale 3,315 MB
      swap figure still drove the hook to 2 workers, the floor, where the CPU
      arm alone would have given 7. A term that only ever ratchets down is worse
      than no term, because it silently makes the cap independent of actual
      conditions. The page counts used here are all instantaneous and recover on
      their own.

    The compressor is deliberately NOT subtracted: pages it occupies are already
    excluded from both free and file-backed, so subtracting would double-count.
    """
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["vm_stat"], capture_output=True, text=True, timeout=5, check=True
            ).stdout
            # Page size is read from the header, never assumed: this host uses
            # 16K pages, so a hardcoded 4096 would under-report by 4x. A miss
            # returns None like every other failure in this function, rather
            # than silently pinning the cap to the floor.
            header = re.search(r"page size of (\d+) bytes", out)
            if header is None:
                return None
            page_size = int(header.group(1))

            counts = {}
            # "File-backed pages" is not present on every macOS version; treat a
            # miss as 0 rather than as a probe failure, which degrades to the
            # free-page estimate instead of discarding a usable measurement.
            for label in ("Pages free", "Pages speculative"):
                match = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", out, re.MULTILINE)
                if match is None:
                    return None
                counts[label] = int(match.group(1))
            file_backed = re.search(r"^File-backed pages:\s+(\d+)\.", out, re.MULTILINE)
            counts["File-backed pages"] = int(file_backed.group(1)) if file_backed else 0

            per_mb = page_size / (1024 * 1024)
            return max(0, int(sum(counts.values()) * per_mb))

        if sys.platform.startswith("linux"):
            # MemAvailable is the kernel's own estimate of what can be handed out
            # without swapping — strictly better than MemFree, which ignores
            # reclaimable page cache and would badly understate a warm container.
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) // 1024
            return None
    except Exception:  # a probe must never break collection
        return None

    return None


@pytest.hookimpl
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int:
    """Resolve ``-n auto`` to a worker count this machine can actually sustain.

    Returning a value here takes priority over xdist's own default provider
    (pluggy ``firstresult``), which is why the ``PYTEST_XDIST_AUTO_NUM_WORKERS``
    handling below is re-implemented rather than delegated: xdist reads that
    variable inside the hook we are displacing, so without this branch the
    documented override would silently stop working.

    Never raises. A suite that cannot start because the worker-count heuristic
    threw would be a far worse failure than a suboptimal worker count.
    """
    try:
        override = os.environ.get(_OVERRIDE_ENV)
        if override:
            try:
                # An explicit operator override is honoured UNCLAMPED. Someone who
                # types a number has a reason (a dedicated machine, or bisecting a
                # parallelism-sensitive failure at 1); second-guessing it would
                # make the escape hatch useless.
                workers = int(override)
            except ValueError:
                warnings.warn(
                    f"{_OVERRIDE_ENV} is not a number: {override!r}. Ignoring it.",
                    stacklevel=2,
                )
            else:
                # Reported, not silent: this is the one path where the count is
                # NOT this hook's decision, so a run that prints nothing is
                # indistinguishable from a `-n0`/explicit-`-n` run (where the
                # hook never ran at all) and the reader has no way to tell that a
                # 12-worker run on a 4-worker machine was typed in by hand.
                _report_worker_override(workers)
                return workers

        cpus = os.cpu_count() or 1
        # `CI` is set by GitHub Actions and essentially every other provider,
        # so it stays the signal - EXCEPT for the one liar we control. Our own
        # bash tool injects `CI=1` into every agent-run command to make CLIs
        # non-interactive, which told this hook "dedicated runner, take all 14
        # cores" on the shared laptop the share exists to protect, and only
        # there. Denying that marker keeps every real provider at full
        # parallelism; see `_AGENT_SHELL_ENV` for why this is not an allowlist.
        on_ci = _on_ci_host()

        cpu_arm = cpus if on_ci else max(1, int(cpus * _CPU_SHARE))
        cap = cpu_arm

        available_mb = _available_memory_mb()
        memory_arm: int | None = None
        reserve_mb: int | None = None
        if available_mb is not None:
            # Budget from AVAILABLE memory, so a machine already hosting three
            # sibling suites hands this run a smaller cap automatically.
            budget_mb = available_mb * _MEMORY_SHARE
            total_mb = _total_memory_mb()
            if total_mb is not None:
                # Hold a floor out of the budget entirely, so the fraction is
                # not the only thing standing between six sibling suites and
                # zero free memory. `min` rather than subtract-then-halve so a
                # solo run is not charged twice for the same memory.
                #
                # `max(0, ...)` keeps the intermediate meaningful when free
                # memory is below the reserve and the subtraction goes
                # negative. It is NOT what guarantees a usable worker count -
                # the `max(_MIN_WORKERS, ...)` clamp on the return does that,
                # and would do it from a negative budget too. Kept because a
                # negative "budget" is nonsense to read in a debugger and
                # invites a later reader to divide by it somewhere new.
                reserve_mb = min(_MEMORY_RESERVE_CAP_MB, total_mb // _MEMORY_RESERVE_FRACTION)
                budget_mb = max(0, min(budget_mb, available_mb - reserve_mb))
            memory_arm = int(budget_mb) // _MB_PER_WORKER
            cap = min(cap, memory_arm)

        # Which arm decided the number, for the report only. Reported rather than
        # logged at debug level because "3 workers on 14 cores" is unactionable
        # without it: the reader needs to know whether to look at the share, the
        # reserve, or the host's memory, and a floor or a clamp can mask all of
        # them. (This is how the 2026-09 investigation found that the memory arm
        # binds at ~5,140 MB available - 2,068 MB of budget = 3 workers - while
        # the machine sat at 0-2.5% CPU.)
        raw = cpu_arm if memory_arm is None else min(cpu_arm, memory_arm)
        if raw < _MIN_WORKERS:
            bound = "the 2-worker floor"
        elif raw > _MAX_WORKERS:
            bound = "the 8-worker cap"
        elif memory_arm is not None and memory_arm <= cpu_arm:
            bound = "memory"
        else:
            bound = "cpu"

        workers = max(_MIN_WORKERS, min(_MAX_WORKERS, cap))
        _report_worker_cap(
            workers=workers,
            bound=bound,
            cpu_arm=cpu_arm,
            memory_arm=memory_arm,
            available_mb=available_mb,
            reserve_mb=reserve_mb,
            sibling_count=_live_sibling_suites(),
            on_ci=on_ci,
        )
        return workers
    except Exception:  # see docstring: never break the run
        return _FALLBACK_WORKERS


# ---------------------------------------------------------------------------
# Thread-leak report (REPORT-ONLY)
# ---------------------------------------------------------------------------
# The CI unit shard `test (3.13, 3)` dies with
# ``OSError: [Errno 12] Cannot allocate memory`` while a thread is starting, and
# the merged instrumented dump of the dying worker says why that is plausible:
# 481 live threads, ``VmData`` 21.9 GB against ``VmRSS`` 776 MB, soft
# ``RLIMIT_STACK`` 16 MiB, and system ``Committed_AS`` 26.8 GiB against an 11.1
# GiB ``CommitLimit`` with ``overcommit_memory=0``. 481 x 16 MiB is ~7.5 GiB of
# thread-stack RESERVATION in one worker, ~30 GiB across four -- the same order
# as the measured commit. What that explanation does not say is which tests left
# the threads behind, and the suite had no way to answer: this file's only
# thread-state assertions are two tests watching their own bodies.
# ``tests/shard_memory_dump.py`` records that state AT the failure; this reports
# the tests that were growing the count before it, continuously.
#
# This section is that answer, and it is REPORT-ONLY by design rather than by
# first draft. Whether a surviving thread is a leak or a deliberate pool that a
# session-scoped fixture tears down at session end depends on the test, so
# failing cells before the leakers have names would turn one memory-hungry shard
# into hundreds of red ones. Nothing here can fail, skip or alter a test: every
# entry point swallows its own errors, and the first internal error stands the
# guard down for the rest of the process with ONE note.
#
# THE DELTA (`after - before`) IS THE POINT, not the absolute count. A shard's
# workers inherit every thread an earlier test left alive -- 400 of them in the
# scenario this exists for -- so an absolute reading blames each later test for
# its predecessor's threads and names none of the real leakers. The delta names
# the test during whose setup/teardown the count grew, which is the only cheap
# signal that attributes a thread to a test at all.
#
# TWO WINDOWS, because a thread alive at the boundary is not a thread the test
# leaked. ``RelayServer.stop()`` sets its stop flag and closes links but does not
# join its four daemon loops -- they exit on their next tick, which is AFTER the
# teardown report this guard reads. Every such test looks like a leaker at the
# boundary, so a boundary total answers "how many threads existed at that
# instant", not "what did this test leave behind". A positive boundary delta
# therefore buys a short grace (default 250 ms, ``LOCAL_OPERATOR_THREAD_LEAK_GRACE_MS``)
# and a second reading: only a still-positive POST-GRACE delta counts as a leak,
# and threads that went away during the grace are reported as wind-down instead.
# The published 481-vs-2,106 comparison from this guard's first run was an
# at-boundary (upper-bound) figure for exactly this reason.
#
# CHEAP, because this runs on 15k-test shards: ``threading.active_count()`` is
# ``len(threading._active)``, i.e. O(1). Two reads are unconditional -- at
# ``pytest_runtest_logstart`` (immediately before setup) and on the teardown
# report (immediately after teardown) -- and the third reading plus the grace are
# paid ONLY by tests whose end count exceeds their start, because a test that
# added nothing has nothing to wait for. ``threading.enumerate()`` is called only
# after that grace, only when the post-grace delta is positive, and its names are
# capped; no stack, no frames, no locals ever leave a thread. The counters are
# kept per flagged test, not per test: a clean run allocates nothing that
# survives a test.
#
# The logstart/logreport boundary is also why the lines reach the job log at all:
# pytest's capture is suspended between phases (it is active only inside setup /
# call / teardown), which is the same window the terminal reporter writes its
# progress into. Writes go to STDERR, never stdout, because ``-q`` output is
# parsed from stdout.
#
# xdist: the hooks run inside each WORKER, and the controller is deliberately
# left with no reporter -- it sees every test's logstart/logreport too (that is
# how the terminal reporter prints), but its own thread table is unrelated to a
# worker's, and a relay thread appearing there would be reported as a leak by a
# process that never ran a test. Each worker's numbers stand alone: a per-worker
# peak is the figure that matters to the worker that died of commit exhaustion,
# and nothing is summed across workers.
#
# Silence with ``LOCAL_OPERATOR_THREAD_LEAK_REPORT=0`` (any value in
# `_FALSY_ENV_VALUES`); a clean run prints nothing at all.

#: Env kill-switch. Default ON -- this is a diagnostic for CI logs, and a run
#: that has to be told to arm it is a run that will not have it when a shard dies.
_LEAK_ENV = "LOCAL_OPERATOR_THREAD_LEAK_REPORT"

#: Per-test lines ONE process may print. A fixture that leaks on every test in a
#: 15k-test shard would otherwise write 15k lines into a CI log; the counters keep
#: counting and the summary still reports the total.
_PER_TEST_LINE_CAP = 40

#: Worst tests named in the summary, and thread names sampled per leak. Names are
#: the diagnostic (an executor pool is named ``ThreadPoolExecutor-0_0``, an asyncio
#: executor ``asyncio_0``); more than a handful per leak is noise in a log.
_WORST_CAP = 10
_NAME_CAP = 5

#: How long a test's boundary delta buys before the second reading, and the
#: knob that moves it. See the two-windows note in the section header: the
#: wait is what separates a relay loop's next tick from a thread the test kept.
_GRACE_ENV = "LOCAL_OPERATOR_THREAD_LEAK_GRACE_MS"
_DEFAULT_GRACE_MS = 250
#: Clamp: a typo must not turn a 15k-test shard into an hour of sleeps.
_MAX_GRACE_MS = 10_000


class _Leak:
    """One test whose threads were still there AFTER the wind-down grace.

    A plain class rather than a dataclass on purpose: ``test_xdist_worker_budget``
    loads this module with ``spec_from_file_location`` without registering it in
    ``sys.modules``, and a dataclass resolves its ``from __future__ import
    annotations`` strings through ``sys.modules[cls.__module__]`` -- so a
    dataclass here would break every test in that file at import.
    """

    __slots__ = ("daemons", "end", "names", "nodeid", "settled", "start")

    def __init__(
        self,
        nodeid: str,
        start: int,
        end: int,
        settled: int,
        names: tuple[str, ...],
        daemons: int,
    ) -> None:
        self.nodeid = nodeid
        self.start = start
        self.end = end
        self.settled = settled
        self.names = names
        self.daemons = daemons

    @property
    def at_boundary(self) -> int:
        """Threads the test appeared to have added when its teardown report fired."""
        return self.end - self.start

    @property
    def after_grace(self) -> int:
        """Threads still there once wind-down had its grace: the leak, by definition."""
        return self.settled - self.start


def _thread_leak_sink(text: str) -> None:
    """One line of report, on stderr (see the section header for why not stdout)."""
    print(text, file=sys.stderr, flush=True)


def _thread_leak_grace_seconds() -> float:
    """How long to wait before the second reading. Never raises, never negative.

    A test that is tearing down four relay loops needs one scheduler tick, not a
    configurable wait, so the default is short and the knob exists for a slow or
    loaded machine. Unparseable values fall back to the default silently: this is
    a diagnostic, and a warning from every worker would be noise in the log it is
    trying to explain. Clamped so a typo cannot turn a 15k-test shard into an
    hour of sleeps.
    """
    raw = os.environ.get(_GRACE_ENV, "").strip()
    try:
        milliseconds = int(raw) if raw else _DEFAULT_GRACE_MS
    except ValueError:
        milliseconds = _DEFAULT_GRACE_MS
    return max(0, min(milliseconds, _MAX_GRACE_MS)) / 1000.0


def _sample_threads(delta: int) -> tuple[tuple[str, ...], int]:
    """Names of a capped sample of live threads, and how many of them are daemons.

    The tail of ``threading.enumerate()`` is an APPROXIMATION of the threads this
    test started, not a proven identity diff: an exact diff needs a full
    enumeration at the start of EVERY test, which is the per-test cost this guard
    exists not to pay. ``threading._active`` preserves insertion order and drops
    a thread when it exits, so its tail is the most recently started live
    threads -- enough to tell an executor pool from a stray ``Thread``, and never
    a claim about which thread belongs to which test.

    Taken only after the grace, and only when the post-grace delta is positive.
    """
    live = threading.enumerate()
    if delta <= 0 or not live:
        return (), 0
    sample = live[-min(delta, _NAME_CAP) :]
    return tuple(thread.name for thread in sample), sum(1 for thread in sample if thread.daemon)


class _ThreadLeakReport:
    """Per-process accumulator: the tests that held threads, and how much.

    Deliberately not thread-safe: every field is touched from the pytest thread
    that runs tests, and a lock here would be new shared state in the very
    process this guard exists to keep out of memory trouble.
    """

    def __init__(
        self,
        worker: str,
        sink: Callable[[str], None] | None = None,
        grace_seconds: float | None = None,
        wait: Callable[[float], None] | None = None,
    ) -> None:
        self.worker = worker
        self._sink = sink if sink is not None else _thread_leak_sink
        self.grace_seconds = (
            _thread_leak_grace_seconds() if grace_seconds is None else max(0.0, grace_seconds)
        )
        #: Injectable so the tests pay no real wall time; production waits.
        self._wait = wait if wait is not None else time.sleep
        #: nodeid -> count at logstart. Emptied per test, so it holds one entry
        #: per in-flight item rather than one per test in the whole shard.
        self._start: dict[str, int] = {}
        self._worst: list[_Leak] = []
        #: Tests whose threads were still there after the grace: the leak count.
        self.tests_reported = 0
        #: Sum of ``after_grace``, i.e. the number the summary may be quoted on.
        self.total_leaked = 0
        #: Tests with ANY positive boundary delta, and the sum of those deltas --
        #: the upper bound that includes traffic which wound down.
        self.boundary_tests = 0
        self.boundary_threads = 0
        #: Of those, the ones whose threads were gone by the grace.
        self.wind_down_tests = 0
        self.wind_down_threads = 0
        self.peak = 0
        self.lines_emitted = 0
        self.suppressed = 0

    def start(self, nodeid: str) -> None:
        """Record the thread count this test starts from."""
        self._start[nodeid] = threading.active_count()

    def finish(self, nodeid: str) -> None:
        """Take the after reading, give wind-down its grace, and report what stayed."""
        start = self._start.pop(nodeid, None)
        if start is None:
            # No start reading: the guard was armed mid-test, or an internal
            # error lost it. Nothing can be attributed without both ends.
            return
        end = threading.active_count()
        # The start reading is part of "peak seen": a test that inherits 481 and
        # ends at 400 is exactly the state that provokes the OSError.
        self.peak = max(self.peak, start, end)
        if end <= start:
            # Nothing was added, so there is nothing to wait for. This is what
            # keeps the grace off the cost of every clean test in the shard.
            return
        self._wait(self.grace_seconds)
        settled = threading.active_count()
        self.peak = max(self.peak, settled)
        at_boundary = end - start
        after_grace = settled - start
        self.boundary_tests += 1
        self.boundary_threads += at_boundary
        if after_grace <= 0:
            # Added threads at the boundary, none of them by the time the grace
            # expired: teardown traffic, not a leak. Counted so it is not lost,
            # and reported as one aggregate line rather than per test.
            self.wind_down_tests += 1
            self.wind_down_threads += at_boundary - max(after_grace, 0)
            return
        names, daemons = _sample_threads(after_grace)
        leak = _Leak(
            nodeid=nodeid,
            start=start,
            end=end,
            settled=settled,
            names=names,
            daemons=daemons,
        )
        self.tests_reported += 1
        self.total_leaked += after_grace
        self._remember(leak)
        self._emit_line(leak)

    def _remember(self, leak: _Leak) -> None:
        """Keep the largest ``_WORST_CAP`` post-grace deltas for the summary."""
        self._worst.append(leak)
        self._worst.sort(key=lambda kept: kept.after_grace, reverse=True)
        del self._worst[_WORST_CAP:]

    def _emit_line(self, leak: _Leak) -> None:
        if self.lines_emitted >= _PER_TEST_LINE_CAP:
            if self.suppressed == 0:
                self._sink(
                    f"[thread-leak] {self.worker}: per-test lines capped at "
                    f"{_PER_TEST_LINE_CAP}; every further leaker is counted in the summary"
                )
            self.suppressed += 1
            return
        self.lines_emitted += 1
        self._sink(
            f"[thread-leak] {self.worker}: {leak.nodeid} threads_at_start={leak.start} "
            f"threads_at_end={leak.end} at_boundary=+{leak.at_boundary} "
            f"after_grace=+{leak.after_grace} daemon={leak.daemons}/{len(leak.names)} "
            f"names={list(leak.names)}"
        )

    def summary(self) -> list[str]:
        """The lines this process owes the log; empty when nothing moved.

        Empty is what makes a clean run silent: no header, no zero counts, no
        "0 leaks" line to scroll past in a log that is already enormous. A run
        whose only traffic wound down inside the grace still says so once --
        otherwise the difference between "the guard saw nothing" and "the guard
        saw transients that resolved" would be invisible.
        """
        lines: list[str] = []
        if self.tests_reported:
            worst = ", ".join(f"+{leak.after_grace} {leak.nodeid}" for leak in self._worst)
            tail = f"; {self.suppressed} further line(s) suppressed" if self.suppressed else ""
            lines.append(
                f"[thread-leak] {self.worker}: {self.tests_reported} test(s) still held "
                f"{self.total_leaked} thread(s) after a {self._grace_ms}ms grace "
                f"(sum of after_grace); peak {self.peak} live; "
                f"worst {len(self._worst)}: {worst}{tail}"
            )
        if self.wind_down_tests:
            lines.append(
                f"[thread-leak] {self.worker}: wind-down: {self.wind_down_tests} test(s) had "
                f"{self.wind_down_threads} thread(s) gone by the grace; at_boundary total "
                f"{self.boundary_threads} thread(s) over {self.boundary_tests} test(s) "
                f"(an upper bound that includes this wind-down, not a leak count)"
            )
        return lines

    @property
    def _grace_ms(self) -> int:
        return int(round(self.grace_seconds * 1000))


#: This process's reporter, or None where no tests run (see
#: `_install_thread_leak_report`).
_THREAD_LEAK: _ThreadLeakReport | None = None

#: Set after the first internal error. The guard stops paying for a broken probe
#: and the note is emitted exactly once -- "at most once", per its contract.
_THREAD_LEAK_FAILED = False


def _thread_leak_enabled() -> bool:
    """ON unless explicitly switched off (the inverse of `_env_flag`'s opt-in).

    Deliberately not ``_env_flag``: that helper reads an EMPTY value as off, which
    is right for its own opt-in knobs and wrong for a kill-switch whose default
    has to be on.
    """
    return os.environ.get(_LEAK_ENV, "").strip().lower() not in _FALSY_ENV_VALUES


def _thread_leak_stand_down() -> None:
    """Note an internal error once, then keep the guard out of the run's way."""
    global _THREAD_LEAK_FAILED
    if _THREAD_LEAK_FAILED:
        return
    _THREAD_LEAK_FAILED = True
    try:
        _thread_leak_sink(
            "[thread-leak] guard stood down after an internal error "
            "(report-only: no test was affected)"
        )
    except Exception:  # a broken stderr must not become a broken run
        pass


def _install_thread_leak_report(config: pytest.Config) -> None:
    """Create this process's reporter -- only where tests actually run.

    An xdist worker is identified by ``workerinput``, xdist's own marker. The
    controller receives every test's logstart/logreport too, so it must not arm:
    its thread table belongs to the controller, and a relay thread appearing
    mid-run would be reported as a leak by a process that ran no test. Without
    ``workerinput`` this process runs the tests itself only when it has no
    workers at all (``-n0``, or no xdist installed).
    """
    global _THREAD_LEAK
    if not _thread_leak_enabled():
        return
    worker_input = getattr(config, "workerinput", None)
    if isinstance(worker_input, dict):
        _THREAD_LEAK = _ThreadLeakReport(str(worker_input.get("workerid") or "worker"))
        return
    if getattr(getattr(config, "option", None), "numprocesses", 0) not in (None, 0, "0"):
        return
    _THREAD_LEAK = _ThreadLeakReport("main")


def _thread_leak_start(nodeid: str) -> None:
    """Take the before reading at the start of setup. Never raises."""
    report = _THREAD_LEAK
    if _THREAD_LEAK_FAILED or report is None:
        return
    try:
        report.start(nodeid)
    except Exception:
        _thread_leak_stand_down()


def _thread_leak_finish(nodeid: str) -> None:
    """Take the after reading at the end of teardown and report a delta. Never raises."""
    report = _THREAD_LEAK
    if _THREAD_LEAK_FAILED or report is None:
        return
    try:
        report.finish(nodeid)
    except Exception:
        _thread_leak_stand_down()


def pytest_unconfigure(config: pytest.Config) -> None:
    """Emit this process's summary lines, and nothing when it saw no traffic.

    ``pytest_unconfigure`` rather than ``pytest_sessionfinish``: that hook is
    already this file's real-store post-mortem, which can return early or raise
    ``pytest.exit``, and the summary must not depend on either. Unconfigure also
    runs in an xdist WORKER, which is the process holding the numbers.
    """
    _fd_growth_summary()
    report = _THREAD_LEAK
    if report is None or _THREAD_LEAK_FAILED:
        return
    try:
        summary = report.summary()
    except Exception:
        _thread_leak_stand_down()
        return
    for line in summary:
        try:
            _thread_leak_sink(line)
        except Exception:
            _thread_leak_stand_down()
            return


# --------------------------------------------------------------------------
# REPORT-ONLY descriptor-growth reporter ("[fd-leak]").
#
# Why: ``select.select`` raises ``ValueError: filedescriptor out of range`` for
# any fd >= 1024, and an xdist worker reaches that height only because earlier
# tests leave descriptors open (PR #4472, CI run 45338434283, job 138256298160:
# seven ``test_linux_prepared_writer.py`` failures on gw0). The readiness checks
# no longer care (``tests/fd_readiness.py``), but the leak itself still costs
# RLIMIT_NOFILE headroom, so this names it: per-test growth of the process's
# open-descriptor count, summed per test file, with the worst offenders printed
# once per process at unconfigure.
#
# Constraints, mirroring the thread-leak reporter above:
# * ADVISORY: it never fails, skips or slows a test; any internal error stands
#   it down silently for the rest of the process.
# * Deltas, never absolutes: a test that inherits 1,000 fds and opens none is
#   not blamed for its predecessors.
# * Cheap: two directory listings per test (``/proc/self/fd`` on Linux,
#   ``/dev/fd`` on macOS); no per-fd identification, which would cost a
#   readlink per descriptor per test. The listing's own descriptor is counted in
#   both readings, so it cancels out of the delta.
# * A delta is an upper bound on a leak: a test whose descriptors close later
#   (a gc-collected socket, a pool that winds down) shows here too, and the
#   next test then shows the matching negative delta. Read the per-file totals
#   as "where to look first", not as a verdict.
# Off switch: LOCAL_OPERATOR_FD_LEAK_REPORT=0.
# --------------------------------------------------------------------------

_FD_LEAK_ENV = "LOCAL_OPERATOR_FD_LEAK_REPORT"
#: Worst tests and worst files printed in the one summary block per process.
_FD_WORST_CAP = 15


def _fd_directory() -> str | None:
    """Where this platform lists the process's open descriptors, if anywhere."""
    for candidate in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(candidate):
            return candidate
    return None


class _FdGrowthReport:
    """Per-process accumulator of per-test descriptor growth.

    Not thread-safe on purpose: every call comes from the thread running tests.
    """

    def __init__(
        self,
        worker: str,
        count: Callable[[], int],
        sink: Callable[[str], None] | None = None,
        worst_cap: int = _FD_WORST_CAP,
    ) -> None:
        self.worker = worker
        self._count = count
        self._sink = sink if sink is not None else _thread_leak_sink
        self._worst_cap = worst_cap
        self._start: dict[str, int] = {}
        #: nodeid -> positive delta, pruned to the worst ``worst_cap`` as it grows.
        self._worst: dict[str, int] = {}
        #: test file -> net delta summed over its tests (negatives included, so a
        #: file whose fds close in a later test of the same file nets out).
        self.per_file: dict[str, int] = {}
        self.first: int | None = None
        self.last: int | None = None
        self.peak = 0
        self.tests = 0
        self.growing_tests = 0

    def start(self, nodeid: str) -> None:
        current = self._count()
        if self.first is None:
            self.first = current
        self._start[nodeid] = current

    def finish(self, nodeid: str) -> None:
        before = self._start.pop(nodeid, None)
        if before is None:
            return
        after = self._count()
        self.tests += 1
        self.last = after
        self.peak = max(self.peak, before, after)
        delta = after - before
        test_file = nodeid.split("::", 1)[0]
        self.per_file[test_file] = self.per_file.get(test_file, 0) + delta
        if delta <= 0:
            return
        self.growing_tests += 1
        self._worst[nodeid] = delta
        if len(self._worst) > self._worst_cap * 4:
            # Bounded memory on a 15k-test shard: keep the leaders only.
            keep = sorted(self._worst.items(), key=lambda item: -item[1])[: self._worst_cap]
            self._worst = dict(keep)

    def summary(self) -> list[str]:
        # Silent when nothing grew: a clean local run should not gain a log line.
        if not self.tests or not self.growing_tests:
            return []
        prefix = f"[fd-leak] {self.worker}:"
        lines = [
            f"{prefix} {self.tests} test(s); open fds first={self.first} last={self.last} "
            f"peak={self.peak} net={(self.last or 0) - (self.first or 0):+d}; "
            f"{self.growing_tests} test(s) ended with more fds than they started with "
            "(advisory: select.select fails at fd >= 1024)"
        ]
        worst_files = sorted(
            ((path, delta) for path, delta in self.per_file.items() if delta > 0),
            key=lambda item: -item[1],
        )[: self._worst_cap]
        for path, delta in worst_files:
            lines.append(f"{prefix} file {path} net={delta:+d}")
        worst_tests = sorted(self._worst.items(), key=lambda item: -item[1])[: self._worst_cap]
        for nodeid, delta in worst_tests:
            lines.append(f"{prefix} test {nodeid} +{delta}")
        return lines


_FD_GROWTH: _FdGrowthReport | None = None


def _count_open_fds() -> int:
    directory = _fd_directory()
    if directory is None:
        raise OSError("no fd directory on this platform")
    return len(os.listdir(directory))


def _install_fd_growth_report(config: pytest.Config) -> None:
    """Arm only where tests run, by the same rule as the thread-leak reporter."""
    global _FD_GROWTH
    try:
        if os.environ.get(_FD_LEAK_ENV, "").strip().lower() in _FALSY_ENV_VALUES:
            return
        if _fd_directory() is None:
            return
        worker_input = getattr(config, "workerinput", None)
        if isinstance(worker_input, dict):
            worker = str(worker_input.get("workerid") or "worker")
        elif getattr(getattr(config, "option", None), "numprocesses", 0) not in (
            None,
            0,
            "0",
        ):
            return
        else:
            worker = "main"
        _FD_GROWTH = _FdGrowthReport(worker, _count_open_fds)
    except Exception:
        _FD_GROWTH = None


def _fd_growth_start(nodeid: str) -> None:
    global _FD_GROWTH
    if _FD_GROWTH is None:
        return
    try:
        _FD_GROWTH.start(nodeid)
    except Exception:
        _FD_GROWTH = None  # advisory: stand down silently, never touch the test


def _fd_growth_finish(nodeid: str) -> None:
    global _FD_GROWTH
    if _FD_GROWTH is None:
        return
    try:
        _FD_GROWTH.finish(nodeid)
    except Exception:
        _FD_GROWTH = None


def _fd_growth_summary() -> None:
    report = _FD_GROWTH
    if report is None:
        return
    try:
        for line in report.summary():
            report._sink(line)
    except Exception:
        pass
