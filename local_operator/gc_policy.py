"""Process-startup garbage-collector policy for long-lived local-operator processes.

WHY THIS EXISTS (serve stalls, 2026-12-23). A 10-minute ``/health`` probe against
``lop serve`` on 0.130.24 (host load 80-115) saw 12 replies over 250 ms and
three over 1 s, worst 5.1 s. Native samples of the worst reply show the
``asyncio_0`` worker thread and the event loop's main thread inside
``_Py_HandlePending -> _PyGC_Collect -> dict_traverse / func_traverse /
visit_add_to_container``: a cyclic-GC pass holding the GIL while it walks the
whole heap.

The interpreter was CPython 3.14.3. CPython 3.14.0-3.14.4 shipped the
incremental collector: automatic collection calls ``gc_collect_increment`` and
the first increment of a cycle runs ``mark_at_start``, which is NOT incremental
(``Python/gc.c``: "TO DO -- Make this incremental") and transitively visits
every tracked object reachable from the interpreter's global roots and every
thread's stack in one GIL-held pass. On a server heap of ~1 GB that is hundreds
of milliseconds of pure traversal even before host contention stretches it to
seconds. CPython 3.14.5 reverted that collector for unrelated memory-pressure
reasons, but this host's tool installs run 3.14.3.

WHAT THIS MODULE DOES. Long-lived processes (the serve daemon, session runtimes,
the mesh relay) call :func:`freeze_startup_heap` once their boot imports and
application state exist. It first runs a full ``gc.collect()`` so unreachable
startup cycles are freed rather than pinned, then calls ``gc.freeze()``:
CPython's permanent generation excludes those objects from every later
traversal. The startup graph — imported modules, class/function objects,
pydantic models, route tables, config and registries — is process-lifetime by
construction, so freezing it loses no collection (objects alive at boot that
are genuinely long-lived are never garbage) while every later collection walks
a much smaller heap.

The pass is safe on every supported interpreter (3.12, 3.13, 3.14.0-3.14.4 and
3.14.5+): ``gc.freeze`` exists since 3.7 and is a no-op on an empty tracked
set. It is deliberately NOT called from short-lived entry points (``lop`` CLI
one-shots, ``lop exec``): the collect costs ~10-30 ms and would sit on a
command's latency for a process that exits before a second collection.

WHAT IS NOT FROZEN: anything allocated after boot (session graphs, parsed
transcript indexes, request state) stays in the ordinary generations and is
collected normally. Their cost is bounded by keeping that live graph small
(see the row-table work on the transcript index) rather than by pinning it —
freezing objects that later become unreachable cycles would leak them.
"""

from __future__ import annotations

import gc
import logging
import os
import time

logger = logging.getLogger("local_operator.gc_policy")

#: Target CPython cyclic-GC thresholds for long-lived server/runtime/relay
#: processes. Paired with :func:`freeze_startup_heap` (which moves boot-time
#: objects into the permanent generation), ``(4_000, 15, 25)`` raises Gen-0 2x,
#: Gen-1 1.5x, and Gen-2 2.5x above CPython 3.14.5+'s classic 3-generation
#: default ``(2000, 10, 10)`` (``(700, 10, 10)`` on 3.12-3.13). Reference
#: counting still frees acyclic short-lived request/JSON transients immediately
#: before cyclic GC wakes up, while keeping Gen-0 12.5x smaller and Gen-1 ~40x
#: smaller than the earlier ``(50_000, 50, 50)`` setting that batched up to
#: ~458k survivors on CPython 3.14.7 into 6-29 s stop-the-world pauses.
SERVE_GC_THRESHOLDS: tuple[int, int, int] = (4_000, 15, 25)

#: Log a diagnostic WARNING when any single cyclic-GC pause reaches this many
#: milliseconds so future heap regressions surface with ground-truth telemetry.
SLOW_GC_PAUSE_MS: float = 250.0

#: pid whose boot heap has already been frozen; a module-level guard makes the
#: call idempotent per process (a fork inherits the parent's module state, so
#: compare pids rather than a bool).
_frozen_pid: int | None = None
#: pid whose GC thresholds and pause callback have already been installed.
_tuned_pid: int | None = None
#: Thresholds observed before :func:`tune_serve_gc` first modified them (used
#: by :func:`reset_for_tests` to leave the pytest worker's GC untouched).
_original_thresholds: tuple[int, int, int] | None = None
#: Active slow-GC warning threshold in milliseconds.
_slow_pause_ms: float = SLOW_GC_PAUSE_MS
#: Stack of ``time.perf_counter_ns()`` start stamps pushed on ``"start"`` and
#: popped on ``"stop"`` by :func:`_slow_gc_callback`.
_gc_starts: list[int] = []


def _slow_gc_callback(phase: str, info: dict[str, int]) -> None:
    """Log a WARNING when any cyclic-GC pause exceeds :data:`_slow_pause_ms`."""
    try:
        if phase == "start":
            _gc_starts.append(time.perf_counter_ns())
            return
        if phase == "stop" and _gc_starts:
            elapsed_ms = (time.perf_counter_ns() - _gc_starts.pop()) / 1_000_000.0
            if elapsed_ms >= _slow_pause_ms:
                logger.warning(
                    "slow GC pause: generation=%s collected=%s uncollectable=%s elapsed=%.1fms",
                    info.get("generation"),
                    info.get("collected"),
                    info.get("uncollectable"),
                    elapsed_ms,
                )
    except Exception:  # noqa: BLE001 — a GC callback must never raise into CPython GC
        return


def tune_serve_gc(
    *,
    force: bool = False,
    slow_pause_ms: float = SLOW_GC_PAUSE_MS,
) -> bool:
    """Raise Gen-0/Gen-1/Gen-2 GC thresholds and install the slow-GC pause logger.

    Idempotent per process (compared by PID so forked children re-apply safely).
    Never lowers caller-configured higher thresholds and never re-enables a
    disabled collector (``threshold0 == 0``). Never raises.
    """
    global _tuned_pid, _original_thresholds, _slow_pause_ms
    pid = os.getpid()
    if not force and _tuned_pid == pid:
        return False
    try:
        current = gc.get_threshold()
        if current[0] > 0:
            if _original_thresholds is None:
                _original_thresholds = current
            target = (
                max(current[0], SERVE_GC_THRESHOLDS[0]),
                max(current[1], SERVE_GC_THRESHOLDS[1]),
                max(current[2], SERVE_GC_THRESHOLDS[2]),
            )
            if target != current:
                gc.set_threshold(*target)
        _slow_pause_ms = float(slow_pause_ms)
        if _slow_gc_callback not in gc.callbacks:
            gc.callbacks.append(_slow_gc_callback)
        _tuned_pid = pid
        logger.debug(
            "serve GC tuned: thresholds=%s slow_pause_ms=%.1f",
            gc.get_threshold(),
            _slow_pause_ms,
        )
        return True
    except Exception:  # noqa: BLE001 — tuning must never fail process startup
        logger.warning("serve GC tuning failed", exc_info=True)
        return False


def freeze_startup_heap(*, force: bool = False) -> bool:
    """Move the objects currently alive to the permanent generation and tune GC.

    Runs one full collection first, then ``gc.freeze()``, then installs
    :func:`tune_serve_gc` (raised Gen-0/Gen-1/Gen-2 thresholds and slow-GC pause
    warnings) so long-lived server, runtime, and relay processes let refcounting
    reclaim short-lived transients and avoid frequent full-heap sweeps. Returns
    ``True`` when the freeze actually ran, ``False`` when it had already run in
    this process (or was skipped). Never raises: a collector failure must not
    fail a process boot; the failure is logged at warning level and the process
    continues with the default collector.

    Args:
        force: run even if this process already froze its startup heap. Tests
            use it; production call sites leave it false.
    """
    global _frozen_pid
    pid = os.getpid()
    if not force and _frozen_pid == pid:
        return False
    try:
        # Collect BEFORE freezing: anything already dead but sitting in an
        # unreachable cycle must not become permanent (and therefore leaked).
        gc.collect()
        gc.freeze()
        _frozen_pid = pid
        tune_serve_gc(force=force)
        logger.debug(
            "startup heap frozen: %d objects in permanent generation",
            gc.get_freeze_count(),
        )
        return True
    except Exception:  # noqa: BLE001 — a diagnostic must never fail startup
        logger.warning("startup heap could not be frozen", exc_info=True)
        return False


def reset_for_tests() -> None:
    """Forget per-process guards, remove the GC callback, and restore thresholds."""
    global _frozen_pid, _tuned_pid, _original_thresholds, _slow_pause_ms
    _frozen_pid = None
    _tuned_pid = None
    _slow_pause_ms = SLOW_GC_PAUSE_MS
    _gc_starts.clear()
    gc.callbacks[:] = [cb for cb in gc.callbacks if cb is not _slow_gc_callback]
    if _original_thresholds is not None:
        gc.set_threshold(*_original_thresholds)
        _original_thresholds = None
