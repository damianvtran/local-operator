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
import queue
import threading
import time
from collections import Counter
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
from typing import Any

logger = logging.getLogger("local_operator.gc_policy")

#: Target CPython cyclic-GC thresholds for long-lived server/relay processes
#: (``lop serve``, ``mobile.service``). Paired with :func:`freeze_startup_heap`
#: (which moves boot-time objects into the permanent generation),
#: ``(4_000, 15, 75)`` keeps Gen-0/Gen-1 small so young pauses stay ``< 20 ms``
#: while raising Gen-2 3x above the previous ``(4_000, 15, 25)`` floor to
#: cut ``collected=0..50`` stop-the-world full-heap sweeps on CPython 3.14.7.
#: Reference counting still frees acyclic short-lived request/JSON transients
#: immediately before cyclic GC wakes up.
SERVE_GC_THRESHOLDS: tuple[int, int, int] = (4_000, 15, 75)

#: Target CPython cyclic-GC thresholds for long-lived session runtimes and
#: ``--workstream`` exec workers. Keeps young generations tight while raising
#: Gen-2 6x above the previous ``25`` (8x fewer full-heap sweeps alongside
#: Gen-1 ``20``) so multi-hour agent sessions do not stall for 572-2,834 ms
#: every 8-14 s collecting 0-50 objects.
RUNTIME_GC_THRESHOLDS: tuple[int, int, int] = (4_000, 20, 150)

#: Log a diagnostic WARNING when any single cyclic-GC pause reaches this many
#: milliseconds so future heap regressions surface with ground-truth telemetry.
SLOW_GC_PAUSE_MS: float = 250.0

#: A pause at or above this many milliseconds ALSO spawns a one-off heap
#: histogram on a daemon thread (``Counter(type(o).__name__)`` over
#: ``gc.get_objects()``) and never inline in the GC stop callback, which holds
#: the GIL right after the stall: the list build is O(heap) (2-3 M objects) and
#: made the pause longer than the pause it was logging.
SLOW_GC_HISTOGRAM_MS: float = 1_000.0

#: Durable destination for slow-GC diagnostics under
#: :func:`local_operator.paths.log_dir`, ONE FILE PER PID
#: (``gc-pauses-<pid>.log``: :func:`gc_log_path`). Serve/mobile/relay/runtime
#: processes log to a stderr pipe or launchd stdout whose reader can be lost,
#: so a pause warning reached no file at all. One file per writer means serve,
#: the relay and every workstream worker can each own a bounded
#: ``RotatingFileHandler`` without the multi-writer rotation hazard
#: ``paths.runtime_log_path`` documents.
GC_LOG_PREFIX: str = "gc-pauses"
_GC_LOG_MAX_BYTES: int = 1_048_576
_GC_LOG_BACKUPS: int = 1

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
#: Active heap-histogram threshold in milliseconds (see
#: :data:`SLOW_GC_HISTOGRAM_MS`).
_histogram_ms: float = SLOW_GC_HISTOGRAM_MS
#: Stack of ``time.perf_counter_ns()`` start stamps pushed on ``"start"`` and
#: popped on ``"stop"`` by :func:`_slow_gc_callback`.
_gc_starts: list[int] = []
#: The in-flight heap-histogram daemon thread, if any (single-flight: a second
#: >= 1 s pause while a snapshot is still walking only logs its pause line).
_histogram_thread: threading.Thread | None = None
#: The producer-side queue handler attached to this module's logger by
#: :func:`tune_serve_gc` (the callback only enqueues; see :func:`_attach_file_handler`).
_file_handler: logging.Handler | None = None
#: The daemon-thread listener that owns the rotating file sink, and the sink itself.
_file_listener: QueueListener | None = None
_file_sink: logging.Handler | None = None


def gc_log_path(pid: int | None = None) -> Path:
    """This process's slow-GC log file under :func:`local_operator.paths.log_dir`."""
    from local_operator.paths import log_dir

    owner = os.getpid() if pid is None else pid
    return log_dir() / f"{GC_LOG_PREFIX}-{owner}.log"


def _slow_gc_callback(phase: str, info: dict[str, int]) -> None:
    """Log a WARNING when any cyclic-GC pause exceeds :data:`_slow_pause_ms`.

    THE STOP CALLBACK RUNS WITH THE GIL HELD immediately after the pause, so
    it only uses cheap O(1) counters: the generation, the collected counts,
    ``gc.get_count()`` (three ints), pid, thread id and the freeze count.
    ``gc.get_objects()`` is NEVER called here (it built a 2-3 M-element list
    right after a multi-second pause and stretched the stall); the heap
    histogram is a one-off daemon thread (:func:`_spawn_heap_histogram`) for a
    pause at or above :data:`_histogram_ms` only.
    """
    try:
        if phase == "start":
            _gc_starts.append(time.perf_counter_ns())
            return
        if phase == "stop" and _gc_starts:
            elapsed_ms = (time.perf_counter_ns() - _gc_starts.pop()) / 1_000_000.0
            if elapsed_ms >= _slow_pause_ms:
                counts = gc.get_count()
                tid = threading.get_ident()
                generation = info.get("generation")
                logger.warning(
                    "slow GC pause: generation=%s collected=%s uncollectable=%s "
                    "elapsed=%.1fms pid=%d tid=%d counts=%d/%d/%d frozen=%d",
                    generation,
                    info.get("collected"),
                    info.get("uncollectable"),
                    elapsed_ms,
                    os.getpid(),
                    tid,
                    counts[0],
                    counts[1],
                    counts[2],
                    gc.get_freeze_count(),
                )
                if elapsed_ms >= _histogram_ms:
                    _spawn_heap_histogram(elapsed_ms, generation, tid)
    except Exception:  # noqa: BLE001 — a GC callback must never raise into CPython GC
        return


def _spawn_heap_histogram(elapsed_ms: float, generation: object, tid: int) -> None:
    """Start ONE daemon thread that logs the tracked-object histogram.

    Called from the GC stop callback only for a pause >= :data:`_histogram_ms`;
    the O(heap) walk (``gc.get_objects()`` + ``Counter(type(o).__name__)``)
    runs on the thread, never inline in the callback's GIL-held frame. A second
    pause while a snapshot is still walking only logs its own pause line.
    """
    global _histogram_thread
    running = _histogram_thread
    if running is not None and running.is_alive():
        return
    thread = threading.Thread(
        target=_log_heap_histogram,
        args=(elapsed_ms, generation, tid),
        name="gc-heap-histogram",
        daemon=True,
    )
    _histogram_thread = thread
    thread.start()


def _log_heap_histogram(elapsed_ms: float, generation: object, tid: int) -> None:
    """Log the tracked-object type histogram for a >= 1 s GC pause (off-callback)."""
    try:
        histogram = Counter(type(obj).__name__ for obj in gc.get_objects())
        tracked = sum(histogram.values())
        top = " ".join(f"{name}={count}" for name, count in histogram.most_common(12))
        logger.warning(
            "slow GC heap histogram: generation=%s elapsed=%.1fms pid=%d tid=%d "
            "tracked=%d frozen=%d top=%s",
            generation,
            elapsed_ms,
            os.getpid(),
            tid,
            tracked,
            gc.get_freeze_count(),
            top,
        )
    except Exception:  # noqa: BLE001 — a diagnostic must never raise
        return


def _attach_file_handler() -> None:
    """Attach the off-callback durable log sink to this module's logger (once).

    Serve/mobile/relay/runtime processes log to a stderr pipe
    (``ServeLogHandler``) or launchd stdout whose reader can be lost, so a
    ``slow GC pause`` warning reached no file at all. The producer side is a
    ``QueueHandler``: the GC stop callback (GIL held, right after the stall)
    only formats the message and puts the record on a queue. A
    ``QueueListener`` daemon thread owns the bounded ``RotatingFileHandler``
    (file open, write, flush and rollover all stay off the callback) on this
    process's OWN file (:func:`gc_log_path`, so concurrent processes never
    rotate each other's file) and ``delay=True`` means no file exists until the
    first warning is recorded. Attached to ``local_operator.gc_policy`` only
    (independent of whatever handlers the host installs on root). Never raises:
    an unwritable log dir degrades to stderr-only exactly as before.
    """
    global _file_handler, _file_listener, _file_sink
    if _file_handler is not None:
        return
    try:
        log_path = gc_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        sink = RotatingFileHandler(
            log_path,
            maxBytes=_GC_LOG_MAX_BYTES,
            backupCount=_GC_LOG_BACKUPS,
            encoding="utf-8",
            delay=True,
        )
        sink.setLevel(logging.WARNING)
        sink.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        records: queue.SimpleQueue[Any] = queue.SimpleQueue()
        producer = QueueHandler(records)
        producer.setLevel(logging.WARNING)
        listener = QueueListener(records, sink, respect_handler_level=True)
        listener.start()
        logger.addHandler(producer)
        _file_sink = sink
        _file_listener = listener
        _file_handler = producer
    except Exception:  # noqa: BLE001 — a diagnostic sink must never fail startup
        logger.debug("gc_policy log file unavailable", exc_info=True)


def tune_serve_gc(
    *,
    force: bool = False,
    slow_pause_ms: float = SLOW_GC_PAUSE_MS,
    histogram_ms: float = SLOW_GC_HISTOGRAM_MS,
    thresholds: tuple[int, int, int] | None = None,
) -> bool:
    """Raise Gen-0/Gen-1/Gen-2 GC thresholds and install the slow-GC pause logger.

    Idempotent per process (compared by PID so forked children re-apply safely).
    Never lowers caller-configured higher thresholds and never re-enables a
    disabled collector (``threshold0 == 0``). Never raises.

    Args:
        force: re-apply even if this PID already tuned GC.
        slow_pause_ms: warning floor for :func:`_slow_gc_callback`.
        histogram_ms: pause floor for the off-callback heap histogram.
        thresholds: optional ``(gen0, gen1, gen2)`` floor; defaults to
            :data:`SERVE_GC_THRESHOLDS`. Session runtimes pass
            :data:`RUNTIME_GC_THRESHOLDS`.
    """
    global _tuned_pid, _original_thresholds, _slow_pause_ms, _histogram_ms
    pid = os.getpid()
    if not force and _tuned_pid == pid:
        return False
    try:
        desired = SERVE_GC_THRESHOLDS if thresholds is None else thresholds
        current = gc.get_threshold()
        if current[0] > 0:
            if _original_thresholds is None:
                _original_thresholds = current
            target = (
                max(current[0], desired[0]),
                max(current[1], desired[1]),
                max(current[2], desired[2]),
            )
            if target != current:
                gc.set_threshold(*target)
        _slow_pause_ms = float(slow_pause_ms)
        _histogram_ms = float(histogram_ms)
        if _slow_gc_callback not in gc.callbacks:
            gc.callbacks.append(_slow_gc_callback)
        _attach_file_handler()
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


def freeze_startup_heap(
    *,
    force: bool = False,
    thresholds: tuple[int, int, int] | None = None,
) -> bool:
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
        thresholds: optional ``(gen0, gen1, gen2)`` floor forwarded to
            :func:`tune_serve_gc`; defaults to :data:`SERVE_GC_THRESHOLDS`.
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
        tune_serve_gc(force=force, thresholds=thresholds)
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
    global _frozen_pid, _tuned_pid, _original_thresholds, _slow_pause_ms, _histogram_ms
    global _histogram_thread, _file_handler, _file_listener, _file_sink
    _frozen_pid = None
    _tuned_pid = None
    _slow_pause_ms = SLOW_GC_PAUSE_MS
    _histogram_ms = SLOW_GC_HISTOGRAM_MS
    _histogram_thread = None
    _gc_starts.clear()
    if _file_handler is not None:
        logger.removeHandler(_file_handler)
        _file_handler = None
    if _file_listener is not None:
        try:
            # Drains queued records up to the sentinel and joins the thread.
            _file_listener.stop()
        except Exception:  # noqa: BLE001 — teardown must never raise
            pass
        _file_listener = None
    if _file_sink is not None:
        try:
            _file_sink.close()
        except Exception:  # noqa: BLE001 — teardown must never raise
            pass
        _file_sink = None
    gc.callbacks[:] = [cb for cb in gc.callbacks if cb is not _slow_gc_callback]
    if _original_thresholds is not None:
        gc.set_threshold(*_original_thresholds)
        _original_thresholds = None
