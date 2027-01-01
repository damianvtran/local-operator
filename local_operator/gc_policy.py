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

#: Environment variable that opts into the post-GC ``gc.get_objects()`` heap
#: histogram worker. Off by default: ``gc.get_objects()`` materializes every
#: tracked object (~1.1-1.2 M objects on a live ``lop serve`` heap) into one
#: Python ``list`` in C without releasing the GIL, causing an extra 155-714 ms
#: uninterruptible GIL aftershock right after a slow Gen-2 pause as backlogged
#: requests arrive. Export ``LOCAL_OPERATOR_GC_HISTOGRAM=1`` (any value outside
#: empty / ``0`` / ``false`` / ``no`` / ``off``) when actively diagnosing heap
#: growth; the zero-cost ``slow GC pause:`` warning always stays on.
GC_HISTOGRAM_ENV: str = "LOCAL_OPERATOR_GC_HISTOGRAM"
_HISTOGRAM_FALSY: frozenset[str] = frozenset({"", "0", "false", "no", "off"})

#: A pause at or above this many milliseconds ALSO requests a heap histogram
#: from the persistent histogram worker thread when
#: :data:`GC_HISTOGRAM_ENV` opts in (``Counter(map(type, ...))`` over
#: ``gc.get_objects()``) and never inline in the GC stop callback.
SLOW_GC_HISTOGRAM_MS: float = 1_000.0

#: Minimum seconds between heap-histogram walks per process. The walk is
#: O(tracked) memory traffic no matter where it runs, so repeated >= 1 s
#: pauses amortise into one snapshot per window instead of one per pause.
SLOW_GC_HISTOGRAM_COOLDOWN_S: float = 300.0

#: Ceiling on objects counted by one histogram walk. A larger heap is counted
#: with a uniform stride (``objects[::stride]``) so a 1.5-2 M-object heap costs
#: ~50 ms instead of ~200 ms; ``tracked`` stays exact and ``sampled`` reports
#: the counted subset.
SLOW_GC_HISTOGRAM_SAMPLE_MAX: int = 200_000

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
#: Poll cadence (seconds) of the serve's idle-GC scheduler loop. 50 ms keeps a
#: tick cheap (three ints read) while bounding how far Gen-0 can overshoot its
#: threshold between polls.
SERVE_IDLE_GC_POLL_S: float = 0.05
#: Lower bound on the poll interval: a non-positive ``poll_s`` would busy-spin.
_SERVE_IDLE_GC_MIN_POLL_S: float = 0.005
#: Seconds without a desktop interaction before a due Gen-2 sweep may run.
SERVE_IDLE_GC_QUIET_S: float = 20.0
#: Hard cap (seconds) a due Gen-2 sweep may be deferred by interactions, so
#: cyclic garbage in the oldest generation cannot grow without bound.
SERVE_IDLE_GC_DEFER_CAP_S: float = 600.0
#: Seconds :func:`stop_serve_idle_gc` waits for the scheduler loop to exit.
SERVE_IDLE_GC_STOP_TIMEOUT_S: float = 5.0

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
#: Active heap-histogram cooldown (seconds) and counted-object ceiling (see
#: :data:`SLOW_GC_HISTOGRAM_COOLDOWN_S` / :data:`SLOW_GC_HISTOGRAM_SAMPLE_MAX`).
_histogram_cooldown_s: float = SLOW_GC_HISTOGRAM_COOLDOWN_S
_histogram_sample_max: int = SLOW_GC_HISTOGRAM_SAMPLE_MAX
#: Whether post-GC ``gc.get_objects()`` histograms are enabled for this
#: process (off by default; opted in via :data:`GC_HISTOGRAM_ENV` or
#: ``tune_serve_gc(histogram_enabled=True)``).
_histogram_enabled: bool = False
#: Stack of ``time.perf_counter_ns()`` start stamps pushed on ``"start"`` and
#: popped on ``"stop"`` by :func:`_slow_gc_callback`.
_gc_starts: list[int] = []
#: Latest histogram request from the GC stop callback: ``(elapsed_ms,
#: generation, tid)``. The callback only stores it and wakes the worker; a
#: newer pause overwrites an unanswered older request (one slot, never a queue).
_histogram_request: tuple[float, object, int] | None = None
#: ``time.monotonic()`` when the last histogram walk started (``None``: never).
_histogram_last_walk: float | None = None
#: Wakeup/shutdown events captured by the histogram worker thread.
_histogram_wakeup: threading.Event | None = None
_histogram_shutdown: threading.Event | None = None
#: Set while the worker holds an accepted request (from before taking it to
#: after the walk returns), so :func:`wait_for_heap_histogram` cannot observe
#: an idle gap between ``_histogram_request`` clearing and the walk starting.
_histogram_active = threading.Event()
#: Persistent heap-histogram worker thread and the pid that started it (a fork
#: inherits the module state but not the thread).
_histogram_worker_thread: threading.Thread | None = None
_histogram_worker_pid: int | None = None
#: The producer-side queue handler attached to this module's logger by
#: :func:`tune_serve_gc` (the callback only enqueues; see :func:`_attach_file_handler`).
_file_handler: logging.Handler | None = None
#: The daemon-thread listener that owns the rotating file sink, and the sink itself.
_file_listener: QueueListener | None = None
_file_sink: logging.Handler | None = None


def gc_histogram_enabled() -> bool:
    """Whether :data:`GC_HISTOGRAM_ENV` opts into post-GC heap histograms.

    Read from the environment on every call (never cached at import) so tests
    and launchers that mutate ``os.environ`` after import take effect cleanly.
    """
    return os.environ.get(GC_HISTOGRAM_ENV, "").strip().lower() not in _HISTOGRAM_FALSY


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
    right after a multi-second pause and stretched the stall), and no thread is
    started here either: ``Thread.start()`` waits for the new thread's first GIL
    slice, which ``gc.get_objects()`` then holds for its whole O(heap) build
    (~28 ms measured at 1.5 M objects). Pauses at or above :data:`_histogram_ms`
    only store a request and wake the persistent histogram worker
    (:func:`_request_heap_histogram`).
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
                if _histogram_enabled and elapsed_ms >= _histogram_ms:
                    _request_heap_histogram(elapsed_ms, generation, tid)
    except Exception:  # noqa: BLE001 — a GC callback must never raise into CPython GC
        return


def _request_heap_histogram(elapsed_ms: float, generation: object, tid: int) -> None:
    """Hand a pause >= :data:`_histogram_ms` to the histogram worker.

    Runs on the GC stop callback, which holds the GIL right after the stall, so
    it only stores the request tuple and sets an ``Event`` (microseconds).
    No-op unless :data:`_histogram_enabled` is true.
    Starting a thread here measured ~28 ms at a 1.5 M-object heap: ``Thread.start()``
    waits for the new thread's first GIL slice, which ``gc.get_objects()`` then
    holds for its whole O(heap) list build.
    """
    global _histogram_request
    if not _histogram_enabled:
        return
    _histogram_request = (elapsed_ms, generation, tid)
    wakeup = _histogram_wakeup
    if wakeup is not None:
        wakeup.set()


def _take_histogram_request() -> tuple[float, object, int] | None:
    """Consume the latest pending histogram request (single slot)."""
    global _histogram_request
    request = _histogram_request
    _histogram_request = None
    return request


def wait_for_heap_histogram(timeout: float = 5.0) -> bool:
    """Block until no histogram request is pending or being walked.

    Diagnostics helper for callers about to capture process-wide log output
    (or yield a window) that must not race a deferred histogram warning. Returns
    ``True`` when idle, ``False`` on timeout.
    """
    deadline = time.monotonic() + timeout
    while True:
        if _histogram_request is None and not _histogram_active.is_set():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.01, remaining))


def _ensure_histogram_worker() -> None:
    """Start the persistent histogram worker for this PID (once).

    Called from :func:`tune_serve_gc` at process boot, never from the GC
    callback, so thread creation is paid once at startup instead of stretching
    the first slow pause.
    """
    global _histogram_worker_thread, _histogram_worker_pid
    global _histogram_wakeup, _histogram_shutdown
    global _histogram_request, _histogram_last_walk
    pid = os.getpid()
    thread = _histogram_worker_thread
    if thread is not None and _histogram_worker_pid == pid and thread.is_alive():
        return
    # A fresh worker (first tune or a forked child that inherited the module
    # state but not the thread) starts with an empty slot and no cooldown.
    _histogram_request = None
    _histogram_last_walk = None
    _histogram_active.clear()
    wakeup = threading.Event()
    shutdown = threading.Event()
    thread = threading.Thread(
        target=_histogram_worker,
        args=(wakeup, shutdown),
        name="gc-heap-histogram",
        daemon=True,
    )
    _histogram_wakeup = wakeup
    _histogram_shutdown = shutdown
    _histogram_worker_thread = thread
    _histogram_worker_pid = pid
    thread.start()


def _stop_histogram_worker() -> None:
    """Shut down and clear the persistent histogram worker, if any."""
    global _histogram_request, _histogram_last_walk
    global _histogram_wakeup, _histogram_shutdown
    global _histogram_worker_thread, _histogram_worker_pid
    shutdown = _histogram_shutdown
    wakeup = _histogram_wakeup
    worker = _histogram_worker_thread
    if shutdown is not None and wakeup is not None:
        shutdown.set()
        wakeup.set()
        if worker is not None:
            try:
                worker.join(timeout=2.0)
            except Exception:  # noqa: BLE001 — teardown must never raise
                pass
    _histogram_wakeup = None
    _histogram_shutdown = None
    _histogram_worker_thread = None
    _histogram_worker_pid = None
    _histogram_request = None
    _histogram_last_walk = None
    _histogram_active.clear()


def _histogram_worker(wakeup: threading.Event, shutdown: threading.Event) -> None:
    """Walk the heap for the latest request, one walk at a time, off-callback."""
    while True:
        wakeup.wait()
        if shutdown.is_set():
            return
        wakeup.clear()
        _histogram_active.set()
        try:
            request = _take_histogram_request()
            if request is None:
                continue
            elapsed_ms, generation, tid = request
            try:
                _log_heap_histogram(elapsed_ms, generation, tid)
            except Exception:  # noqa: BLE001 — a diagnostic must never raise
                continue
        finally:
            _histogram_active.clear()


def _log_heap_histogram(elapsed_ms: float, generation: object, tid: int) -> None:
    """Log the tracked-object type histogram for a >= 1 s GC pause (off-callback).

    Bounded three ways: it runs on the persistent worker (never inline in the
    GC callback), at most one walk per :data:`_histogram_cooldown_s` window,
    and at most :data:`_histogram_sample_max` objects are counted (uniform
    stride over ``gc.get_objects()``) through the C-level ``Counter(map(type,
    ...))`` path instead of a per-object Python generator.
    """
    global _histogram_last_walk
    try:
        now = time.monotonic()
        last = _histogram_last_walk
        if last is not None and _histogram_cooldown_s > 0 and now - last < _histogram_cooldown_s:
            logger.warning(
                "slow GC heap histogram: skipped (cooldown=%.0fs since=%.1fs) "
                "generation=%s elapsed=%.1fms pid=%d tid=%d",
                _histogram_cooldown_s,
                now - last,
                generation,
                elapsed_ms,
                os.getpid(),
                tid,
            )
            return
        _histogram_last_walk = now
        objects = gc.get_objects()
        tracked = len(objects)
        sample_max = _histogram_sample_max
        stride = 1
        if sample_max > 0 and tracked > sample_max:
            stride = (tracked + sample_max - 1) // sample_max
        sample = objects[::stride] if stride > 1 else objects
        by_type = Counter(map(type, sample))
        # Merge classes sharing a __name__ (the previous per-object
        # Counter(type(o).__name__) merged them) over the distinct-type map
        # only, which is a few thousand entries at most.
        names: Counter[str] = Counter()
        for cls, count in by_type.items():
            names[cls.__name__] += count
        top = " ".join(f"{name}={count}" for name, count in names.most_common(12))
        logger.warning(
            "slow GC heap histogram: generation=%s elapsed=%.1fms pid=%d tid=%d "
            "tracked=%d sampled=%d frozen=%d top=%s",
            generation,
            elapsed_ms,
            os.getpid(),
            tid,
            tracked,
            len(sample),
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
    histogram_cooldown_s: float = SLOW_GC_HISTOGRAM_COOLDOWN_S,
    histogram_sample_max: int = SLOW_GC_HISTOGRAM_SAMPLE_MAX,
    histogram_enabled: bool | None = None,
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
        histogram_cooldown_s: minimum seconds between histogram walks.
        histogram_sample_max: ceiling on objects counted per histogram walk.
        histogram_enabled: opt in/out of the post-GC ``gc.get_objects()`` heap
            histogram worker; ``None`` (default) follows
            :func:`gc_histogram_enabled` (``LOCAL_OPERATOR_GC_HISTOGRAM``, off
            by default).
        thresholds: optional ``(gen0, gen1, gen2)`` floor; defaults to
            :data:`SERVE_GC_THRESHOLDS`. Session runtimes pass
            :data:`RUNTIME_GC_THRESHOLDS`.
    """
    global _tuned_pid, _original_thresholds, _slow_pause_ms, _histogram_ms
    global _histogram_cooldown_s, _histogram_sample_max, _histogram_enabled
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
        _histogram_cooldown_s = float(histogram_cooldown_s)
        _histogram_sample_max = int(histogram_sample_max)
        enable_histogram = (
            gc_histogram_enabled() if histogram_enabled is None else bool(histogram_enabled)
        )
        _histogram_enabled = enable_histogram
        if _slow_gc_callback not in gc.callbacks:
            gc.callbacks.append(_slow_gc_callback)
        _attach_file_handler()
        if enable_histogram:
            _ensure_histogram_worker()
        else:
            _stop_histogram_worker()
        _tuned_pid = pid
        logger.debug(
            "serve GC tuned: thresholds=%s slow_pause_ms=%.1f histogram=%s",
            gc.get_threshold(),
            _slow_pause_ms,
            "on" if _histogram_enabled else "off",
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
    """Forget per-process guards, stop the idle scheduler, restore GC state."""
    global _frozen_pid, _tuned_pid, _original_thresholds, _slow_pause_ms, _histogram_ms
    global _histogram_cooldown_s, _histogram_sample_max, _histogram_enabled
    global _file_handler, _file_listener, _file_sink
    global _interactions_in_flight, _last_interaction_at
    stop_serve_idle_gc()
    with _interaction_lock:
        _interactions_in_flight = 0
        _last_interaction_at = None
    _frozen_pid = None
    _tuned_pid = None
    _slow_pause_ms = SLOW_GC_PAUSE_MS
    _histogram_ms = SLOW_GC_HISTOGRAM_MS
    _histogram_cooldown_s = SLOW_GC_HISTOGRAM_COOLDOWN_S
    _histogram_sample_max = SLOW_GC_HISTOGRAM_SAMPLE_MAX
    _histogram_enabled = False
    _stop_histogram_worker()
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


# ---------------------------------------------------------------------------
# Idle-gated cyclic GC for the serve daemon
# ---------------------------------------------------------------------------
# WHY: every multi-second serve event-loop stall measured on 2026-12/2027-01
# (faulthandler dumps in serve-stall-<pid>.log) landed inside a Gen-2 cyclic-GC
# pause recorded in gc-pauses-<pid>.log (9.97-22.93 s on pid 89379, 39.81 s on
# pid 95640, 87.4 s episode). CPython's automatic rule triggers Gen-2 on the
# allocation threshold OR on heap growth (long_lived_pending > long_lived_total
# / 4), so raising thresholds cannot schedule a full sweep out of a user's way.
# Under host memory pressure a Gen-2 pause is 10-1000x its isolated CPU cost and
# holds the GIL for its whole traversal, so it lands on every in-flight request.
#
# WHAT: the serve takes automatic cyclic collection out of the interpreter's
# hands (``gc.disable()`` after :func:`freeze_startup_heap`) and drives it from
# a small scheduler on the server's background executor: Gen-0/Gen-1 keep the
# same cadence CPython had (drained every poll at the live thresholds), while a
# full Gen-2 sweep runs only when the serve is quiet - no desktop interaction
# in flight and none finished within :data:`SERVE_IDLE_GC_QUIET_S` - with a
# hard :data:`SERVE_IDLE_GC_DEFER_CAP_S` backstop so the heap cannot grow
# unbounded. Every scheduled/deferred/forced sweep is logged on this module's
# logger, i.e. the existing ``gc-pauses-<pid>.log`` sink attached by
# :func:`tune_serve_gc`. Other entry points (session runtimes, relay, mobile)
# keep their existing policy untouched.

#: In-flight desktop interaction requests, and the ``time.monotonic()`` stamp
#: of the last interaction start/finish. Read only by the idle-GC scheduler,
#: updated by the interaction layer (``server.interaction_timing``).
_interaction_lock = threading.Lock()
_interactions_in_flight: int = 0
_last_interaction_at: float | None = None


class _IdleGcHandle:
    """Bookkeeping for one running serve idle-GC scheduler."""

    __slots__ = ("shutdown", "stopped", "future")

    def __init__(self) -> None:
        self.shutdown = threading.Event()
        self.stopped = threading.Event()
        self.future: Any = None


_idle_gc_lock = threading.Lock()
_idle_gc_pid: int | None = None
_idle_gc_handle: _IdleGcHandle | None = None
#: True while the installed scheduler is the reason cyclic GC is disabled, so a
#: forked child or stop can restore the collector; cleared once restored.
_idle_gc_disabled_by_us: bool = False


def note_interaction_started() -> None:
    """Tell the idle-GC gate a desktop interaction request is now in flight."""
    global _interactions_in_flight, _last_interaction_at
    with _interaction_lock:
        _interactions_in_flight += 1
        _last_interaction_at = time.monotonic()


def note_interaction_finished() -> None:
    """Tell the idle-GC gate an interaction round trip completed (quiet starts)."""
    global _interactions_in_flight, _last_interaction_at
    with _interaction_lock:
        if _interactions_in_flight > 0:
            _interactions_in_flight -= 1
        _last_interaction_at = time.monotonic()


def interaction_activity(now: float | None = None) -> tuple[int, float | None]:
    """Snapshot ``(in_flight, seconds_since_last_interaction)`` for the gate.

    ``None`` seconds means no interaction has been seen since process start (or
    since :func:`reset_for_tests`), i.e. the serve has been quiet all along.
    """
    with _interaction_lock:
        in_flight = _interactions_in_flight
        last = _last_interaction_at
    if last is None:
        return in_flight, None
    stamp = time.monotonic() if now is None else now
    return in_flight, max(0.0, stamp - last)


def _idle_text(idle_s: float | None) -> str:
    return "never" if idle_s is None else f"{idle_s:.1f}"


def _run_gen2_sweep(due_since: float, *, forced: bool) -> None:
    started = time.monotonic()
    collected = gc.collect(2)
    elapsed_ms = (time.monotonic() - started) * 1000.0
    logger.warning(
        "idle GC: gen-2 sweep completed collected=%s elapsed_ms=%.1f deferred_s=%.1f forced=%s",
        collected,
        elapsed_ms,
        started - due_since,
        "yes" if forced else "no",
    )


def _serve_idle_gc_step(
    due_since: float | None,
    deferred_logged: bool,
    quiet_s: float,
    defer_cap_s: float,
) -> tuple[float | None, bool]:
    """One scheduler tick; returns the updated ``(due_since, deferred_logged)``.

    Gen-2 is decided first (a full sweep also collects the young generations),
    then the young generations get AT MOST ONE collection per tick - the
    highest one over its threshold, like CPython's ``gc_collect_generations``
    (``Python/gc.c``), which picks the highest overdue generation and breaks -
    so a tick never traverses Gen-0 and then Gen-1 again in the same pass.
    The comparison stays CPython's ``count > threshold``.
    """
    t0, t1, t2 = gc.get_threshold()
    if t0 <= 0:
        # Threshold 0 disabled the collector at the interpreter level; never
        # resurrect what the operator turned off.
        return due_since, deferred_logged
    if gc.isenabled():
        # Automatic collection (whose Gen-2 trigger cannot be gated) got turned
        # back on somewhere; this scheduler owns collection for the serve.
        gc.disable()
    counts = gc.get_count()
    if t2 > 0 and counts[2] > t2:
        now = time.monotonic()
        if due_since is None:
            due_since = now
        deferred_s = now - due_since
        in_flight, idle_s = interaction_activity(now)
        idle = _idle_text(idle_s)
        quiet = in_flight == 0 and (idle_s is None or idle_s >= quiet_s)
        if quiet:
            logger.warning(
                "idle GC: gen-2 sweep scheduled idle_s=%s deferred_s=%.1f",
                idle,
                deferred_s,
            )
            _run_gen2_sweep(due_since, forced=False)
            return None, False
        if deferred_s >= defer_cap_s:
            logger.warning(
                "idle GC: gen-2 sweep forced at defer cap (%.0fs) in_flight=%d idle_s=%s",
                defer_cap_s,
                in_flight,
                idle,
            )
            _run_gen2_sweep(due_since, forced=True)
            return None, False
        if not deferred_logged:
            logger.warning(
                "idle GC: gen-2 sweep deferred in_flight=%d idle_s=%s "
                "quiet_s=%.0f defer_cap_s=%.0f",
                in_flight,
                idle,
                quiet_s,
                defer_cap_s,
            )
            deferred_logged = True
    else:
        due_since = None
        deferred_logged = False
    # Young generations: ONE collection per tick, the highest overdue one (a
    # Gen-1 collection merges and collects Gen-0 with it).
    if counts[1] > t1:
        gc.collect(1)
    elif counts[0] > t0:
        gc.collect(0)
    return due_since, deferred_logged


def _serve_idle_gc_loop(
    handle: _IdleGcHandle, poll_s: float, quiet_s: float, defer_cap_s: float
) -> None:
    """Scheduler loop body (runs on the serve's background executor)."""
    due_since: float | None = None
    deferred_logged = False
    try:
        while not handle.shutdown.wait(poll_s):
            try:
                due_since, deferred_logged = _serve_idle_gc_step(
                    due_since, deferred_logged, quiet_s, defer_cap_s
                )
            except Exception:  # noqa: BLE001 — one bad tick must not end the scheduler
                logger.warning("serve idle GC tick failed", exc_info=True)
    except Exception:  # noqa: BLE001 — the scheduler must never raise out of its lane
        logger.warning("serve idle GC scheduler crashed", exc_info=True)
    finally:
        # Restore the collector this scheduler disabled (unless something else
        # has since disabled it): see _restore_collector.
        _restore_collector()
        handle.stopped.set()
        _unregister_idle_gc(handle)


def _unregister_idle_gc(handle: _IdleGcHandle) -> None:
    global _idle_gc_pid, _idle_gc_handle
    with _idle_gc_lock:
        if _idle_gc_handle is handle and _idle_gc_pid == os.getpid():
            _idle_gc_handle = None
            _idle_gc_pid = None


def _restore_collector() -> None:
    """Re-enable cyclic GC when the scheduler's disable is still in effect.

    Never overrides an interpreter-level disable applied after install:
    ``gc.set_threshold(0)`` disables collection through the threshold, which is
    observable, so the collector is left disabled in that case.
    """
    global _idle_gc_disabled_by_us
    if not _idle_gc_disabled_by_us:
        return
    _idle_gc_disabled_by_us = False
    try:
        if not gc.isenabled() and gc.get_threshold()[0] > 0:
            gc.enable()
    except Exception:  # noqa: BLE001 — teardown must never raise
        pass


def _reset_idle_gc_after_fork() -> None:
    """Give a forked child stock cyclic GC (runs in the child after ``fork``).

    A forked child inherits the parent's ``gc.disable()`` but NOT the scheduler
    thread, so without this it would run forever with cyclic collection off
    (and inherited in-flight interaction counters could never reach zero).
    Fresh locks replace any the parent held at fork time; the scheduler
    bookkeeping is cleared; the collector the parent's scheduler took over is
    re-enabled. The parent's own state is untouched.
    """
    global _idle_gc_lock, _interaction_lock
    global _idle_gc_pid, _idle_gc_handle
    global _interactions_in_flight, _last_interaction_at
    _idle_gc_lock = threading.Lock()
    _interaction_lock = threading.Lock()
    _idle_gc_pid = None
    _idle_gc_handle = None
    _interactions_in_flight = 0
    _last_interaction_at = None
    _restore_collector()


_register_at_fork = getattr(os, "register_at_fork", None)
if _register_at_fork is not None:  # POSIX only; Windows has no fork
    _register_at_fork(after_in_child=_reset_idle_gc_after_fork)


def install_serve_idle_gc(
    executor: Any,
    *,
    poll_s: float = SERVE_IDLE_GC_POLL_S,
    quiet_s: float = SERVE_IDLE_GC_QUIET_S,
    defer_cap_s: float = SERVE_IDLE_GC_DEFER_CAP_S,
) -> bool:
    """Install idle-gated cyclic GC for the serve daemon (once per PID).

    Disables the automatic collector and schedules :func:`_serve_idle_gc_loop`
    on ``executor`` (the serve's background lane, any object with ``submit``).
    Returns ``False`` when already installed in this PID, when the collector is
    already disabled (threshold 0 or ``gc.isenabled()`` false: an operator's
    explicit choice is never overridden), or when anything fails; on failure
    the collector is left enabled as it was. Never raises.
    """
    global _idle_gc_pid, _idle_gc_handle, _idle_gc_disabled_by_us
    pid = os.getpid()
    try:
        with _idle_gc_lock:
            if _idle_gc_pid == pid and _idle_gc_handle is not None:
                return False
            if not gc.isenabled() or gc.get_threshold()[0] <= 0:
                return False
            handle = _IdleGcHandle()
            poll = max(float(poll_s), _SERVE_IDLE_GC_MIN_POLL_S)
            gc.disable()
            _idle_gc_disabled_by_us = True
            try:
                handle.future = executor.submit(
                    _serve_idle_gc_loop,
                    handle,
                    poll,
                    float(quiet_s),
                    float(defer_cap_s),
                )
            except Exception:
                _restore_collector()
                raise
            _idle_gc_pid = pid
            _idle_gc_handle = handle
        logger.debug(
            "serve idle GC installed: poll=%.2fs quiet=%.1fs defer_cap=%.0fs",
            poll,
            quiet_s,
            defer_cap_s,
        )
        return True
    except Exception:  # noqa: BLE001 — collector policy must never fail startup
        logger.warning("serve idle GC could not be installed", exc_info=True)
        return False


def stop_serve_idle_gc(*, timeout: float = SERVE_IDLE_GC_STOP_TIMEOUT_S) -> bool:
    """Stop the serve idle-GC scheduler and restore cyclic GC (idempotent).

    Sets the scheduler's shutdown event and waits up to ``timeout`` seconds for
    the loop to exit; the loop's ``finally`` re-enables the automatic collector.
    Returns ``True`` when the scheduler stopped or was not running in this PID,
    ``False`` when the loop did not exit within ``timeout`` (it still restores
    the collector when its current tick returns). Never raises.
    """
    global _idle_gc_pid, _idle_gc_handle
    try:
        pid = os.getpid()
        with _idle_gc_lock:
            handle = _idle_gc_handle if _idle_gc_pid == pid else None
            if handle is None:
                if _idle_gc_pid != pid:
                    # A forked child inherits module state but not the thread.
                    _idle_gc_pid = None
                    _idle_gc_handle = None
                return True
        handle.shutdown.set()
        if not handle.stopped.wait(timeout):
            logger.warning(
                "serve idle GC scheduler still running %.1fs into stop",
                timeout,
            )
            return False
        with _idle_gc_lock:
            if _idle_gc_handle is handle:
                _idle_gc_handle = None
                _idle_gc_pid = None
        return True
    except Exception:  # noqa: BLE001 — teardown must never raise
        logger.warning("serve idle GC could not be stopped", exc_info=True)
        return False
