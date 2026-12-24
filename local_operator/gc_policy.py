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

logger = logging.getLogger("local_operator.gc_policy")

#: pid whose boot heap has already been frozen; a module-level guard makes the
#: call idempotent per process (a fork inherits the parent's module state, so
#: compare pids rather than a bool).
_frozen_pid: int | None = None


def freeze_startup_heap(*, force: bool = False) -> bool:
    """Move the objects currently alive to the permanent generation.

    Runs one full collection first, then ``gc.freeze()``. Returns ``True`` when
    the freeze actually ran, ``False`` when it had already run in this process
    (or was skipped). Never raises: a collector failure must not fail a process
    boot; the failure is logged at warning level and the process continues with
    the default collector.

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
        logger.debug(
            "startup heap frozen: %d objects in permanent generation",
            gc.get_freeze_count(),
        )
        return True
    except Exception:  # noqa: BLE001 — a diagnostic must never fail startup
        logger.warning("startup heap could not be frozen", exc_info=True)
        return False


def reset_for_tests() -> None:
    """Forget the per-process once-guard (tests only)."""
    global _frozen_pid
    _frozen_pid = None
