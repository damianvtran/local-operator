"""Priority-isolated thread pools for the HTTP server.

WHY THIS EXISTS. Previously every foreground route (sidebar listing, companion
catalogues, settings/config writes, receipt commits) shared Python's single
default ``ThreadPoolExecutor`` with background pollers (``DesktopFeed`` ticks,
attention polling, boot warmups, index/library background work). When a
background worker stalled on a busy SQLite write or a cold filesystem walk,
interactive operator requests queued behind it.

BOUNDED LANES, lifespan-owned on ``app.state.executors`` and shut down in
``app.py`` teardown so worker threads never outlive ``TestClient`` or a server
shutdown:

* ``interactive`` (``lop-io-fast``): foreground HTTP handlers only.
* ``background`` (``lop-io-bg``): periodic pollers and deferred boot warmups.
* ``snapshot`` (``lop-io-snap``): heavy transcript/history snapshot reads.
* ``meta`` (``lop-io-meta``): small cold-open metadata reads (session locate,
  facade birth selection, fork instant, tail-live flag) that sit on the
  first-frame path of every open; isolated from heavy parses so a busy
  snapshot pool never queues an open behind another session's page build.
* ``health`` (``lop-io-health``): the single-flight install identity read.
* ``buildwatch`` (``lop-io-buildwatch``): dedicated 1-worker pool for
  ``server/retire.py``'s ``OffLoopBuildRead`` disk probes, isolated from both
  ``lop-io-default`` and ``health`` so a stalled build probe cannot block
  ``/health`` and saturated fallback workers cannot time out buildwatch.
* ``search`` (``lop-io-search``): conversation store search, isolated from
  interactive sidebar/history reads so search storms never starve them.
* ``mesh`` (``lop-io-mesh``): blocking mesh relay control-socket calls and peer
  listing fan-outs, isolated from interactive/background/default pools so a slow
  or black-holed peer relay cannot stall sidebar, health, or warmup traffic.
* ``frontend_apply`` (``lop-io-frontend``): shared pool backing
  ``AttachedSession._FrontendApplyPump`` drains so frame bursts never call
  ``threading.Thread.start()`` (``pthread_create`` + ``_started.wait()``)
  synchronously on ``MainThread`` while still guaranteeing at most one serial
  drain task per session at a time.

Standalone unit tests that construct routers or helper objects without running
the full ``lifespan`` pass ``None`` (or an app without ``state.executors``) and
fall back cleanly to :func:`asyncio.to_thread`.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ParamSpec, TypeVar

from local_operator.server.serve_qos import prioritize_worker_thread

_P = ParamSpec("_P")
_T = TypeVar("_T")


def _default_interactive_workers() -> int:
    # Right-sized for CPython's single GIL: 3-4 interactive workers overlap
    # SQLite and filesystem I/O without building a multi-thread GIL convoy on
    # high-core-count Macs under heavy host load.
    return min(4, max(3, (os.cpu_count() or 4) // 2))


class ServerExecutors:
    """Lifespan-owned priority-isolated thread pools for ``local_operator.server``."""

    def __init__(
        self,
        *,
        interactive_workers: int | None = None,
        # Concurrent cold session opens fan out bounded optional reads
        # (``AttentionStore.state``, ``index_read_model.summary``) and
        # ``_OpeningHistoryCut.invalidated`` onto ``background``; 4 workers
        # ensure two stalled/abandoned reads cannot starve concurrent first
        # frames. Never demoted to UTILITY QoS because demoting any
        # GIL-sharing thread worsens XNU priority inversion.
        background_workers: int = 4,
        # One snapshot() open fans out short off-loop reads plus frame encoding;
        # 3 workers prevent self-queueing while keeping total GIL waiters lean
        # (abandoned bounded reads run on ``background``, leaving ``snapshot``
        # free for history load and fallback SSE serialization).
        snapshot_workers: int = 3,
        # Cold-open metadata (session locate, birth selection, fork instant,
        # tail-live flag) is milliseconds of marker/stat work on the first-frame
        # path of EVERY open. Isolated from heavy snapshot parses on a lean
        # 3-worker user-initiated QoS lane.
        meta_workers: int = 3,
        search_workers: int = 2,
        mesh_workers: int = 2,
        # Shared bounded pool for ``AttachedSession._FrontendApplyPump`` drains:
        # avoids synchronous ``threading.Thread.start()`` (``_started.wait()``)
        # on ``MainThread`` for every streaming burst while keeping serial
        # per-session FIFO ordering and zero parked per-session threads.
        frontend_apply_workers: int = 4,
    ) -> None:
        interactive_count = (
            _default_interactive_workers()
            if interactive_workers is None
            else max(1, int(interactive_workers))
        )
        background_count = max(1, int(background_workers))
        snapshot_count = max(1, int(snapshot_workers))
        meta_count = max(1, int(meta_workers))
        search_count = max(1, int(search_workers))
        mesh_count = max(1, int(mesh_workers))
        frontend_apply_count = max(1, int(frontend_apply_workers))

        # Promote ALL 9 GIL-sharing serve pools to ``QOS_CLASS_USER_INITIATED``
        # (matching ``MainThread`` PRI 37 in ``lop serve``). CPython's
        # ``take_gil`` uses ``pthread_cond_wait`` without priority inheritance
        # on macOS, so ANY lower-QoS thread (PRI 29-31) that acquires the GIL
        # — including background pollers, GC callbacks, buildwatch, search, or
        # mesh workers — can be preempted behind competing PRI 31 batch
        # processes and stall ``MainThread`` for minutes under high host load.
        # ``prioritize_worker_thread`` is a strict no-op outside dedicated
        # ``lop serve`` (guarded by ``_SERVE_QOS_ACTIVE``).
        self.interactive = ThreadPoolExecutor(
            max_workers=interactive_count,
            thread_name_prefix="lop-io-fast",
            initializer=prioritize_worker_thread,
        )
        self.background = ThreadPoolExecutor(
            max_workers=background_count,
            thread_name_prefix="lop-io-bg",
            initializer=prioritize_worker_thread,
        )
        self.snapshot = ThreadPoolExecutor(
            max_workers=snapshot_count,
            thread_name_prefix="lop-io-snap",
            initializer=prioritize_worker_thread,
        )
        self.meta = ThreadPoolExecutor(
            max_workers=meta_count,
            thread_name_prefix="lop-io-meta",
            initializer=prioritize_worker_thread,
        )
        # A single lazy worker: probes join one read and should never queue
        # behind a burst of session work, even on the default executor.
        self.health = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="lop-io-health",
            initializer=prioritize_worker_thread,
        )
        # Dedicated 1-worker pool for ``buildwatch.OffLoopBuildRead`` inside
        # ``server/retire.py``. Never shares ``self.health`` so a stalled disk
        # probe cannot block ``/health``, and isolated from ``lop-io-default``
        # so fallback blocking socket reads cannot trigger 5 s buildwatch timeouts.
        self.buildwatch = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="lop-io-buildwatch",
            initializer=prioritize_worker_thread,
        )
        self.search = ThreadPoolExecutor(
            max_workers=search_count,
            thread_name_prefix="lop-io-search",
            initializer=prioritize_worker_thread,
        )
        self.mesh = ThreadPoolExecutor(
            max_workers=mesh_count,
            thread_name_prefix="lop-io-mesh",
            initializer=prioritize_worker_thread,
        )
        self.frontend_apply = ThreadPoolExecutor(
            max_workers=frontend_apply_count,
            thread_name_prefix="lop-io-frontend",
            initializer=prioritize_worker_thread,
        )
        self._lock = threading.Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether :meth:`shutdown` has been invoked on this executor set."""
        return self._closed

    def shutdown(self, wait: bool = True, cancel_futures: bool = True) -> None:
        """Shut down all pools cleanly. Safe to call repeatedly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        first_error: BaseException | None = None
        for pool in (
            self.interactive,
            self.background,
            self.snapshot,
            self.meta,
            self.health,
            self.buildwatch,
            self.search,
            self.mesh,
            self.frontend_apply,
        ):
            try:
                pool.shutdown(wait=wait, cancel_futures=cancel_futures)
            except BaseException as exc:  # pragma: no cover - defensive teardown
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


def get_executors(target: Any) -> ServerExecutors | None:
    """Extract a :class:`ServerExecutors` from an executor, bridge/pool, app, state, or request.

    Accepts a ``ServerExecutors`` directly, a bridge/pool/holder with
    ``.executors`` or ``._executors``, a FastAPI/Starlette ``app``, a
    ``State``/holder with ``.executors``, or a Starlette ``Request`` (via
    ``request.app.state.executors``). Returns ``None`` when absent so standalone
    unit tests and lightweight doubles degrade gracefully to
    :func:`asyncio.to_thread`.
    """
    if target is None:
        return None
    if isinstance(target, ServerExecutors):
        return target
    direct = getattr(target, "executors", None)
    if isinstance(direct, ServerExecutors):
        return direct
    private = getattr(target, "_executors", None)
    if isinstance(private, ServerExecutors):
        return private
    state = getattr(target, "state", None)
    if state is not None:
        from_state = getattr(state, "executors", None)
        if isinstance(from_state, ServerExecutors):
            return from_state
    app_obj = getattr(target, "app", None)
    if app_obj is not None:
        app_state = getattr(app_obj, "state", None)
        if app_state is not None:
            from_app = getattr(app_state, "executors", None)
            if isinstance(from_app, ServerExecutors):
                return from_app
    return None


async def _run_on_pool(
    pool: ThreadPoolExecutor | None,
    fn: Callable[_P, _T],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _T:
    """Execute ``fn`` on ``pool`` with ``contextvars`` propagation like ``to_thread``."""
    if pool is None:
        return await asyncio.to_thread(fn, *args, **kwargs)
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    call = functools.partial(ctx.run, fn, *args, **kwargs)
    return await loop.run_in_executor(pool, call)


async def run_health(executors: ServerExecutors | None, fn: Callable[[], _T]) -> _T:
    """Reserve this lane for the one identity read shared by liveness probes."""
    return await _run_on_pool(executors.health if executors is not None else None, fn)


async def run_interactive(
    target: Any,
    fn: Callable[_P, _T],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _T:
    """Run foreground blocking I/O on the ``interactive`` pool (fallback: ``to_thread``)."""
    executors = get_executors(target)
    pool = executors.interactive if executors is not None else None
    return await _run_on_pool(pool, fn, *args, **kwargs)


async def run_background(
    target: Any,
    fn: Callable[_P, _T],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _T:
    """Run background blocking I/O on the ``background`` pool (fallback: ``to_thread``)."""
    executors = get_executors(target)
    pool = executors.background if executors is not None else None
    return await _run_on_pool(pool, fn, *args, **kwargs)


async def run_snapshot(
    target: Any,
    fn: Callable[_P, _T],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _T:
    """Run heavy snapshot reads on the ``snapshot`` pool (fallback: ``to_thread``)."""
    executors = get_executors(target)
    pool = executors.snapshot if executors is not None else None
    return await _run_on_pool(pool, fn, *args, **kwargs)


async def run_open_meta(
    target: Any,
    fn: Callable[_P, _T],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _T:
    """Run a latency-critical cold-open metadata read on the ``meta`` lane.

    These reads (session locate, facade birth selection, fork instant, tail-live
    flag) are short marker/stat work on the first-frame path of every open.
    They must never queue on ``snapshot`` behind another session's whole-journal
    parse or page build: live at host load ~600 a cold ``locate_ms`` was
    16,267.8 ms while the shared snapshot pool was busy. Fallback: ``to_thread``.
    """
    executors = get_executors(target)
    pool = executors.meta if executors is not None else None
    return await _run_on_pool(pool, fn, *args, **kwargs)


async def run_search(
    target: Any,
    fn: Callable[_P, _T],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _T:
    """Run conversation searches on the ``search`` pool (fallback: ``to_thread``)."""
    executors = get_executors(target)
    pool = executors.search if executors is not None else None
    return await _run_on_pool(pool, fn, *args, **kwargs)


async def run_mesh(
    target: Any,
    fn: Callable[_P, _T],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _T:
    """Run blocking mesh relay I/O on the ``mesh`` pool (fallback: ``to_thread``)."""
    executors = get_executors(target)
    pool = executors.mesh if executors is not None else None
    return await _run_on_pool(pool, fn, *args, **kwargs)
