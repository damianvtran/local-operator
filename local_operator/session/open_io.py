"""Task-local worker choice for foreground session reads, not background refreshes."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ParamSpec, TypeVar

_P = ParamSpec("_P")
_T = TypeVar("_T")
_Worker = Callable[..., Awaitable[Any]]
_worker: ContextVar[_Worker | None] = ContextVar("open_worker", default=None)

#: Width of the lane a read lands on when its caller bound no worker.
#:
#: WHY NOT ``asyncio.to_thread``. That rides the loop's DEFAULT executor, which
#: is shared with every other ``to_thread`` in the process and grows to 32
#: threads. A transcript page read is a full ``json.loads`` of the journal, and
#: ``json``'s C scanner holds the GIL for the whole document, so N reads in
#: flight meant the event loop queued behind every one of them: the serve-stall
#: dumps of 2026-12-25..27 sampled 7-13 ``asyncio_N`` threads inside
#: ``condensed_reader`` -> ``transcript.from_json`` while the loop waited (70.9 s
#: in one episode). Here the lane is ours and two wide -- the same width as the
#: server's snapshot lane (``server.utils.executors.ServerExecutors``), which is
#: the pool this module cannot reach from the session layer.
_FALLBACK_WORKERS = 2

#: Width of the lane :func:`offload_blocking` uses for calls that can BLOCK.
#:
#: WHY ITS OWN LANE. These calls wait on the network (``RemoteOwner.locate`` is
#: a synchronous relay round trip bounded at 5 s) or start their own event loop
#: (``cold_model.resolve_context_metadata``), so they must not hold a parse
#: worker -- see :func:`offload_blocking`. Nor may they ride the loop's default
#: executor through ``asyncio.to_thread``: it is shared with every other
#: ``to_thread`` in the process, and anything that blocks it (a caller that
#: swapped in a one-worker default executor, a saturated ``to_thread`` crowd)
#: then holds every conversation open behind it. Four workers: the calls are
#: rare (one per remote attach or model resolve) and each can wait seconds, so
#: a one-worker lane would just move the head-of-line stall here.
_BLOCKING_WORKERS = 4

_pool_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None
_blocking_pool: ThreadPoolExecutor | None = None
_lane = threading.local()


def _fallback_pool() -> ThreadPoolExecutor:
    global _pool
    pool = _pool
    if pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ThreadPoolExecutor(
                    max_workers=_FALLBACK_WORKERS, thread_name_prefix="lop-io-open"
                )
            pool = _pool
    return pool


def _blocking_lane() -> ThreadPoolExecutor:
    global _blocking_pool
    pool = _blocking_pool
    if pool is None:
        with _pool_lock:
            if _blocking_pool is None:
                _blocking_pool = ThreadPoolExecutor(
                    max_workers=_BLOCKING_WORKERS, thread_name_prefix="lop-io-block"
                )
            pool = _blocking_pool
    return pool


def shutdown_fallback_pool(*, wait: bool = False) -> None:
    """Stop the fallback lane (``wait=True`` joins its workers).

    Mirrors ``desktop_sessions.shutdown_snapshot_pool``: tests call it so no
    ``lop-io-open`` thread outlives the test that started the lane, and the
    next :func:`offload` starts a fresh pool. A server leaves the lane to exit
    with the process.
    """
    global _pool
    with _pool_lock:
        pool, _pool = _pool, None
    if pool is not None:
        pool.shutdown(wait=wait, cancel_futures=True)


def shutdown_blocking_pool(*, wait: bool = False) -> None:
    """Stop the blocking lane (``wait=True`` joins its workers).

    Same contract as :func:`shutdown_fallback_pool` for the lane
    :func:`offload_blocking` rides; the next blocking offload starts a fresh
    pool.
    """
    global _blocking_pool
    with _pool_lock:
        pool, _blocking_pool = _blocking_pool, None
    if pool is not None:
        pool.shutdown(wait=wait, cancel_futures=True)


@contextmanager
def use_worker(worker: _Worker | None) -> Iterator[None]:
    """Share a server lane across nested reads without importing the server here.

    Only explicit ``offload`` sites opt in. An index scan started by an open
    still runs on its normal pool, even though tasks inherit their context.

    CONTEXTVAR LEAKAGE: the binding lives in a :class:`ContextVar`, so every task
    created inside the ``with`` block (``asyncio.create_task``, an executor hop)
    copies it and keeps seeing this ``worker`` after the block has exited. The
    server's ``_open_io_lane`` decorator therefore binds the snapshot lane across
    the whole page-read route, and a task that route spawns (the abandoned
    frame-read task ``_bounded_frame_read`` leaves behind on a spent deadline)
    still routes its own later ``offload`` calls to that lane. Harmless for the
    bounded file reads this binding is for; wrong the moment such a task were
    long-lived background work, so spawn that outside the ``with`` block.
    """
    token = _worker.set(worker)
    try:
        yield
    finally:
        _worker.reset(token)


async def _run_on(pool: ThreadPoolExecutor, fn: Callable[_P, _T], args: Any, kwargs: Any) -> _T:
    """Run ``fn`` on one of this module's lanes, carrying the task's context across."""
    ctx = contextvars.copy_context()

    def call() -> _T:
        # A sync read that started its own event loop inside this worker and
        # asked for another offload runs it inline (see ``offload``), so the
        # lane can never have every worker waiting on itself.
        _lane.inside = True
        try:
            return ctx.run(fn, *args, **kwargs)
        finally:
            _lane.inside = False

    return await asyncio.get_running_loop().run_in_executor(pool, call)


async def offload(fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Run one bounded foreground read off the event loop on the lane it belongs to.

    The task's bound worker when a caller supplied one (the server's snapshot or
    background lane), otherwise this module's own bounded lane -- never the
    asyncio default executor. See ``_FALLBACK_WORKERS``. A call that can BLOCK on
    the network or start its own event loop does not belong here; use
    :func:`offload_blocking`.
    """
    worker = _worker.get()
    if worker is not None:
        return await worker(fn, *args, **kwargs)
    if getattr(_lane, "inside", False):
        return fn(*args, **kwargs)
    return await _run_on(_fallback_pool(), fn, args, kwargs)


async def offload_blocking(fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Run a call that can BLOCK (a socket round trip, its own event loop) off the loop.

    WHY NOT :func:`offload`. Its unbound lane is two workers wide and carries
    bounded file reads (transcript parses). A call that waits on the network
    holds its worker for seconds without holding the GIL: ``SessionOwner.locate``
    is synchronous by contract and ``RemoteOwner.locate`` is a blocking relay
    round trip bounded at 5 s, so two concurrent remote attaches filled
    ``lop-io-open`` and every unbound read queued behind them (measured
    884-951 ms wait against 27-72 ms for a bound read). The same holds for a
    resolve that runs its own ``asyncio.run`` (``cold_model.resolve_context_metadata``).
    These calls ride their own bounded lane (:data:`_BLOCKING_WORKERS`,
    ``lop-io-block``) -- never ``lop-io-open`` and never ``asyncio.to_thread``:
    the loop's default executor is shared with every other ``to_thread`` in the
    process, so anything that blocks it holds every cold open and create behind
    it (``test_desktop_cold_worker_trace`` swaps in a one-worker default
    executor blocked on an event and requires both inside 5 s). A parse worker
    must never sit behind a socket wait, and a socket wait must never sit
    behind whoever else is using the default executor. Any bound parse lane is
    ignored for the same reason.
    """
    if getattr(_lane, "inside", False):
        # Already inside one of our own workers (see ``offload``): run inline
        # instead of queueing on a pool from a thread that owns its own loop.
        return fn(*args, **kwargs)
    return await _run_on(_blocking_lane(), fn, args, kwargs)
