"""Task-local worker choice for foreground session reads, not background refreshes."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import sys
import threading
import weakref
from collections.abc import Awaitable, Callable, Hashable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Any, ParamSpec, TypeVar

_P = ParamSpec("_P")
_T = TypeVar("_T")
_Worker = Callable[..., Awaitable[Any]]
_worker: ContextVar[_Worker | None] = ContextVar("open_worker", default=None)
_flight_cancel: ContextVar[threading.Event | None] = ContextVar("open_flight_cancel", default=None)


class FlightCancelled(Exception):
    """Raised inside a worker when its coalesced flight has no awaiters left.

    Cooperative cancellation allows already-running worker threads (e.g.
    condensed page reads on ``lop-io-snap``) to exit early after every caller
    disconnects, freeing the bounded worker lane for live clicks instead of
    finishing dead work.
    """


def current_cancel_event() -> threading.Event | None:
    """Return the active coalesced flight's cancellation event, or ``None``."""
    return _flight_cancel.get()


def is_cancelled(cancel: threading.Event | None = None) -> bool:
    """Return whether ``cancel`` (or the active flight's cancel event) is set."""
    event = cancel if cancel is not None else _flight_cancel.get()
    return event is not None and event.is_set()


def check_cancelled(cancel: threading.Event | None = None) -> None:
    """Raise :class:`FlightCancelled` if ``cancel`` (or the active flight) was abandoned."""
    event = cancel if cancel is not None else _flight_cancel.get()
    if event is not None and event.is_set():
        raise FlightCancelled()


@contextmanager
def use_cancel_event(cancel: threading.Event | None) -> Iterator[None]:
    """Bind ``cancel`` as the active flight cancel event for nested reads in this context."""
    token = _flight_cancel.set(cancel)
    try:
        yield
    finally:
        _flight_cancel.reset(token)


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


def _prioritize_open_io_worker() -> None:
    """Promote ``lop-io-open`` / ``lop-io-block`` workers inside ``lop serve`` (no-op elsewhere).

    Reads ``sys.modules`` instead of importing ``local_operator.server.serve_qos``
    so non-serve cold opens (CLI/TUI) never pull ``local_operator.server`` and
    ``ctypes`` into memory when ``_SERVE_QOS_ACTIVE`` cannot be ``True``.
    """
    serve_qos = sys.modules.get("local_operator.server.serve_qos")
    promote = getattr(serve_qos, "prioritize_worker_thread", None)
    if callable(promote):
        promote()


def _fallback_pool() -> ThreadPoolExecutor:
    global _pool
    pool = _pool
    if pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ThreadPoolExecutor(
                    max_workers=_FALLBACK_WORKERS,
                    thread_name_prefix="lop-io-open",
                    initializer=_prioritize_open_io_worker,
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
                    max_workers=_BLOCKING_WORKERS,
                    thread_name_prefix="lop-io-block",
                    initializer=_prioritize_open_io_worker,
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


async def _run_on(
    pool: ThreadPoolExecutor,
    fn: Callable[_P, _T],
    args: Any,
    kwargs: Any,
    *,
    joined_at_loop_shutdown: bool,
) -> _T:
    """Run ``fn`` on one of this module's lanes, carrying the task's context across.

    ``joined_at_loop_shutdown`` attaches the join handle
    :func:`_join_at_loop_shutdown` describes, so the caller's loop still drains
    this call when it shuts down. Only :func:`offload_blocking` wants it -- a
    bounded parse read has nothing to persist (see :func:`offload`).
    """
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

    loop = asyncio.get_running_loop()
    future = pool.submit(call)
    if joined_at_loop_shutdown:
        _join_at_loop_shutdown(loop, future)
    return await asyncio.wrap_future(future, loop=loop)


def _join_at_loop_shutdown(loop: asyncio.AbstractEventLoop, future: Future[Any]) -> None:
    """Make ``loop``'s own teardown wait for ``future`` -- without queueing it there.

    WHY. A blocking offload must not WAIT IN the loop's default executor: that
    pool is shared with every other ``to_thread`` in the process, so anything
    holding it (``test_desktop_cold_worker_trace`` swaps in a one-worker default
    executor parked on an event) holds every cold open and create behind it.
    But the loop's teardown still has to JOIN the work it started. ``asyncio.run``
    awaits ``loop.shutdown_default_executor()`` before it returns, so work that
    rode that executor was joined there: a cold resolve's credential rotation,
    already on the wire when its viewer is cancelled, was persisted before the
    loop returned (``tests/unit/session/test_cold_account_context.py``::
    ``test_normal_loop_shutdown_drains_refresh_after_viewer_cancellation``).
    Moving the call onto our own lane would drop that join and leave the
    rotation racing the loop's return.

    So the call runs on the lane and only a join handle -- a job that blocks one
    default-executor worker on ``future.result()`` -- goes to the default
    executor. The caller awaits ``future`` itself, so a parked default executor
    delays neither the call nor its answer, and the worker spent waiting is the
    one ``asyncio.to_thread`` used to spend running the call.
    """

    def join() -> None:
        # The caller owns the outcome: a failure, or the lane's shutdown
        # cancelling an offload that never started, is reported to whoever
        # awaits the call -- this handle only holds the join.
        with suppress(BaseException):
            future.result()

    try:
        loop.run_in_executor(None, join)
    except RuntimeError:
        # The loop already shut its default executor down (it is past the
        # teardown join and closing), so there is nothing left to join.
        pass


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
    return await _run_on(_fallback_pool(), fn, args, kwargs, joined_at_loop_shutdown=False)


class _Flight:
    """One shared coalesced read: its driver task, waiter count, and cancel signal."""

    __slots__ = ("task", "waiters", "cancel")

    def __init__(self, task: asyncio.Task[Any], cancel: threading.Event) -> None:
        self.task = task
        self.waiters = 1
        self.cancel = cancel


def _run_cancellable(
    cancel: threading.Event,
    fn: Callable[..., _T],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> _T:
    """Run ``fn`` bound to ``cancel``, aborting immediately if already abandoned."""
    if cancel.is_set():
        raise FlightCancelled()
    token = _flight_cancel.set(cancel)
    try:
        return fn(*args, **kwargs)
    finally:
        _flight_cancel.reset(token)


#: In-flight coalesced reads per event loop, keyed by the caller's request key.
#:
#: WHY PER LOOP. A flight's driver is an ``asyncio.Task`` bound to the loop that
#: created it and its waiters await that loop's futures; two loops in one
#: process (tests, an embedded server) must never join each other's task. An
#: entry is dropped the moment its task finishes or its last awaiter leaves
#: (see :func:`offload_coalesced`), so nothing is retained between reads; the
#: weak key only saves explicit cleanup of a table nothing is left to clear.
_flights_lock = threading.Lock()
_flights: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[Hashable, _Flight]] = (
    weakref.WeakKeyDictionary()
)


def _flight_table(loop: asyncio.AbstractEventLoop) -> dict[Hashable, _Flight]:
    table = _flights.get(loop)
    if table is None:
        table = {}
        _flights[loop] = table
    return table


def _flight_finished(
    loop: asyncio.AbstractEventLoop, key: Hashable, flight: _Flight, _task: asyncio.Task[Any]
) -> None:
    """Drop a finished flight from its loop's table and retrieve its outcome."""
    with _flights_lock:
        table = _flights.get(loop)
        if table is not None and table.get(key) is flight:
            del table[key]
    if not flight.task.cancelled():
        # Retrieved so a shared read whose waiters all left (or whose failure
        # no remaining waiter saw) never logs "Task exception was never
        # retrieved" at GC; every awaiter still receives the exception.
        flight.task.exception()


async def offload_coalesced(
    key: Hashable, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
) -> _T:
    """Single-flight :func:`offload`: concurrent callers with the same ``key`` share one read.

    WHY. A conversation switch that is slow enough for the client to abort and
    retry used to queue a SECOND identical page read behind the first on the
    two-wide open lane (serve-stall incident 2026-12-30: 31 aborted switches
    against 38 answered ones in 20 minutes, one open paying 30.3 s of queue
    wait). The same page requested again while its read is queued or running
    is the same question: join the in-flight read instead of enqueuing
    duplicate work, and hand every awaiter the same result (or exception).

    WAITER ACCOUNTING. The shared read lives exactly as long as someone awaits
    it. Each caller's own cancellation (a client disconnect) only leaves its
    share: a cancelled joiner never keeps the read alive, and a cancelled
    leader hands it to the joiners that remain. When the LAST awaiter leaves
    before the read finished, the flight's cooperative cancel event is set
    first (waking/aborting an already-started worker at its next check via
    :class:`FlightCancelled`) and the driver task is cancelled (which also
    cancels a still-queued pool future so ``fn`` never starts). The registry
    entry is removed under the lock before signalling, so any fresh caller for
    the same key gets a brand-new unset cancel event.

    The driver task copies this task's context, so a lane bound with
    :func:`use_worker` (or the unbound fallback lane choice) is the same one
    :func:`offload` would have used.
    """
    loop = asyncio.get_running_loop()
    with _flights_lock:
        table = _flight_table(loop)
        flight = table.get(key)
        if flight is None:
            cancel = threading.Event()
            task = asyncio.ensure_future(offload(_run_cancellable, cancel, fn, args, kwargs))
            flight = _Flight(task, cancel)
            table[key] = flight
            task.add_done_callback(functools.partial(_flight_finished, loop, key, flight))
        else:
            flight.waiters += 1
    try:
        # Shielded: this awaiter's cancellation must not cancel the shared
        # read while another awaiter is still counting on it.
        return await asyncio.shield(flight.task)
    finally:
        abandoned: asyncio.Task[Any] | None = None
        abandoned_cancel: threading.Event | None = None
        with _flights_lock:
            flight.waiters -= 1
            if flight.waiters <= 0 and not flight.task.done():
                table = _flights.get(loop)
                if table is not None and table.get(key) is flight:
                    del table[key]
                abandoned = flight.task
                abandoned_cancel = flight.cancel
        if abandoned_cancel is not None:
            # Set the cooperative cancel event BEFORE cancelling the asyncio
            # task so an already-running worker thread sees abandonment at once.
            abandoned_cancel.set()
        if abandoned is not None:
            abandoned.cancel()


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

    THE LOOP STILL DRAINS IT. Being off the default executor's QUEUE is not
    being off its teardown: a join handle for the call goes to the caller
    loop's default executor (:func:`_join_at_loop_shutdown`), so a loop that
    shuts down normally does not return while a blocking offload it started is
    still in flight -- the credential rotation a cancelled cold resolve already
    sent is persisted before ``asyncio.run`` returns.
    """
    if getattr(_lane, "inside", False):
        # Already inside one of our own workers (see ``offload``): run inline
        # instead of queueing on a pool from a thread that owns its own loop.
        return fn(*args, **kwargs)
    return await _run_on(_blocking_lane(), fn, args, kwargs, joined_at_loop_shutdown=True)
