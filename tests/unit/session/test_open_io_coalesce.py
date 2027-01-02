"""Pin single-flight coalescing and abandoned-waiter skip in ``open_io``."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import gc
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from local_operator.session import open_io

_WAIT = 5.0


class _OneWorkerLane:
    """A one-worker bound lane: a second read queues until the first finishes."""

    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-open-lane")
        self.submitted = 0
        self.futures: list[asyncio.Future[Any]] = []

    async def __call__(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        ctx = contextvars.copy_context()
        call = functools.partial(ctx.run, fn, *args, **kwargs)
        self.submitted += 1
        future = self.loop.run_in_executor(self.pool, call)
        self.futures.append(future)
        return await future


async def _until(predicate: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + _WAIT
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.002)


def _flights() -> dict[Any, open_io._Flight]:
    with open_io._flights_lock:
        table = open_io._flights.get(asyncio.get_running_loop())
        return dict(table) if table is not None else {}


def _flight_waiters() -> int:
    return sum(flight.waiters for flight in _flights().values())


@pytest.fixture(autouse=True)
def _release_open_lanes() -> Iterator[None]:
    yield
    open_io.shutdown_fallback_pool(wait=True)
    open_io.shutdown_blocking_pool(wait=True)


@pytest.mark.asyncio
async def test_concurrent_same_key_reads_run_one_worker_call() -> None:
    """Three concurrent callers for one key share a single worker read."""
    entered = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def read(tag: str) -> str:
        calls.append(tag)
        entered.set()
        assert release.wait(_WAIT)
        return "shared-page"

    first = asyncio.create_task(open_io.offload_coalesced("page-a", read, "one"))
    await _until(entered.is_set, "the shared read to start")
    second = asyncio.create_task(open_io.offload_coalesced("page-a", read, "two"))
    third = asyncio.create_task(open_io.offload_coalesced("page-a", read, "three"))
    await _until(lambda: _flight_waiters() == 3, "all three callers to join the flight")
    release.set()
    assert await asyncio.gather(first, second, third) == ["shared-page"] * 3
    assert calls == ["one"], "one worker read served every concurrent caller"
    assert _flights() == {}, "a finished flight is dropped"


@pytest.mark.asyncio
async def test_distinct_keys_do_not_coalesce_and_finished_flights_are_not_reused() -> None:
    calls: list[int] = []

    def read(n: int) -> int:
        calls.append(n)
        return n * 2

    assert await open_io.offload_coalesced("a", read, 1) == 2
    assert await open_io.offload_coalesced("b", read, 2) == 4
    # The ``a`` flight finished and was dropped: a later read is a new read.
    assert await open_io.offload_coalesced("a", read, 3) == 6
    assert calls == [1, 2, 3]
    assert _flights() == {}


@pytest.mark.asyncio
async def test_shared_read_failure_reaches_every_awaiter() -> None:
    entered = threading.Event()
    release = threading.Event()

    def boom() -> None:
        entered.set()
        assert release.wait(_WAIT)
        raise ValueError("bad read")

    first = asyncio.create_task(open_io.offload_coalesced("k", boom))
    await _until(entered.is_set, "the worker read to start")
    second = asyncio.create_task(open_io.offload_coalesced("k", boom))
    await _until(lambda: _flight_waiters() == 2, "the joiner to attach")
    release.set()
    results = await asyncio.gather(first, second, return_exceptions=True)
    assert all(isinstance(result, ValueError) for result in results)
    assert len({id(result) for result in results}) == 1, "every awaiter gets the same failure"
    assert _flights() == {}


@pytest.mark.asyncio
async def test_the_bound_lane_follows_the_leader_into_the_flight_task() -> None:
    """The shared driver copies the leader's context, so a bound lane is kept."""
    lane = _OneWorkerLane()
    try:
        seen: list[object] = []

        def read() -> str:
            seen.append(open_io._worker.get())
            return "ok"

        with open_io.use_worker(lane):
            assert await open_io.offload_coalesced("bound", read) == "ok"
        assert seen == [lane]
        assert lane.submitted == 1
    finally:
        lane.pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_cancelled_joiner_leaves_only_its_share() -> None:
    """Cancelling one waiter must not cancel the read another waiter still needs."""
    lane = _OneWorkerLane()
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []
    try:

        def read() -> str:
            calls.append("read")
            started.set()
            assert release.wait(_WAIT)
            return "page"

        with open_io.use_worker(lane):
            leader = asyncio.create_task(open_io.offload_coalesced("page", read))
            await _until(started.is_set, "the worker read to start")
            joiner = asyncio.create_task(open_io.offload_coalesced("page", read))
            await _until(lambda: _flight_waiters() == 2, "the joiner to attach")
            joiner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await joiner
            assert _flight_waiters() == 1, "the cancelled joiner no longer counts"
            release.set()
            assert await leader == "page"
        assert calls == ["read"]
        assert lane.submitted == 1
        assert _flights() == {}
    finally:
        release.set()
        lane.pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_cancelled_leader_hands_the_read_to_a_remaining_joiner() -> None:
    """A disconnect on the first open must not kill a read a joiner is awaiting."""
    lane = _OneWorkerLane()
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []
    try:

        def read() -> str:
            calls.append("read")
            started.set()
            assert release.wait(_WAIT)
            return "page"

        with open_io.use_worker(lane):
            leader = asyncio.create_task(open_io.offload_coalesced("page", read))
            await _until(started.is_set, "the worker read to start")
            joiner = asyncio.create_task(open_io.offload_coalesced("page", read))
            await _until(lambda: _flight_waiters() == 2, "the joiner to attach")
            leader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await leader
            assert _flight_waiters() == 1
            release.set()
            assert await joiner == "page"
        assert calls == ["read"]
        assert lane.submitted == 1
        assert _flights() == {}
    finally:
        release.set()
        lane.pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_last_awaiter_cancel_before_start_never_runs_the_queued_read() -> None:
    """A queued read whose last awaiter cancels (client disconnect) never runs."""
    lane = _OneWorkerLane()
    busy = threading.Event()
    release = threading.Event()
    calls: list[str] = []
    try:

        def blocker() -> str:
            busy.set()
            assert release.wait(_WAIT)
            return "blocker"

        def queued() -> str:
            calls.append("queued")
            return "queued"

        with open_io.use_worker(lane):
            gate = asyncio.create_task(open_io.offload(blocker))
            await _until(busy.is_set, "the lane to be occupied")
            first = asyncio.create_task(open_io.offload_coalesced("page", queued))
            second = asyncio.create_task(open_io.offload_coalesced("page", queued))
            await _until(
                lambda: lane.submitted == 2 and _flight_waiters() == 2,
                "the shared read to be queued behind the busy worker",
            )
            first.cancel()
            second.cancel()
            for task in (first, second):
                with pytest.raises(asyncio.CancelledError):
                    await task
            # The flight task cancels the queued submission before the lane
            # frees up: let the cancellation reach the pool's queue first.
            await _until(lambda: lane.futures[-1].cancelled(), "the queued submission to cancel")
            for _ in range(5):
                await asyncio.sleep(0)
            assert _flights() == {}, "an abandoned flight is dropped at once"
            release.set()
            assert await gate == "blocker"
        await asyncio.sleep(0.05)
        assert calls == [], "the abandoned queued read must never run"
        assert lane.submitted == 2
    finally:
        release.set()
        lane.pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_abandoning_a_running_read_finishes_quietly_without_a_full_lane() -> None:
    """A read already running cannot be interrupted; its late failure is contained."""
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, Any]] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
    started = threading.Event()
    release = threading.Event()
    try:

        def boom() -> None:
            started.set()
            assert release.wait(_WAIT)
            raise RuntimeError("late failure")

        task = asyncio.create_task(open_io.offload_coalesced("k", boom))
        await _until(started.is_set, "the worker read to start")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert _flights() == {}, "the abandoned flight is dropped while the thread finishes"
        release.set()
        await asyncio.sleep(0.05)
        gc.collect()
        await asyncio.sleep(0)
        assert unhandled == []
    finally:
        release.set()
        loop.set_exception_handler(previous)


@pytest.mark.asyncio
async def test_solo_abandoned_flight_signals_cancel_and_aborts_running_worker_cleanly() -> None:
    """Cancelling the sole waiter sets the worker's cancel event and logs no unhandled errors."""
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, Any]] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
    started = threading.Event()
    aborted = threading.Event()
    observed_events: list[threading.Event | None] = []
    try:

        def cooperative_read() -> str:
            ev = open_io.current_cancel_event()
            observed_events.append(ev)
            assert ev is not None and not open_io.is_cancelled()
            started.set()
            # Block directly on the cooperative cancel event so abandonment wakes
            # this thread immediately instead of running to completion.
            if ev.wait(_WAIT):
                assert open_io.is_cancelled()
                aborted.set()
                open_io.check_cancelled()
            return "should-not-finish"

        task = asyncio.create_task(open_io.offload_coalesced("solo-cancel", cooperative_read))
        await _until(started.is_set, "the cooperative worker to start")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await _until(aborted.is_set, "the worker to wake on cooperative cancel")
        assert observed_events and observed_events[0] is not None and observed_events[0].is_set()
        assert _flights() == {}
        # Give the worker's FlightCancelled completion a moment to settle and GC.
        await asyncio.sleep(0.05)
        gc.collect()
        await asyncio.sleep(0)
        assert unhandled == []
        # ContextVar outside a flight remains unset.
        assert open_io.current_cancel_event() is None
        assert open_io.is_cancelled() is False
        open_io.check_cancelled()
    finally:
        loop.set_exception_handler(previous)


@pytest.mark.asyncio
async def test_leader_cancel_with_remaining_joiner_does_not_set_cancel_event() -> None:
    """Coalescing safety: cancelling leader while a joiner waits leaves flight.cancel unset."""
    lane = _OneWorkerLane()
    started = threading.Event()
    release = threading.Event()
    observed_cancel_states: list[bool] = []
    try:

        def read() -> str:
            ev = open_io.current_cancel_event()
            assert ev is not None
            started.set()
            assert release.wait(_WAIT)
            observed_cancel_states.append(ev.is_set())
            open_io.check_cancelled(ev)
            return "full-result"

        with open_io.use_worker(lane):
            leader = asyncio.create_task(open_io.offload_coalesced("shared-key", read))
            await _until(started.is_set, "the shared worker to start")
            joiner = asyncio.create_task(open_io.offload_coalesced("shared-key", read))
            await _until(lambda: _flight_waiters() == 2, "joiner to attach")
            flight = _flights()["shared-key"]
            leader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await leader
            assert _flight_waiters() == 1
            assert not flight.cancel.is_set(), "flight.cancel must stay unset while joiner awaits"
            release.set()
            assert await joiner == "full-result"
        assert observed_cancel_states == [False]
        assert _flights() == {}
    finally:
        release.set()
        lane.pool.shutdown(wait=True)


def test_abandoned_before_start_worker_skips_fn_immediately() -> None:
    """If cancel is already set when a worker dequeues the job, fn is never invoked."""
    called: list[str] = []
    cancel = threading.Event()
    cancel.set()

    def fn() -> str:
        called.append("ran")
        return "value"

    with pytest.raises(open_io.FlightCancelled):
        open_io._run_cancellable(cancel, fn, (), {})
    assert called == []
    assert open_io.current_cancel_event() is None


@pytest.mark.asyncio
async def test_fresh_flight_after_abandonment_gets_brand_new_unset_cancel_event() -> None:
    """Re-requesting the same key after abandonment gets a fresh, unset cancel event."""
    first_started = threading.Event()
    first_exited = threading.Event()
    seen_events: list[threading.Event] = []

    def first_read() -> str:
        ev = open_io.current_cancel_event()
        assert ev is not None
        seen_events.append(ev)
        first_started.set()
        assert ev.wait(_WAIT)
        first_exited.set()
        raise open_io.FlightCancelled()

    def second_read() -> str:
        ev = open_io.current_cancel_event()
        assert ev is not None
        seen_events.append(ev)
        assert not ev.is_set()
        open_io.check_cancelled()
        return "fresh-page"

    first = asyncio.create_task(open_io.offload_coalesced("reuse-key", first_read))
    await _until(first_started.is_set, "first flight to enter worker")
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    # Immediately launch a fresh flight on the exact same key (even before first finishes).
    result = await open_io.offload_coalesced("reuse-key", second_read)
    assert result == "fresh-page"
    await _until(first_exited.is_set, "first abandoned worker to exit")
    assert len(seen_events) == 2
    assert seen_events[0] is not seen_events[1]
    assert seen_events[0].is_set() is True
    assert seen_events[1].is_set() is False
    assert _flights() == {}
