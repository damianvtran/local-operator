"""Pin the attribution and lifecycle of the acquire-scoped worker trace."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import json
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ParamSpec, TypeVar

import pytest

from local_operator.session import open_io, open_trace
from local_operator.session.open_trace import ColdOpenTrace, ColdWorkerPhase

_WAIT = 10  # Deadlock backstop, not a performance assertion.
_ID = "0123456789abcdef0123456789abcdef"
_SECRET = "synthetic-data-must-not-enter-the-worker-row"
_P = ParamSpec("_P")
_T = TypeVar("_T")
_PHASE = ColdWorkerPhase.MODEL_SYNTHESIS


def _hold_until(event: threading.Event) -> None:
    assert event.wait(_WAIT), "worker test barrier did not release"


@pytest.fixture
def output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "trace.jsonl"
    monkeypatch.setattr(open_trace, "_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def _release_open_lane() -> Iterator[None]:
    """An unbound ``open_io.offload`` starts the module's ``lop-io-open`` lane.

    That lane is process-wide by design, so its two idle workers would outlive
    this test and be reported against it; release them here, exactly as the
    server-route tests release the snapshot pool.
    """
    yield
    open_io.shutdown_fallback_pool(wait=True)
    open_io.shutdown_blocking_pool(wait=True)


def _rows(path: Path) -> list[dict[str, Any]]:
    open_trace.flush()
    return [json.loads(line) for line in path.read_text().splitlines()]


class _GatedPool(ThreadPoolExecutor):
    """One worker, with independent witnesses for enqueue and Future delivery."""

    def __init__(self) -> None:
        super().__init__(max_workers=1)
        self.watch = False
        self.queued = asyncio.Event()
        self.done = threading.Event()
        self.target_running: Callable[[], bool] | None = None

    def submit(self, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> Future[_T]:
        future = super().submit(fn, *args, **kwargs)
        if self.watch:
            self.watch = False
            self.target_running = future.running
            future.add_done_callback(lambda _: self.done.set())
            self.queued.set()
        return future


async def _shape(output: Path, *, cpu_work: bool) -> tuple[dict[str, Any], dict[str, int]]:
    before = _rows(output) if output.exists() else []
    loop = asyncio.get_running_loop()
    context = ContextVar("probe-input", default="not copied")
    context.set(_SECRET)
    loop_thread = threading.get_ident()
    release_pool, release_work = threading.Event(), threading.Event()
    blocker_entered, target_entered = asyncio.Event(), asyncio.Event()
    points: dict[str, int] = {}
    trace = ColdOpenTrace("do-not-include-session", _ID)

    def blocker() -> None:
        loop.call_soon_threadsafe(blocker_entered.set)
        _hold_until(release_pool)

    def work(value: str, *, phase: str, func: str) -> object:
        assert threading.get_ident() != loop_thread
        assert value == phase == func == context.get() == _SECRET
        points["called"] = time.monotonic_ns()
        loop.call_soon_threadsafe(target_entered.set)
        _hold_until(release_work)
        cpu_start = time.thread_time_ns()
        if cpu_work:
            result = sum(i * i for i in range(1_000_000))
        else:
            time.sleep(0.03)  # Deliberate wall-only work, not a readiness wait.
            result = 17
        points["body_cpu"] = time.thread_time_ns() - cpu_start
        return result

    # A private, one-worker lane for THIS traced read only. The traced worker
    # used to ride the loop's default executor (``to_thread``); ``open_io`` now
    # runs a read whose caller bound no worker on its own bounded lane
    # (``test_unbound_offload_runs_on_the_bounded_open_lane...``), so the gated
    # pool is lent through the documented ``use_worker`` seam instead of by
    # replacing the loop's default.
    pool = _GatedPool()
    loop.set_default_executor(pool)

    async def gated(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        ctx = contextvars.copy_context()
        return await loop.run_in_executor(pool, functools.partial(ctx.run, fn, *args, **kwargs))

    prior = asyncio.create_task(asyncio.to_thread(blocker))
    target: asyncio.Task[object] | None = None
    try:
        await asyncio.wait_for(blocker_entered.wait(), _WAIT)
        pool.watch = True
        with open_io.use_worker(gated):
            target = asyncio.create_task(
                trace.worker(_PHASE, work, _SECRET, phase=_SECRET, func=_SECRET)
            )
        await asyncio.wait_for(pool.queued.wait(), _WAIT)
        assert pool.target_running is not None and not pool.target_running()
        points["queue_release"] = time.monotonic_ns()
        release_pool.set()
        await asyncio.wait_for(target_entered.wait(), _WAIT)
        # Hold this loop until the real concurrent future completes. A sleep
        # is not needed: readiness comes from the executor, not the loop.
        release_work.set()
        _hold_until(pool.done)
        points["loop_release"] = time.monotonic_ns()
        assert not target.done()
        expected = 333_332_833_333_500_000 if cpu_work else 17
        assert await asyncio.wait_for(target, _WAIT) == expected
    finally:
        release_pool.set()
        release_work.set()
        await prior
        if target is not None and not target.done():
            await target
        pool.shutdown()

    # Nothing writes from the worker or at the individual await. Only finish
    # appends one bounded row on the acquire's caller.
    assert (_rows(output) if output.exists() else []) == before
    trace.finish("ok")
    written = _rows(output)[len(before) :]
    assert [row["stage"] for row in written] == ["cold.summary", "cold.worker"]
    return written[1], points


@pytest.mark.asyncio
async def test_worker_times_discriminate_queue_work_and_caller_delivery(output: Path) -> None:
    cpu, cpu_points = await _shape(output, cpu_work=True)
    wait, wait_points = await _shape(output, cpu_work=False)
    for row, points in ((cpu, cpu_points), (wait, wait_points)):
        assert set(row) == {
            "at",
            "pid",
            "stage",
            "acquire_id",
            "phase",
            "submit_ns",
            "worker_start_ns",
            "worker_end_ns",
            "resume_ns",
            "worker_cpu_ns",
        }
        assert (row["stage"], row["acquire_id"], row["phase"]) == ("cold.worker", _ID, _PHASE)
        assert isinstance(row["at"], float) and type(row["pid"]) is int
        assert all(type(value) is int for key, value in row.items() if key.endswith("_ns"))
        assert (
            row["submit_ns"]
            < points["queue_release"]
            <= row["worker_start_ns"]
            <= points["called"]
            <= row["worker_end_ns"]
            <= points["loop_release"]
            <= row["resume_ns"]
        )
        assert row["worker_cpu_ns"] >= points["body_cpu"] >= 0
    # Compare controlled workloads, not a CPU/wall ratio: host scheduling can
    # stretch even the known CPU-heavy body's wall time considerably.
    assert cpu_points["body_cpu"] > wait["worker_cpu_ns"]
    assert wait["worker_end_ns"] - wait["worker_start_ns"] > wait["worker_cpu_ns"]
    assert _SECRET not in output.read_text()
    assert all("do-not-include-session" not in json.dumps(row) for row in (cpu, wait))


@pytest.mark.asyncio
async def test_worker_preserves_error_and_running_worker_cancellation(output: Path) -> None:
    trace = ColdOpenTrace("synthetic", _ID)
    error = RuntimeError(_SECRET)

    def fail() -> None:
        raise error

    with pytest.raises(RuntimeError) as caught:
        await trace.worker(_PHASE, fail)
    assert caught.value is error
    trace.finish("failed")
    assert [r["stage"] for r in _rows(output)] == ["cold.summary", "cold.worker"]
    assert _SECRET not in output.read_text()

    loop = asyncio.get_running_loop()
    entered, exited, release = asyncio.Event(), asyncio.Event(), threading.Event()
    cancelled = ColdOpenTrace("synthetic", "different-acquire")

    def running() -> None:
        loop.call_soon_threadsafe(entered.set)
        _hold_until(release)
        loop.call_soon_threadsafe(exited.set)

    task = asyncio.create_task(cancelled.worker(_PHASE, running))
    try:
        await asyncio.wait_for(entered.wait(), _WAIT)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not exited.is_set(), "cancel must not join or release a running worker"
        cancelled.finish("cancelled")
    finally:
        release.set()
        await asyncio.wait_for(exited.wait(), _WAIT)
    assert [r["stage"] for r in _rows(output)] == ["cold.summary", "cold.worker", "cold.summary"]


@pytest.mark.asyncio
async def test_unbound_offload_runs_on_the_bounded_open_lane_not_the_default_executor() -> None:
    """A read with no bound worker must not ride the asyncio default executor.

    That executor is process-wide, grows to 32 threads and is shared with every
    ``to_thread`` in the process; the serve-stall dumps found it full of
    ``condensed_reader`` -> ``transcript.from_json`` threads holding the GIL
    away from the loop. ``open_io`` keeps its own lane instead, capped at
    ``_FALLBACK_WORKERS`` however many reads ask at once.
    """
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="not-the-open-lane")
    loop.set_default_executor(pool)
    try:
        on_default = await asyncio.to_thread(lambda: threading.current_thread().name)
        names = await asyncio.gather(
            *(open_io.offload(lambda: threading.current_thread().name) for _ in range(8))
        )
    finally:
        pool.shutdown(wait=True)
    assert on_default.startswith("not-the-open-lane")
    assert all(name.startswith("lop-io-open_") for name in names)
    assert len(set(names)) <= open_io._FALLBACK_WORKERS


@pytest.mark.asyncio
async def test_blocking_offload_never_occupies_the_bounded_parse_lane() -> None:
    """A blocking call must not saturate ``lop-io-open`` against unbound reads.

    ``SessionOwner.locate`` is synchronous by contract and its remote
    implementation is a relay round trip bounded at 5 s; offloaded onto the
    two-worker parse lane, two concurrent remote attaches held both workers and
    every unbound read queued behind them (measured 884-951 ms wait against
    27-72 ms for a bound read).
    """
    loop = asyncio.get_running_loop()
    release = threading.Event()
    # Saturate the blocking lane itself: every worker it owns is held, so the
    # parse lane below is only free if the two lanes really are separate.
    entered = [asyncio.Event() for _ in range(open_io._BLOCKING_WORKERS)]
    names: list[str] = []

    def hold(slot: int) -> str:
        names.append(threading.current_thread().name)
        loop.call_soon_threadsafe(entered[slot].set)
        _hold_until(release)
        return f"blocked-{slot}"

    blockers = [
        asyncio.create_task(open_io.offload_blocking(hold, slot)) for slot in range(len(entered))
    ]
    try:
        for event in entered:
            await asyncio.wait_for(event.wait(), _WAIT)
        started = time.monotonic()
        lane = await asyncio.wait_for(
            open_io.offload(lambda: threading.current_thread().name), timeout=2.0
        )
        elapsed = time.monotonic() - started
        assert lane.startswith("lop-io-open_")
        assert elapsed < 1.0
    finally:
        release.set()
        assert await asyncio.gather(*blockers) == [
            f"blocked-{slot}" for slot in range(len(entered))
        ]
    assert len(names) == open_io._BLOCKING_WORKERS
    assert all(name.startswith("lop-io-block") for name in names)
    assert not any(name.startswith("lop-io-open") for name in names)

    # A parse lane bound by the caller is ignored too: a socket wait must never
    # hold the snapshot lane either.
    async def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("offload_blocking used the bound parse lane")

    with open_io.use_worker(fail_if_called):
        assert await open_io.offload_blocking(lambda: "blocking-lane") == "blocking-lane"


@pytest.mark.asyncio
async def test_blocking_offload_ignores_a_blocked_default_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocked loop default executor must not hold a cold open or create.

    ``test_desktop_cold_worker_trace`` swaps the loop's default executor for a
    one-worker pool parked on an event and requires a cold frame plus a create
    to finish inside 5 s. ``offload_blocking`` is on that path
    (``attach_existing`` -> ``SessionOwner.locate``), so riding
    ``asyncio.to_thread`` made it queue behind the parked worker forever.
    """
    loop = asyncio.get_running_loop()
    release = threading.Event()
    carried: ContextVar[str] = ContextVar("blocking_lane_context", default="unset")
    carried.set("carried")
    with ThreadPoolExecutor(max_workers=1) as blocked, monkeypatch.context() as m:
        m.setattr(loop, "_default_executor", blocked)
        barrier = blocked.submit(release.wait, _WAIT)
        try:
            # The default executor really is parked: anything sent to it queues.
            queued = blocked.submit(lambda: "default")
            assert not queued.done()
            started = time.monotonic()
            name, seen = await asyncio.wait_for(
                open_io.offload_blocking(lambda: (threading.current_thread().name, carried.get())),
                timeout=2.0,
            )
            elapsed = time.monotonic() - started
            assert not queued.done()
            assert name.startswith("lop-io-block")
            assert seen == "carried"
            assert elapsed < 1.0
        finally:
            release.set()
        barrier.result(_WAIT)


def test_blocking_offload_is_joined_by_the_loop_that_shut_down() -> None:
    """A normal loop shutdown still drains a blocking offload it started.

    ``offload_blocking`` no longer queues on the loop's default executor (the
    test above), but the loop's teardown has to keep JOINING its work:
    ``asyncio.run`` awaits ``loop.shutdown_default_executor()`` before it
    returns, and a cold resolve that is mid credential rotation when its viewer
    is cancelled must be persisted before that returns. The real-path proof is
    ``tests/unit/session/test_cold_account_context.py``::
    ``test_normal_loop_shutdown_drains_refresh_after_viewer_cancellation``; this
    pins the primitive it rests on.
    """
    entered, release, joining, drained = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    order: list[str] = []

    def blocked() -> str:
        entered.set()
        _hold_until(release)
        order.append("offload-finished")
        return "drained"

    async def viewer() -> None:
        loop = asyncio.get_running_loop()
        shutdown = loop.shutdown_default_executor

        async def at_shutdown(*args: Any, **kwargs: Any) -> None:
            # Signal the join as soon as the loop is inside it, exactly as the
            # cold-account drain test observes its refresh.
            loop.call_soon(joining.set)
            await shutdown(*args, **kwargs)
            drained.set()

        loop.shutdown_default_executor = at_shutdown  # type: ignore[method-assign]
        task = asyncio.create_task(open_io.offload_blocking(blocked))
        assert await asyncio.to_thread(entered.wait, _WAIT)
        task.cancel()  # the viewer went away; the offload is already running
        with pytest.raises(asyncio.CancelledError):
            await task

    def run() -> None:
        asyncio.run(viewer())
        order.append("loop-returned")

    owner = threading.Thread(target=run, daemon=True)
    owner.start()
    try:
        assert joining.wait(_WAIT), "loop teardown never reached its join"
        assert not drained.is_set(), "loop shutdown escaped the blocking offload it started"
    finally:
        release.set()
    owner.join(_WAIT)
    assert not owner.is_alive()
    # The offload finished BEFORE ``asyncio.run`` returned, not after it.
    assert order == ["offload-finished", "loop-returned"]


@pytest.mark.asyncio
async def test_worker_trace_fails_open_and_does_not_sample_unscoped_opens(
    output: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bad_clock() -> int:
        raise OSError("synthetic dead clock")

    for clock in ("monotonic_ns", "thread_time_ns"):
        trace = ColdOpenTrace("synthetic", _ID)
        proxy = SimpleNamespace(
            time=time.time,
            monotonic=time.monotonic,
            monotonic_ns=time.monotonic_ns,
            thread_time_ns=time.thread_time_ns,
        )
        setattr(proxy, clock, bad_clock)
        with monkeypatch.context() as m:
            m.setattr(open_trace, "time", proxy)
            assert await trace.worker(_PHASE, lambda: 23) == 23
            trace.finish("ok")
    unscoped = ColdOpenTrace("synthetic")
    assert await unscoped.worker(_PHASE, lambda: 27) == 27
    unscoped.finish("ok")
    assert [r["stage"] for r in _rows(output)] == ["cold.summary"] * 3

    real_mark = open_trace.mark

    def broken_sink(stage: str, *args: Any, **kwargs: Any) -> None:
        if stage == "cold.worker":
            raise OSError("synthetic unwritable sink")
        real_mark(stage, *args, **kwargs)

    trace = ColdOpenTrace("synthetic", _ID)
    monkeypatch.setattr(open_trace, "mark", broken_sink)
    assert await trace.worker(_PHASE, lambda: 29) == 29
    trace.finish("ok")
    assert [r["stage"] for r in _rows(output)] == ["cold.summary"] * 4
