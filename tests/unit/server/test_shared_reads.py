"""``SharedReads``: one run at a time per key, and never an answer older than the ask."""

from __future__ import annotations

import asyncio

import pytest

from local_operator.server.utils.shared_reads import SharedReads

pytestmark = pytest.mark.asyncio


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def test_late_callers_share_the_next_run_not_the_one_under_way() -> None:
    reads = SharedReads()
    gates: list[asyncio.Event] = []
    active = peak = 0

    async def read() -> int:
        nonlocal active, peak
        gate = asyncio.Event()
        gates.append(gate)
        number = len(gates)
        active += 1
        peak = max(peak, active)
        await gate.wait()
        active -= 1
        return number

    first = asyncio.ensure_future(reads.run("k", read))
    await _settle()
    late = [asyncio.ensure_future(reads.run("k", read)) for _ in range(5)]
    await _settle()
    assert len(gates) == 1  # the late five queued; none started a second run
    gates[0].set()
    await _settle()
    assert await first == 1
    gates[1].set()
    assert await asyncio.gather(*late) == [2] * 5
    assert len(gates) == 2 and peak == 1
    assert not reads._running and not reads._queued


async def test_a_failure_or_a_hang_up_does_not_strand_the_next_caller() -> None:
    reads = SharedReads()
    gate = asyncio.Event()

    async def failing() -> int:
        await gate.wait()
        raise OSError("disk")

    async def working() -> int:
        return 7

    first = asyncio.ensure_future(reads.run("k", failing))
    await _settle()
    gone = asyncio.ensure_future(reads.run("k", working))
    stays = asyncio.ensure_future(reads.run("k", working))
    await _settle()
    gone.cancel()
    gate.set()
    with pytest.raises(OSError):
        await first
    assert await stays == 7
    assert await reads.run("k", working) == 7
    assert not reads._running and not reads._queued


async def test_bounded_reads_withdraw_abandoned_queue_but_hold_dispatched_slots() -> None:
    reads = SharedReads(concurrency=1)
    started = asyncio.Event()
    finish = asyncio.Event()
    calls: list[str] = []

    async def block() -> None:
        started.set()
        await finish.wait()

    async def record(label: str) -> None:
        calls.append(label)

    first = asyncio.create_task(reads.run("a", block))
    await started.wait()
    # Simulate a worker already doing blocking I/O. Losing its last caller must
    # not free the slot early, and a retry must not join abandoned queued work.
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    abandoned = asyncio.create_task(reads.run("b", lambda: record("abandoned")))
    same_key = asyncio.create_task(reads.run("a", lambda: record("also abandoned")))
    await _settle()
    assert not calls
    for task in (abandoned, same_key):
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    live = asyncio.create_task(reads.run("b", lambda: record("retry")))
    peer = asyncio.create_task(reads.run("b", lambda: record("duplicate")))
    await _settle()
    assert not calls
    peer.cancel()
    finish.set()
    await live
    with pytest.raises(asyncio.CancelledError):
        await peer
    assert calls == ["retry"]
    assert not reads._queued and not reads._running and not reads._waiters
