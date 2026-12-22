"""The discovery record's disk I/O never runs on a session runtime's loops.

Every arm parks the staged write the way a saturated disk (or a relay restart
holding the admission fence) does, then checks two things: the event loop stays
responsive, and what reaches the disk is still ordered and still durable where a
caller depends on it.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from local_operator.session.runtime import registry, restart_fence
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.runtime.types import SessionRecord
from tests.e2e.harness import ScriptedStream, build_session, text_turn

#: How long a parked write stays parked when nothing releases it: long enough to
#: be unmistakable, short enough that a tree which blocks FAILS instead of hangs.
_PARK_S = 1.5


class _Disk:
    """``registry._staged_write`` with a gate in front and a log behind."""

    def __init__(self) -> None:
        self.open = threading.Event()
        self.open.set()
        self.entered = threading.Event()
        self.payloads: list[dict[str, Any]] = []
        self.threads: list[str] = []
        self._real = registry._staged_write

    def write(self, target: Path, payload: Any, *, prefix: str) -> None:
        self.entered.set()
        self.open.wait(_PARK_S)
        self.threads.append(threading.current_thread().name)
        self._real(target, payload, prefix=prefix)
        self.payloads.append(payload)

    def park(self) -> None:
        self.entered.clear()
        self.open.clear()


@pytest.fixture
def disk(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Disk]:
    gate = _Disk()
    monkeypatch.setattr(registry, "_staged_write", gate.write)
    yield gate
    gate.open.set()


def _publisher(root: Path) -> registry.RecordPublisher:
    record = SessionRecord(
        pid=4242,
        session_id="synthrecord1",
        kind="daemon",
        conversation_name="",
        cwd="",
        model_label="",
        control_port=1,
        control_key="synthetic",
    )
    return registry.RecordPublisher(record, root, background=True)


def _full_disk(*_args: Any, **_kwargs: Any) -> None:
    raise OSError("disk full")


def _on_disk(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def test_a_burst_during_a_slow_write_lands_as_its_last_state(tmp_path: Path, disk: _Disk) -> None:
    """Ordering: the file only moves forward, and the backlog is one write."""
    publisher = _publisher(tmp_path)
    try:
        disk.payloads.clear()
        disk.park()
        started = time.monotonic()
        publisher.heartbeat(busy=True, waiting_on=1)
        assert disk.entered.wait(5), "the write never reached the writer thread"
        for count in range(2, 20):
            publisher.heartbeat(waiting_on=count)
        publisher.heartbeat(busy=False)
        assert time.monotonic() - started < _PARK_S, "an update waited for the disk"
        disk.open.set()
        publisher.settled().result(timeout=5)
        assert [(p["busy"], p["waiting_on"]) for p in disk.payloads] == [(True, 1), (False, 19)]
        assert _on_disk(publisher.path)["waiting_on"] == 19
    finally:
        disk.open.set()
        publisher.close()


def test_the_beat_is_stamped_when_reported_not_when_the_disk_let_it_through(
    tmp_path: Path, disk: _Disk
) -> None:
    """A write that sat for a minute must not claim the owner was alive at its end."""
    publisher = _publisher(tmp_path)
    try:
        disk.park()
        publisher.heartbeat()
        assert disk.entered.wait(5)
        time.sleep(0.3)
        released = time.time()
        disk.open.set()
        publisher.settled().result(timeout=5)
        assert _on_disk(publisher.path)["heartbeat_at"] <= released - 0.25
    finally:
        disk.open.set()
        publisher.close()


def test_a_failed_write_releases_its_waiters_and_the_next_one_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publisher = _publisher(tmp_path)
    real = registry._staged_write

    try:
        monkeypatch.setattr(registry, "_staged_write", _full_disk)
        publisher.heartbeat(waiting_on=3)
        publisher.settled().result(timeout=5)
        monkeypatch.setattr(registry, "_staged_write", real)
        publisher.heartbeat()
        publisher.settled().result(timeout=5)
        assert _on_disk(publisher.path)["waiting_on"] == 3
    finally:
        publisher.close()


def test_an_unserialisable_record_releases_its_waiters_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure can come before the disk is reached; a turn must not park on it."""
    publisher = _publisher(tmp_path)
    attempts: list[int] = []

    def refuse(self: SessionRecord) -> dict[str, Any]:
        attempts.append(1)
        raise TypeError("not serialisable")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(SessionRecord, "to_json", refuse)
            publisher.heartbeat(waiting_on=3)
            publisher.settled().result(timeout=5)
            time.sleep(0.1)
            assert len(attempts) == 1, "the writer spun on a write that cannot succeed"
        publisher.heartbeat()
        publisher.settled().result(timeout=5)
        assert _on_disk(publisher.path)["waiting_on"] == 3
    finally:
        publisher.close()


def test_a_writer_that_cannot_start_writes_inline_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disk: _Disk
) -> None:
    """One ``can't start new thread`` used to end every later write and park every
    ``settled()`` waiter: a turn admission waiting there holds the restart fence."""
    publisher = _publisher(tmp_path)
    real = threading.Thread.start
    refused: list[str] = []

    def start(self: threading.Thread) -> None:
        if self.name == "lop-record-writer" and len(refused) < 2:
            refused.append(self.name)
            raise RuntimeError("can't start new thread")
        real(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    try:
        disk.threads.clear()
        publisher.heartbeat(busy=True)
        publisher.settled().result(timeout=5)
        assert _on_disk(publisher.path)["busy"] is True
        # Refused again, and this time the disk refuses too: still nobody parks.
        with monkeypatch.context() as patch:
            patch.setattr(registry, "_staged_write", _full_disk)
            publisher.heartbeat(waiting_on=3)
            publisher.settled().result(timeout=5)
        # Threads are available again: the write goes back off the caller's loop.
        publisher.heartbeat(busy=False)
        publisher.settled().result(timeout=5)
        on_disk = _on_disk(publisher.path)
        assert (on_disk["busy"], on_disk["waiting_on"]) == (False, 3)
        assert len(refused) == 2
        assert disk.threads == [threading.current_thread().name, "lop-record-writer"]
    finally:
        publisher.close()


def test_close_wins_over_a_requested_write_and_strands_no_waiter(
    tmp_path: Path, disk: _Disk
) -> None:
    publisher = _publisher(tmp_path)
    disk.park()
    publisher.heartbeat(waiting_on=1)
    assert disk.entered.wait(5)
    publisher.heartbeat(waiting_on=2)
    waiter = publisher.settled()
    disk.open.set()
    publisher.close()
    waiter.result(timeout=5)
    publisher.heartbeat(waiting_on=3)
    publisher.settled().result(timeout=5)
    assert not publisher.path.exists()


@asynccontextmanager
async def _rig(directory: Path) -> AsyncIterator[tuple[Any, ServingSessionHandle, RuntimeServer]]:
    """A real Session, the production handle and a listening in-process server."""
    directory.mkdir(parents=True, exist_ok=True)
    session = build_session(directory, ScriptedStream([text_turn("reply")]))
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(directory))
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    try:
        yield session, handle, server
    finally:
        await server.aclose()
        await session.dispose()


async def _longest_gap(during: Any) -> float:
    """The longest time the loop went without running a ready callback."""
    gaps: list[float] = []

    async def tick() -> None:
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.01)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    ticker = asyncio.create_task(tick())
    try:
        await asyncio.sleep(0.05)
        await during()
        await asyncio.sleep(0.05)
    finally:
        ticker.cancel()
        await asyncio.gather(ticker, return_exceptions=True)
    return max(gaps)


@pytest.mark.asyncio
async def test_the_loop_keeps_running_while_the_record_write_is_stuck(
    tmp_path: Path, disk: _Disk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The heartbeat AND a transition, with the disk parked under both."""
    import local_operator.session.runtime.server as server_module

    monkeypatch.setattr(server_module, "HEARTBEAT_INTERVAL_S", 0.05)
    async with _rig(tmp_path / "s") as (_session, _handle, server):

        async def stuck() -> None:
            disk.park()
            server.set_waiting(7)
            await asyncio.sleep(0.3)
            assert disk.entered.is_set(), "nothing was written, so nothing was proven"
            disk.open.set()

        gap = await _longest_gap(stuck)
        assert gap < _PARK_S * 0.8, f"the loop was held {gap:.2f}s by a record write"
        assert "MainThread" not in disk.threads[1:], "a write after boot ran on the loop"


@pytest.mark.asyncio
async def test_a_busy_edge_behind_an_exclusive_restart_does_not_hold_the_loop(
    tmp_path: Path,
) -> None:
    """The fence wait moves off the loop too, and still orders the write."""
    async with _rig(tmp_path / "s") as (_session, _handle, server):
        root = server._publisher._root  # type: ignore[union-attr]
        held, release = threading.Event(), threading.Event()

        def restart() -> None:
            # Lets go by itself, so a tree that locks on the loop fails below
            # instead of hanging the suite.
            with restart_fence.exclusive(root, timeout_s=1.0):
                held.set()
                release.wait(_PARK_S)

        holder = threading.Thread(target=restart, daemon=True)
        holder.start()
        assert await asyncio.to_thread(held.wait, 5)
        started = time.monotonic()
        server.set_busy(True)
        assert time.monotonic() - started < _PARK_S * 0.8, "the loop waited for the fence"
        assert _on_disk(server.record_path)["busy"] is False
        release.set()
        settled = server.record_settled()
        assert settled is not None
        await asyncio.wait_for(asyncio.wrap_future(settled), 5)
        assert _on_disk(server.record_path)["busy"] is True


@pytest.mark.asyncio
async def test_a_turn_crosses_the_fence_only_behind_a_durable_busy_record(
    tmp_path: Path, disk: _Disk
) -> None:
    """Off-loop must not mean "released early": a relay restart re-reads the disk."""
    async with _rig(tmp_path / "s") as (session, handle, server):
        crossed: list[bool] = []
        refresh = session._refresh_context_metadata

        async def after_admission() -> None:
            crossed.append(_on_disk(server.record_path)["busy"])
            await refresh()

        session._refresh_context_metadata = after_admission
        disk.park()
        turn = asyncio.create_task(handle.prompt("hello", wait_complete=True))
        assert await asyncio.to_thread(disk.entered.wait, 5)
        await asyncio.sleep(0.1)
        assert not crossed, "the turn crossed with its busy record still unwritten"
        with pytest.raises(restart_fence.AdmissionConflict):
            with restart_fence.exclusive(session._config_dir, timeout_s=0.0):
                pass
        disk.open.set()
        await asyncio.wait_for(turn, 20)
        assert crossed and crossed[0] is True
