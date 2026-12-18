"""Bounded, fair wake dispatch regressions using the real asyncio sweeper.

All launch boundaries are synthetic: ``_engage_one``/``engage_runtime`` are
replaced, never a process.  Structural task counts and events replace wall
clock latency assertions so the cells remain stable under host load.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.wakes import supervisor as sup
from local_operator.wakes.store import write_entry
from local_operator.wakes.supervisor import _due_sessions, fire_due_wakes, serve

NOW = 1_800_000_000_000


def _entry(due: int) -> dict[str, Any]:
    return {
        "schema": 1,
        "cwd": "",
        "schedules": [{"id": "w1", "message": "check", "next_due_at": due}],
    }


def _retry(
    due: int,
    *,
    attempts: int = 1,
    state: str = "retrying",
    eligible_ms: int | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "occurrence_ms": due,
        "attempts": attempts,
        "state": state,
        "next_attempt_ms": NOW - 1_000 if eligible_ms is None else eligible_ms,
    }
    if state == "live-stalled":
        record.pop("attempts")
        record.pop("next_attempt_ms")
    return record


def _monitor(due: int, monitor_id: str = "m1") -> dict[str, Any]:
    return {
        "cwd": "",
        "monitors": [
            {
                "id": monitor_id,
                "name": "watch",
                "tool": "bash",
                "arguments": {"command": "date -u"},
                "every_ms": 60_000,
                "created_at": 1,
                "next_due_at": due,
            }
        ],
    }


def test_fresh_first_attempt_beats_an_older_young_retry() -> None:
    fresh_due = NOW - 1_000
    young_due = NOW - 100_000
    rows = _due_sessions(
        {"fresh": _entry(fresh_due), "young": _entry(young_due)},
        NOW,
        deliveries={"young": _retry(young_due)},
    )
    assert [row[0] for row in rows] == ["fresh", "young"]


def test_fresh_and_aged_lanes_each_get_a_slot_and_young_retries_only_fill() -> None:
    aged_due = NOW - 200_000
    young_due = NOW - 50_000
    rows = _due_sessions(
        {
            "fresh-a": _entry(NOW - 1_000),
            "fresh-b": _entry(NOW - 2_000),
            "aged": _entry(aged_due),
            "young": _entry(young_due),
        },
        NOW,
        deliveries={
            "aged": _retry(aged_due, eligible_ms=aged_due),
            "young": _retry(young_due),
        },
    )
    assert [row[0] for row in rows[:2]] == ["fresh-b", "aged"]
    assert rows[-1][0] == "young"


def test_live_stalled_is_immediately_aged_and_ties_use_stable_session_ids() -> None:
    stalled_due = NOW - 1_000
    rows = _due_sessions(
        {
            "fresh": _entry(NOW - 500),
            "stalled": _entry(stalled_due),
            "tie-b": _entry(NOW - 2_000),
            "tie-a": _entry(NOW - 2_000),
        },
        NOW,
        deliveries={"stalled": _retry(stalled_due, state="live-stalled")},
    )
    # The fresh lane's oldest row wins the first slot; the live-stalled owed
    # row wins the second despite being younger than WAKE_DEADLINE_S.
    assert [row[0] for row in rows[:2]] == ["tie-a", "stalled"]
    assert [row[0] for row in rows if row[0].startswith("tie-")] == ["tie-a", "tie-b"]


@pytest.mark.parametrize("producer", ["monitor", "spooled", "triggers"])
def test_non_wake_producers_are_not_reclassified_by_the_wake_ledger(producer: str) -> None:
    older_due = NOW - 2_000
    newer_due = NOW - 1_000
    records: dict[str, dict[str, Any]]
    if producer == "monitor":
        records = {"older": _monitor(older_due), "newer": _monitor(newer_due)}
    else:
        records = {
            "older": {"cwd": "", "noted_at_ms": older_due, "attempts": 0},
            "newer": {"cwd": "", "noted_at_ms": newer_due, "attempts": 0},
        }

    def due(deliveries: dict[str, dict[str, Any]] | None = None) -> list[tuple[str, str, int]]:
        if producer == "monitor":
            return _due_sessions({}, NOW, monitors=records, deliveries=deliveries)
        if producer == "spooled":
            return _due_sessions({}, NOW, spooled=records, deliveries=deliveries)
        return _due_sessions({}, NOW, triggers=records, deliveries=deliveries)

    baseline = due()
    # This ledger entry matches the newer non-wake row's timestamp.  It must
    # not turn that row into an aged wake retry or change its own backoff.
    ledger = {"newer": _retry(newer_due, attempts=4)}
    assert due(ledger) == baseline


async def _turns_until(predicate, turns: int = 100) -> None:
    for _ in range(turns):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition did not settle within bounded loop turns")


@pytest.mark.asyncio
async def test_one_free_slot_alternates_fresh_and_aged_across_dispatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    blocker_release = asyncio.Event()
    fresh_done = asyncio.Event()
    aged_done = asyncio.Event()

    async def fake_engage(
        config_dir: Path,
        session_id: str,
        cwd: str,
        due_ms: int,
        now_ms: int | None,
        semaphore: asyncio.Semaphore,
        **kwargs: Any,
    ) -> bool:
        calls.append(session_id)
        if session_id == "blocker":
            await blocker_release.wait()
        elif session_id == "fresh":
            fresh_done.set()
        elif session_id == "aged":
            aged_done.set()
        return True

    monkeypatch.setattr(sup, "_engage_one", fake_engage)
    sweeper = sup._Sweeper(now_ms=NOW)
    aged_due = NOW - 200_000
    index = {"fresh": _entry(NOW - 1_000), "aged": _entry(aged_due)}
    deliveries = {"aged": _retry(aged_due, eligible_ms=aged_due)}
    try:
        assert sweeper.engage(tmp_path, "blocker", "", NOW, NOW, schedule_id="goal")
        # One active probe/engagement leaves exactly one dispatch slot.
        assert sweeper.sweep(tmp_path, index, NOW, deliveries=deliveries) == 1
        await asyncio.wait_for(fresh_done.wait(), timeout=2)
        await _turns_until(lambda: sweeper.in_flight == 1)
        assert calls == ["blocker", "fresh"]

        # Continuous fresh work must not starve the aged owed lane on the next
        # dispatch sequence, even when the new fresh row is older by due time.
        index = {"fresh-new": _entry(NOW - 500_000), "aged": _entry(aged_due)}
        assert sweeper.sweep(tmp_path, index, NOW, deliveries=deliveries) == 1
        await asyncio.wait_for(aged_done.wait(), timeout=2)
        assert calls == ["blocker", "fresh", "aged"]
    finally:
        blocker_release.set()
        await sweeper.drain()
        await sweeper.shutdown()


@pytest.mark.asyncio
async def test_large_backlog_creates_only_two_active_tasks_and_zero_waiters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = asyncio.Event()

    async def fake_engage(*args: Any, **kwargs: Any) -> bool:
        await release.wait()
        return True

    monkeypatch.setattr(sup, "_engage_one", fake_engage)
    sweeper = sup._Sweeper(now_ms=NOW)
    index = {f"session-{i:02d}": _entry(NOW - 10_000 + i) for i in range(20)}
    before = set(asyncio.all_tasks())
    try:
        assert sweeper.sweep(tmp_path, index, NOW) == 2
        created = set(asyncio.all_tasks()) - before
        assert sweeper.in_flight == 2
        assert len(created) == 2
        assert created == set(sweeper._in_flight.values())
    finally:
        release.set()
        await sweeper.drain()
        await sweeper.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("producer", ["monitor", "spooled", "triggers"])
async def test_full_capacity_defers_non_wake_rows_without_an_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, producer: str
) -> None:
    calls: list[str] = []
    release = asyncio.Event()

    async def fake_engage(
        config_dir: Path,
        session_id: str,
        cwd: str,
        due_ms: int,
        now_ms: int | None,
        semaphore: asyncio.Semaphore,
        **kwargs: Any,
    ) -> bool:
        calls.append(session_id)
        if session_id.startswith("blocker"):
            await release.wait()
            return True
        if kwargs.get("on_outcome") is not None:
            kwargs["on_outcome"]("failed")
        return False

    monkeypatch.setattr(sup, "_engage_one", fake_engage)
    sweeper = sup._Sweeper(now_ms=NOW)
    due = NOW - 1_000
    if producer == "monitor":
        records = {"deferred": _monitor(due)}
    else:
        records = {
            "deferred": {
                "cwd": "",
                "noted_at_ms": due,
                "attempts": 3,
                "next_attempt_ms": NOW - 1_000,
            }
        }
    original = repr(records)
    kwargs = {"monitors" if producer == "monitor" else producer: records}
    try:
        assert sweeper.engage(tmp_path, "blocker-a", "", NOW, NOW)
        assert sweeper.engage(tmp_path, "blocker-b", "", NOW, NOW)
        assert sweeper.sweep(tmp_path, {}, NOW, **kwargs) == 0
        await asyncio.sleep(0)
        assert calls == ["blocker-a", "blocker-b"]
        assert repr(records) == original
        assert sweeper.in_flight == 2
    finally:
        release.set()
        await sweeper.drain()
        await sweeper.shutdown()


def _write_due_sessions(
    root: Path, count: int, *, prefix: str = "session", now_ms: int = NOW
) -> None:
    for i in range(count):
        session_id = f"{prefix}-{i}"
        directory = root / "sessions" / session_id
        directory.mkdir(parents=True, exist_ok=True)
        from local_operator.resume import TRANSCRIPT_NAME

        (directory / TRANSCRIPT_NAME).write_text("", encoding="utf-8")
        write_entry(
            root,
            session_id,
            cwd=str(root),
            schedules=[{"id": "w1", "message": "check", "next_due_at": now_ms - 5_000 + i}],
        )


@pytest.mark.asyncio
async def test_full_capacity_leaves_durable_attempts_and_backoff_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.wakes import deliveries, spooled

    due = NOW - 1_000
    deliveries.note_failure(tmp_path, "wake-deferred", due, error="prior", now_ms=NOW - 20_000)
    spooled.note_spooled_turn(tmp_path, "spool-deferred", now_ms=due)
    monkeypatch.setattr(spooled, "_now_ms", lambda: NOW - 20_000)
    spooled.note_attempt(tmp_path, "spool-deferred", error="prior")
    wake_before = deliveries.read_delivery(tmp_path, "wake-deferred")
    spool_before = spooled.read_spooled_turn(tmp_path, "spool-deferred")
    assert wake_before is not None and spool_before is not None
    spool_rows = spooled.read_spooled(tmp_path)
    release = asyncio.Event()
    calls: list[str] = []

    async def fake_engage(
        config_dir: Path,
        session_id: str,
        cwd: str,
        due_ms: int,
        now_ms: int | None,
        semaphore: asyncio.Semaphore,
        **kwargs: Any,
    ) -> bool:
        calls.append(session_id)
        if session_id.startswith("blocker"):
            await release.wait()
            return True
        if session_id == "wake-deferred":
            deliveries.note_failure(
                config_dir, session_id, due_ms, error="new", now_ms=NOW - 20_000
            )
        if kwargs.get("on_outcome") is not None:
            kwargs["on_outcome"]("failed")
        return False

    monkeypatch.setattr(sup, "_engage_one", fake_engage)
    sweeper = sup._Sweeper(now_ms=NOW)
    try:
        assert sweeper.engage(tmp_path, "blocker-a", "", NOW, NOW)
        assert sweeper.engage(tmp_path, "blocker-b", "", NOW, NOW)
        launched = sweeper.sweep(
            tmp_path,
            {"wake-deferred": _entry(due)},
            NOW,
            deliveries=deliveries.read_deliveries(tmp_path),
            spooled=spool_rows,
        )
        for _ in range(10):
            await asyncio.sleep(0)
        assert deliveries.read_delivery(tmp_path, "wake-deferred") == wake_before
        assert spooled.read_spooled_turn(tmp_path, "spool-deferred") == spool_before
        assert calls == ["blocker-a", "blocker-b"]
        assert launched == 0
    finally:
        release.set()
        await sweeper.drain()


@pytest.mark.asyncio
async def test_fire_due_wakes_drains_deferred_batches_without_duplicate_occurrences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_due_sessions(tmp_path, 5)
    calls: list[str] = []
    batch_sizes: list[int] = []

    async def fake_launch(session_id: str, *args: Any, **kwargs: Any) -> None:
        calls.append(session_id)
        await asyncio.sleep(0)

    async def no_live(config_dir: Path, session_id: str) -> bool:
        return False

    real_sweep = sup._Sweeper.sweep

    def observing_sweep(self: sup._Sweeper, *args: Any, **kwargs: Any) -> int:
        launched = real_sweep(self, *args, **kwargs)
        batch_sizes.append(self.in_flight)
        return launched

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", fake_launch)
    monkeypatch.setattr(sup, "_has_live_runtime", no_live)
    monkeypatch.setattr(sup._Sweeper, "sweep", observing_sweep)

    assert await asyncio.wait_for(fire_due_wakes(tmp_path, now_ms=NOW), timeout=10) == 5
    assert sorted(calls) == [f"session-{i}" for i in range(5)]
    assert len(calls) == len(set(calls))
    assert batch_sizes and max(batch_sizes) <= 2


@pytest.mark.asyncio
async def test_serve_once_shares_the_multi_batch_diagnostic_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_due_sessions(tmp_path, 5, prefix="once", now_ms=int(time.time() * 1000))
    calls: list[str] = []
    batch_sizes: list[int] = []

    async def fake_launch(session_id: str, *args: Any, **kwargs: Any) -> None:
        calls.append(session_id)
        await asyncio.sleep(0)

    async def no_live(config_dir: Path, session_id: str) -> bool:
        return False

    real_sweep = sup._Sweeper.sweep

    def observing_sweep(self: sup._Sweeper, *args: Any, **kwargs: Any) -> int:
        launched = real_sweep(self, *args, **kwargs)
        batch_sizes.append(self.in_flight)
        return launched

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", fake_launch)
    monkeypatch.setattr(sup, "_has_live_runtime", no_live)
    monkeypatch.setattr(sup._Sweeper, "sweep", observing_sweep)

    assert await asyncio.wait_for(serve(tmp_path, once=True), timeout=10) == 0
    assert sorted(calls) == [f"once-{i}" for i in range(5)]
    assert len(calls) == len(set(calls))
    assert batch_sizes and max(batch_sizes) <= 2


@pytest.mark.asyncio
async def test_diagnostic_drain_terminates_on_live_and_failed_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_due_sessions(tmp_path, 3, prefix="cold")
    _write_due_sessions(tmp_path, 1, prefix="live")
    _write_due_sessions(tmp_path, 1, prefix="failed")
    calls: list[str] = []

    async def fake_launch(session_id: str, *args: Any, **kwargs: Any) -> None:
        calls.append(session_id)
        if session_id == "failed-0":
            raise TimeoutError("synthetic engage failure")

    async def live_only(config_dir: Path, session_id: str) -> bool:
        return session_id == "live-0"

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", fake_launch)
    monkeypatch.setattr(sup, "_has_live_runtime", live_only)

    assert await asyncio.wait_for(fire_due_wakes(tmp_path, now_ms=NOW), timeout=10) == 3
    assert sorted(call for call in calls if call.startswith("cold-")) == [
        "cold-0",
        "cold-1",
        "cold-2",
    ]
    assert calls.count("failed-0") == 1
    assert "live-0" not in calls


@pytest.mark.asyncio
async def test_shutdown_cancels_active_tasks_only_and_never_deferred_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[str] = []
    cancelled: list[str] = []
    all_started = asyncio.Event()

    async def fake_engage(
        config_dir: Path,
        session_id: str,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        started.append(session_id)
        if len(started) == 2:
            all_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(session_id)
            raise
        return True

    monkeypatch.setattr(sup, "_engage_one", fake_engage)
    sweeper = sup._Sweeper(now_ms=NOW)
    index = {f"session-{i}": _entry(NOW - 5_000 + i) for i in range(4)}
    assert sweeper.sweep(tmp_path, index, NOW) == 2
    await asyncio.wait_for(all_started.wait(), timeout=1)
    active = set(started)
    await sweeper.shutdown()
    assert set(cancelled) == active
    assert len(started) == 2
    assert sweeper.in_flight == 0
