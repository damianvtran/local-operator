"""Bounded, fair wake dispatch regressions using the real asyncio sweeper.

All launch boundaries are synthetic: ``_engage_one``/``engage_runtime`` are
replaced, never a process.  Structural task counts and events replace wall
clock latency assertions so the cells remain stable under host load.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from local_operator.wakes import spooled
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


# --------------------------------------------------------------------------
# Rows that never advance must not pin the dispatch slots (2026-12-19).
#
# #5445 bounded dispatch to ``_MAX_CONCURRENT_ENGAGES`` ACTIVE tasks but kept
# oldest-first ordering.  A live-owned session or a failing poison monitor
# leaves its due time untouched, so it stayed the OLDEST due row and took both
# slots on every 10 s sweep: on the operator's machine "started a runtime" fell
# from 10-19 per 30 min to 0 for 5 h, then 28 sessions (25 of them > 1 h late)
# were dispatched in one burst when the heads cleared.  Existing cells only
# used failing rows that eventually settle or back off, never rows that NEVER
# advance, which is why none of them noticed.
# --------------------------------------------------------------------------

SLICE_MS = int(sup.SLICE_S * 1000)
HOUR_MS = 3_600_000


async def _inline_spool_write(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run the engage task's spool write inline instead of on a worker thread.

    Production's ``await_spool_write`` ships the write to an OS thread and joins
    it so a cancelled engagement cannot orphan a submitted write.  That join
    makes how long an engagement holds its slot depend on thread latency, while
    the cells below count slot occupancy in zero-length loop turns
    (``_turns_until`` and the ``sweep(settle=False)`` loops).  A fast box
    usually wins that race and a loaded CI runner does not (merge gate run
    50464613669, ``test (3.13, 0)``: two cells saw slots still pinned after
    their turn budget).  Dispatch order is the only thing under test and it does
    not depend on the thread, so this runs the same function synchronously and
    returns its result: the turn counts are then fixed by the loop alone, with no
    OS scheduler in them.  The join/cancellation contract itself is covered where
    ``await_spool_write`` lives.
    """
    return function(*args, **kwargs)


class _Fleet:
    """Drive the REAL ``_Sweeper.sweep`` once per slice over synthetic rows.

    Only the launch boundary (``_engage_one``) is replaced.  ``stuck`` wake rows
    model every row that never advances (a live-owned session): the engage
    reports ``live`` and leaves the schedule alone, so the row is due again on
    the next sweep.  ``poison`` adds a monitor row whose engage always fails
    and never advances its counters.  Every other row "settles": engaging it
    advances its schedule, so it leaves the index like a started runtime would.
    """

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        stuck: dict[str, int] | None = None,
        fresh: dict[str, int] | None = None,
        aged: dict[str, int] | None = None,
        poison: bool = False,
        engage_turns: int = 1,
        step_ms: int = SLICE_MS,
        failing_monitors: dict[str, int] | None = None,
    ) -> None:
        self.config_dir = tmp_path
        self.stuck = set(stuck or {})
        self.fresh = set(fresh or {})
        self.step_ms = step_ms
        self.failing_monitors = set(failing_monitors or {})
        due_by_id = {**(stuck or {}), **(fresh or {}), **(aged or {})}
        self.index = {sid: _entry(due) for sid, due in due_by_id.items()}
        self.monitors = {"poison": _monitor(NOW - 5 * 24 * HOUR_MS)} if poison else {}
        for sid, due in (failing_monitors or {}).items():
            self.monitors[sid] = _monitor(due)
        # An ``aged`` row is an owed retry whose backoff expired long ago.
        self.deliveries = {sid: _retry(due, eligible_ms=due) for sid, due in (aged or {}).items()}
        self.engage_turns = engage_turns
        self.release = asyncio.Event()
        self.calls: list[tuple[int, str]] = []
        self.running: set[tuple[str, int]] = set()
        self.duplicates: list[tuple[str, int]] = []
        self.peak = 0
        self.sweep_no = 0
        monkeypatch.setattr(sup, "_engage_one", self._engage)
        # ``engage()`` imports this at call time, so patching the module
        # attribute is what its engage task sees.
        monkeypatch.setattr(spooled, "await_spool_write", _inline_spool_write)
        monkeypatch.setattr(sup, "_session_exists", lambda *_args: True)
        monkeypatch.setattr(sup, "_monitor_backoff", sup._MonitorBackoff())
        self.sweeper = sup._Sweeper(now_ms=NOW)

    @property
    def due_rows(self) -> int:
        return len(self.index) + len(self.monitors)

    async def _engage(
        self,
        config_dir: Path,
        session_id: str,
        cwd: str,
        due_ms: int,
        now_ms: int | None,
        semaphore: asyncio.Semaphore,
        **kwargs: Any,
    ) -> bool:
        key = (session_id, due_ms)
        # An assert here would be swallowed by the engage belt as a "raised"
        # outcome, so record and let the test assert.
        if key in self.running:
            self.duplicates.append(key)
        self.running.add(key)
        self.peak = max(self.peak, len(self.running))
        self.calls.append((self.sweep_no, session_id))
        try:
            if session_id.startswith("blocker"):
                await self.release.wait()
                return True
            for _ in range(self.engage_turns):
                await asyncio.sleep(0)
            outcome = kwargs["on_outcome"]
            if session_id == "poison" or session_id in self.failing_monitors:
                outcome("failed")
                return False
            if session_id in self.stuck:
                outcome("live")
                return False
            self.index.pop(session_id, None)
            outcome("started")
            return True
        finally:
            self.running.discard(key)

    async def sweep(self, *, settle: bool = True) -> int:
        moment = NOW + self.sweep_no * self.step_ms
        self.sweeper._now_ms = moment
        free = sup._MAX_CONCURRENT_ENGAGES - self.sweeper.in_flight
        launched = self.sweeper.sweep(
            self.config_dir,
            self.index,
            moment,
            deliveries=self.deliveries,
            monitors=self.monitors,
        )
        # Active dispatch: a sweep creates tasks only for FREE slots, never a
        # waiter queue behind the semaphore (what #5445 removed).
        assert launched <= free
        assert self.sweeper.in_flight <= sup._MAX_CONCURRENT_ENGAGES
        if settle:
            # Held slots (goal engagements parked on ``release``) stay occupied.
            await _turns_until(lambda: self.sweeper.in_flight == self.held(), turns=500)
        else:
            await asyncio.sleep(0)
        self.sweep_no += 1
        return launched

    def held(self) -> int:
        return sum(1 for session_id, _due in self.running if session_id.startswith("blocker"))

    def sweeps_of(self, session_id: str) -> list[int]:
        return [sweep for sweep, sid in self.calls if sid == session_id]

    def served_within(self, ids: set[str]) -> int | None:
        """Sweeps used until every id has been engaged, or ``None`` if some never were."""
        firsts = [min(self.sweeps_of(sid), default=None) for sid in ids]
        if any(first is None for first in firsts):
            return None
        return max(first for first in firsts if first is not None) + 1

    async def close(self) -> None:
        self.release.set()
        await self.sweeper.drain()
        await self.sweeper.shutdown()


def _aged_ids(count: int, *, first_hours: float, step_hours: float, prefix: str) -> dict[str, int]:
    return {
        f"{prefix}-{i:02d}": NOW - int((first_hours - i * step_hours) * HOUR_MS)
        for i in range(count)
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stuck_count", "poison"),
    [(0, True), (2, False), (2, True), (1, True)],
    ids=["S1-poison", "S2-two-live", "S3-poison-two-live", "S4-poison-one-live"],
)
async def test_never_advancing_rows_do_not_starve_fresh_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stuck_count: int, poison: bool
) -> None:
    fleet = _Fleet(
        tmp_path,
        monkeypatch,
        stuck=_aged_ids(stuck_count, first_hours=6.0, step_hours=0.5, prefix="live"),
        fresh=_aged_ids(8, first_hours=4.0, step_hours=0.4, prefix="fresh"),
        poison=poison,
    )
    # Every due row, the never-advancing heads and the poison included, gets a
    # turn once per ceil(N / slots) sweeps; the fresh rows are among them.
    bound = math.ceil(fleet.due_rows / sup._MAX_CONCURRENT_ENGAGES)
    try:
        for _ in range(bound):
            await fleet.sweep()
        assert fleet.served_within(fleet.fresh) is not None, (
            f"fresh rows still starved after {bound} sweeps: "
            f"{sorted(fleet.fresh - {sid for _, sid in fleet.calls})}"
        )
        assert fleet.served_within(fleet.fresh) <= bound  # type: ignore[operator]
        assert not fleet.index.keys() & fleet.fresh
        assert fleet.duplicates == []
        assert fleet.peak <= sup._MAX_CONCURRENT_ENGAGES
    finally:
        await fleet.close()


@pytest.mark.asyncio
async def test_never_advancing_rows_are_reattempted_and_engage_once_they_can_settle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    heads = _aged_ids(3, first_hours=6.0, step_hours=0.5, prefix="live")
    fleet = _Fleet(
        tmp_path,
        monkeypatch,
        stuck=heads,
        fresh=_aged_ids(4, first_hours=2.0, step_hours=0.4, prefix="fresh"),
    )
    try:
        # 7 due rows over 2 slots: every fresh row and every head has had a
        # turn by the fourth sweep.
        for _ in range(4):
            await fleet.sweep()
        assert fleet.served_within(fleet.fresh) == 4
        assert all(fleet.sweeps_of(head) for head in heads)

        # Only the three heads remain.  They are neither dropped nor silenced:
        # each is re-attempted at least once every ceil(3 / 2) sweeps.
        tail_start = fleet.sweep_no
        for _ in range(8):
            await fleet.sweep()
        bound = math.ceil(len(heads) / sup._MAX_CONCURRENT_ENGAGES)
        for head in heads:
            attempts = [sweep for sweep in fleet.sweeps_of(head) if sweep >= tail_start - 1]
            gaps = [later - earlier for earlier, later in zip(attempts, attempts[1:])]
            assert len(attempts) >= 4 and max(gaps) <= bound, (head, attempts)

        # The live runtime that owned "live-01" exits: the next re-attempt
        # settles it, within the same bound, and it leaves the due set.
        fleet.stuck.discard("live-01")
        released_at = fleet.sweep_no
        for _ in range(bound):
            await fleet.sweep()
        assert "live-01" not in fleet.index
        assert min(sweep for sweep in fleet.sweeps_of("live-01") if sweep >= released_at) < (
            released_at + bound
        )
        assert fleet.duplicates == []
    finally:
        await fleet.close()


@pytest.mark.asyncio
async def test_brand_new_row_is_attempted_before_a_row_already_tried_without_advancing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fleet = _Fleet(
        tmp_path,
        monkeypatch,
        stuck={"old-live": NOW - 6 * HOUR_MS},
    )
    try:
        await fleet.sweep()  # old-live is tried; it does not advance
        assert fleet.sweeps_of("old-live") == [0]
        fleet.index["new-fresh"] = _entry(NOW - 2_000)
        # One occupied slot leaves exactly one launch.  Oldest-first would pick
        # "old-live" again; the untried "new-fresh" must win it.
        assert fleet.sweeper.engage(tmp_path, "blocker", "", NOW, NOW, schedule_id="goal")
        await _turns_until(lambda: fleet.held() == 1)
        assert await fleet.sweep() == 1
        assert fleet.sweeps_of("new-fresh") == [1]
        assert fleet.sweeps_of("old-live") == [0]
        # Nothing left untried: the tried row is attempted again, not dropped.
        fleet.release.set()
        await fleet.sweeper.drain()
        await fleet.sweep()
        assert fleet.sweeps_of("old-live") == [0, 2]
    finally:
        await fleet.close()


@pytest.mark.asyncio
async def test_an_attempt_still_in_flight_keeps_its_place_in_the_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fleet = _Fleet(tmp_path, monkeypatch, stuck={"old-live": NOW - 6 * HOUR_MS}, engage_turns=3)
    try:
        assert await fleet.sweep(settle=False) == 1  # outlives the sweep that started it
        fleet.index["fresh-a"] = _entry(NOW - 3 * HOUR_MS)
        # "old-live" is excluded while in flight, so a sweep that forgot rows
        # absent from its candidates would drop its mark here.
        assert await fleet.sweep(settle=False) == 1
        await _turns_until(lambda: fleet.sweeper.in_flight == 0)

        # Its attempt ended without advancing it: a newer untried row still wins
        # the single free slot over the older row that was already tried.
        fleet.index["fresh-b"] = _entry(NOW - 2 * HOUR_MS)
        assert fleet.sweeper.engage(tmp_path, "blocker", "", NOW, NOW, schedule_id="goal")
        await _turns_until(lambda: fleet.held() == 1)
        assert await fleet.sweep() == 1
        assert fleet.sweeps_of("fresh-b") == [2]
        assert fleet.sweeps_of("old-live") == [0]
    finally:
        await fleet.close()


@pytest.mark.asyncio
async def test_two_launches_per_sweep_still_alternate_the_leading_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fresh = {f"fresh-{i}": NOW - 1_000 - i for i in range(4)}
    aged = {f"aged-{i}": NOW - 400_000 - i for i in range(4)}
    fleet = _Fleet(tmp_path, monkeypatch, fresh=fresh, aged=aged)
    try:
        for _ in range(4):
            assert await fleet.sweep() == 2
        lanes_by_sweep: dict[int, list[str]] = {}
        for sweep, sid in fleet.calls:
            lanes_by_sweep.setdefault(sweep, []).append(sid.split("-")[0])
        # Both slots launch every sweep, so the old ``+= launched`` advanced
        # the parity by 2 and "fresh" led forever; each lane gets a slot every
        # sweep either way, but the lead must alternate.
        assert lanes_by_sweep == {
            0: ["fresh", "aged"],
            1: ["aged", "fresh"],
            2: ["fresh", "aged"],
            3: ["aged", "fresh"],
        }
    finally:
        await fleet.close()


@pytest.mark.asyncio
async def test_slow_engagements_stay_bounded_and_never_double_up_while_rotating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fleet = _Fleet(
        tmp_path,
        monkeypatch,
        stuck=_aged_ids(3, first_hours=6.0, step_hours=0.5, prefix="live"),
        fresh=_aged_ids(10, first_hours=3.0, step_hours=0.2, prefix="fresh"),
        poison=True,
        engage_turns=3,
    )
    try:
        # Engagements outlive a sweep here, so slots are genuinely contended and
        # a sweep sees 0, 1 or 2 free.  Termination, not latency, is asserted:
        # the bound above covers latency with instant engages.
        for _ in range(200):
            await fleet.sweep(settle=False)
            if not fleet.index.keys() & fleet.fresh:
                break
        assert not fleet.index.keys() & fleet.fresh
        assert fleet.peak <= sup._MAX_CONCURRENT_ENGAGES
        assert fleet.duplicates == []
        for sid in fleet.fresh:
            assert len(fleet.sweeps_of(sid)) == 1
    finally:
        await fleet.close()


@pytest.mark.asyncio
async def test_replay_of_the_incident_shape_serves_every_due_row_within_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 28 due rows as seen at the 23:42Z unblock: three live-owned sessions and
    # one poison monitor older than everything else, 24 fresh rows aged 7 s .. 6.7 h.
    fresh_ages_ms = [7_000 + i * (int(6.7 * HOUR_MS) - 7_000) // 23 for i in range(24)]
    fleet = _Fleet(
        tmp_path,
        monkeypatch,
        stuck={f"live-{i}": NOW - int((6.9 - 0.05 * i) * HOUR_MS) for i in range(3)},
        fresh={f"fresh-{i:02d}": NOW - age for i, age in enumerate(fresh_ages_ms)},
        poison=True,
    )
    assert fleet.due_rows == 28
    bound = math.ceil(28 / sup._MAX_CONCURRENT_ENGAGES) + 1
    try:
        for _ in range(bound):
            await fleet.sweep()
        assert fleet.served_within(fleet.fresh) is not None
        assert fleet.served_within(fleet.fresh) <= bound  # type: ignore[operator]
        assert not fleet.index.keys() & fleet.fresh
        assert all(len(fleet.sweeps_of(sid)) == 1 for sid in fleet.fresh)
        assert fleet.duplicates == []
        assert fleet.peak <= sup._MAX_CONCURRENT_ENGAGES
        # Settled rows leave the attempt table; only rows that never advance
        # remain (the poison monitor too, unless its backoff holds it out of the
        # due set at this instant), so it is bounded by the CURRENT due set.
        await fleet.sweep()
        assert {sid for sid, _due in fleet.sweeper._attempted} - {"poison"} == {
            "live-0",
            "live-1",
            "live-2",
        }
    finally:
        await fleet.close()


# --------------------------------------------------------------------------
# Monitor vs fresh-wake queue ordering and attempt stamps across backoff
#
# Monitors keep their original schedule due_ms as eligibility (often hours or
# days old) and back off in memory after a failed engage.  Two defects starved
# fresh daily wakes behind monitor probes (Dec 22): untried monitors sorted at
# the head of "fresh" by that ancient due time, and _attempted stamps were
# deleted on every sweep a monitor sat in backoff, so each backoff expiry
# rejoined it as brand-new untried work ahead of untried wakes.
# --------------------------------------------------------------------------


def test_fresh_scheduled_wakes_precede_untried_monitors_without_changing_lane_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sup, "_monitor_backoff", sup._MonitorBackoff())
    monitors = {f"mon-{i}": _monitor(NOW - (2 + i) * HOUR_MS, f"m{i}") for i in range(8)}
    mon_ids_oldest = [f"mon-{i}" for i in reversed(range(8))]  # mon-7 (9 h) .. mon-0 (2 h)

    # A wake that came due 1 s ago leads all 8 monitors due 2-9 h ago; within
    # monitor rows oldest-first by due_ms is preserved.
    ordered = [
        row[0]
        for row in _due_sessions(
            {"daily-wake": _entry(NOW - 1_000)}, NOW, monitors=monitors, _dispatch_sequence=0
        )
    ]
    assert ordered == ["daily-wake", *mon_ids_oldest]

    # Non-monitor fresh rows also keep oldest-first order among themselves and
    # all precede monitor rows (spooled and triggers stay non-monitor "fresh").
    mixed_producers = _due_sessions(
        {"wake": _entry(NOW - 1_000)},
        NOW,
        monitors={"mon": _monitor(NOW - 9 * HOUR_MS)},
        spooled={"spooled-1": {"cwd": "", "noted_at_ms": NOW - 3_000, "attempts": 0}},
        triggers={"trig-1": {"cwd": "", "noted_at_ms": NOW - 4_000, "attempts": 0}},
        _dispatch_sequence=0,
    )
    assert [row[0] for row in mixed_producers] == ["trig-1", "spooled-1", "wake", "mon"]

    # Monitor-only input order is unchanged for every fresh/aged parity.
    for seq in range(4):
        mon_only = _due_sessions({}, NOW, monitors=monitors, _dispatch_sequence=seq)
        assert [row[0] for row in mon_only] == mon_ids_oldest
        assert [row[2] for row in mon_only] == sorted(
            (NOW - (2 + i) * HOUR_MS for i in range(8)),
        )

    # Non-monitor-only input order is unchanged: oldest fresh first, 1:1
    # fresh/aged alternation from the leading lane, young after both, tried last.
    non_mon_index = {
        "fresh-a": _entry(NOW - 1_000),
        "fresh-b": _entry(NOW - 2_000),
        "aged-1": _entry(NOW - 300_000),
        "aged-2": _entry(NOW - 240_000),
        "young-1": _entry(NOW - 60_000),
    }
    non_mon_deliveries = {
        "aged-1": _retry(NOW - 300_000, eligible_ms=NOW - 300_000),
        "aged-2": _retry(NOW - 240_000, eligible_ms=NOW - 240_000),
        "young-1": _retry(NOW - 60_000, eligible_ms=NOW - 60_000),
    }
    attempted = {("fresh-a", NOW - 1_000): 11}
    assert [
        row[0]
        for row in _due_sessions(
            non_mon_index,
            NOW,
            deliveries=non_mon_deliveries,
            _attempted=attempted,
            _dispatch_sequence=0,
        )
    ] == ["fresh-b", "aged-1", "aged-2", "young-1", "fresh-a"]
    assert [
        row[0]
        for row in _due_sessions(
            non_mon_index,
            NOW,
            deliveries=non_mon_deliveries,
            _attempted=attempted,
            _dispatch_sequence=1,
        )
    ] == ["aged-1", "fresh-b", "aged-2", "young-1", "fresh-a"]

    # With monitors mixed in, monitors stay on the fresh side of the 1:1
    # fresh/aged alternation, ahead of young retries and ahead of tried rows.
    mon_pair = {
        "mon-old": _monitor(NOW - 6 * HOUR_MS),
        "mon-new": _monitor(NOW - 2 * HOUR_MS),
    }
    attempted_with_mon = {
        ("fresh-a", NOW - 1_000): 11,
        ("mon-new", NOW - 2 * HOUR_MS): 12,
    }
    assert [
        row[0]
        for row in _due_sessions(
            non_mon_index,
            NOW,
            deliveries=non_mon_deliveries,
            monitors=mon_pair,
            _attempted=attempted_with_mon,
            _dispatch_sequence=0,
        )
    ] == ["fresh-b", "aged-1", "mon-old", "aged-2", "young-1", "fresh-a", "mon-new"]
    assert [
        row[0]
        for row in _due_sessions(
            non_mon_index,
            NOW,
            deliveries=non_mon_deliveries,
            monitors=mon_pair,
            _attempted=attempted_with_mon,
            _dispatch_sequence=1,
        )
    ] == ["aged-1", "fresh-b", "aged-2", "mon-old", "young-1", "fresh-a", "mon-new"]


@pytest.mark.asyncio
async def test_failed_monitor_keeps_attempt_stamp_across_backoff_and_rejoins_tried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2 s virtual step so the real 10 s -> 20 s _MonitorBackoff windows span
    # several whole sweeps; engagements settle in counted loop turns (_Fleet).
    fleet = _Fleet(tmp_path, monkeypatch, poison=True, step_ms=2_000)
    poison_due = NOW - 5 * 24 * HOUR_MS
    poison_key = ("poison", poison_due)
    try:
        # Sweep 0 (t=0): poison is the only due row and is launched once; it
        # fails ("failed") and enters its first 10 s monitor backoff.
        assert await fleet.sweep() == 1
        assert fleet.sweeps_of("poison") == [0]
        assert poison_key in fleet.sweeper._attempted

        # Sweeps 1-4 (t=2s..8s): poison is held in backoff and absent from
        # ``rows``. Its stamp must survive every one of those sweeps.
        for sweep_index in range(1, 5):
            moment = NOW + sweep_index * fleet.step_ms
            assert sup._monitor_backoff.holds("poison", moment)
            assert await fleet.sweep() == 0
            assert poison_key in fleet.sweeper._attempted
            assert fleet.sweeps_of("poison") == [0]

        # Backoff expires at t=10 s (sweep 5). Untried wakes are due that never
        # advanced: fresh non-monitor wakes, an aged retry and a young retry.
        fleet.index.update(
            {
                "fresh-a": _entry(NOW - 1_000),
                "fresh-b": _entry(NOW - 2_000),
                "aged-1": _entry(NOW - 200_000),
                "young-1": _entry(NOW - 50_000),
            }
        )
        fleet.deliveries.update(
            {
                "aged-1": _retry(NOW - 200_000, eligible_ms=NOW - 200_000),
                "young-1": _retry(NOW - 50_000, eligible_ms=NOW - 50_000),
            }
        )
        moment = NOW + 5 * fleet.step_ms
        assert not sup._monitor_backoff.holds("poison", moment)
        assert poison_key in fleet.sweeper._attempted

        # (ii) The already-failed monitor rejoins in the ``tried`` tail: behind
        # every untried wake AND behind aged/young retries (an untried fresh
        # monitor row would sit ahead of aged/young instead).
        rejoin_ids = [
            row[0]
            for row in _due_sessions(
                fleet.index,
                moment,
                deliveries=fleet.deliveries,
                monitors=fleet.monitors,
                _dispatch_sequence=fleet.sweeper._dispatch_sequence,
                _attempted=fleet.sweeper._attempted,
            )
        ]
        assert rejoin_ids == ["aged-1", "fresh-b", "fresh-a", "young-1", "poison"]

        # Real sweep proof under contention: one slot held by a goal blocker
        # leaves exactly one launch, which an untried fresh wake must win over
        # the older already-failed monitor.
        fleet.index = {"fresh-b": _entry(NOW - 2_000), "fresh-a": _entry(NOW - 1_000)}
        fleet.deliveries = {}
        assert fleet.sweeper.engage(tmp_path, "blocker", "", NOW, moment, schedule_id="goal")
        await _turns_until(lambda: fleet.held() == 1)
        assert await fleet.sweep() == 1  # sweep 5 at t=10s
        assert fleet.sweeps_of("fresh-b") == [5]
        assert fleet.sweeps_of("poison") == [0]

        # Positive control: tried monitors still get spare slots and are not
        # starved forever. Release the blocker: sweep 6 has 2 free slots and
        # only fresh-a (untried) + poison (tried), so both launch and poison's
        # second failure starts a real 20 s backoff.
        fleet.release.set()
        await fleet.sweeper.drain()
        assert await fleet.sweep() == 2  # sweep 6 at t=12s
        assert fleet.sweeps_of("fresh-a") == [6]
        assert fleet.sweeps_of("poison") == [0, 6]
        assert fleet.index == {}
        assert sup._monitor_backoff.holds("poison", NOW + 12_001)

        # Across the 20 s backoff (sweeps 7..15, t=14s..30s) the stamp survives
        # again and poison is not engaged while its backoff holds.
        for _ in range(9):
            moment_next = NOW + fleet.sweep_no * fleet.step_ms
            assert moment_next < NOW + 32_000
            assert sup._monitor_backoff.holds("poison", moment_next)
            assert await fleet.sweep() == 0
            assert poison_key in fleet.sweeper._attempted
        assert fleet.sweeps_of("poison") == [0, 6]

        # Sweep 16 at t=32s: backoff has just expired and all slots are idle,
        # so poison is engaged on the very first eligible sweep.
        assert NOW + fleet.sweep_no * fleet.step_ms == NOW + 32_000
        assert await fleet.sweep() == 1
        assert fleet.sweeps_of("poison") == [0, 6, 16]
        assert not fleet.duplicates
        assert fleet.peak <= sup._MAX_CONCURRENT_ENGAGES
    finally:
        await fleet.close()


@pytest.mark.asyncio
async def test_failing_monitor_backoff_cycles_serve_fresh_wakes_within_rotation_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Four failing monitors older than every wake (5+ days due) plus fresh wake
    # waves arriving across repeated fail/backoff cycles (10 s, 20 s, 40 s, 80 s).
    failing = {f"pm-{i}": NOW - (5 * 24 + i) * HOUR_MS for i in range(4)}
    fleet = _Fleet(tmp_path, monkeypatch, failing_monitors=failing, step_ms=2_000, engage_turns=1)
    waves = [(0, 8), (8, 6), (20, 6), (35, 6)]
    wave_ids: dict[int, set[str]] = {w: set() for w, _ in enumerate(waves)}
    bounds: dict[int, int] = {}
    starts: dict[int, int] = {}
    try:
        for sweep_index in range(60):
            for w_idx, (start_sweep, count) in enumerate(waves):
                if start_sweep == sweep_index:
                    ids = {f"wave-{w_idx}-{i}" for i in range(count)}
                    wave_ids[w_idx] = ids
                    wave_due = NOW + sweep_index * fleet.step_ms - 1_000
                    for offset, sid in enumerate(sorted(ids)):
                        fleet.index[sid] = _entry(wave_due - offset)
                    starts[w_idx] = sweep_index
                    # The #5504 bound for the due set competing at wave arrival.
                    bounds[w_idx] = math.ceil(fleet.due_rows / sup._MAX_CONCURRENT_ENGAGES)
            await fleet.sweep()

        # Across every fail/backoff cycle each fresh wave was served within the
        # #5504 ceil(due / slots) bound, and every fresh wake actually settled.
        for w_idx, ids in wave_ids.items():
            firsts = [min(fleet.sweeps_of(sid), default=None) for sid in ids]
            assert all(
                first is not None for first in firsts
            ), f"wave {w_idx} starved across monitor backoff cycles"
            used = max(first for first in firsts if first is not None) - starts[w_idx] + 1
            assert (
                used <= bounds[w_idx]
            ), f"wave {w_idx} took {used} sweeps, exceeds #5504 bound {bounds[w_idx]}"
            assert not (ids & fleet.index.keys())

        # Positive control: failing monitors are retried repeatedly (not
        # dropped after one failure), and once fresh waves drain they keep
        # being served whenever a backoff expires and a slot is free.
        for mon_sid in failing:
            attempts = fleet.sweeps_of(mon_sid)
            assert len(attempts) >= 3, (mon_sid, attempts)
        # Once all fresh waves have settled (fleet.index empty), idle slots
        # still serve monitors: every failing monitor is engaged again as its
        # backoff expires.
        assert fleet.index == {}
        prior_attempts = {sid: len(fleet.sweeps_of(sid)) for sid in failing}
        for _ in range(200):
            if all(len(fleet.sweeps_of(sid)) > n for sid, n in prior_attempts.items()):
                break
            await fleet.sweep()
        for mon_sid, prior in prior_attempts.items():
            assert len(fleet.sweeps_of(mon_sid)) > prior, (mon_sid, fleet.sweeps_of(mon_sid))
        assert fleet.duplicates == []
        assert fleet.peak <= sup._MAX_CONCURRENT_ENGAGES
    finally:
        await fleet.close()
