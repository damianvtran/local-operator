"""Regression coverage for wake cadence and explicit skipped-occurrence reporting.

The clocks are injectable and the real :class:`WakeScheduler` runs on asyncio;
no runtime process is launched.  These cells model restart/load, sleep or wall
clock movement, and a large due batch without replaying missed occurrences.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from local_operator.harness.wake import (
    LOAD_GRACE_MS,
    DueWake,
    WakeSchedule,
    WakeScheduler,
)

T = 1_800_000_000_000
DAY = 86_400_000


def _row(wake_id: str, due: int, **extra: Any) -> WakeSchedule:
    return WakeSchedule(
        id=wake_id,
        message=f"message for {wake_id}",
        next_due_at=due,
        created_at=1,
        **extra,
    )


class _Runtime:
    def __init__(self, now: int) -> None:
        self.now = now
        self.delivered: list[DueWake] = []
        self.retired: list[tuple[str, str]] = []
        self.scheduler = WakeScheduler(
            now=lambda: self.now,
            deliver=self._deliver,
            persist=lambda _rows: None,
            on_retire=self._retire,
        )

    async def _deliver(self, due: DueWake) -> None:
        # A real await point lets a high-load cell interleave pump callers.
        await asyncio.sleep(0)
        self.delivered.append(due)

    async def _retire(self, row: WakeSchedule, reason: str) -> None:
        self.retired.append((row.id, reason))

    def close(self) -> None:
        self.scheduler.dispose()


def test_due_wake_carries_only_additional_skips_with_a_compatible_default() -> None:
    row = _row("w1", T, every_ms=DAY)
    assert DueWake(schedule=row, occurrence=1).skipped_occurrences == 0
    assert DueWake(schedule=row, occurrence=1, skipped_occurrences=2).skipped_occurrences == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("pull", [False, True], ids=["ordinary-load", "supervisor-pull"])
async def test_overdue_recurring_load_keeps_the_original_due_cadence(pull: bool) -> None:
    runtime = _Runtime(T + 587_000)
    try:
        runtime.scheduler.load(
            [_row("w1", T, every_ms=DAY)],
            pull_forward_ms=15 * 60_000 if pull else 0,
        )
        runtime.now += LOAD_GRACE_MS
        assert await runtime.scheduler.pump() == 1
        assert len(runtime.delivered) == 1
        assert runtime.scheduler.schedules[0].next_due_at == T + DAY
        assert runtime.delivered[0].skipped_occurrences == 0
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_live_clock_forward_reports_two_skips_in_one_delivery() -> None:
    runtime = _Runtime(T - 1_000)
    try:
        runtime.scheduler.load([_row("w1", T, every_ms=DAY)])
        runtime.now = T + 2 * DAY + 5_000
        assert await runtime.scheduler.pump() == 1
        assert len(runtime.delivered) == 1
        due = runtime.delivered[0]
        assert due.skipped_occurrences == 2
        assert runtime.scheduler.schedules[0].next_due_at == T + 3 * DAY
        assert await runtime.scheduler.pump() == 0
        assert len(runtime.delivered) == 1
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_load_reported_skips_are_subtracted_and_only_a_new_delta_is_emitted() -> None:
    already_reported = _Runtime(T + 2 * DAY + 1_000)
    try:
        already_reported.scheduler.load([_row("w1", T, every_ms=DAY)])
        already_reported.now += LOAD_GRACE_MS
        await already_reported.scheduler.pump()
        assert already_reported.delivered[0].skipped_occurrences == 0
        assert already_reported.scheduler.schedules[0].next_due_at == T + 3 * DAY
    finally:
        already_reported.close()

    one_new = _Runtime(T + 2 * DAY + 1_000)
    try:
        one_new.scheduler.load([_row("w1", T, every_ms=DAY)])
        one_new.now = T + 3 * DAY + 1_000
        await one_new.scheduler.pump()
        assert one_new.delivered[0].skipped_occurrences == 1
        assert one_new.scheduler.schedules[0].next_due_at == T + 4 * DAY
    finally:
        one_new.close()


@pytest.mark.asyncio
async def test_reload_resets_anchors_and_load_reported_counts() -> None:
    runtime = _Runtime(T + 2 * DAY)
    try:
        runtime.scheduler.load([_row("w1", T, every_ms=DAY)])
        runtime.scheduler.load([_row("w1", T + 10 * DAY, every_ms=DAY)])
        runtime.now = T + 12 * DAY
        await runtime.scheduler.pump()
        assert runtime.delivered[0].skipped_occurrences == 2
        assert runtime.scheduler.schedules[0].next_due_at == T + 13 * DAY
    finally:
        runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"every_ms": None}, "one-shot"),
        ({"every_ms": DAY, "limit": 1}, "limit"),
        ({"every_ms": DAY, "until_at": T + DAY}, "until"),
    ],
    ids=["one-shot", "limit", "until"],
)
async def test_retirement_controls_survive_original_anchor_advance(
    extra: dict[str, Any], reason: str
) -> None:
    runtime = _Runtime(T - 1_000)
    try:
        runtime.scheduler.load([_row("w1", T, **extra)])
        runtime.now = T + 2 * DAY
        assert await runtime.scheduler.pump() == 1
        assert runtime.retired == [("w1", reason)]
        assert runtime.scheduler.schedules == ()
        assert len(runtime.delivered) == 1
    finally:
        runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [{"hidden": True}, {"kind": "cache_keepalive", "hidden": True}],
    ids=["hidden", "internal"],
)
async def test_hidden_and_internal_rows_never_emit_a_live_skip_delta(extra: dict[str, Any]) -> None:
    runtime = _Runtime(T - 1_000)
    try:
        runtime.scheduler.load([_row("w1", T, every_ms=DAY, **extra)])
        runtime.now = T + 2 * DAY
        await runtime.scheduler.pump()
        assert runtime.delivered[0].skipped_occurrences == 0
        assert runtime.scheduler.schedules[0].next_due_at == T + 3 * DAY
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_high_load_due_batch_fires_each_row_once_under_concurrent_pumps() -> None:
    runtime = _Runtime(T - 1_000)
    try:
        runtime.scheduler.load([_row(f"w{i}", T, every_ms=DAY) for i in range(40)])
        runtime.now = T + 2 * DAY
        fired = await asyncio.gather(*(runtime.scheduler.pump() for _ in range(8)))
        assert sum(fired) == 40
        assert len(runtime.delivered) == 40
        assert len({due.schedule.id for due in runtime.delivered}) == 40
        assert all(due.skipped_occurrences == 2 for due in runtime.delivered)
        assert all(row.next_due_at == T + 3 * DAY for row in runtime.scheduler.schedules)
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_a_message_only_update_keeps_the_anchor_and_reports_no_skips() -> None:
    runtime = _Runtime(T + 2 * DAY + 1_000)
    try:
        runtime.scheduler.load([_row("w1", T, every_ms=DAY)])
        (adopted,) = runtime.scheduler.schedules
        await runtime.scheduler.update([adopted.model_copy(update={"message": "reworded"})])
        runtime.now += LOAD_GRACE_MS
        await runtime.scheduler.pump()
        assert runtime.delivered[0].skipped_occurrences == 0
        assert runtime.delivered[0].schedule.message == "reworded"
        # Same adopted occurrence: still advances from the ORIGINAL due, not the grace re-arm.
        assert runtime.scheduler.schedules[0].next_due_at == T + 3 * DAY
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_a_retime_before_the_grace_fire_gets_exact_new_cadence_and_zero_skips() -> None:
    """Review round 1, MAJOR 1: the stale anchor/baseline applied to the edited row."""
    runtime = _Runtime(T + 2 * DAY + 1_000)
    try:
        runtime.scheduler.load([_row("w1", T, every_ms=DAY)])
        edited_due = T + 10 * DAY + 12 * 3_600_000
        (adopted,) = runtime.scheduler.schedules
        await runtime.scheduler.update([adopted.model_copy(update={"next_due_at": edited_due})])
        runtime.now = edited_due
        assert await runtime.scheduler.pump() == 1
        assert runtime.delivered[0].skipped_occurrences == 0
        assert runtime.scheduler.schedules[0].next_due_at == edited_due + DAY
    finally:
        runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "edit",
    [{"every_ms": 2 * DAY}, {"limit": 5}, {"until_at": T + 30 * DAY}, {"fired_count": 1}],
    ids=["recurrence", "limit", "until", "fired-count"],
)
async def test_any_timing_recurrence_or_bounds_edit_discards_the_loaded_record(
    edit: dict[str, Any],
) -> None:
    runtime = _Runtime(T + 2 * DAY + 1_000)
    try:
        runtime.scheduler.load([_row("w1", T, every_ms=DAY)])
        (adopted,) = runtime.scheduler.schedules
        await runtime.scheduler.update([adopted.model_copy(update=edit)])
        assert "w1" not in runtime.scheduler._loaded
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_removal_discards_the_record_so_a_recreated_id_starts_clean() -> None:
    runtime = _Runtime(T + 2 * DAY + 1_000)
    try:
        runtime.scheduler.load([_row("w1", T, every_ms=DAY)])
        await runtime.scheduler.update([])
        assert runtime.scheduler._loaded == {}
        fresh_due = runtime.now + 3_600_000
        await runtime.scheduler.update([_row("w1", fresh_due, every_ms=DAY)])
        runtime.now = fresh_due
        await runtime.scheduler.pump()
        assert runtime.delivered[0].skipped_occurrences == 0
        assert runtime.scheduler.schedules[0].next_due_at == fresh_due + DAY
    finally:
        runtime.close()
