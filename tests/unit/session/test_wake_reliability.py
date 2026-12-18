"""Delivery-level proof for deduplicated live-skip wake notes.

The real Session delivery/catch-up/spool methods and real WakeScheduler are
used with synthetic clocks and isolated transcripts.  No provider or runtime
process is launched; the scripted stream is the provider boundary.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
)
from local_operator.harness.wake import MAX_ARM_MS, DueWake, WakeSchedule
from local_operator.session.runtime.inbox import peek_inbox
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript

DAY = 86_400_000
MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)


@pytest.fixture(autouse=True)
def _no_external_wake_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Session construction and disposal inside the isolated transcript."""
    monkeypatch.setattr(Session, "_rebuild_wake_index_entry", lambda _self: None)
    monkeypatch.setattr(Session, "_rebuild_monitor_index_entry", lambda _self, prune=False: None)
    monkeypatch.setattr(
        "local_operator.wakes.install.ensure_supervisor_installed",
        lambda *_args, **_kwargs: False,
    )


class _Stream:
    def __init__(self, turns: int = 8) -> None:
        self.requests: list[ChatRequest] = []
        self.turns = turns

    def __call__(
        self, request: ChatRequest, signal: AbortSignal | None
    ) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)

        async def events() -> AsyncIterator[StreamEvent]:
            yield StreamTextDelta(delta="ack")
            yield StreamEndEvent(stop_reason="stop")

        return events()


def _session(root: Path) -> tuple[Session, _Stream]:
    stream = _Stream()
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(root / "sess"),
        system_blocks_provider=lambda: [],
    )
    # The scheduler's real pump/delivery path stays intact; only its durable
    # write boundary is replaced so this cell cannot install or write a supervisor.
    session._wake._persist = lambda _rows: None
    return session, stream


def _row(due: int, **extra: Any) -> WakeSchedule:
    return WakeSchedule(
        id="w1",
        message="check the deploy",
        next_due_at=due,
        created_at=1,
        **extra,
    )


async def _wait_for(predicate: Any) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("condition did not settle")
        await asyncio.sleep(0.005)


def _texts(stream: _Stream) -> str:
    return "\n".join(
        str(getattr(message, "text", ""))
        for request in stream.requests
        for message in request.messages
    )


@pytest.mark.asyncio
async def test_note_uses_only_the_new_delta_and_preserves_one_shot_jitter(
    tmp_path: Path,
) -> None:
    session, _stream = _session(tmp_path)
    try:
        session._missed_wake_occurrences = {"w1": 5}
        session._resume_grace_ends_ms = 0
        recurring = DueWake(schedule=_row(0, every_ms=DAY), occurrence=1, skipped_occurrences=2)
        assert session._missed_delivery_note(recurring) == (
            "(This recurring wake came due while the session was closed and is being "
            "delivered after the resume — 2 occurrences were missed and have been "
            "deduplicated into this single delivery.)"
        )
        assert (
            session._missed_delivery_note(DueWake(schedule=_row(0, every_ms=DAY), occurrence=1))
            is None
        )

        now = int(time.time() * 1000)
        jitter = DueWake(schedule=_row(now - MAX_ARM_MS + 1_000), occurrence=1, final=True)
        assert session._missed_delivery_note(jitter) is None
        late = DueWake(schedule=_row(now - MAX_ARM_MS - 1_000), occurrence=1, final=True)
        assert session._missed_delivery_note(late) == (
            "(This wake was scheduled to fire earlier but is being delivered after "
            "the session resumed, so it was missed at its scheduled time.)"
        )
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_normal_scheduler_delivery_reports_two_live_skips_once(tmp_path: Path) -> None:
    session, stream = _session(tmp_path)
    try:
        due_at = int(time.time() * 1000) + 3_600_000
        session._wake.load([_row(due_at, every_ms=DAY)])
        await session._wake.pump(due_at + 2 * DAY + 5_000)
        await _wait_for(lambda: bool(stream.requests))
        text = _texts(stream)
        assert text.count("2 occurrences were missed and have been deduplicated") == 1
        assert len(stream.requests) == 1
        assert session._wake.schedules[0].next_due_at == due_at + 3 * DAY
        assert await session._wake.pump(due_at + 2 * DAY + 5_000) == 0
        assert len(stream.requests) == 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_draining_spool_carries_the_same_single_skip_note(tmp_path: Path) -> None:
    session, _stream = _session(tmp_path)
    try:
        due_at = int(time.time() * 1000) + 3_600_000
        session.retire_wakes_to_inbox()
        session._wake.load([_row(due_at, every_ms=DAY)])
        await session._wake.pump(due_at + 2 * DAY + 5_000)
        rows = peek_inbox(tmp_path / "sess")
        assert len(rows) == 1
        assert rows[0].text.count("2 occurrences were missed and have been deduplicated") == 1
        assert session._wake.schedules[0].next_due_at == due_at + 3 * DAY
    finally:
        await session.dispose()


def _pending_catchup(session: Session, *, sent: bool, grace: float = 0) -> str:
    text = "aggregate: 2 occurrences were missed while the session was down."
    session._resume_catchup_phantoms = {"w1"}
    session._resume_catchup_ids = set() if sent else {"w1"}
    session._resume_catchup_text = None if sent else text
    session._resume_catchup_sent = sent
    session._resume_grace_ends_ms = grace
    session._missed_wake_occurrences = {} if sent else {"w1": 2}
    return text


@pytest.mark.asyncio
async def test_pending_aggregate_adds_one_new_delta_note_without_replaying_the_old_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _stream = _session(tmp_path)
    try:
        original = _pending_catchup(session, sent=False)
        aggregates: list[Any] = []
        normal: list[DueWake] = []

        async def capture_normal(due: DueWake) -> None:
            normal.append(due)

        monkeypatch.setattr(session, "_deliver_resume_catchup", aggregates.append)
        monkeypatch.setattr(session, "_deliver_wake", capture_normal)
        due = DueWake(schedule=_row(0, every_ms=DAY), occurrence=1, skipped_occurrences=1)
        await session._deliver_wake_catchup(due)
        await session._deliver_wake_catchup(due)
        assert len(aggregates) == 1
        assert normal == []
        text = aggregates[0].details["text"]
        assert text.count("1 occurrence was missed.") == 1
        assert text.count("2 occurrences were missed") == 1
        assert original in text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_pre_grace_delta_is_retained_in_the_pending_aggregate_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _stream = _session(tmp_path)
    try:
        _pending_catchup(session, sent=False, grace=float("inf"))
        aggregates: list[Any] = []
        monkeypatch.setattr(session, "_deliver_resume_catchup", aggregates.append)
        due = DueWake(schedule=_row(0, every_ms=DAY), occurrence=1, skipped_occurrences=1)
        await session._deliver_wake_catchup(due)
        await session._deliver_wake_catchup(due)
        assert aggregates == []
        assert session._resume_catchup_text is not None
        assert session._resume_catchup_text.count("1 occurrence was missed.") == 1
        session._resume_grace_ends_ms = 0
        session._handle_missed_wakes()
        assert len(aggregates) == 1
        assert aggregates[0].details["text"].count("1 occurrence was missed.") == 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_already_consumed_aggregate_reports_a_new_delta_once_never_the_old_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _stream = _session(tmp_path)
    try:
        _pending_catchup(session, sent=True)
        normal: list[tuple[DueWake, str | None]] = []

        async def capture(due: DueWake) -> None:
            normal.append((due, session._missed_delivery_note(due)))

        monkeypatch.setattr(session, "_deliver_wake", capture)
        due = DueWake(schedule=_row(0, every_ms=DAY), occurrence=1, skipped_occurrences=1)
        await session._deliver_wake_catchup(due)
        assert len(normal) == 1
        await session._deliver_wake_catchup(due)
        assert len(normal) == 1
        note = normal[0][1]
        assert note is not None and "1 occurrence was missed." in note
        assert note is not None and "2 occurrences" not in note
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_zero_delta_keeps_the_existing_aggregate_swallow_byte_for_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _stream = _session(tmp_path)
    try:
        original = _pending_catchup(session, sent=False)
        aggregates: list[Any] = []
        normal: list[DueWake] = []

        async def capture_normal(due: DueWake) -> None:
            normal.append(due)

        monkeypatch.setattr(session, "_deliver_resume_catchup", aggregates.append)
        monkeypatch.setattr(session, "_deliver_wake", capture_normal)
        await session._deliver_wake_catchup(DueWake(schedule=_row(0, every_ms=DAY), occurrence=1))
        assert len(aggregates) == 1
        assert aggregates[0].details["text"] == original
        assert normal == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_load_time_two_skips_aggregate_once_and_repeated_pumps_add_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = int(time.time() * 1000)
    row = _row(now - 2 * DAY - 5_000, every_ms=DAY)
    transcript = Transcript(tmp_path / "sess")
    await transcript.append_custom("wake_schedules", {"schedules": [row.model_dump()]})
    stream = _Stream()
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: [],
    )
    session._wake._persist = lambda _rows: None
    try:
        assert "2 occurrences were missed" in (session._resume_catchup_text or "")
        aggregates: list[Any] = []
        normal: list[DueWake] = []

        async def capture_normal(due: DueWake) -> None:
            normal.append(due)

        monkeypatch.setattr(session, "_deliver_resume_catchup", aggregates.append)
        monkeypatch.setattr(session, "_deliver_wake", capture_normal)
        session._resume_grace_ends_ms = 0
        fire_at = session._wake.schedules[0].next_due_at
        assert await session._wake.pump(fire_at) == 1
        assert await session._wake.pump(fire_at) == 0
        session._handle_missed_wakes()
        session._handle_missed_wakes()
        assert len(aggregates) == 1
        assert normal == []
        text = aggregates[0].details["text"]
        assert text.count("2 occurrences were missed") == 1
        assert session._wake.schedules[0].next_due_at == row.next_due_at + 3 * DAY
    finally:
        await session.dispose()
