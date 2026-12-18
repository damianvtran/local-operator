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

from local_operator.harness.rows import wake_receipt_headline
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
)
from local_operator.harness.wake import MAX_ARM_MS, DueWake, WakeSchedule
from local_operator.session.runtime.inbox import coalesce_wake_rows, peek_inbox
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript

DAY = 86_400_000
MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)


@pytest.fixture(autouse=True)
def _no_external_wake_writes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep Session construction and disposal inside the isolated transcript.

    The owed-turn spool vehicle writes ``<config>/wakes/spooled``, so the config
    dir is pinned to the test's own tmp_path rather than inherited.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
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
async def test_load_note_never_speaks_for_a_live_delta_and_preserves_one_shot_jitter(
    tmp_path: Path,
) -> None:
    session, _stream = _session(tmp_path)
    try:
        # The closed/resume sentence is LOAD-TIME recovery only: with the load
        # snapshot already aggregated (grace over) a live delta adds no resume note.
        session._missed_wake_occurrences = {"w1": 5}
        session._resume_grace_ends_ms = 0
        recurring = DueWake(schedule=_row(0, every_ms=DAY), occurrence=1, skipped_occurrences=2)
        assert session._missed_delivery_note(recurring) is None
        assert (
            session._missed_delivery_note(DueWake(schedule=_row(0, every_ms=DAY), occurrence=1))
            is None
        )
        # Genuine load recovery (grace still open) keeps its full sentence.
        session._resume_grace_ends_ms = float("inf")
        note = session._missed_delivery_note(DueWake(schedule=_row(0, every_ms=DAY), occurrence=1))
        assert note is not None
        assert "came due while the session was closed" in note
        assert "after the resume — 5 occurrences were missed" in note

        session._missed_wake_occurrences = {}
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
    """Seed the pending-aggregate state exactly as ``_prepare_missed_wake_catchup`` does."""
    now = int(time.time() * 1000)
    entry: Any = {"schedule": _row(0, every_ms=DAY), "occurrences": 2, "due": 2}
    text = Session._format_missed_wake_catchup([entry], now)
    session._resume_catchup_phantoms = {"w1"}
    session._resume_catchup_ids = set() if sent else {"w1"}
    session._resume_catchup_entries = [] if sent else [entry]
    session._resume_catchup_live_skips = {}
    session._resume_catchup_prepared_ms = now
    session._resume_catchup_text = None if sent else text
    session._resume_catchup_sent = sent
    session._resume_grace_ends_ms = grace
    session._missed_wake_occurrences = {} if sent else {"w1": 2}
    return text


@pytest.mark.asyncio
async def test_pending_aggregate_places_one_new_delta_line_inside_its_own_bullet(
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
        assert len(aggregates) == 1
        assert normal == []
        text = aggregates[0].details["text"]
        # The first paragraph stays the aggregate preamble the receipt parser reads.
        assert text.split("\n\n")[0] == original.split("\n\n")[0]
        assert text.count("2 occurrences were missed while the session was down.") == 1
        assert text.count("(1 occurrence was missed.)") == 1
        assert text.count("check the deploy") == 1
        lines = text.splitlines()
        bullet = next(i for i, line in enumerate(lines) if line.startswith("- w1"))
        delta = lines.index("  (1 occurrence was missed.)")
        message = lines.index("  Message: check the deploy")
        assert bullet < delta < message
        # Spent exactly once: nothing pending survives the take.
        assert session._resume_catchup_entries == []
        assert session._resume_catchup_live_skips == {}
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
        assert aggregates == []
        assert session._resume_catchup_live_skips == {"w1": 1}
        assert session._resume_catchup_text is not None
        assert session._resume_catchup_text.count("(1 occurrence was missed.)") == 1
        session._resume_grace_ends_ms = 0
        session._handle_missed_wakes()
        session._handle_missed_wakes()
        assert len(aggregates) == 1
        assert aggregates[0].details["text"].count("(1 occurrence was missed.)") == 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_already_consumed_aggregate_reports_a_new_delta_once_never_the_old_count(
    tmp_path: Path,
) -> None:
    session, stream = _session(tmp_path)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        _pending_catchup(session, sent=True)
        due = DueWake(schedule=_row(0, every_ms=DAY), occurrence=1, skipped_occurrences=1)
        await session._deliver_wake_catchup(due)
        await _wait_for(lambda: bool(stream.requests))
        receipts = [e for e in events if getattr(e, "type", None) == "wake_delivered"]
        assert len(receipts) == 1
        text = receipts[0].text
        assert text.split("\n\n")[1] == "(1 occurrence was missed.)"
        assert "2 occurrences" not in text
        assert "session was closed" not in text
        # The phantom was spent by this fire: a later fire is an ordinary delivery.
        assert "w1" not in session._resume_catchup_phantoms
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
        # The literal bytes the aggregate has always had for this entry.
        assert original.endswith(
            "- w1 (every 1d, first missed at "
            + original.split("first missed at ", 1)[1].split("):", 1)[0]
            + "): 2 occurrences were missed while the session was down.\n"
            "  Message: check the deploy"
        )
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


PARA_1 = "(1 occurrence was missed.)"


def _para(count: int) -> str:
    if count == 1:
        return PARA_1
    return (
        f"({count} occurrences were missed and have been deduplicated into this single delivery.)"
    )


def _receipts(events: list[Any]) -> list[Any]:
    return [e for e in events if getattr(e, "type", None) == "wake_delivered"]


@pytest.mark.asyncio
async def test_a_live_clock_jump_is_neutral_and_keeps_the_envelope_as_the_identity(
    tmp_path: Path,
) -> None:
    session, stream = _session(tmp_path)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        due_at = int(time.time() * 1000) + 3_600_000
        session._wake.load([_row(due_at, every_ms=DAY)])
        await session._wake.pump(due_at + 2 * DAY + 5_000)
        await _wait_for(lambda: bool(stream.requests))
        (receipt,) = _receipts(events)
        envelope, note, message = receipt.text.split("\n\n")
        assert envelope.startswith("(alarm) Scheduled wake w1 (")
        assert wake_receipt_headline(receipt.text).startswith("w1 (")
        assert note == _para(2)
        assert message == "check the deploy"
        # No restart happened, so no closed/resume history may be claimed.
        assert "session was closed" not in receipt.text
        assert "after the resume" not in receipt.text
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_offset", "total"), [(4 * DAY + 5_000, 3), (3 * DAY + 5_000, 2)], ids=["2+1", "2+0"]
)
async def test_parked_replacement_reports_the_summed_skips_once(
    tmp_path: Path, second_offset: int, total: int
) -> None:
    session, stream = _session(tmp_path)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        session._operator_turn_open = True  # an operator conversation parks idle wakes
        due_at = int(time.time() * 1000) + 3_600_000
        session._wake.load([_row(due_at, every_ms=DAY)])
        await session._wake.pump(due_at + 2 * DAY + 5_000)
        await session._wake.pump(due_at + second_offset)
        parked = list(session._parked_wakes.values())
        assert len(parked) == 1
        assert parked[0].details["skipped_occurrences"] == total
        assert parked[0].details["occurrence"] == 2, "the latest fire's identity wins"
        text = parked[0].details["text"]
        assert text.count("occurrences were missed") == 1
        assert text.split("\n\n")[1] == _para(total)
        assert text.endswith("check the deploy")
        assert _receipts(events) == [], "a parked wake paints nothing at park time"
        session._operator_turn_open = False  # the quiet window closes: ONE delivery
        await _wait_for(lambda: bool(_receipts(events)))
        (receipt,) = _receipts(events)
        assert receipt.text.count("occurrences were missed") == 1
        assert receipt.text.split("\n\n")[1] == _para(total)
        await _wait_for(lambda: bool(stream.requests))
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_offset", "total", "fires"),
    [(4 * DAY + 5_000, 3, 2), (3 * DAY + 5_000, 2, 2)],
    ids=["2+1", "2+0"],
)
async def test_draining_spool_coalesces_to_the_summed_skips_independent_of_fires(
    tmp_path: Path, second_offset: int, total: int, fires: int
) -> None:
    session, _stream = _session(tmp_path)
    try:
        due_at = int(time.time() * 1000) + 3_600_000
        session.retire_wakes_to_inbox()
        session._wake.load([_row(due_at, every_ms=DAY)])
        await session._wake.pump(due_at + 2 * DAY + 5_000)
        await session._wake.pump(due_at + second_offset)
        rows = peek_inbox(tmp_path / "sess")
        assert [r.skipped_occurrences for r in rows] == [2, total - 2]
        (merged,) = coalesce_wake_rows(rows)
        assert merged.wake_fires == fires
        assert merged.skipped_occurrences == total
        assert merged.text.count("occurrences were missed and have been deduplicated") == 1
        assert merged.text.split("\n\n")[1] == _para(total)
        assert wake_receipt_headline(merged.text).startswith("w1 (")
        assert merged.text.endswith("check the deploy")
        # A re-drain of the coalesced row alone (deferral) double-counts nothing...
        assert coalesce_wake_rows([merged]) == [merged]
        # ...and a later fire folds in ONCE, totals incremented, one paragraph.
        await session._wake.pump(due_at + 7 * DAY + 5_000)  # 2 more skipped (5DAY..)
        third = peek_inbox(tmp_path / "sess")[-1]
        (again,) = coalesce_wake_rows([merged, third])
        assert again.skipped_occurrences == total + third.skipped_occurrences
        assert again.wake_fires == fires + 1
        assert again.text.count("occurrences were missed and have been deduplicated") == 1
    finally:
        await session.dispose()


async def _overdue_session(tmp_path: Path, **extra: Any) -> tuple[Session, _Stream, WakeSchedule]:
    """A real Session whose transcript holds a row two intervals overdue at open."""
    now = int(time.time() * 1000)
    row = _row(now - 2 * DAY - 5_000, every_ms=DAY, **extra)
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
    return session, stream, row


async def _successor_text(tmp_path: Path, text: str) -> str:
    """What a successor runtime's model reads when it runs a spooled wake row."""
    stream = _Stream()
    successor = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "successor"),
        system_blocks_provider=lambda: [],
    )
    successor._wake._persist = lambda _rows: None
    try:
        await successor.receive_peer_message(text, wake=True, sender={})
        await _wait_for(lambda: bool(stream.requests))
        return _texts(stream)
    finally:
        await successor.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("consumed", [False, True], ids=["pending", "consumed"])
async def test_idle_drain_carries_the_unsent_old_count_plus_the_new_delta_once(
    tmp_path: Path, consumed: bool
) -> None:
    session, _stream, row = await _overdue_session(tmp_path)
    try:
        assert "2 occurrences were missed" in (session._resume_catchup_text or "")
        if consumed:
            session._resume_grace_ends_ms = 0
            assert session._take_resume_catchup() is not None
        session.retire_wakes_to_inbox()
        # One interval farther than load saw: 3 came due, load reported 2 -> delta 1.
        await session._wake.pump(row.next_due_at + 3 * DAY + 1_000)
        (spooled,) = peek_inbox(tmp_path / "sess")
        expected = 1 if consumed else 3  # old 2 + new 1 only while the aggregate is unsent
        assert spooled.skipped_occurrences == expected
        assert spooled.text.split("\n\n")[1] == _para(expected)
        assert spooled.text.count("occurrences were missed") == (0 if expected == 1 else 1)
        # The transferred entry is gone: an abandoned drain cannot re-report it.
        assert session._resume_catchup_entries == []
        assert session._resume_catchup_text is None
        delivered = await _successor_text(tmp_path, spooled.text)
        assert delivered.count(_para(expected)) == 1
        assert "(2 occurrences were missed" not in delivered
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{"limit": 1}, {"until_at": 1}], ids=["limit", "until_at"])
async def test_final_fire_with_skips_reaches_the_successor_with_its_count(
    tmp_path: Path, extra: dict[str, Any]
) -> None:
    session, _stream = _session(tmp_path)
    try:
        due_at = int(time.time() * 1000) + 3_600_000
        if "until_at" in extra:
            extra = {"until_at": due_at + DAY}
        session.retire_wakes_to_inbox()
        session._wake.load([_row(due_at, every_ms=DAY, **extra)])
        await session._wake.pump(due_at + 2 * DAY + 5_000)
        (spooled,) = peek_inbox(tmp_path / "sess")
        assert spooled.wake and spooled.wake_id == "w1"
        assert spooled.skipped_occurrences == 2
        # Written through the owed-turn vehicle, not left to a bare one-shot re-arm.
        from local_operator.wakes.spooled import spool_owes_turn

        assert spool_owes_turn(tmp_path / "sess")
        assert session._wake.held_schedules == ()
        delivered = await _successor_text(tmp_path, spooled.text)
        assert delivered.count(_para(2)) == 1
        assert "w1" in delivered
        assert "None was missed" not in delivered
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_retiring_fire_with_nothing_to_report_keeps_the_existing_rearm(
    tmp_path: Path,
) -> None:
    session, _stream = _session(tmp_path)
    try:
        due_at = int(time.time() * 1000) + 3_600_000
        session.retire_wakes_to_inbox()
        session._wake.load([_row(due_at, every_ms=DAY, limit=1)])
        await session._wake.pump(due_at)  # punctual: no skips
        assert peek_inbox(tmp_path / "sess") == []
        (held,) = session._wake.held_schedules
        assert held.id == "w1" and held.every_ms is None and held.limit is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_failed_owed_turn_write_falls_back_to_the_held_occurrence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _stream = _session(tmp_path)
    try:

        def refuse(*_args: Any, **_kwargs: Any) -> bool:
            raise OSError("spool unavailable")

        monkeypatch.setattr("local_operator.session.runtime.inbox.append_for_successor", refuse)
        due_at = int(time.time() * 1000) + 3_600_000
        session.retire_wakes_to_inbox()
        session._wake.load([_row(due_at, every_ms=DAY, limit=1)])
        await session._wake.pump(due_at + 2 * DAY + 5_000)
        assert peek_inbox(tmp_path / "sess") == []
        # The occurrence itself is never lost; only its note may be (and is logged).
        (held,) = session._wake.held_schedules
        assert held.id == "w1" and held.every_ms is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_punctual_and_late_one_shot_deliveries_keep_their_existing_bytes(
    tmp_path: Path,
) -> None:
    from local_operator.harness.wake import format_wake_delivery_text

    session, stream = _session(tmp_path)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        now = int(time.time() * 1000)
        punctual = DueWake(schedule=_row(now, every_ms=DAY), occurrence=3)
        await session._deliver_wake(punctual)
        # The first delivery opened a turn; let it end so the second is idle too.
        await _wait_for(lambda: bool(stream.requests) and not session._is_streaming)
        late = DueWake(
            schedule=_row(now - MAX_ARM_MS - 1_000), occurrence=1, planned_total=1, final=True
        )
        await session._deliver_wake(late)
        punctual_receipt, late_receipt = _receipts(events)
        assert punctual_receipt.text == format_wake_delivery_text(punctual)
        assert late_receipt.text == (
            "(This wake was scheduled to fire earlier but is being delivered after the "
            "session resumed, so it was missed at its scheduled time.)\n\n"
            + format_wake_delivery_text(late)
        )
        await _wait_for(lambda: len(stream.requests) >= 1)
    finally:
        await session.dispose()
