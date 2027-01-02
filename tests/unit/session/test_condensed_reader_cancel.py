"""Cooperative cancellation tests for ``condensed_reader`` and ``index_read_model``."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import gc
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from local_operator.session import (
    condensed_reader,
    index_read_model,
    open_io,
    page_cache,
    replay_cache,
)
from local_operator.session import transcript_index as ti
from local_operator.session.transcript import TRANSCRIPT_FILENAME, TranscriptEntry

_WAIT = 5.0


@pytest.fixture(autouse=True)
def _reset_caches() -> Iterator[None]:
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    page_cache.reset_page_cache()
    replay_cache.replay_cache().clear()
    condensed_reader._reset_hide_cross_reproject_cache()
    yield
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    page_cache.reset_page_cache()
    replay_cache.replay_cache().clear()
    condensed_reader._reset_hide_cross_reproject_cache()
    open_io.shutdown_fallback_pool(wait=True)
    open_io.shutdown_blocking_pool(wait=True)


def _entry_line(entry_id: str, ts: float, etype: str, payload: dict[str, Any]) -> bytes:
    return (
        TranscriptEntry(id=entry_id, ts=ts, type=etype, payload=payload).to_json().encode("utf-8")
        + b"\n"
    )


def _write_turns_journal(
    root: Path,
    sid: str,
    *,
    turns: int = 8,
    tools_per_turn: int = 4,
    payload_pad: int = 200,
    settle_last: bool = True,
) -> Path:
    """Create a realistic multi-turn session journal under ``<root>/sessions/<sid>``."""
    lines: list[bytes] = []
    base_ts = 1_700_000_000.0
    pad = "x" * payload_pad
    for turn_idx in range(turns):
        t = base_ts + turn_idx * 100.0
        lines.append(
            _entry_line(
                f"{sid}-u-{turn_idx}",
                t,
                "message",
                {"role": "user", "content": [{"type": "text", "text": f"Task {turn_idx} {pad}"}]},
            )
        )
        lines.append(
            _entry_line(
                f"{sid}-att-s-{turn_idx}",
                t + 0.1,
                "custom",
                {"custom_type": "attention_started", "details": {"turn": turn_idx}},
            )
        )
        for k in range(tools_per_turn):
            cid = f"{sid}-call-{turn_idx}-{k}"
            lines.append(
                _entry_line(
                    f"{sid}-ac-{turn_idx}-{k}",
                    t + 1.0 + k * 2.0,
                    "message",
                    {
                        "role": "assistant",
                        "content": [],
                        "tool_calls": [
                            {"id": cid, "name": "bash", "arguments": {"cmd": f"echo {k}"}}
                        ],
                    },
                )
            )
            lines.append(
                _entry_line(
                    f"{sid}-tr-{turn_idx}-{k}",
                    t + 2.0 + k * 2.0,
                    "message",
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "tool_name": "bash",
                        "content": [{"type": "text", "text": f"out {turn_idx}-{k} {pad}"}],
                        "is_error": False,
                    },
                )
            )
        is_settled = settle_last or (turn_idx < turns - 1)
        if is_settled:
            ans_id = f"{sid}-ans-{turn_idx}"
            lines.append(
                _entry_line(
                    ans_id,
                    t + 60.0,
                    "message",
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"Answer {turn_idx} {pad}"}],
                    },
                )
            )
            lines.append(
                _entry_line(
                    f"{sid}-att-e-{turn_idx}",
                    t + 60.5,
                    "custom",
                    {
                        "custom_type": "completion_attention",
                        "details": {"anchor": ans_id, "kind": "closed"},
                    },
                )
            )
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / TRANSCRIPT_FILENAME).write_bytes(b"".join(lines))
    return sdir


def _build_companion(root: Path, sid: str) -> ti.TranscriptIndex:
    idx = ti.refresh_index(root, sid)
    assert idx is not None
    assert index_read_model.publish(root, sid, idx)
    return idx


def test_pre_cancelled_event_aborts_before_path1_and_never_falls_back_to_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pre-set cancel_event raises FlightCancelled before Path 1, Path 2, or Path 3 runs."""
    sid = "precancel001"
    sdir = _write_turns_journal(tmp_path, sid, turns=3, tools_per_turn=2)
    _build_companion(tmp_path, sid)

    called: list[str] = []
    monkeypatch.setattr(
        condensed_reader,
        "_verify_append_anchor",
        lambda *_a, **_kw: called.append("verify_append_anchor"),
    )
    monkeypatch.setattr(
        index_read_model,
        "condensed_window",
        lambda *_a, **_kw: called.append("condensed_window"),
    )
    monkeypatch.setattr(
        condensed_reader,
        "_resident_condensed_window",
        lambda *_a, **_kw: called.append("resident"),
    )
    monkeypatch.setattr(
        condensed_reader,
        "read_condensed_tail_streaming",
        lambda *_a, **_kw: called.append("streaming"),
    )

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(open_io.FlightCancelled):
        condensed_reader.read_condensed_page(sdir, session_id=sid, cancel_event=cancel)
    assert called == [], f"no read path should run when pre-cancelled, saw {called}"


def test_mid_read_cancel_during_path1_condensed_window_never_falls_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FlightCancelled inside Path 1 must propagate directly (never fall to Path 2 or Path 3)."""
    sid = "path1cancel1"
    sdir = _write_turns_journal(tmp_path, sid, turns=6, tools_per_turn=3)
    _build_companion(tmp_path, sid)

    cancel = threading.Event()
    real_fetch_run_ranges = index_read_model._fetch_run_ranges
    fallbacks: list[str] = []

    def cancel_inside_sql(*args: Any, **kwargs: Any) -> Any:
        # Cancel mid-Path-1 right inside SQLite range resolution; the companion
        # reader must raise FlightCancelled without retrying or returning corrupt.
        cancel.set()
        return real_fetch_run_ranges(*args, **kwargs)

    monkeypatch.setattr(index_read_model, "_fetch_run_ranges", cancel_inside_sql)
    monkeypatch.setattr(
        condensed_reader,
        "_resident_condensed_window",
        lambda *_a, **_kw: fallbacks.append("path2"),
    )
    monkeypatch.setattr(
        condensed_reader,
        "read_condensed_tail_streaming",
        lambda *_a, **_kw: fallbacks.append("path3"),
    )

    with pytest.raises(open_io.FlightCancelled):
        condensed_reader.read_condensed_page(
            sdir,
            session_id=sid,
            limit_turns=6,
            journal_order=True,
            cancel_event=cancel,
        )
    assert fallbacks == [], f"cancelled Path 1 fell through to {fallbacks}"


def test_mid_read_cancel_during_path2_resident_never_falls_through_to_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FlightCancelled inside Path 2 resident select propagates without falling to Path 3."""
    sid = "path2cancel1"
    sdir = _write_turns_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    idx = ti.refresh_index(tmp_path, sid)
    assert idx is not None
    # Keep resident index in memory, force Path 1 miss so Path 2 runs.
    ti._remember(ti._key(tmp_path, sid), idx, None)
    monkeypatch.setattr(
        index_read_model,
        "condensed_window",
        lambda *_a, **_kw: index_read_model.Result("missing"),
    )

    cancel = threading.Event()
    real_resident = condensed_reader._resident_condensed_window
    streaming_calls: list[str] = []

    def cancel_inside_resident(*args: Any, **kwargs: Any) -> Any:
        cancel.set()
        return real_resident(*args, **kwargs)

    monkeypatch.setattr(condensed_reader, "_resident_condensed_window", cancel_inside_resident)
    monkeypatch.setattr(
        condensed_reader,
        "read_condensed_tail_streaming",
        lambda *_a, **_kw: streaming_calls.append("streaming"),
    )

    with pytest.raises(open_io.FlightCancelled):
        condensed_reader.read_condensed_page(sdir, session_id=sid, cancel_event=cancel)
    assert streaming_calls == []


def test_mid_read_cancel_during_assemble_pread_and_strip_aborts_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling during _pread_entries_by_seq or _strip_and_clip_entries aborts Path 1 cleanly."""
    sid = "assemblecnl1"
    # Build enough rows (> 64 entries) to exercise the per-32 inner checks in pread & strip.
    sdir = _write_turns_journal(tmp_path, sid, turns=1, tools_per_turn=50, settle_last=False)
    _build_companion(tmp_path, sid)

    streaming_calls: list[str] = []
    monkeypatch.setattr(
        condensed_reader,
        "read_condensed_tail_streaming",
        lambda *_a, **_kw: streaming_calls.append("streaming"),
    )

    # 1. Cancel during _pread_entries_by_seq after parsing first 10 entries.
    cancel_pread = threading.Event()
    real_from_json_bytes = TranscriptEntry.from_json_bytes
    pread_decodes = 0

    def counting_from_json_bytes(raw: bytes) -> TranscriptEntry | None:
        nonlocal pread_decodes
        pread_decodes += 1
        if pread_decodes == 10:
            cancel_pread.set()
        return real_from_json_bytes(raw)

    with monkeypatch.context() as m:
        m.setattr(TranscriptEntry, "from_json_bytes", staticmethod(counting_from_json_bytes))
        with pytest.raises(open_io.FlightCancelled):
            condensed_reader.read_condensed_page(
                sdir, session_id=sid, live=True, cancel_event=cancel_pread
            )
    # Checked every 32 rows inside _pread_entries_by_seq, so it stops well before all 102 rows.
    assert 10 <= pread_decodes <= 40, f"expected early abort in pread, decoded {pread_decodes}"
    assert streaming_calls == []

    # 2. Cancel during _strip_and_clip_entries after stripping the first 10 rows.
    cancel_strip = threading.Event()
    real_memo_wire = condensed_reader._memo_wire_entry_dict
    strip_prepared = 0

    def counting_memo_wire(entry: TranscriptEntry, memo: Any) -> dict[str, Any]:
        nonlocal strip_prepared
        strip_prepared += 1
        if strip_prepared == 10:
            cancel_strip.set()
        return real_memo_wire(entry, memo)

    with monkeypatch.context() as m:
        m.setattr(condensed_reader, "_memo_wire_entry_dict", counting_memo_wire)
        with pytest.raises(open_io.FlightCancelled):
            condensed_reader.read_condensed_page(
                sdir, session_id=sid, live=True, cancel_event=cancel_strip
            )
    assert 10 <= strip_prepared <= 40, f"expected early abort in strip, prepared {strip_prepared}"
    assert streaming_calls == []


def test_mid_read_cancel_during_path3_streaming_and_bounded_raw_tail_aborts_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path 3 streaming (both generic walk and bounded raw-tail snapshot) aborts mid-scan."""
    # Case A: Generic Path 3 backward streaming walk (settled multi-turn, no companion).
    sid_a = "streamcnl001"
    sdir_a = _write_turns_journal(tmp_path, sid_a, turns=12, tools_per_turn=10, payload_pad=120)
    cancel_a = threading.Event()
    real_from_json_bytes = TranscriptEntry.from_json_bytes
    parsed_a = 0

    def counting_stream_parse(raw: bytes) -> TranscriptEntry | None:
        nonlocal parsed_a
        parsed_a += 1
        if parsed_a == 12:
            cancel_a.set()
        return real_from_json_bytes(raw)

    with monkeypatch.context() as m:
        m.setattr(TranscriptEntry, "from_json_bytes", staticmethod(counting_stream_parse))
        with pytest.raises(open_io.FlightCancelled):
            condensed_reader.read_condensed_tail_streaming(
                sdir_a,
                session_id=sid_a,
                limit_turns=12,
                max_seconds=5.0,
                max_wire_bytes=condensed_reader.CONDENSED_HISTORY_MAX_WIRE_BYTES,
                cancel_event=cancel_a,
            )
    assert 12 <= parsed_a <= 50, f"generic streaming walk should stop early, parsed {parsed_a}"

    # Case B: _bounded_raw_tail_snapshot (live=True, snapshot budget, single huge unsettled run).
    sid_b = "rawtailcnl01"
    sdir_b = _write_turns_journal(
        tmp_path, sid_b, turns=1, tools_per_turn=80, payload_pad=120, settle_last=False
    )
    cancel_b = threading.Event()
    real_from_json = TranscriptEntry.from_json
    parsed_b = 0

    def counting_raw_tail_parse(raw: str) -> TranscriptEntry | None:
        nonlocal parsed_b
        parsed_b += 1
        if parsed_b == 12:
            cancel_b.set()
        return real_from_json(raw)

    with monkeypatch.context() as m:
        m.setattr(TranscriptEntry, "from_json", staticmethod(counting_raw_tail_parse))
        with pytest.raises(open_io.FlightCancelled):
            condensed_reader.read_condensed_tail_streaming(
                sdir_b,
                session_id=sid_b,
                live=True,
                max_seconds=5.0,
                max_wire_bytes=condensed_reader.CONDENSED_SNAPSHOT_MAX_WIRE_BYTES,
                cancel_event=cancel_b,
            )
    assert 12 <= parsed_b <= 50, f"bounded raw tail should stop early, parsed {parsed_b}"


@pytest.mark.asyncio
async def test_abandoned_reads_free_saturated_three_worker_pool_for_live_click(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real-path saturation proof: cancelling 3 active reads frees a 3-worker pool immediately.

    Simulates the production v0.136.49 ``lop-io-snap`` saturation episode: 3 rapid
    aborted switches occupy all 3 snapshot workers, and a 4th live click queues behind
    them. Cooperative ``FlightCancelled`` aborts the 3 abandoned workers promptly so
    the 4th live ``read_condensed_page`` completes well within budget instead of
    waiting behind dead reads.
    """
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, Any]] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    # Build 3 heavy indexed sessions (the aborted switches) and 1 live target session.
    slow_sids = ["sat-slow-001", "sat-slow-002", "sat-slow-003"]
    slow_dirs = [
        _write_turns_journal(tmp_path, sid, turns=1, tools_per_turn=40, settle_last=False)
        for sid in slow_sids
    ]
    for sid in slow_sids:
        _build_companion(tmp_path, sid)

    live_sid = "sat-live-004"
    live_dir = _write_turns_journal(tmp_path, live_sid, turns=2, tools_per_turn=2)
    _build_companion(tmp_path, live_sid)

    # Gate the 3 slow reads inside real ``_pread_entries_by_seq`` (via the real
    # ``TranscriptEntry.from_json_bytes`` decode loop) so all 3 pool threads are
    # provably occupied simultaneously before we cancel them. Without cooperative
    # cancellation, each slow worker would sit for 10s blocking the entire 3-worker
    # pool; WITH cooperative cancellation, ``cancel.wait(10.0)`` wakes immediately
    # and the real ``_pread_entries_by_seq`` check raises ``FlightCancelled``.
    entered_lock = threading.Lock()
    entered_sids: set[str] = set()
    all_three_running = threading.Event()
    slow_release = threading.Event()
    aborted_in_reader = 0
    real_pread = condensed_reader._pread_entries_by_seq

    def instrumented_pread(
        journal: Path,
        ranges_by_seq: Any,
        *,
        expected_inode: int | None = None,
        file_size: int | None = None,
        cancel: threading.Event | None = None,
    ) -> dict[int, TranscriptEntry]:
        nonlocal aborted_in_reader
        sid = journal.parent.name
        if sid in slow_sids:
            assert cancel is not None, "offload_coalesced must bind cancel event into reader"
            with entered_lock:
                entered_sids.add(sid)
                if len(entered_sids) == len(slow_sids):
                    all_three_running.set()
            # Simulate a multi-second slow read on a huge journal that only finishes
            # early if cooperative cancellation wakes it.
            cancel.wait(10.0)
            if not cancel.is_set():
                slow_release.wait(10.0)
        try:
            return real_pread(
                journal,
                ranges_by_seq,
                expected_inode=expected_inode,
                file_size=file_size,
                cancel=cancel,
            )
        except open_io.FlightCancelled:
            with entered_lock:
                aborted_in_reader += 1
            raise

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", instrumented_pread)

    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="test-lop-io-snap")

    async def three_worker_lane(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        ctx = contextvars.copy_context()
        call = functools.partial(ctx.run, fn, *args, **kwargs)
        return await loop.run_in_executor(pool, call)

    try:
        with open_io.use_worker(three_worker_lane):
            aborted_tasks = [
                asyncio.create_task(
                    open_io.offload_coalesced(
                        ("condensed", sid),
                        condensed_reader.read_condensed_page,
                        sdir,
                        session_id=sid,
                        live=True,
                        journal_order=True,
                        snapshot_budget=True,
                    )
                )
                for sid, sdir in zip(slow_sids, slow_dirs, strict=True)
            ]

            deadline = time.monotonic() + _WAIT
            while not all_three_running.is_set():
                assert time.monotonic() < deadline, "all 3 slow reads did not enter the pool"
                await asyncio.sleep(0.005)

            # All 3 snapshot workers are now saturated. Cancel all 3 aborted switches
            # and immediately submit the 4th live conversation open.
            for task in aborted_tasks:
                task.cancel()
            for task in aborted_tasks:
                with pytest.raises(asyncio.CancelledError):
                    await task

            live_started = time.monotonic()
            live_page = await open_io.offload_coalesced(
                ("condensed", live_sid),
                condensed_reader.read_condensed_page,
                live_dir,
                session_id=live_sid,
                journal_order=True,
                snapshot_budget=True,
            )
            live_elapsed = time.monotonic() - live_started

        assert live_page.condensed_state == "indexed"
        assert len(live_page.entries) > 0
        # Without cooperative cancellation, all 3 threads stay blocked for 10 s.
        assert live_elapsed < 1.5, f"4th live read waited {live_elapsed:.2f}s behind dead workers"

        abort_deadline = time.monotonic() + _WAIT
        while aborted_in_reader < 3:
            assert (
                time.monotonic() < abort_deadline
            ), f"only {aborted_in_reader}/3 abandoned workers raised FlightCancelled"
            await asyncio.sleep(0.005)
        gc.collect()
        await asyncio.sleep(0)
        assert unhandled == []
    finally:
        slow_release.set()
        pool.shutdown(wait=True)
        loop.set_exception_handler(previous_handler)
