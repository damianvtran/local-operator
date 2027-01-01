"""Regression tests for Phase 12B: switch(200) tail bottlenecks & structural macOS serve QoS.

Covers all five slices:
1. Tail-only ``raw_batch_rows`` enabled on unsettled tail runs even when
   ``is_prefix=True`` (including trailing silent rows, multi-batch reopen via
   ``raw_range_reader`` with prefix witness, ``before_id`` mid-run pagination,
   and witness invalidation on compaction/republish).
2. Single-attempt ``_read()`` promotion on concurrent live append when
   ``prefix_ok=True`` and ``probe.state == "ready"`` (zero wasted ``retry=1``
   SQLite re-scan, updated ``live_source`` spliced into ``_assemble_indexed_page``,
   plus ``PRAGMA mmap_size=8388608`` with clean unlink on close).
3. Bounded backward tail read for large unindexed suffixes on unsettled tail
   snapshot opens (skipping full forward ``_read_appended_suffix`` while keeping
   100% bit-for-bit parity on ``entries``, ``has_more``, ``next_before_id``,
   ``journal_ordinals``, ``hide_cross_session``, ``attention_started``, and
   fail-closed handling of torn/malformed suffixes and ``live=False`` settlement).
4. Conservative upper-bound JSON byte estimator (``_estimate_json_bytes_upper``)
   skipping redundant full-payload ``json.dumps`` inside ``sync_wire_payload``
   while preserving bit-for-bit identical trimming at ``_MODEL_CATALOGUE_LINE_LIMIT``
   including Unicode/escape/control/surrogate/subclass stress cases.
5. Structural macOS QoS promotion via one-time idempotent
   ``threading.Thread._bootstrap_inner`` hook in ``serve_qos.prioritize_serve_loop()``
   covering bare ``threading.Thread`` and ``anyio.to_thread.run_sync`` workers,
   with strict boundary isolation when inactive and exception-safe startup.
"""

from __future__ import annotations

import ctypes
import json
import sqlite3
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import anyio
import pytest

from local_operator.server import desktop, serve_qos
from local_operator.session import condensed_reader, frontend_state, index_read_model
from local_operator.session import transcript_index as ti
from local_operator.session.condensed_reader import CondensedReadPhases
from local_operator.session.frontend_state import (
    FrontendSessionState,
    FrontendStateStore,
    JobState,
    PendingAskState,
    _estimate_json_bytes_upper,
    sync_wire_payload,
)
from local_operator.session.transcript import TRANSCRIPT_FILENAME


def _entry_line(entry_id: str, ts: float, etype: str, payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            {"id": entry_id, "ts": ts, "type": etype, "payload": payload},
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _settled_turn_lines(turn_idx: int, *, base_ts: float = 1_700_000_000.0) -> list[bytes]:
    t = base_ts + turn_idx * 100.0
    tok = f"tok-{turn_idx}"
    return [
        _entry_line(
            f"u-{turn_idx}",
            t,
            "message",
            {"role": "user", "content": [{"type": "text", "text": f"Turn {turn_idx}"}]},
        ),
        _entry_line(
            f"as-{turn_idx}",
            t + 0.1,
            "custom",
            {"custom_type": "attention_started", "details": {"token": tok}},
        ),
        _entry_line(
            f"ac-{turn_idx}",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {"id": f"cid-{turn_idx}", "name": "bash", "arguments": {"cmd": "ls"}}
                ],
            },
        ),
        _entry_line(
            f"tr-{turn_idx}",
            t + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": f"cid-{turn_idx}",
                "tool_name": "bash",
                "content": [{"type": "text", "text": f"out-{turn_idx}"}],
            },
        ),
        _entry_line(
            f"ans-{turn_idx}",
            t + 3.0,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": f"Done {turn_idx}"}]},
        ),
        _entry_line(
            f"ca-{turn_idx}",
            t + 4.0,
            "custom",
            {"custom_type": "completion_attention", "details": {"token": tok}},
        ),
    ]


def _unsettled_tail_lines(
    *,
    num_pairs: int,
    prefix: str = "tail",
    payload_text: str = "tool-output",
    base_ts: float = 1_701_000_000.0,
    with_cross_session: bool = False,
) -> list[bytes]:
    lines: list[bytes] = [
        _entry_line(
            f"u-{prefix}",
            base_ts,
            "message",
            {"role": "user", "content": [{"type": "text", "text": f"Start {prefix}"}]},
        ),
        _entry_line(
            f"as-{prefix}",
            base_ts + 0.1,
            "custom",
            {"custom_type": "attention_started", "details": {"token": f"tok-{prefix}"}},
        ),
    ]
    for k in range(num_pairs):
        t = base_ts + 1.0 + k * 2.0
        cid = f"cid-{prefix}-{k}"
        tname = "send" if (with_cross_session and k % 5 == 0) else "bash"
        args = {"to": "peer-1", "text": "ping"} if tname == "send" else {"cmd": f"echo {k}"}
        lines.append(
            _entry_line(
                f"ac-{prefix}-{k}",
                t,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": cid, "name": tname, "arguments": args}],
                },
            )
        )
        lines.append(
            _entry_line(
                f"tr-{prefix}-{k}",
                t + 0.5,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": tname,
                    "content": [{"type": "text", "text": f"{payload_text}-{k}"}],
                },
            )
        )
    return lines


def _append_tool_pairs(
    journal: Path,
    *,
    num_pairs: int,
    prefix: str,
    payload_text: str,
    base_ts: float,
    include_blank_and_custom: bool = False,
    with_cross_session: bool = False,
) -> None:
    chunks: list[bytes] = []
    for k in range(num_pairs):
        t = base_ts + k * 2.0
        if include_blank_and_custom and k % 7 == 0:
            chunks.append(b"\n")
            chunks.append(
                _entry_line(
                    f"cust-skip-{prefix}-{k}",
                    t - 0.1,
                    "custom",
                    {"custom_type": "turn_budget_tick", "details": {"k": k}},
                )
            )
        if include_blank_and_custom and k % 15 == 0:
            chunks.append(
                _entry_line(
                    f"att-{prefix}-{k}",
                    t - 0.05,
                    "custom",
                    {"custom_type": "attention_started", "details": {"token": f"tok-{prefix}-{k}"}},
                )
            )
        cid = f"cid-{prefix}-{k}"
        tname = "send" if (with_cross_session and k % 6 == 0) else "bash"
        args = {"to": "peer-2", "text": "status"} if tname == "send" else {"cmd": f"step {k}"}
        chunks.append(
            _entry_line(
                f"ac-{prefix}-{k}",
                t,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": cid, "name": tname, "arguments": args}],
                },
            )
        )
        chunks.append(
            _entry_line(
                f"tr-{prefix}-{k}",
                t + 0.5,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": tname,
                    "content": [{"type": "text", "text": f"{payload_text}-{k}"}],
                },
            )
        )
    with journal.open("ab") as fh:
        fh.write(b"".join(chunks))


def _page_snapshot(page: condensed_reader.CondensedPageResult) -> dict[str, Any]:
    return {
        "entries": page.entries,
        "collapsed_segments": page.collapsed_segments,
        "has_more": page.has_more,
        "cursor_missing": page.cursor_missing,
        "has_newer": page.has_newer,
        "next_before_id": page.next_before_id,
        "condensed_state": page.condensed_state,
        "journal_generation": page.journal_generation,
        "journal_order_state": page.journal_order_state,
        "journal_ordinals": page.journal_ordinals,
        "journal_missing_ids": page.journal_missing_ids,
        "inline_ui": page.inline_ui,
        "needs_index_refresh": page.needs_index_refresh,
    }


def _build_session(tmp_path: Path, sid: str, lines: list[bytes]) -> tuple[Path, Path]:
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    journal = sdir / TRANSCRIPT_FILENAME
    journal.write_bytes(b"".join(lines))
    idx = ti.refresh_index(tmp_path, sid)
    assert idx is not None
    assert index_read_model.publish(tmp_path, sid, idx) is not None
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    return sdir, journal


# ---------------------------------------------------------------------------
# 1. Part 1.1 — Prefix raw_batch_rows on unsettled tail runs
# ---------------------------------------------------------------------------


def test_prefix_raw_batch_rows_avoids_full_node_scan_and_matches_eager_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``is_prefix=True`` unsettled tail runs fetch only ``raw_batch_rows`` from SQLite."""
    sid = "p12b-prefix-raw-batch"
    lines: list[bytes] = []
    for turn in range(4):
        lines.extend(_settled_turn_lines(turn))
    # Giant unsettled tail run: 500 tool pairs = 1,002 rows (> _RAW_RUN_BATCH_ROWS = 256).
    lines.extend(
        _unsettled_tail_lines(
            num_pairs=500,
            prefix="giant",
            payload_text="P" * 180,
            with_cross_session=True,
        )
    )
    # Include trailing silent custom rows AFTER tail.last_seq (before covered_rows)
    # to verify the trailing-gap prefetch & on-demand reader parity.
    lines.append(
        _entry_line(
            "silent-trailing-1",
            1_701_900_000.0,
            "custom",
            {"custom_type": "turn_budget_tick", "details": {"step": 1}},
        )
    )
    lines.append(
        _entry_line(
            "silent-trailing-2",
            1_701_900_001.0,
            "custom",
            {"custom_type": "attention_started", "details": {"token": "tok-silent"}},
        )
    )
    sdir, journal = _build_session(tmp_path, sid, lines)

    # Append a modest live suffix (still under bounded-suffix threshold) so
    # is_prefix=True and runs[-1] is extended across the silent trailing gap.
    _append_tool_pairs(
        journal,
        num_pairs=12,
        prefix="live",
        payload_text="L" * 180,
        base_ts=1_702_000_000.0,
    )
    st = journal.stat()
    live_source = (st.st_ino, st.st_size, st.st_mtime)

    # Direct selector verification: raw_ranges is enabled under is_prefix=True
    # and node_ranges stays bounded instead of loading all 1,002+ rows.
    res = index_read_model.condensed_window(
        tmp_path,
        sid,
        limit_turns=12,
        source=live_source,
        prefix_ok=True,
        defer_older_runs=True,
        raw_batch_rows=256,
    )
    assert res.state == "ready"
    sel = res.value
    assert isinstance(sel, index_read_model.CondensedWindowSelection)
    assert sel.is_prefix is True
    assert sel.deferred_older is not None
    assert sel.deferred_older.witness.is_prefix is True
    assert sel.deferred_older.count == 4
    assert sel.deferred_older.rows == ()
    assert len(sel.runs) == 1
    assert sel.raw_ranges is not None
    assert sel.raw_ranges.witness.is_prefix is True
    assert len(sel.node_ranges) < 400, f"expected bounded node_ranges, got {len(sel.node_ranges)}"

    def _force_eager(m: pytest.MonkeyPatch) -> None:
        orig_cw = index_read_model.condensed_window

        def eager_cw(*a: Any, **kw: Any) -> index_read_model.Result:
            kw["defer_older_runs"] = False
            kw["raw_batch_rows"] = None
            return orig_cw(*a, **kw)

        m.setattr(index_read_model, "condensed_window", eager_cw)

    # Verify parity across:
    # - saturated batch 1 (zero raw_range_reader reopen)
    # - unsaturated batch 1 requiring batch 2+ via raw_range_reader (prefix witness)
    # - before_id mid-run pagination while is_prefix=True
    # - live=True/False and hide_cross_session=True/False
    raw_reader_opens = 0
    orig_raw_reader = index_read_model.raw_range_reader

    @contextmanager
    def spy_raw_reader(witness: index_read_model.PublicationWitness) -> Iterator[Any]:
        with orig_raw_reader(witness) as fetch:

            def _wrapped_fetch(lo: int, hi: int) -> dict[int, tuple[str, int, int]]:
                nonlocal raw_reader_opens
                raw_reader_opens += 1
                return fetch(lo, hi)

            yield _wrapped_fetch

    monkeypatch.setattr(index_read_model, "raw_range_reader", spy_raw_reader)

    # Saturated in batch 1: 0 secondary raw_range_reader fetches.
    raw_reader_opens = 0
    got_small = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        max_wire_bytes=16_000,
    )
    assert raw_reader_opens == 0
    with monkeypatch.context() as m:
        _force_eager(m)
        want_small = condensed_reader.read_condensed_page(
            sdir,
            limit_turns=12,
            live=True,
            session_id=sid,
            journal_order=True,
            max_wire_bytes=16_000,
        )
    assert _page_snapshot(got_small) == _page_snapshot(want_small)
    assert got_small.condensed_state == "indexed"
    assert got_small.has_more is True

    # Multi-batch reopen under is_prefix=True (budget large enough to pull >256 rows).
    raw_reader_opens = 0
    got_multi = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        hide_cross_session=True,
        max_wire_bytes=240_000,
    )
    assert raw_reader_opens >= 1, "expected raw_range_reader to fetch older batch under prefix"
    with monkeypatch.context() as m:
        _force_eager(m)
        want_multi = condensed_reader.read_condensed_page(
            sdir,
            limit_turns=12,
            live=True,
            session_id=sid,
            journal_order=True,
            hide_cross_session=True,
            max_wire_bytes=240_000,
        )
    assert _page_snapshot(got_multi) == _page_snapshot(want_multi)

    # Mid-unsettled-run before_id pagination while is_prefix=True.
    cursor = got_small.next_before_id
    assert cursor is not None
    # Pick a cursor strictly inside the companion-covered portion of the unsettled run.
    mid_cursor = "tr-giant-450"
    got_before = condensed_reader.read_condensed_page(
        sdir,
        before_id=mid_cursor,
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
        max_wire_bytes=20_000,
    )
    with monkeypatch.context() as m:
        _force_eager(m)
        want_before = condensed_reader.read_condensed_page(
            sdir,
            before_id=mid_cursor,
            limit_turns=12,
            live=False,
            session_id=sid,
            journal_order=True,
            max_wire_bytes=20_000,
        )
    assert _page_snapshot(got_before) == _page_snapshot(want_before)


def test_prefix_raw_batch_rows_witness_invalidates_on_republish_and_redoes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Republishing the companion mid-span invalidates a prefix witness and redoes eagerly."""
    sid = "p12b-prefix-witness-race"
    lines = _settled_turn_lines(0) + _unsettled_tail_lines(
        num_pairs=400, prefix="race", payload_text="R" * 160
    )
    sdir, journal = _build_session(tmp_path, sid, lines)
    _append_tool_pairs(
        journal, num_pairs=5, prefix="live", payload_text="L" * 160, base_ts=1_702_000_000.0
    )

    republished = False
    orig_raw_reader = index_read_model.raw_range_reader

    def racing_raw_reader(witness: index_read_model.PublicationWitness) -> Any:
        nonlocal republished
        if not republished:
            republished = True
            # Republish canonical index + companion before batch 2 opens.
            fresh = ti.refresh_index(tmp_path, sid)
            assert fresh is not None
            assert index_read_model.publish(tmp_path, sid, fresh) is not None
        return orig_raw_reader(witness)

    monkeypatch.setattr(index_read_model, "raw_range_reader", racing_raw_reader)
    page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        max_wire_bytes=160_000,
    )
    assert republished is True
    assert page.condensed_state == "indexed"
    assert any(row["id"] == "tr-live-4" for row in page.entries)


# ---------------------------------------------------------------------------
# 2. Part 1.2 — Zero retry=1 on concurrent live append + PRAGMA mmap_size
# ---------------------------------------------------------------------------


def test_condensed_window_accepts_attempt1_on_concurrent_append_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A monotonic append during Attempt 1 of a ready read avoids ``retry=1`` and splices suffix."""
    sid = "p12b-no-retry-append"
    lines = _settled_turn_lines(0) + _unsettled_tail_lines(
        num_pairs=350, prefix="conc", payload_text="C" * 140
    )
    sdir, journal = _build_session(tmp_path, sid, lines)

    connect_calls = 0
    appended_mid_select = False
    orig_connect = sqlite3.connect

    def spy_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        nonlocal connect_calls, appended_mid_select
        conn = orig_connect(*args, **kwargs)
        connect_calls += 1
        if not appended_mid_select and isinstance(args[0], str) and "immutable=1" in args[0]:
            appended_mid_select = True
            # Simulate live runtime appending a new row WHILE Attempt 1 is executing.
            _append_tool_pairs(
                journal,
                num_pairs=2,
                prefix="concurrent",
                payload_text="NEW-LIVE-DATA",
                base_ts=1_702_500_000.0,
            )
        return conn

    monkeypatch.setattr(sqlite3, "connect", spy_connect)

    phases: list[CondensedReadPhases] = []
    page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        max_wire_bytes=20_000,
        phases_out=phases,
    )
    assert appended_mid_select is True
    assert phases and phases[0].select_retry == 0, f"expected zero retry, got {phases}"
    # 1 connect for condensed_window Attempt 1 + 1 for upfront deferred_older
    # materialization when promoted to prefix (still strictly < retry + redo).
    assert connect_calls <= 2, f"unexpected SQLite reconnects: {connect_calls}"
    assert page.condensed_state == "indexed"
    assert page.needs_index_refresh is True
    # The concurrently appended rows MUST be spliced into the served page!
    entry_ids = [row["id"] for row in page.entries]
    assert "tr-concurrent-1" in entry_ids, f"concurrent append missing from page: {entry_ids[-5:]}"

    # Verify bit-for-bit parity with a fresh read taken right after the append.
    monkeypatch.undo()
    fresh = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        max_wire_bytes=20_000,
    )
    assert _page_snapshot(page) == _page_snapshot(fresh)


def test_concurrent_republish_or_over_budget_append_still_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Republish, inode swap, or append beyond prefix budget must NOT skip retry."""
    sid = "p12b-retry-guards"
    lines = _settled_turn_lines(0) + _unsettled_tail_lines(num_pairs=5, prefix="g")
    _sdir, journal = _build_session(tmp_path, sid, lines)

    # Case 1: append exceeds _APPEND_PREFIX_ACCEPT_MAX_BYTES -> cannot promote Attempt 1.
    monkeypatch.setattr(index_read_model, "_APPEND_PREFIX_ACCEPT_MAX_BYTES", 16)
    appended = False
    orig_connect = sqlite3.connect

    def append_on_open(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        nonlocal appended
        conn = orig_connect(*args, **kwargs)
        if not appended and isinstance(args[0], str) and "immutable=1" in args[0]:
            appended = True
            _append_tool_pairs(
                journal, num_pairs=1, prefix="over", payload_text="X" * 100, base_ts=1_703_000_000.0
            )
        return conn

    monkeypatch.setattr(sqlite3, "connect", append_on_open)
    retries: list[int] = []
    res = index_read_model.condensed_window(
        tmp_path, sid, limit_turns=4, prefix_ok=True, retries_out=retries
    )
    assert appended is True
    assert retries == [1], "append exceeding prefix accept budget must retry"
    assert res.state == "ready"
    assert res.value.is_prefix is True

    # Case 2: real publication move (new canonical index) -> must retry to new companion.
    monkeypatch.undo()
    _sdir2, journal2 = _build_session(tmp_path, "p12b-retry-repub", lines)
    republished = False

    def republish_on_open(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        nonlocal republished
        conn = orig_connect(*args, **kwargs)
        if not republished and isinstance(args[0], str) and "immutable=1" in args[0]:
            republished = True
            _append_tool_pairs(
                journal2, num_pairs=1, prefix="rep", payload_text="Y", base_ts=1_703_100_000.0
            )
            fresh = ti.refresh_index(tmp_path, "p12b-retry-repub")
            assert fresh is not None
            assert index_read_model.publish(tmp_path, "p12b-retry-repub", fresh) is not None
        return conn

    monkeypatch.setattr(sqlite3, "connect", republish_on_open)
    retries2: list[int] = []
    res2 = index_read_model.condensed_window(
        tmp_path, "p12b-retry-repub", limit_turns=4, prefix_ok=True, retries_out=retries2
    )
    assert republished is True
    assert retries2 == [1], "republished canonical index must retry against new companion"
    assert res2.state == "ready"
    assert res2.value.is_prefix is False


def test_companion_read_sets_mmap_size_and_handles_pragma_error_cleanly(
    tmp_path: Path,
) -> None:
    """``_configure_read_db`` sets ``PRAGMA mmap_size=8388608`` and survives errors cleanly."""
    sid = "p12b-mmap"
    lines = _settled_turn_lines(0)
    _sdir, _journal = _build_session(tmp_path, sid, lines)

    probe = index_read_model.header(tmp_path, sid)
    assert probe.state == "ready"
    pub_path = probe.value.path

    # Normal read configures mmap_size=8388608 and closes cleanly so unlink works.
    seen_mmap: list[int] = []

    def inspect_mmap(db: sqlite3.Connection, _pub: Any, _meta: dict[str, Any]) -> int:
        val = int(db.execute("PRAGMA mmap_size").fetchone()[0])
        seen_mmap.append(val)
        return val

    res = index_read_model._read(tmp_path, sid, inspect_mmap)
    assert res.state == "ready"
    assert seen_mmap == [index_read_model._READ_MMAP_BYTES]
    pub_path.unlink()
    assert not pub_path.exists()

    # Error tolerance on platforms/builds that reject PRAGMA mmap_size.
    class _FakeDb:
        def __init__(self) -> None:
            self.pragmas: list[str] = []

        def execute(self, sql: str) -> None:
            self.pragmas.append(sql)
            if "mmap_size" in sql:
                raise sqlite3.OperationalError("mmap not supported")

    fake_db = _FakeDb()
    index_read_model._configure_read_db(fake_db)  # type: ignore[arg-type]
    assert fake_db.pragmas == [
        "PRAGMA trusted_schema=OFF",
        "PRAGMA query_only=ON",
        f"PRAGMA mmap_size={index_read_model._READ_MMAP_BYTES}",
    ]


# ---------------------------------------------------------------------------
# 3. Part 1.3 — Bounded _read_appended_suffix on large unindexed bursts
# ---------------------------------------------------------------------------


def test_bounded_appended_suffix_tail_skips_full_parse_and_matches_full_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large unindexed burst (> 256 KiB) on unsettled tail skips full parse with parity."""
    sid = "p12b-bounded-suffix"
    lines = _settled_turn_lines(0) + _unsettled_tail_lines(num_pairs=20, prefix="base")
    sdir, journal = _build_session(tmp_path, sid, lines)

    # Append a > 400 KiB burst (> CONDENSED_SNAPSHOT_MAX_WIRE_BYTES = 256 KiB)
    # containing blank lines, head-skippable custom rows, attention_started
    # markers, cross-session tool rows, and a new user turn mid-burst.
    _append_tool_pairs(
        journal,
        num_pairs=60,
        prefix="burst-a",
        payload_text="A" * 2400,
        base_ts=1_702_000_000.0,
        include_blank_and_custom=True,
        with_cross_session=True,
    )
    # Start a new turn mid-burst, then append another >320 KiB of active work
    # so the newest run alone saturates the 256 KiB snapshot wire budget.
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "u-burst-b",
                1_702_500_000.0,
                "message",
                {"role": "user", "content": [{"type": "text", "text": "Continue burst B"}]},
            )
        )
        fh.write(
            _entry_line(
                "as-burst-b",
                1_702_500_000.5,
                "custom",
                {"custom_type": "attention_started", "details": {"token": "tok-burst-b"}},
            )
        )
    _append_tool_pairs(
        journal,
        num_pairs=130,
        prefix="burst-b",
        payload_text="B" * 2400,
        base_ts=1_702_500_001.0,
        include_blank_and_custom=True,
        with_cross_session=True,
    )

    def forbid_full_suffix(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("_read_appended_suffix must be skipped for large unsettled burst")

    for live_flag in (True, False):
        for hide_cross in (False, True):
            with monkeypatch.context() as m:
                m.setattr(condensed_reader, "_read_appended_suffix", forbid_full_suffix)
                fast = condensed_reader.read_condensed_page(
                    sdir,
                    limit_turns=12,
                    live=live_flag,
                    hide_cross_session=hide_cross,
                    session_id=sid,
                    journal_order=True,
                    snapshot_budget=True,
                )
            with monkeypatch.context() as m:
                m.setattr(
                    condensed_reader, "_read_bounded_appended_suffix_page", lambda *a, **kw: None
                )
                # Ensure full path also exercises inline re-projection (not row-bound bailout).
                m.setattr(condensed_reader, "_APPEND_REPROJECT_MAX_ROWS", 10**9)
                full = condensed_reader.read_condensed_page(
                    sdir,
                    limit_turns=12,
                    live=live_flag,
                    hide_cross_session=hide_cross,
                    session_id=sid,
                    journal_order=True,
                    snapshot_budget=True,
                )
            assert fast.condensed_state == "indexed"
            assert fast.journal_order_state == "ready"
            assert fast.has_more is True
            assert fast.needs_index_refresh is True
            assert fast.next_before_id == fast.entries[0]["id"]
            assert fast.journal_ordinals is not None
            assert _page_snapshot(fast) == _page_snapshot(full), (live_flag, hide_cross)

    # Explicit /history budget (snapshot_budget=False, 4 MiB) still uses full suffix path.
    full_suffix_called = False
    orig_suffix = condensed_reader._read_appended_suffix

    def spy_suffix(*a: Any, **kw: Any) -> Any:
        nonlocal full_suffix_called
        full_suffix_called = True
        return orig_suffix(*a, **kw)

    monkeypatch.setattr(condensed_reader, "_read_appended_suffix", spy_suffix)
    hist_page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=False,
    )
    assert full_suffix_called is True
    assert hist_page.condensed_state == "indexed"


def test_bounded_appended_suffix_declines_when_live_false_settled_or_non_saturating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``live=False`` with ``completion_attention`` declines fast path for settled segments."""
    sid = "p12b-bounded-suffix-decline"
    lines = _settled_turn_lines(0) + _unsettled_tail_lines(num_pairs=10, prefix="open")
    sdir, journal = _build_session(tmp_path, sid, lines)

    _append_tool_pairs(
        journal,
        num_pairs=130,
        prefix="closing",
        payload_text="Z" * 2400,
        base_ts=1_702_000_000.0,
    )
    # Close & settle the turn at EOF.
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "ans-final",
                1_702_500_000.0,
                "message",
                {"role": "assistant", "content": [{"type": "text", "text": "All done!"}]},
            )
        )
        fh.write(
            _entry_line(
                "ca-final",
                1_702_500_001.0,
                "custom",
                {"custom_type": "completion_attention", "details": {"token": "tok-open"}},
            )
        )

    got = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=False, session_id=sid, journal_order=True, snapshot_budget=True
    )
    with monkeypatch.context() as m:
        m.setattr(condensed_reader, "_read_bounded_appended_suffix_page", lambda *a, **kw: None)
        want = condensed_reader.read_condensed_page(
            sdir,
            limit_turns=12,
            live=False,
            session_id=sid,
            journal_order=True,
            snapshot_budget=True,
        )
    assert _page_snapshot(got) == _page_snapshot(want)
    assert got.collapsed_segments, "settled turn must produce collapsed segments when live=False"


def test_bounded_appended_suffix_fails_closed_on_torn_line(tmp_path: Path) -> None:
    """A torn trailing line (no newline) fails closed to streaming fallback."""
    sid = "p12b-bounded-suffix-torn"
    lines = _settled_turn_lines(0) + _unsettled_tail_lines(num_pairs=10, prefix="torn")
    sdir, journal = _build_session(tmp_path, sid, lines)

    _append_tool_pairs(
        journal, num_pairs=130, prefix="bulk", payload_text="T" * 2400, base_ts=1_702_000_000.0
    )
    assert journal.stat().st_size > condensed_reader._SUFFIX_TAIL_BOUND_THRESHOLD_BYTES
    with journal.open("ab") as fh:
        fh.write(b'{"id":"partial-torn","type":"message"')  # no trailing newline

    page = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, journal_order=True, snapshot_budget=True
    )
    assert page.condensed_state == "streaming"
    assert page.has_more is True


# ---------------------------------------------------------------------------
# 4. Part 1.4 — sync_wire_payload upper-bound byte estimator
# ---------------------------------------------------------------------------


def test_estimate_json_bytes_upper_is_provable_upper_bound_and_short_circuits() -> None:
    """Upper bound strictly dominates ``json.dumps`` across Unicode/escapes/scalars/containers."""

    class _CustomStr(str):
        pass

    class _CustomInt(int):
        pass

    cases: list[Any] = [
        "",
        "hello",
        '"\\',
        "".join(chr(c) for c in range(0x20)),  # all ASCII control chars \x00..\x1f
        "\x7f",
        "\u0080\u07ff\u0800\u2026\uffff",  # 2-byte and 3-byte UTF-8 (BMP)
        "\U0001f600\U0010ffff",  # astral plane (UTF-16 surrogate pairs -> 12 bytes/char!)
        "\ud800",  # lone surrogate
        "A" * 2048,  # large printable ASCII (> 1024)
        '"\\' * 1024,  # large escape-heavy printable ASCII (> 1024)
        "line\n" * 600 + "\u2026",  # large multiline + ellipsis (> 1024)
        "\x1b[31mred\x1b[0m" * 300,  # large ANSI control string (> 1024)
        "\U0001f680" * 1500,  # large emoji string (> 1024)
        None,
        True,
        False,
        0,
        -1,
        1,
        9,
        10,
        99,
        100,
        999,
        1000,
        -1000,
        10**40,
        -(10**40),
        0.0,
        -0.0,
        1.5,
        -1.7976931348623157e308,
        -2.2250738585072014e-308,
        -4.9406564584124654e-324,
        float("nan"),
        float("inf"),
        float("-inf"),
        [],
        [1],
        [1, 2, 3],
        (),
        (1, "x", None),
        {},
        {"": ""},
        {2: "a", True: "b", None: "c", 1.5: "d"},
        {"\U0001f600" * 2000: ["\x00" * 1200, {"nested": (1, 2, "\u2026")}]},
    ]
    for obj in cases:
        exact_default = len(json.dumps(obj))
        exact_compact = len(
            json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        )
        upper = _estimate_json_bytes_upper(obj, limit=10**9)
        assert upper >= exact_default >= exact_compact, (obj, upper, exact_default, exact_compact)

    # Subclasses and unknown objects force fallback (> limit).
    assert _estimate_json_bytes_upper(_CustomStr("hi"), limit=10_000) > 10_000
    assert _estimate_json_bytes_upper(_CustomInt(42), limit=10_000) > 10_000
    assert _estimate_json_bytes_upper({"k": object()}, limit=10_000) > 10_000
    assert _estimate_json_bytes_upper({}, limit=-1) > -1

    # Short-circuiting: stops before touching unserializable sentinel at tail.
    huge_list: list[Any] = ["x" * 100] * 1000 + [object()]
    est = _estimate_json_bytes_upper(huge_list, limit=500)
    assert est > 500


def test_sync_wire_payload_skips_frame_line_bytes_when_under_and_matches_exact_at_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``sync_wire_payload`` does 0 ``_frame_line_bytes`` calls when under, exact when over."""
    base_state = FrontendSessionState(
        session_id="s-p12b",
        epoch="e1",
        cwd="/tmp",
        model_catalogue=[{"id": f"prov/m-{i}", "label": f"Model {i}"} for i in range(10)],
        jobs=[
            JobState(
                id=f"j-{i}",
                type="task",
                label=f"child-{i}",
                status="running",
                result_text=f"working on slice {i} \u2026 \U0001f680",
            )
            for i in range(5)
        ],
        goal_judge={"state": "continuing", "run": 1, "verdict": "continue", "reason": "ok"},
        asks=[
            PendingAskState(
                ask_id="ask-1",
                created_at=1_700_000_000,
                questions=[{"id": "q1", "text": "Proceed?", "options": ["yes", "no"]}],
            )
        ],
        asks_open=1,
    )

    # 1. Comfortably under 1 MiB -> ZERO calls to _frame_line_bytes!
    calls = 0
    real_flb = frontend_state._frame_line_bytes

    def spy_flb(payload: dict[str, Any]) -> int:
        nonlocal calls
        calls += 1
        return real_flb(payload)

    monkeypatch.setattr(frontend_state, "_frame_line_bytes", spy_flb)
    sync_under = FrontendStateStore(base_state).subscribe(lambda _u: None).sync
    payload_fast = sync_wire_payload(sync_under, desktop=True)
    assert calls == 0, f"expected zero _frame_line_bytes calls under limit, got {calls}"

    # Verify identical output vs forcing exact _frame_line_bytes path.
    with monkeypatch.context() as m:
        m.setattr(frontend_state, "_estimate_json_bytes_upper", lambda obj, *, limit: limit + 1)
        payload_exact = sync_wire_payload(sync_under, desktop=True)
    assert payload_fast == payload_exact

    # 2. Tight boundary right around exact size (with Unicode + escape chars) ->
    #    100% bit-for-bit identical trimming to exact _frame_line_bytes!
    exact_size = real_flb(payload_exact)
    for tight_limit in (exact_size + 5, exact_size, exact_size - 1, exact_size - 120):
        with monkeypatch.context() as m:
            m.setattr(frontend_state, "_MODEL_CATALOGUE_LINE_LIMIT", tight_limit)
            got_boundary = sync_wire_payload(sync_under, desktop=False)
        with monkeypatch.context() as m:
            m.setattr(frontend_state, "_MODEL_CATALOGUE_LINE_LIMIT", tight_limit)
            m.setattr(frontend_state, "_estimate_json_bytes_upper", lambda obj, *, limit: limit + 1)
            want_boundary = sync_wire_payload(sync_under, desktop=False)
        assert got_boundary == want_boundary, f"mismatch at tight_limit={tight_limit}"


# ---------------------------------------------------------------------------
# 5. Part 2 — Structural macOS QoS promotion via Thread._bootstrap_inner
# ---------------------------------------------------------------------------


def test_serve_qos_bootstrap_hook_inactive_does_not_install_or_mutate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ``prioritize_serve_loop`` fails, no hook is installed and zero QoS calls fire."""
    serve_qos._uninstall_thread_bootstrap_hook()
    orig_bootstrap = threading.Thread._bootstrap_inner  # type: ignore[attr-defined]
    qos_calls: list[tuple[int, int, int]] = []

    monkeypatch.setattr(serve_qos, "_SERVE_QOS_ACTIVE", False)
    monkeypatch.setattr(
        serve_qos,
        "_WORKER_SET_QOS",
        lambda qos, rel: qos_calls.append((threading.get_ident(), qos, rel)) or 0,
    )
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS_CHECKED", True)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(desktop, "_relaunchable_argv", lambda: ["lop", "serve"])
    monkeypatch.setattr(ctypes.c_uint, "in_dll", staticmethod(lambda lib, name: ctypes.c_uint(7)))
    monkeypatch.setattr(serve_qos, "_apply_policy", lambda lib, task: False)

    assert serve_qos.prioritize_serve_loop() is False
    assert serve_qos._SERVE_QOS_ACTIVE is False
    assert threading.Thread._bootstrap_inner is orig_bootstrap  # type: ignore[attr-defined]

    ran = threading.Event()
    t = threading.Thread(target=ran.set, name="bare-inactive")
    t.start()
    t.join(timeout=5.0)
    assert ran.is_set()
    assert qos_calls == []


def test_serve_qos_bootstrap_hook_promotes_bare_and_anyio_threads_and_is_crash_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active ``prioritize_serve_loop()`` promotes bare ``Thread`` and ``anyio.WorkerThread``."""
    import anyio._backends._asyncio as anyio_asyncio

    serve_qos._uninstall_thread_bootstrap_hook()
    orig_bootstrap = threading.Thread._bootstrap_inner  # type: ignore[attr-defined]
    qos_lock = threading.Lock()
    qos_by_ident: dict[int, list[tuple[int, int]]] = {}

    def fake_set_qos(qos: int, rel: int) -> int:
        ident = threading.get_ident()
        with qos_lock:
            qos_by_ident.setdefault(ident, []).append((qos, rel))
        return 0

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(serve_qos, "_SERVE_QOS_ACTIVE", False)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS", fake_set_qos)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS_CHECKED", True)
    monkeypatch.setattr(desktop, "_relaunchable_argv", lambda: ["lop", "serve"])
    monkeypatch.setattr(ctypes, "CDLL", lambda *_a, **_kw: Mock())
    monkeypatch.setattr(ctypes.c_uint, "in_dll", staticmethod(lambda lib, name: ctypes.c_uint(7)))
    monkeypatch.setattr(serve_qos, "_apply_policy", lambda lib, task: True)

    try:
        # Install once; second call must be strictly idempotent (no double-wrap).
        assert serve_qos.prioritize_serve_loop() is True
        wrapper_after_first = threading.Thread._bootstrap_inner  # type: ignore[attr-defined]
        assert wrapper_after_first is not orig_bootstrap
        assert serve_qos.prioritize_serve_loop() is True
        assert getattr(threading.Thread, "_bootstrap_inner") is wrapper_after_first

        # 1. Bare threading.Thread (no custom initializer).
        bare_seen_promoted: list[bool] = []
        bare_ident: list[int] = []

        def bare_target() -> None:
            ident = threading.get_ident()
            bare_ident.append(ident)
            with qos_lock:
                # Hook must have promoted BEFORE target started!
                bare_seen_promoted.append(ident in qos_by_ident)

        t = threading.Thread(target=bare_target, name="bare-phase12b")
        t.start()
        t.join(timeout=5.0)
        assert bare_seen_promoted == [True]
        assert qos_by_ident[bare_ident[0]] == [(serve_qos._USER_INITIATED, 0)]

        # Clear before spawning anyio.WorkerThread because macOS can reuse the
        # just-joined pthread pointer (``threading.get_ident()``) immediately.
        with qos_lock:
            qos_by_ident.clear()

        # 2. anyio.to_thread.run_sync worker thread (anyio.WorkerThread overrides run()).
        # Swap in an isolated WorkerThreadPool inside a fresh anyio.run() loop and
        # shut it down in finally so:
        # - an idle worker left by an earlier test on the same xdist worker is never reused;
        # - the spawned WorkerThread is cleanly joined (zero leaked thread).
        async def _get_anyio_worker_ident() -> int:
            return await anyio.to_thread.run_sync(threading.get_ident)

        pool_cls = getattr(anyio_asyncio, "WorkerThreadPool", None)
        if pool_cls is not None and hasattr(anyio_asyncio, "_threadpool"):
            isolated_pool = pool_cls()
            try:
                with monkeypatch.context() as pool_ctx:
                    pool_ctx.setattr(anyio_asyncio, "_threadpool", isolated_pool)
                    anyio_ident = anyio.run(_get_anyio_worker_ident)
            finally:
                isolated_pool.shutdown()
        else:
            anyio_ident = anyio.run(_get_anyio_worker_ident)
        with qos_lock:
            anyio_calls = list(qos_by_ident.get(anyio_ident, []))
        assert anyio_calls == [
            (serve_qos._USER_INITIATED, 0)
        ], f"expected anyio.WorkerThread ({anyio_ident}) promoted once, got {anyio_calls}"

        # 3. Crash safety: raising inside prioritize_worker_thread never crashes thread start.
        def exploding_prioritize() -> bool:
            raise RuntimeError("simulated qos boom")

        monkeypatch.setattr(serve_qos, "prioritize_worker_thread", exploding_prioritize)
        survived = threading.Event()
        t_safe = threading.Thread(target=survived.set, name="crash-safe-phase12b")
        t_safe.start()
        t_safe.join(timeout=5.0)
        assert survived.is_set()
    finally:
        assert serve_qos._uninstall_thread_bootstrap_hook() is True
        assert serve_qos._uninstall_thread_bootstrap_hook() is False
        assert threading.Thread._bootstrap_inner is orig_bootstrap  # type: ignore[attr-defined]


def test_serve_qos_bootstrap_hook_tolerates_missing_bootstrap_inner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing ``Thread._bootstrap_inner`` degrades cleanly without raising."""
    serve_qos._uninstall_thread_bootstrap_hook()

    class _NoBootstrapThread:
        pass

    monkeypatch.setattr(serve_qos.threading, "Thread", _NoBootstrapThread)
    try:
        assert serve_qos._install_thread_bootstrap_hook() is False
        assert serve_qos._uninstall_thread_bootstrap_hook() is False
    finally:
        serve_qos._uninstall_thread_bootstrap_hook()
