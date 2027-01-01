"""Tests for condensed_reader, O(1) cursor seeks, cold_tail_facts, and v8->v9 migration."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from local_operator.session import (
    condensed_reader,
    index_read_model,
    page_cache,
    replay_cache,
)
from local_operator.session import transcript as transcript_module
from local_operator.session import transcript_index as ti
from local_operator.session.frontend_state import FRONTEND_CHECKPOINT_CUSTOM_TYPE
from local_operator.session.model_selection import SELECTED_MODEL_CUSTOM_TYPE
from local_operator.session.spend import SESSION_SPEND_CUSTOM_TYPE
from local_operator.session.transcript import (
    TRANSCRIPT_FILENAME,
    TranscriptEntry,
    read_transcript_page,
)


@pytest.fixture(autouse=True)
def _reset_caches():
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


def _entry_line(entry_id: str, ts: float, etype: str, payload: dict[str, Any]) -> bytes:
    return (
        TranscriptEntry(id=entry_id, ts=ts, type=etype, payload=payload).to_json().encode("utf-8")
        + b"\n"
    )


def _build_turn_lines(
    turn_idx: int,
    *,
    num_tools: int = 3,
    with_narration: bool = False,
    with_attachment_media: bool = False,
    with_inline_base64_media: bool = False,
    with_unknown_row: bool = False,
    with_usage: bool = False,
    with_cross_session: bool = False,
    settled: bool = True,
    base_ts: float = 1_700_000_000.0,
) -> list[bytes]:
    """Generate realistic journal lines for one turn."""
    t = base_ts + turn_idx * 100.0
    lines: list[bytes] = []
    # User opening row
    lines.append(
        _entry_line(
            f"u-{turn_idx}",
            t,
            "message",
            {"role": "user", "content": [{"type": "text", "text": f"Task {turn_idx}"}]},
        )
    )
    lines.append(
        _entry_line(
            f"att-start-{turn_idx}",
            t + 0.1,
            "custom",
            {"custom_type": "attention_started", "details": {"turn": turn_idx}},
        )
    )
    if with_narration:
        lines.append(
            _entry_line(
                f"narr-{turn_idx}",
                t + 0.5,
                "message",
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"Let me inspect turn {turn_idx}..."}],
                },
            )
        )
    for k in range(num_tools):
        cid = f"call-{turn_idx}-{k}"
        tname = "send" if (with_cross_session and k == 0) else "bash"
        args = (
            {"to": "peer-1", "text": "ping"}
            if tname == "send"
            else {"op": "run", "cmd": f"echo {k}"}
        )
        lines.append(
            _entry_line(
                f"acall-{turn_idx}-{k}",
                t + 1.0 + k * 2.0,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": cid, "name": tname, "arguments": args}],
                },
            )
        )
        tool_content: list[dict[str, Any]] = [{"type": "text", "text": f"output {turn_idx}-{k}"}]
        if with_attachment_media and k == 0:
            tool_content.append(
                {
                    "type": "image",
                    "attachment": f"att-digest-{turn_idx}",
                    "mime_type": "image/png",
                    "width": 640,
                    "height": 480,
                }
            )
        if with_inline_base64_media and k == 1:
            tool_content.append(
                {
                    "type": "image",
                    "data": "iVBORw0KGgo=",
                    "mime_type": "image/png",
                }
            )
        lines.append(
            _entry_line(
                f"tres-{turn_idx}-{k}",
                t + 2.0 + k * 2.0,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": tname,
                    "content": tool_content,
                    "is_error": False,
                    "provider_payload": {"duration_s": 1.25},
                },
            )
        )
        # Interleave a bookkeeping spend row to exercise skip/strip paths.
        lines.append(
            _entry_line(
                f"spend-{turn_idx}-{k}",
                t + 2.1 + k * 2.0,
                "custom",
                {
                    "custom_type": SESSION_SPEND_CUSTOM_TYPE,
                    "details": {
                        "version": 1,
                        "micro": 100 * (turn_idx + 1) + k,
                        "calls": k + 1,
                        "priced_calls": k + 1,
                    },
                },
            )
        )
    if with_unknown_row:
        lines.append(
            _entry_line(
                f"unk-{turn_idx}",
                t + 50.0,
                "future_custom_envelope_v99",
                {"hello": "world"},
            )
        )
    if settled:
        ans_payload: dict[str, Any] = {
            "role": "assistant",
            "content": [{"type": "text", "text": f"Final answer {turn_idx}"}],
        }
        if with_usage:
            ans_payload["usage"] = {
                "input_tokens": 100 + turn_idx,
                "output_tokens": 50 + turn_idx,
                "context_tokens": 200 + turn_idx,
            }
        lines.append(_entry_line(f"ans-{turn_idx}", t + 60.0, "message", ans_payload))
        lines.append(
            _entry_line(
                f"att-end-{turn_idx}",
                t + 60.5,
                "custom",
                {
                    "custom_type": "completion_attention",
                    "details": {"anchor": f"ans-{turn_idx}", "kind": "closed"},
                },
            )
        )
    return lines


def _write_session_journal(root: Path, sid: str, lines: list[bytes]) -> Path:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    journal = sdir / TRANSCRIPT_FILENAME
    journal.write_bytes(b"".join(lines))
    return sdir


def _build_index_and_companion(root: Path, sid: str) -> ti.TranscriptIndex:
    idx = ti.refresh_index(root, sid)
    assert idx is not None
    assert index_read_model.publish(root, sid, idx)
    return idx


def test_indexed_condensed_page_media_failsafe_and_pagination(tmp_path: Path) -> None:
    """Indexed read returns visible entries, collapsed segments, media, and fail-safe rows."""
    lines: list[bytes] = []
    for i in range(6):
        lines.extend(
            _build_turn_lines(
                i,
                num_tools=3,
                with_attachment_media=(i == 4),
                with_inline_base64_media=(i == 5),
                with_unknown_row=(i == 5),
            )
        )
    sid = "sess-indexed"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    # Clear resident index to prove SQLite companion alone answers.
    ti._reset_for_tests()

    page = condensed_reader.read_condensed_page(
        sdir, limit_turns=3, journal_order=True, session_id=sid
    )
    assert page.condensed_state == "indexed"
    assert page.has_more is True
    assert page.journal_order_state == "ready"
    assert page.journal_generation is not None

    entry_ids = [e["id"] for e in page.entries]
    # Turns 3, 4, 5 visible user + final answers
    for i in (3, 4, 5):
        assert f"u-{i}" in entry_ids
        assert f"ans-{i}" in entry_ids
    # Positive-collapse fail-safe: unknown entry type stays visible verbatim!
    assert "unk-5" in entry_ids
    # Legacy inline-base64 media row stays visible verbatim in entries!
    assert "tres-5-1" in entry_ids
    # Normal bash tool rows in turns 3 & 4 are collapsed, NOT in entries.
    assert "tres-3-0" not in entry_ids
    assert "tres-4-0" not in entry_ids

    # Turn 4's collapsed segment carries hydrated attachment-backed FoldMedia ref!
    seg_t4 = [s for s in page.collapsed_segments if s["run_key"] == "ans-4"]
    assert len(seg_t4) == 1
    assert seg_t4[0]["span_start_id"] == "acall-4-0"
    assert seg_t4[0]["first_id"] == "tool:call-4-0"
    assert seg_t4[0]["media_count"] == 1
    assert len(seg_t4[0]["media"]) == 1
    assert seg_t4[0]["media"][0]["attachment"] == "att-digest-4"
    assert seg_t4[0]["media"][0]["mime_type"] == "image/png"

    # Backward pagination via ``next_before_id`` covers turns 0, 1, 2 cleanly with zero overlap.
    assert page.next_before_id == "u-3"
    older = condensed_reader.read_condensed_page(
        sdir, before_id=page.next_before_id, limit_turns=3, journal_order=True, session_id=sid
    )
    assert older.condensed_state == "indexed"
    assert older.has_more is False
    older_ids = [e["id"] for e in older.entries]
    for i in (0, 1, 2):
        assert f"u-{i}" in older_ids
        assert f"ans-{i}" in older_ids
    assert set(entry_ids).isdisjoint(set(older_ids))


def test_append_prefix_hybrid_serves_newly_appended_turn(tmp_path: Path) -> None:
    """Appending a turn on the same inode (<= 8 MiB) serves it via hybrid without rebuild."""
    lines: list[bytes] = []
    for i in range(4):
        lines.extend(_build_turn_lines(i, num_tools=2))
    sid = "sess-hybrid"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    # Append turn 4 directly to the same journal file (same inode).
    with (sdir / TRANSCRIPT_FILENAME).open("ab") as fh:
        fh.write(b"".join(_build_turn_lines(4, num_tools=3)))

    page = condensed_reader.read_condensed_page(
        sdir, limit_turns=3, journal_order=True, session_id=sid
    )
    assert page.condensed_state == "indexed"
    assert page.needs_index_refresh is True
    entry_ids = [e["id"] for e in page.entries]
    assert "u-4" in entry_ids and "ans-4" in entry_ids
    assert "u-3" in entry_ids and "ans-3" in entry_ids
    assert "u-2" in entry_ids and "ans-2" in entry_ids
    seg_t4 = [s for s in page.collapsed_segments if s["run_key"] == "ans-4"]
    assert len(seg_t4) == 1
    assert seg_t4[0]["action_count"] == 3


def test_cold_streaming_fallback_matches_indexed_segments(tmp_path: Path) -> None:
    """Unindexed session falls back to streaming and matches indexed bar keys and counts."""
    lines: list[bytes] = []
    for i in range(8):
        lines.extend(_build_turn_lines(i, num_tools=4))
    sid = "sess-streaming"
    sdir = _write_session_journal(tmp_path, sid, lines)

    # 1. Cold streaming (no index or companion exists yet).
    streamed = condensed_reader.read_condensed_page(
        sdir, limit_turns=4, journal_order=True, session_id=sid, snapshot_budget=True
    )
    assert streamed.condensed_state == "streaming"
    assert streamed.needs_index_refresh is True
    assert streamed.has_more is True
    assert streamed.journal_order_state == "building"

    # 2. Build v9 index + companion and compare bar keys, counts, and visible ids!
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    indexed = condensed_reader.read_condensed_page(
        sdir, limit_turns=4, journal_order=True, session_id=sid
    )
    assert indexed.condensed_state == "indexed"
    assert [e["id"] for e in streamed.entries] == [e["id"] for e in indexed.entries]
    assert [
        (s["segment_key"], s["first_id"], s["span_start_id"], s["span_end_id"], s["action_count"])
        for s in streamed.collapsed_segments
    ] == [
        (s["segment_key"], s["first_id"], s["span_start_id"], s["span_end_id"], s["action_count"])
        for s in indexed.collapsed_segments
    ]


@pytest.mark.parametrize("indexed_mode", [True, False], ids=["indexed", "streaming"])
def test_around_id_pre_expands_containing_collapsed_segment(
    tmp_path: Path, indexed_mode: bool
) -> None:
    """Jumping via ``around_id`` to a row inside a collapsed span pre-expands that one segment."""
    lines: list[bytes] = []
    for i in range(6):
        lines.extend(_build_turn_lines(i, num_tools=4))
    sid = f"sess-around-{indexed_mode}"
    sdir = _write_session_journal(tmp_path, sid, lines)
    if indexed_mode:
        _build_index_and_companion(tmp_path, sid)
        ti._reset_for_tests()

    page = condensed_reader.read_condensed_page(
        sdir, around_id="tres-2-2", limit_turns=3, journal_order=True, session_id=sid
    )
    entry_ids = [e["id"] for e in page.entries]
    # Target row AND its owning tool-call assistant row are pre-expanded into entries!
    assert "tres-2-2" in entry_ids
    assert "acall-2-2" in entry_ids
    # Turn 2's segment is NOT in collapsed_segments, while neighboring turns stay collapsed!
    seg_run_keys = {s["run_key"] for s in page.collapsed_segments}
    assert "ans-2" not in seg_run_keys
    assert "ans-1" in seg_run_keys or "ans-3" in seg_run_keys
    assert page.has_more is True
    assert page.has_newer is True


def test_read_history_span_2000_tools_chunking_atomicity_and_clipping(tmp_path: Path) -> None:
    """Mega-run paginates cleanly without splitting assistant/tool pairs and clips >1.5 MiB."""
    # Build one mega-turn with 600 tool calls (1,200 paintable assistant+tool rows)
    # plus a single 2 MiB tool output row to verify clipping.
    lines: list[bytes] = []
    lines.append(
        _entry_line(
            "u-mega",
            1_700_000_000.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Run big sweep"}]},
        )
    )
    total_tools = 600
    for k in range(total_tools):
        cid = f"mega-call-{k}"
        lines.append(
            _entry_line(
                f"mega-a-{k}",
                1_700_000_001.0 + k * 0.2,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": cid, "name": "bash", "arguments": {"cmd": f"step {k}"}}],
                },
            )
        )
        body = ("X" * (2 * 1024 * 1024)) if k == 5 else f"ok {k}"
        lines.append(
            _entry_line(
                f"mega-t-{k}",
                1_700_000_001.1 + k * 0.2,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": "bash",
                    "content": [{"type": "text", "text": body}],
                    "is_error": False,
                },
            )
        )
    lines.append(
        _entry_line(
            "ans-mega",
            1_700_001_000.0,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": "Done"}]},
        )
    )
    sid = "sess-mega"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    # Walk the entire span [mega-a-0 .. mega-t-599] via chunked ``read_history_span``.
    assembled_ids: list[str] = []
    after_id: str | None = None
    chunks = 0
    saw_clipped = False
    while True:
        chunks += 1
        assert chunks <= 10, "span pagination must terminate cleanly"
        res = condensed_reader.read_history_span(
            sdir,
            from_id="mega-a-0",
            to_id=f"mega-t-{total_tools - 1}",
            after_id=after_id,
            limit=399,  # odd limit deliberately forces mid-pair boundary to test atomicity!
            max_bytes=1_572_864,
            session_id=sid,
            journal_order=True,
        )
        assert res.entries, "every chunk must make forward progress"
        assert res.journal_order_state == "ready"
        # Atomicity: no chunk may end on a lone assistant tool_calls row!
        last_row = res.entries[-1]
        if res.has_more_in_span:
            assert not (
                last_row.get("type") == "message"
                and last_row.get("payload", {}).get("role") == "assistant"
                and last_row.get("payload", {}).get("tool_calls")
            ), f"chunk {chunks} split assistant tool_calls from its tool result"
        for row in res.entries:
            if row["id"] == "mega-t-5":
                assert row.get("truncated") is not None
                assert row["truncated"]["reason"] == "history_cap"
                assert isinstance(row["truncated"]["ref"], str) and row["truncated"]["ref"]
                saw_clipped = True
            assembled_ids.append(row["id"])
        if not res.has_more_in_span:
            assert res.remaining_rows == 0
            assert res.next_after_id is None
            break
        assert res.next_after_id is not None
        assert res.remaining_rows is not None and res.remaining_rows > 0
        after_id = res.next_after_id

    assert chunks >= 3
    assert saw_clipped is True
    expected_ids = [item for k in range(total_tools) for item in (f"mega-a-{k}", f"mega-t-{k}")]
    assert assembled_ids == expected_ids


def test_corrupt_companion_byte_ranges_fall_back_safely(tmp_path: Path) -> None:
    """Negative control: corrupting SQLite node byte ranges triggers silent verified fallback."""
    lines: list[bytes] = []
    for i in range(4):
        lines.extend(_build_turn_lines(i, num_tools=2))
    sid = "sess-corrupt-comp"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    # Corrupt byte_start/byte_end in the SQLite companion directly.
    hdr = index_read_model.header(tmp_path, sid)
    assert hdr.state == "ready" and hdr.value is not None
    db_path = hdr.value.path
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE nodes SET byte_start = 0, byte_end = 10")
        conn.commit()

    # Condensed page falls back cleanly to streaming with exact visible entries.
    page = condensed_reader.read_condensed_page(sdir, limit_turns=4, session_id=sid)
    assert page.condensed_state == "streaming"
    entry_ids = [e["id"] for e in page.entries]
    assert "u-3" in entry_ids and "ans-3" in entry_ids

    # Lazy span expand ALSO falls back silently to _locate_cursor_row and returns exact rows.
    span = condensed_reader.read_history_span(
        sdir, from_id="acall-2-0", to_id="tres-2-1", session_id=sid
    )
    assert [e["id"] for e in span.entries] == ["acall-2-0", "tres-2-0", "acall-2-1", "tres-2-1"]


@pytest.mark.asyncio
async def test_cursor_offset_hint_o1_seek_and_bad_hint_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """O(1) cursor_offset_hint skips backward scan when valid and falls back silently when wrong."""
    lines: list[bytes] = []
    for i in range(10):
        lines.extend(_build_turn_lines(i, num_tools=2))
    sid = "sess-hint"
    sdir = _write_session_journal(tmp_path, sid, lines)
    idx = _build_index_and_companion(tmp_path, sid)
    target_id = "u-5"
    expected_page = read_transcript_page(sdir, before_id=target_id, limit=5)

    # 1. With valid hint from index, ``_locate_cursor_row`` is NOT called at all!
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(
            "_locate_cursor_row must not run when verified cursor_offset_hint hits"
        )

    monkeypatch.setattr(transcript_module, "_locate_cursor_row", _boom)
    hint_start = idx.journal_ranges[target_id][0]
    hinted_page = read_transcript_page(
        sdir, before_id=target_id, limit=5, cursor_offset_hint=hint_start
    )
    assert [e.id for e in hinted_page.entries] == [e.id for e in expected_page.entries]
    assert hinted_page.has_more == expected_page.has_more

    # Also prove ``page_cache.load_transcript_page`` resolves the hint via SQLite companion!
    ti._reset_for_tests()
    page_cache.reset_page_cache()
    cached_page = await page_cache.load_transcript_page(sdir, before_id=target_id, limit=5)
    assert [e.id for e in cached_page.entries] == [e.id for e in expected_page.entries]

    # 2. Negative control: wrong / mid-line / mismatched-id hint falls back cleanly!
    monkeypatch.undo()
    for bad_hint in (0, 7, idx.journal_ranges["u-2"][0], 999_999_999):
        recovered = read_transcript_page(
            sdir, before_id=target_id, limit=5, cursor_offset_hint=bad_hint
        )
        assert [e.id for e in recovered.entries] == [e.id for e in expected_page.entries]


def test_cold_tail_facts_deferred_proof_exact_and_prefix_with_shrink(tmp_path: Path) -> None:
    """``build_cold_tail_metadata`` proves cold facts in O(1) via companion ``tail_facts``."""
    lines: list[bytes] = [
        _entry_line(
            "sel-v2",
            1_700_000_000.0,
            "custom",
            {
                "custom_type": SELECTED_MODEL_CUSTOM_TYPE,
                "details": {"version": 2, "selector": "openai/gpt-4o", "effort": "medium"},
            },
        )
    ]
    for i in range(3):
        lines.extend(_build_turn_lines(i, num_tools=2, with_usage=True))
    lines.append(
        _entry_line(
            "fc-1",
            1_700_000_999.0,
            "custom",
            {
                "custom_type": FRONTEND_CHECKPOINT_CUSTOM_TYPE,
                "details": {"checkpoint_id": "cp-1", "state": {"conversation_title": "Test"}},
            },
        )
    )
    sid = "sess-tail-facts"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    key = replay_cache.replay_key(
        sdir,
        through_id=None,
        strict_cut=False,
        checkpoint_types=(FRONTEND_CHECKPOINT_CUSTOM_TYPE,),
        opportunistic_types=(SESSION_SPEND_CUSTOM_TYPE,),
    )
    assert key is not None
    stats: dict[str, Any] = {}
    meta_path = tmp_path / "cold-meta.json"
    record = replay_cache.build_cold_tail_metadata(key, meta_path, stats)
    assert record is not None
    assert stats["proof_mode"] == "index"
    assert stats["absence_scan_bytes"] == 0
    assert record.checkpoint == {"checkpoint_id": "cp-1", "state": {"conversation_title": "Test"}}
    assert record.seed_usage is not None
    assert record.seed_usage.context_tokens == 202
    assert record.selection is not None
    assert record.selection.selection is not None
    assert record.selection.selection.selector == "openai/gpt-4o"
    # Checkpoint is newer than spend (lower order ordinal = newer).
    assert record.order[FRONTEND_CHECKPOINT_CUSTOM_TYPE] < record.order[SESSION_SPEND_CUSTOM_TYPE]

    # Append a compaction shrink + newer spend on the SAME inode (append-prefix hybrid):
    # usage seed must reset to None after shrink, and spend must become newer than checkpoint!
    with (sdir / TRANSCRIPT_FILENAME).open("ab") as fh:
        fh.write(
            _entry_line(
                "compact-1",
                1_700_001_500.0,
                "compaction",
                {"first_kept_entry_id": "u-2", "summary": "compacted"},
            )
        )
        fh.write(
            _entry_line(
                "spend-newer",
                1_700_001_501.0,
                "custom",
                {
                    "custom_type": SESSION_SPEND_CUSTOM_TYPE,
                    "details": {"version": 1, "micro": 9999, "calls": 10, "priced_calls": 10},
                },
            )
        )

    key2 = replay_cache.replay_key(
        sdir,
        through_id=None,
        strict_cut=False,
        checkpoint_types=(FRONTEND_CHECKPOINT_CUSTOM_TYPE,),
        opportunistic_types=(SESSION_SPEND_CUSTOM_TYPE,),
    )
    assert key2 is not None
    stats2: dict[str, Any] = {}
    record2 = replay_cache.build_cold_tail_metadata(key2, tmp_path / "cold-meta-2.json", stats2)
    assert record2 is not None
    assert stats2["proof_mode"] == "index"
    assert record2.seed_usage is None, "compaction shrink in appended suffix must reset usage seed"
    assert record2.checkpoints[SESSION_SPEND_CUSTOM_TYPE]["micro"] == 9999
    assert record2.order[SESSION_SPEND_CUSTOM_TYPE] < record2.order[FRONTEND_CHECKPOINT_CUSTOM_TYPE]


def test_v8_to_v10_index_upgrade_preserves_naming(tmp_path: Path) -> None:
    """Discarding a v8 index cache preserves ``naming`` into the rebuilt current index."""
    sid = "sess-v8-upgrade"
    _write_session_journal(tmp_path, sid, _build_turn_lines(0, num_tools=2))
    # First build a real current-version index so we have the exact on-disk shape, then
    # downgrade its version to 8 with custom naming items and strip v9+ fields.
    idx = ti.refresh_index(tmp_path, sid)
    assert idx is not None
    idx_file = ti.index_path(tmp_path, sid)
    raw_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert raw_doc["version"] == ti.TRANSCRIPT_INDEX_VERSION
    raw_doc["version"] = 8
    raw_doc["naming"] = {
        "prompt_version": ti.NAMING_PROMPT_VERSION,
        "items": {
            "u-0": {
                "title": "Preserved Checkpoint Title",
                "state": "ready",
                "fingerprint": "fp-preserved",
            }
        },
    }
    raw_doc.pop("condensed_runs", None)
    raw_doc.pop("tail_facts", None)
    idx_file.write_text(json.dumps(raw_doc), encoding="utf-8")

    # Reset resident cache and rebuild — v8 is discarded and current version preserves naming!
    ti._reset_for_tests()
    rebuilt = ti.refresh_index(tmp_path, sid)
    assert rebuilt is not None
    assert rebuilt.naming["items"]["u-0"]["title"] == "Preserved Checkpoint Title"
    assert len(rebuilt.condensed_runs) == 1
    rebuilt_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert rebuilt_doc["version"] == ti.TRANSCRIPT_INDEX_VERSION
    assert rebuilt_doc["naming"]["items"]["u-0"]["title"] == "Preserved Checkpoint Title"


def test_v9_to_v10_index_upgrade_gracefully_streams_and_rebuilds_with_intents(
    tmp_path: Path,
) -> None:
    """A v9 cache degrades cleanly to streaming, then rebuilds preserving naming."""
    sid = "sess-v9-upgrade"
    lines = [
        _entry_line(
            "u-0",
            1_700_000_000.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Check status"}]},
        ),
        _entry_line(
            "ac-0",
            1_700_000_001.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "call-v9",
                        "name": "bash",
                        "arguments": {"cmd": "git status", "i": "Checking git status..."},
                    }
                ],
            },
        ),
        _entry_line(
            "tr-0",
            1_700_000_002.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-v9",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "clean"}],
                "provider_payload": {"duration_s": 1.2},
            },
        ),
        _entry_line(
            "ans-0",
            1_700_000_003.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "All clean."}],
                "stop_reason": "stop",
            },
        ),
    ]
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)

    # Simulate an existing v9 cache on disk (missing "intents" in condensed_runs, custom naming).
    idx_file = ti.index_path(tmp_path, sid)
    raw_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert raw_doc["version"] == ti.TRANSCRIPT_INDEX_VERSION
    raw_doc["version"] = 9
    raw_doc["naming"] = {
        "prompt_version": ti.NAMING_PROMPT_VERSION,
        "items": {
            "u-0": {
                "title": "Preserved V9 Title",
                "state": "ready",
                "fingerprint": "fp-v9",
            }
        },
    }
    for run_doc in raw_doc.get("condensed_runs", []):
        for seg_doc in run_doc.get("segments_by_turn", []):
            seg_doc.pop("intents", None)
            seg_doc.pop("non_cross_session_intents", None)
    idx_file.write_text(json.dumps(raw_doc), encoding="utf-8")

    # Before rebuild: read_condensed_page sees version mismatch, falls back cleanly to streaming
    # (emitting normalized intents immediately) and requests an index refresh.
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    degraded = condensed_reader.read_condensed_page(sdir, limit_turns=12)
    assert degraded.condensed_state == "streaming"
    assert degraded.needs_index_refresh is True
    assert len(degraded.collapsed_segments) == 1
    assert degraded.collapsed_segments[0]["intents"] == ["Checking git status"]

    # After refresh + companion publish: rebuilt index preserves naming and serves indexed intents!
    rebuilt = _build_index_and_companion(tmp_path, sid)
    assert rebuilt.naming["items"]["u-0"]["title"] == "Preserved V9 Title"
    assert json.loads(idx_file.read_text(encoding="utf-8"))["version"] == (
        ti.TRANSCRIPT_INDEX_VERSION
    )

    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    indexed = condensed_reader.read_condensed_page(sdir, limit_turns=12)
    assert indexed.condensed_state == "indexed"
    assert len(indexed.collapsed_segments) == 1
    assert indexed.collapsed_segments[0]["intents"] == ["Checking git status"]


def test_v10_to_v11_index_upgrade_reprojects_and_preserves_naming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A persisted v10 cache triggers refresh and reprojects under v11 single-tier rules."""
    sid = "sess-v10-upgrade"
    lines = [
        _entry_line(
            "u-0",
            1_700_000_000.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Inspect and fix"}]},
        ),
        _entry_line(
            "ac-0",
            1_700_000_001.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "call-v10-1",
                        "name": "bash",
                        "arguments": {"cmd": "pytest", "i": "Running tests"},
                    }
                ],
            },
        ),
        _entry_line(
            "tr-0",
            1_700_000_002.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-v10-1",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "failed"}],
                "is_error": True,
                "provider_payload": {"duration_s": 1.0},
            },
        ),
        _entry_line(
            "narr-0",
            1_700_000_003.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Found the bug; applying fix now."}],
                "tool_calls": [
                    {
                        "id": "call-v10-2",
                        "name": "edit",
                        "arguments": {"path": "app.py", "i": "Editing app.py"},
                    }
                ],
            },
        ),
        _entry_line(
            "tr-1",
            1_700_000_004.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-v10-2",
                "tool_name": "edit",
                "content": [{"type": "text", "text": "ok"}],
                "provider_payload": {"duration_s": 0.5},
            },
        ),
        _entry_line(
            "ans-0",
            1_700_000_005.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Fixed."}],
                "stop_reason": "stop",
            },
        ),
    ]
    sdir = _write_session_journal(tmp_path, sid, lines)
    project_run = ti.project_run

    def project_without_between_call_prose(*args, **kwargs):
        # Stand in for the obsolete by-turn visibility decision. The real
        # publisher still writes both versioned caches from this summary.
        run = project_run(*args, **kwargs)
        assert run is not None
        return replace(
            run,
            visible_seqs_by_turn=(run.first_seq, run.last_seq),
            has_narration_rows=False,
        )

    with monkeypatch.context() as v10:
        v10.setattr(ti, "TRANSCRIPT_INDEX_VERSION", 10)
        v10.setattr(ti, "project_run", project_without_between_call_prose)
        _build_index_and_companion(tmp_path, sid)
        stale = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
        assert stale.condensed_state == "indexed"
        assert [e["id"] for e in stale.entries] == ["u-0", "ans-0"]

    idx_file = ti.index_path(tmp_path, sid)
    raw_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert raw_doc["version"] == 10
    raw_doc["naming"] = {
        "prompt_version": ti.NAMING_PROMPT_VERSION,
        "items": {
            "u-0": {
                "title": "Preserved V10 Title",
                "state": "ready",
                "fingerprint": "fp-v10",
            }
        },
    }
    idx_file.write_text(json.dumps(raw_doc), encoding="utf-8")

    # Both old caches remain on disk; v11 must decline them before serving the new projection.
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    degraded = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
    assert degraded.condensed_state == "streaming"
    assert degraded.needs_index_refresh is True
    assert [e["id"] for e in degraded.entries] == ["u-0", "narr-0", "ans-0"]
    assert len(degraded.collapsed_segments) == 2

    # After refresh + companion publish: current index preserves naming and serves indexed segments.
    rebuilt = _build_index_and_companion(tmp_path, sid)
    assert rebuilt.naming["items"]["u-0"]["title"] == "Preserved V10 Title"
    rebuilt_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert rebuilt_doc["version"] == ti.TRANSCRIPT_INDEX_VERSION
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    indexed = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
    assert indexed.condensed_state == "indexed"
    assert indexed.needs_index_refresh is False
    assert [e["id"] for e in indexed.entries] == ["u-0", "narr-0", "ans-0"]
    assert len(indexed.collapsed_segments) == 2
    assert indexed.collapsed_segments[0]["failed_count"] == 1
    assert indexed.collapsed_segments[0]["intents"] == ["Running tests"]
    assert indexed.collapsed_segments[1]["intents"] == ["Editing app.py"]


def test_v11_to_v12_index_upgrade_populates_receipt_sender_and_preserves_naming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persisted v11 cache refreshes to v12 and populates ``receipt_sender`` cleanly."""
    from local_operator.server.models.desktop_sessions import CollapsedSegment

    sid = "sess-v11-upgrade"
    t = 1_700_010_000.0
    lines = [
        # Turn 0: single collapsed peer receipt after an answer
        _entry_line(
            "u-0", t, "message", {"role": "user", "content": [{"type": "text", "text": "Start"}]}
        ),
        _entry_line(
            "ans-0",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Ready."}],
                "stop_reason": "stop",
            },
        ),
        _entry_line(
            "peer-0",
            t + 2.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {
                    "text": "Check staging",
                    "sender": {"conversation_name": "Scout", "pid": "4210"},
                },
            },
        ),
        _entry_line(
            "nr-0",
            t + 2.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "cnr-0",
                "tool_name": "no_reply",
                "content": [{"type": "text", "text": ""}],
            },
        ),
        # Turn 1: single collapsed hub_message (with expects_reply + steer) -> clean label only
        _entry_line(
            "u-1",
            t + 10.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Next"}]},
        ),
        _entry_line(
            "ans-1",
            t + 11.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Ack."}],
                "stop_reason": "stop",
            },
        ),
        _entry_line(
            "hub-1",
            t + 12.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "hub_message",
                "details": {
                    "body": "Status check",
                    "direction": "to_parent",
                    "label": "Reviewer",
                    "expects_reply": False,
                    "steer": False,
                },
            },
        ),
        _entry_line(
            "nr-1",
            t + 12.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "cnr-1",
                "tool_name": "no_reply",
                "content": [{"type": "text", "text": ""}],
            },
        ),
        # Turn 2: single collapsed team_bridge_message -> bridge_receipt.sender.name
        _entry_line(
            "u-2",
            t + 20.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Bridge"}]},
        ),
        _entry_line(
            "ans-2",
            t + 21.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Listening."}],
                "stop_reason": "stop",
            },
        ),
        _entry_line(
            "bridge-2",
            t + 22.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "team_bridge_message",
                "details": {
                    "text": "Thread reply",
                    "sender": {"source": "team_bridge_message"},
                    "bridge_receipt": {
                        "v": 1,
                        "sender": {"name": "Aida (Damian)", "kind": "agent"},
                        "conversation": {"kind": "channel", "label": "qa-coordination"},
                    },
                },
            },
        ),
        _entry_line(
            "nr-2",
            t + 22.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "cnr-2",
                "tool_name": "no_reply",
                "content": [{"type": "text", "text": ""}],
            },
        ),
        # Turn 3: multi-receipt + tool-bearing + non-named segments must omit receipt_sender
        _entry_line(
            "u-3",
            t + 30.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Negatives"}]},
        ),
        _entry_line(
            "ans-3",
            t + 31.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Watching."}],
                "stop_reason": "stop",
            },
        ),
        _entry_line(
            "peer-3a",
            t + 32.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"text": "First", "sender": {"conversation_name": "Alice"}},
            },
        ),
        _entry_line(
            "peer-3b",
            t + 33.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"text": "Second", "sender": {"conversation_name": "Bob"}},
            },
        ),
        _entry_line(
            "nr-3",
            t + 33.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "cnr-3",
                "tool_name": "no_reply",
                "content": [{"type": "text", "text": ""}],
            },
        ),
        _entry_line(
            "u-4",
            t + 40.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Tool turn"}]},
        ),
        _entry_line(
            "ans-4",
            t + 41.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Done."}],
                "stop_reason": "stop",
            },
        ),
        _entry_line(
            "peer-4",
            t + 42.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"text": "Run check", "sender": {"conversation_name": "Ops"}},
            },
        ),
        _entry_line(
            "ac-4",
            t + 43.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-4", "name": "bash", "arguments": {"cmd": "echo ok"}}],
            },
        ),
        _entry_line(
            "tr-4",
            t + 44.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-4",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "ok"}],
                "provider_payload": {"duration_s": 1.0},
            },
        ),
        _entry_line(
            "nr-4",
            t + 44.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "cnr-4",
                "tool_name": "no_reply",
                "content": [{"type": "text", "text": ""}],
            },
        ),
        _entry_line(
            "u-5",
            t + 50.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Anonymous"}]},
        ),
        _entry_line(
            "ans-5",
            t + 51.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Idle."}],
                "stop_reason": "stop",
            },
        ),
        _entry_line(
            "peer-5",
            t + 52.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"text": "Anonymous ping", "sender": {}},
            },
        ),
        _entry_line(
            "nr-5",
            t + 52.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "cnr-5",
                "tool_name": "no_reply",
                "content": [{"type": "text", "text": ""}],
            },
        ),
    ]
    sdir = _write_session_journal(tmp_path, sid, lines)
    project_run = ti.project_run

    def project_without_receipt_sender(*args, **kwargs):
        run = project_run(*args, **kwargs)
        assert run is not None
        return replace(
            run,
            segments_by_turn=tuple(
                replace(seg, receipt_sender=None) for seg in run.segments_by_turn
            ),
            segments_by_response=(
                tuple(replace(seg, receipt_sender=None) for seg in run.segments_by_response)
                if run.segments_by_response is not None
                else None
            ),
        )

    with monkeypatch.context() as v11:
        v11.setattr(ti, "TRANSCRIPT_INDEX_VERSION", 11)
        v11.setattr(ti, "project_run", project_without_receipt_sender)
        _build_index_and_companion(tmp_path, sid)
        stale = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
        assert stale.condensed_state == "indexed"
        assert all("receipt_sender" not in s for s in stale.collapsed_segments)

    idx_file = ti.index_path(tmp_path, sid)
    raw_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert raw_doc["version"] == 11
    raw_doc["naming"] = {
        "prompt_version": ti.NAMING_PROMPT_VERSION,
        "items": {
            "u-0": {
                "title": "Preserved V11 Title",
                "state": "ready",
                "fingerprint": "fp-v11",
            }
        },
    }
    idx_file.write_text(json.dumps(raw_doc), encoding="utf-8")

    # v12 declines stale v11 cache, degrades cleanly to streaming, and flags needs_index_refresh.
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    degraded = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
    assert degraded.condensed_state == "streaming"
    assert degraded.needs_index_refresh is True

    by_first_streaming = {seg["first_id"]: seg for seg in degraded.collapsed_segments}
    assert by_first_streaming["peer-0"]["receipt_sender"] == "Scout"
    assert by_first_streaming["hub-1"]["receipt_sender"] == "Reviewer"
    assert by_first_streaming["bridge-2"]["receipt_sender"] == "Aida (Damian)"
    assert "receipt_sender" not in by_first_streaming["peer-3a"]
    assert "receipt_sender" not in by_first_streaming["peer-4"]
    assert "receipt_sender" not in by_first_streaming["peer-5"]

    # After refresh + companion publish: current index preserves naming and serves
    # indexed receipt_sender.
    rebuilt = _build_index_and_companion(tmp_path, sid)
    assert rebuilt.naming["items"]["u-0"]["title"] == "Preserved V11 Title"
    rebuilt_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert rebuilt_doc["version"] == ti.TRANSCRIPT_INDEX_VERSION
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    indexed = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
    assert indexed.condensed_state == "indexed"
    assert indexed.needs_index_refresh is False

    by_first_indexed = {seg["first_id"]: seg for seg in indexed.collapsed_segments}
    assert by_first_indexed["peer-0"]["receipt_sender"] == "Scout"
    assert by_first_indexed["hub-1"]["receipt_sender"] == "Reviewer"
    assert by_first_indexed["bridge-2"]["receipt_sender"] == "Aida (Damian)"
    assert "receipt_sender" not in by_first_indexed["peer-3a"]
    assert "receipt_sender" not in by_first_indexed["peer-4"]
    assert "receipt_sender" not in by_first_indexed["peer-5"]

    # Pydantic wire validation preserves receipt_sender when set and omits when None.
    validated = {
        s["first_id"]: CollapsedSegment.model_validate(s).model_dump()
        for s in indexed.collapsed_segments
    }
    assert validated["peer-0"]["receipt_sender"] == "Scout"
    assert validated["hub-1"]["receipt_sender"] == "Reviewer"
    assert validated["bridge-2"]["receipt_sender"] == "Aida (Damian)"
    assert "receipt_sender" not in validated["peer-3a"]
    assert "receipt_sender" not in validated["peer-4"]
    assert "receipt_sender" not in validated["peer-5"]


def test_v12_to_v13_index_upgrade_keeps_ask_response_and_ask_timeout_visible_while_collapsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v13 declines stale v12 caches, preserves naming, and keeps ask rows visible."""
    from local_operator.session import condensed_projection as cp

    sid = "sess-v12-to-v13-asks"
    t = 1_700_000_000.0
    lines = [
        _entry_line(
            "u-0",
            t,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Deploy staging"}]},
        ),
        _entry_line(
            "ac-0",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "call-t1",
                        "name": "read",
                        "arguments": {"path": "deploy.yaml", "i": "Reading deploy config"},
                    }
                ],
            },
        ),
        _entry_line(
            "tr-0",
            t + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-t1",
                "tool_name": "read",
                "content": [{"type": "text", "text": "env: staging"}],
                "provider_payload": {"duration_s": 1.0},
            },
        ),
        _entry_line(
            "at-0",
            t + 3.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "ask_timeout",
                "details": {
                    "ask_id": "a-1001",
                    "status": "timed_out",
                    "waited_s": 600,
                    "urgent": False,
                    "lapsed_while_stopped": False,
                    "tool_call_id": "tc-ask-1",
                    "questions": [
                        {
                            "id": "q1",
                            "question": "Which region should we deploy to?",
                            "options": [],
                            "multi": False,
                            "secret": False,
                            "persist": False,
                        }
                    ],
                    "text": "Proceed with default region.",
                },
            },
        ),
        _entry_line(
            "ac-1",
            t + 4.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "call-t2",
                        "name": "bash",
                        "arguments": {"command": "deploy.sh", "i": "Running deploy"},
                    }
                ],
            },
        ),
        _entry_line(
            "tr-1",
            t + 5.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-t2",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "ok"}],
                "provider_payload": {"duration_s": 2.0},
            },
        ),
        _entry_line(
            "ar-0",
            t + 6.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "ask_response",
                "details": {
                    "ask_id": "a-1002",
                    "status": "answered",
                    "questions": [
                        {
                            "id": "q2",
                            "question": "Run smoke tests?",
                            "options": [],
                            "multi": False,
                            "secret": False,
                            "persist": False,
                        }
                    ],
                    "answers": {"q2": ["yes"]},
                    "text": "User answered yes.",
                },
            },
        ),
        _entry_line(
            "ans-0",
            t + 7.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Deployment complete."}],
                "stop_reason": "stop",
            },
        ),
    ]
    sdir = _write_session_journal(tmp_path, sid, lines)

    with monkeypatch.context() as v12:
        v12.setattr(ti, "TRANSCRIPT_INDEX_VERSION", 12)
        v12.setattr(cp, "stays_visible_while_collapsed", cp.is_terminal_marker)
        _build_index_and_companion(tmp_path, sid)
        stale = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
        assert stale.condensed_state == "indexed"
        stale_ids = [e["id"] for e in stale.entries]
        assert "at-0" not in stale_ids
        assert "ar-0" not in stale_ids

    idx_file = ti.index_path(tmp_path, sid)
    raw_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert raw_doc["version"] == 12
    raw_doc["naming"] = {
        "prompt_version": ti.NAMING_PROMPT_VERSION,
        "items": {
            "u-0": {
                "title": "Preserved V12 Title",
                "state": "ready",
                "fingerprint": "fp-v12",
            }
        },
    }
    idx_file.write_text(json.dumps(raw_doc), encoding="utf-8")

    # v13 declines stale v12 cache, degrades cleanly to streaming, and pins ask rows.
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    degraded = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
    assert degraded.condensed_state == "streaming"
    assert degraded.needs_index_refresh is True
    degraded_ids = [e["id"] for e in degraded.entries]
    assert "at-0" in degraded_ids
    assert "ar-0" in degraded_ids

    # After refresh + companion publish: v13 preserves naming and serves indexed pinned ask rows.
    rebuilt = _build_index_and_companion(tmp_path, sid)
    assert rebuilt.naming["items"]["u-0"]["title"] == "Preserved V12 Title"
    rebuilt_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert rebuilt_doc["version"] == ti.TRANSCRIPT_INDEX_VERSION
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    indexed = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
    assert indexed.condensed_state == "indexed"
    assert indexed.needs_index_refresh is False
    indexed_ids = [e["id"] for e in indexed.entries]
    assert "at-0" in indexed_ids
    assert "ar-0" in indexed_ids
    assert "tr-0" not in indexed_ids
    assert "tr-1" not in indexed_ids


def test_cold_tail_facts_35_model_switches_resolves_newest(tmp_path: Path) -> None:
    """R1-1: 35-switch ``selected_model`` journal resolves the 35th (newest) model."""
    lines: list[bytes] = []
    for i in range(34):
        lines.append(
            _entry_line(
                f"sel-{i}",
                1_700_000_000.0 + i,
                "custom",
                {
                    "custom_type": SELECTED_MODEL_CUSTOM_TYPE,
                    "details": {"version": 2, "selector": "openai/gpt-4o", "effort": "medium"},
                },
            )
        )
    lines.append(
        _entry_line(
            "sel-34",
            1_700_000_100.0,
            "custom",
            {
                "custom_type": SELECTED_MODEL_CUSTOM_TYPE,
                "details": {
                    "version": 2,
                    "selector": "anthropic/claude-sonnet-4-5",
                    "effort": "high",
                },
            },
        )
    )
    lines.extend(_build_turn_lines(0, num_tools=2, with_usage=True))
    sid = "sess-35-switches"
    sdir = _write_session_journal(tmp_path, sid, lines)
    idx = _build_index_and_companion(tmp_path, sid)

    # Index keeps the newest 32 selection ranges (sliding window) and flags incomplete.
    assert idx.tail_facts["selection_complete"] is False
    assert len(idx.tail_facts["selection_ranges"]) == 32
    last_start, last_end = idx.tail_facts["selection_ranges"][-1]
    with (sdir / TRANSCRIPT_FILENAME).open("rb") as fh:
        fh.seek(last_start)
        last_sel_entry = TranscriptEntry.from_json(fh.read(last_end - last_start).decode("utf-8"))
    assert last_sel_entry is not None and last_sel_entry.id == "sel-34"

    # Cold metadata build must resolve the 35th (newest) model, never stale #32.
    ti._reset_for_tests()
    key = replay_cache.replay_key(
        sdir,
        through_id=None,
        strict_cut=False,
        checkpoint_types=(FRONTEND_CHECKPOINT_CUSTOM_TYPE,),
        opportunistic_types=(SESSION_SPEND_CUSTOM_TYPE,),
    )
    assert key is not None
    record = replay_cache.build_cold_tail_metadata(key, tmp_path / "cold-35.json", {})
    assert record is not None
    assert record.selection is not None and record.selection.selection is not None
    assert record.selection.selection.selector == "anthropic/claude-sonnet-4-5"

    # Even if a pre-fix companion kept the OLDEST 32 ranges with selection_complete=False,
    # `_cold_metadata_from_index` declines the incomplete ranges and resolves #35!
    comp_dir = index_read_model._directory(tmp_path) / sid
    sqlite_files = list(comp_dir.glob("*.sqlite"))
    assert sqlite_files
    conn = sqlite3.connect(sqlite_files[0])
    try:
        raw_meta = conn.execute("SELECT payload FROM meta").fetchone()[0]
        meta_obj = json.loads(raw_meta)
        # Overwrite selection_ranges with ONLY the oldest range (openai/gpt-4o)
        sel0_span = idx.journal_ranges["sel-0"]
        meta_obj["tail_facts"]["selection_ranges"] = [[sel0_span[0], sel0_span[1]]]
        meta_obj["tail_facts"]["selection_complete"] = False
        conn.execute("UPDATE meta SET payload=?", (json.dumps(meta_obj),))
        conn.commit()
    finally:
        conn.close()
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    record_stale = replay_cache.build_cold_tail_metadata(key, tmp_path / "cold-35-stale.json", {})
    assert record_stale is not None
    assert record_stale.selection is not None and record_stale.selection.selection is not None
    assert record_stale.selection.selection.selector == "anthropic/claude-sonnet-4-5"


def test_history_span_unindexed_600_tools_and_over_4mib_non_null_remaining_rows(
    tmp_path: Path,
) -> None:
    """R1-2 / B1: unindexed 600-tool and >4 MiB spans always emit non-null int remaining_rows."""
    from local_operator.server.models.desktop_sessions import HistorySpanPage

    # 1. Unindexed 600-tool span
    lines_600: list[bytes] = [
        _entry_line("u0", 100.0, "message", {"role": "user", "content": [{"text": "big turn"}]})
    ]
    for k in range(600):
        lines_600.append(
            _entry_line(
                f"t-{k}",
                101.0 + k * 0.01,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": f"c-{k}",
                    "tool_name": "read",
                    "content": [{"text": f"line {k}"}],
                },
            )
        )
    sdir_600 = _write_session_journal(tmp_path, "sess-600-unindexed", lines_600)
    # Deliberately do NOT build index or companion!
    chunk1 = condensed_reader.read_history_span(sdir_600, from_id="t-0", to_id="t-599", limit=200)
    assert chunk1.has_more_in_span is True
    assert isinstance(chunk1.remaining_rows, int) and chunk1.remaining_rows >= 1
    assert chunk1.next_after_id is not None

    seen_ids = [e["id"] for e in chunk1.entries]
    cur = chunk1
    while cur.has_more_in_span:
        assert isinstance(cur.remaining_rows, int) and cur.remaining_rows >= 1
        cur = condensed_reader.read_history_span(
            sdir_600, from_id="t-0", to_id="t-599", after_id=cur.next_after_id, limit=200
        )
        seen_ids.extend(e["id"] for e in cur.entries)
    assert cur.has_more_in_span is False
    assert cur.remaining_rows == 0
    assert len(seen_ids) == 600

    # 2. Unindexed >4 MiB span (>5.5 MiB total so >4 MiB remains after chunk 1)
    big_text = "x" * 100_000
    lines_big: list[bytes] = []
    for k in range(60):
        lines_big.append(
            _entry_line(
                f"b-{k}",
                200.0 + k,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": f"bc-{k}",
                    "tool_name": "bash",
                    "content": [{"text": big_text}],
                },
            )
        )
    sdir_big = _write_session_journal(tmp_path, "sess-over4m-unindexed", lines_big)
    big_c1 = condensed_reader.read_history_span(
        sdir_big, from_id="b-0", to_id="b-59", max_bytes=250_000
    )
    assert big_c1.has_more_in_span is True
    assert isinstance(big_c1.remaining_rows, int) and big_c1.remaining_rows >= 1
    wire_model = HistorySpanPage.model_validate(
        {
            "entries": big_c1.entries,
            "has_more_in_span": big_c1.has_more_in_span,
            "next_after_id": big_c1.next_after_id,
            "remaining_rows": big_c1.remaining_rows,
        }
    )
    assert isinstance(wire_model.remaining_rows, int) and wire_model.remaining_rows >= 1

    # Walk to final chunk and assert remaining_rows == 0
    cur_big = big_c1
    while cur_big.has_more_in_span:
        assert isinstance(cur_big.remaining_rows, int) and cur_big.remaining_rows >= 1
        cur_big = condensed_reader.read_history_span(
            sdir_big,
            from_id="b-0",
            to_id="b-59",
            after_id=cur_big.next_after_id,
            max_bytes=1_500_000,
        )
    assert cur_big.remaining_rows == 0


def test_streaming_partition_parity_attention_supplement_failed_noreply_incident_compaction(
    tmp_path: Path,
) -> None:
    """R1-4: streaming partition matches indexed projection and ``walk_turns`` on all boundaries."""
    from local_operator.session.condensed_projection import (
        durable_record_from_entry,
        walk_turns,
    )

    def _att_start(eid: str, ts: float, tok: str) -> bytes:
        return _entry_line(
            eid, ts, "custom", {"custom_type": "attention_started", "details": {"token": tok}}
        )

    def _att_done(eid: str, ts: float, tok: str, kind: str = "complete") -> bytes:
        return _entry_line(
            eid,
            ts,
            "custom",
            {"custom_type": "completion_attention", "details": {"token": tok, "kind": kind}},
        )

    lines: list[bytes] = [
        # Turn 0: [attention_started][user] + trailing supplement_v1 (must NOT glue Turn 1!)
        _att_start("as-0", 10.0, "tok0"),
        _entry_line("u-0", 11.0, "message", {"role": "user", "content": [{"text": "turn 0"}]}),
        _entry_line(
            "t-0",
            12.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-0",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.2},
            },
        ),
        _entry_line(
            "ans-0",
            13.0,
            "message",
            {"role": "assistant", "content": [{"text": "answer 0"}], "stop_reason": "stop"},
        ),
        _entry_line(
            "sup-0",
            14.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "supplement_v1",
                "details": {"anchor": "ans-0", "text": "extra card"},
            },
        ),
        _att_done("ca-0", 15.0, "tok0", "complete"),
        # Turn 1: failed no_reply MUST NOT split steered user!
        _att_start("as-1", 20.0, "tok1"),
        _entry_line("u-1", 21.0, "message", {"role": "user", "content": [{"text": "turn 1"}]}),
        _entry_line(
            "nr-fail",
            22.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-nr-fail",
                "tool_name": "no_reply",
                "is_error": True,
                "content": [{"text": "error"}],
            },
        ),
        _entry_line(
            "u-1-steer",
            23.0,
            "message",
            {"role": "user", "content": [{"text": "steer into turn 1"}]},
        ),
        _entry_line(
            "t-1",
            24.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-1",
                "tool_name": "read",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.5},
            },
        ),
        _entry_line(
            "ans-1",
            25.0,
            "message",
            {"role": "assistant", "content": [{"text": "answer 1"}], "stop_reason": "stop"},
        ),
        _att_done("ca-1", 26.0, "tok1", "complete"),
        # Turn 2: session_incident MUST close the run so Turn 3 opens fresh!
        _att_start("as-2", 30.0, "tok2"),
        _entry_line("u-2", 31.0, "message", {"role": "user", "content": [{"text": "turn 2"}]}),
        _entry_line(
            "t-2",
            32.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-2",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.1},
            },
        ),
        _entry_line(
            "inc-2",
            33.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "session_incident",
                "details": {"text": "provider failed"},
            },
        ),
        _att_done("ca-2", 34.0, "tok2", "error"),
        # Turn 3: mid-turn compaction MUST NOT split steered user!
        _att_start("as-3", 40.0, "tok3"),
        _entry_line("u-3", 41.0, "message", {"role": "user", "content": [{"text": "turn 3"}]}),
        _entry_line(
            "t-3",
            42.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-3",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.3},
            },
        ),
        _entry_line(
            "cmp-3",
            43.0,
            "compaction",
            {"first_kept_entry_id": "u-3", "summary": "compacted mid turn"},
        ),
        _entry_line(
            "u-3-steer",
            44.0,
            "message",
            {"role": "user", "content": [{"text": "steer after compaction"}]},
        ),
        _entry_line(
            "ans-3",
            45.0,
            "message",
            {"role": "assistant", "content": [{"text": "answer 3"}], "stop_reason": "stop"},
        ),
        _att_done("ca-3", 46.0, "tok3", "complete"),
        # Turn 4: preceded by attention_started as-4 right before u-4
        _att_start("as-4", 50.0, "tok4"),
        _entry_line("u-4", 51.0, "message", {"role": "user", "content": [{"text": "turn 4"}]}),
        _entry_line(
            "t-4",
            52.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-4",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.4},
            },
        ),
        _entry_line(
            "ans-4",
            53.0,
            "message",
            {"role": "assistant", "content": [{"text": "answer 4"}], "stop_reason": "stop"},
        ),
        _att_done("ca-4", 54.0, "tok4", "complete"),
    ]
    sid = "sess-r1-4-parity"
    sdir = _write_session_journal(tmp_path, sid, lines)

    # Compute ground-truth walk_turns over durable records
    parsed = [TranscriptEntry.from_json(ln.decode("utf-8")) for ln in lines]
    entries_with_seq = [(i, e) for i, e in enumerate(parsed) if e is not None]
    durable_recs = [
        rec
        for seq, e in entries_with_seq
        if (
            rec := durable_record_from_entry(
                {"id": e.id, "ts": e.ts, "type": e.type, "payload": e.payload},
                seq=seq,
                supplements=True,
            )
        )
        is not None
    ]
    wt_spans = walk_turns(durable_recs)
    assert len(wt_spans) == 5

    # 1. Cold streaming (unindexed) before_id="u-4" (which includes trailing `as-4`!):
    # Turn 3 MUST stay settled & collapsed, NOT de-collapsed into raw rows!
    stream_before = condensed_reader.read_condensed_tail_streaming(
        sdir, before_id="u-4", limit_turns=12, supplements=True
    )
    assert stream_before.condensed_state == "streaming"
    before_entry_ids = [e["id"] for e in stream_before.entries]
    assert "t-3" not in before_entry_ids, "Turn 3 must stay collapsed despite trailing as-4"
    assert "ans-3" in before_entry_ids
    assert len(stream_before.collapsed_segments) >= 4

    # 2. Compare full streaming vs indexed projection bit-for-bit!
    stream_full = condensed_reader.read_condensed_tail_streaming(
        sdir, limit_turns=12, supplements=True
    )
    idx = _build_index_and_companion(tmp_path, sid)
    assert len(idx.condensed_runs) == 5
    ti._reset_for_tests()
    indexed_full = condensed_reader.read_condensed_page(sdir, limit_turns=12, supplements=True)
    indexed_before = condensed_reader.read_condensed_page(
        sdir, before_id="u-4", limit_turns=12, supplements=True
    )

    assert [e["id"] for e in stream_full.entries] == [e["id"] for e in indexed_full.entries]
    assert [s["span_start_id"] for s in stream_full.collapsed_segments] == [
        s["span_start_id"] for s in indexed_full.collapsed_segments
    ]
    assert [e["id"] for e in stream_before.entries] == [e["id"] for e in indexed_before.entries]
    assert [s["span_start_id"] for s in stream_before.collapsed_segments] == [
        s["span_start_id"] for s in indexed_before.collapsed_segments
    ]


def test_history_span_seq_across_blank_malformed_and_unindexed_missing_inverted_to_id(
    tmp_path: Path,
) -> None:
    """R1-5 / B6: blank/malformed lines preserve journal_seq; bad unindexed to_id returns empty."""
    lines: list[bytes] = [
        _entry_line("u-0", 10.0, "message", {"role": "user", "content": [{"text": "go"}]}),
        _entry_line(
            "t-0",
            11.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-0",
                "tool_name": "read",
                "content": [{"text": "0"}],
            },
        ),
        b"\n",  # blank line consumes an ordinal in transcript_index!
        b"{not valid json\n",  # malformed line also consumes an ordinal!
        _entry_line(
            "t-1",
            12.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-1",
                "tool_name": "read",
                "content": [{"text": "1"}],
            },
        ),
        _entry_line(
            "t-2",
            13.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-2",
                "tool_name": "read",
                "content": [{"text": "2"}],
            },
        ),
    ]
    sid_idx = "sess-span-blank-seq"
    sdir_idx = _write_session_journal(tmp_path, sid_idx, lines)
    idx = _build_index_and_companion(tmp_path, sid_idx)
    ti._reset_for_tests()

    res = condensed_reader.read_history_span(
        sdir_idx, from_id="t-0", to_id="t-2", journal_order=True
    )
    assert res.journal_order_state == "ready"
    assert [e["id"] for e in res.entries] == ["t-0", "t-1", "t-2"]
    for row in res.entries:
        assert row["journal_seq"] == idx.journal_rows[row["id"]]

    # Unindexed journal: missing to_id and inverted (from_id after to_id) return empty!
    sdir_unidx = _write_session_journal(tmp_path, "sess-span-unindexed-bad", lines)
    missing_res = condensed_reader.read_history_span(
        sdir_unidx, from_id="t-0", to_id="does-not-exist"
    )
    assert missing_res.entries == []
    assert missing_res.has_more_in_span is False
    assert missing_res.remaining_rows == 0

    inverted_res = condensed_reader.read_history_span(sdir_unidx, from_id="t-2", to_id="t-0")
    assert inverted_res.entries == []
    assert inverted_res.has_more_in_span is False
    assert inverted_res.remaining_rows == 0


def test_append_prefix_around_id_in_last_companion_run_reports_has_newer(tmp_path: Path) -> None:
    """R1-7: append-prefix ``around_id`` in companion's last run reports ``has_newer=True``."""
    lines: list[bytes] = []
    for i in range(2):
        lines.extend(_build_turn_lines(i, num_tools=2))
    sid = "sess-r1-7-around-prefix"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    # Append a newer Turn 2 on the SAME inode without rebuilding the companion.
    with (sdir / TRANSCRIPT_FILENAME).open("ab") as fh:
        for ln in _build_turn_lines(2, num_tools=2):
            fh.write(ln)

    res_one = condensed_reader.read_condensed_page(sdir, around_id="u-1", limit_turns=1)
    assert res_one.condensed_state == "indexed"
    assert res_one.needs_index_refresh is True
    assert res_one.has_newer is True

    res_all = condensed_reader.read_condensed_page(sdir, around_id="u-1", limit_turns=4)
    assert res_all.condensed_state == "indexed"
    assert res_all.has_newer is False
    assert "ans-2" in [e["id"] for e in res_all.entries]


def test_hide_cross_session_pure_quiet_single_peer_and_failed_send_parity(tmp_path: Path) -> None:
    """B3: hide_cross_session matches raw visible_records on quiet, peer, and failed send turns."""
    lines: list[bytes] = [
        # Turn 0: pure cross-session quiet turn (peer_message -> send -> no_reply)
        _entry_line(
            "p-pure",
            100.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "peer ping", "sender": {"conversation_name": "Peer1"}},
            },
        ),
        _entry_line(
            "a-pure-send",
            101.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-pure-send", "name": "send", "arguments": {}}],
                "stop_reason": "toolUse",
            },
        ),
        _entry_line(
            "t-pure-send",
            102.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-pure-send",
                "tool_name": "send",
                "content": [{"text": "sent"}],
                "provider_payload": {"duration_s": 0.5},
            },
        ),
        _entry_line(
            "a-pure-nr",
            103.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-pure-nr", "name": "no_reply", "arguments": {}}],
                "stop_reason": "toolUse",
            },
        ),
        _entry_line(
            "t-pure-nr",
            104.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-pure-nr",
                "tool_name": "no_reply",
                "content": [{"text": ""}],
            },
        ),
        # Turn 1: mixed peer_message + send (ok) + send (failed) + bash (ok) -> answer,
        # followed by a single-receipt peer internal episode (peer_message + bash + no_reply).
        _entry_line("u-1", 200.0, "message", {"role": "user", "content": [{"text": "work"}]}),
        _entry_line(
            "p-mix",
            201.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "peer note", "sender": {"conversation_name": "Peer2"}},
            },
        ),
        _entry_line(
            "t-send-ok",
            202.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-s-ok",
                "tool_name": "send",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 0.8},
            },
        ),
        _entry_line(
            "t-send-fail",
            203.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-s-fail",
                "tool_name": "send",
                "is_error": True,
                "content": [{"text": "failed"}],
                "provider_payload": {"duration_s": 0.3},
            },
        ),
        _entry_line(
            "t-bash-ok",
            204.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-b-ok",
                "tool_name": "bash",
                "content": [{"text": "ran"}],
                "provider_payload": {"duration_s": 1.7},
            },
        ),
        _entry_line(
            "ans-1",
            205.0,
            "message",
            {"role": "assistant", "content": [{"text": "finished"}], "stop_reason": "stop"},
        ),
        _entry_line(
            "p-single-ep",
            206.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "follow up", "sender": {"conversation_name": "Peer3"}},
            },
        ),
        _entry_line(
            "t-after-bash",
            207.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-after-b",
                "tool_name": "bash",
                "content": [{"text": "checked"}],
                "provider_payload": {"duration_s": 1.2},
            },
        ),
        _entry_line(
            "t-after-nr",
            208.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-after-nr",
                "tool_name": "no_reply",
                "content": [{"text": ""}],
            },
        ),
    ]
    sid = "sess-b3-hide-cross"
    sdir = _write_session_journal(tmp_path, sid, lines)

    from local_operator.session.condensed_projection import (
        build_rows,
        collapse_plan,
        durable_record_from_entry,
        visible_records,
    )

    # Compute exact ground-truth collapse_plan over raw visible_records(records, True)
    parsed_b3 = [TranscriptEntry.from_json(ln.decode("utf-8")) for ln in lines]
    raw_recs = [
        rec
        for seq, e in enumerate(parsed_b3)
        if e is not None
        and (
            rec := durable_record_from_entry(
                {"id": e.id, "ts": e.ts, "type": e.type, "payload": e.payload}, seq=seq
            )
        )
        is not None
    ]
    expected_plan = collapse_plan(build_rows(visible_records(raw_recs, True)))
    expected_segs = [seg for rp in expected_plan.runs for seg in rp.segments if seg.collapsed]
    assert len(expected_segs) == 2

    # Check both streaming and indexed paths match raw hidden-cross-session projection bit-for-bit!
    stream_hidden = condensed_reader.read_condensed_tail_streaming(
        sdir, limit_turns=12, hide_cross_session=True
    )
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    indexed_hidden = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, hide_cross_session=True
    )

    for res in (stream_hidden, indexed_hidden):
        # Pure cross-session quiet turn produces ZERO collapsed segments!
        segs = res.collapsed_segments
        assert len(segs) == len(expected_segs) == 2
        for actual_seg, exp_seg in zip(segs, expected_segs):
            assert actual_seg["segment_key"] == exp_seg.key
            assert actual_seg["after_answer"] == exp_seg.after_answer
            assert actual_seg["action_count"] == exp_seg.facts.actions
            assert actual_seg["failed_count"] == exp_seg.facts.failed
            assert actual_seg["label_kind"] == exp_seg.label_kind
            assert actual_seg["internal"] == (
                exp_seg.internal.to_wire_dict(ts_in_seconds=True)
                if exp_seg.internal is not None
                else None
            )
            assert actual_seg["worked_seconds"] == pytest.approx(exp_seg.facts.duration_s)
        # First segment: only bash(ok) remains (action_count=1, failed=0, no peer label)
        pre_seg, post_seg = segs[0], segs[1]
        assert pre_seg["action_count"] == 1
        assert pre_seg["failed_count"] == 0
        assert pre_seg["label_kind"] is None
        assert pre_seg["worked_seconds"] == pytest.approx(1.7)
        assert pre_seg["action_buckets"] == [{"name": "bash", "op": None, "count": 1}]
        # Second segment (formerly single-receipt peer internal episode): peer dropped
        assert post_seg["action_count"] == 1
        assert post_seg["failed_count"] == 0
        assert post_seg["label_kind"] is None
        assert post_seg["internal"] is None
        assert post_seg["worked_seconds"] == pytest.approx(1.2)
        # No cross-session raw rows leak into entries
        entry_ids = {e["id"] for e in res.entries}
        assert "p-pure" not in entry_ids
        assert "t-pure-send" not in entry_ids
        assert "a-pure-send" not in entry_ids
        assert "p-mix" not in entry_ids
        assert "t-send-ok" not in entry_ids
        assert "t-send-fail" not in entry_ids
        assert "p-single-ep" not in entry_ids


def test_dropped_oversized_tool_preserves_call_id_name_and_inline_base64_pin(
    tmp_path: Path,
) -> None:
    """R1-8: >2 MiB head-scanned tools keep ``tool:<call_id>``, ``tool_name``, and base64 pin."""
    big_text_tool = _entry_line(
        "big-txt",
        101.0,
        "message",
        {
            "kind": "message",
            "role": "tool",
            "content": [{"type": "text", "text": "a" * (3 << 20)}],
            "tool_name": "bash",
            "tool_call_id": "call-big-bash",
            "provider_payload": {"details": {}, "duration_s": 2.0},
        },
    )
    big_inline_img = _entry_line(
        "big-img",
        102.0,
        "message",
        {
            "kind": "message",
            "role": "tool",
            "content": [
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": "B" * (3 << 20),
                }
            ],
            "tool_name": "read",
            "tool_call_id": "call-big-img",
        },
    )
    lines = [
        _entry_line("u-0", 100.0, "message", {"role": "user", "content": [{"text": "big"}]}),
        big_text_tool,
        big_inline_img,
        _entry_line(
            "ans-0",
            103.0,
            "message",
            {"role": "assistant", "content": [{"text": "done"}], "stop_reason": "stop"},
        ),
    ]
    sid = "sess-r1-8-big-tools"
    _write_session_journal(tmp_path, sid, lines)
    idx = ti.refresh_index(tmp_path, sid)
    assert idx is not None and len(idx.condensed_runs) == 1
    run = idx.condensed_runs[0]
    # big-txt collapsed cleanly with preserved first_id ("tool:call-big-bash") and name ("bash")
    assert len(run.segments_by_turn) == 1
    seg = run.segments_by_turn[0]
    assert seg.first_id == "tool:call-big-bash"
    assert [b.name for b in seg.action_buckets] == ["bash"]
    # big-img (legacy inline base64) stayed pinned visible in visible_seqs_by_turn!
    img_seq = idx.journal_rows["big-img"]
    assert img_seq in run.visible_seqs_by_turn


def test_history_span_clips_to_max_bytes_and_unterminated_cursor_hint_returns_none(
    tmp_path: Path,
) -> None:
    """R1-9 + R1-10: span clips to min(OPEN_FRAME_MAX_BYTES, max_bytes); hint requires newline."""
    from local_operator.session.row_clip import wire_size

    lines = [
        _entry_line(
            "t-big",
            100.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-big",
                "tool_name": "bash",
                "content": [{"text": "y" * 120_000}],
            },
        ),
        _entry_line(
            "t-small",
            101.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-small",
                "tool_name": "read",
                "content": [{"text": "ok"}],
            },
        ),
    ]
    sid = "sess-r1-9-clip"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    res = condensed_reader.read_history_span(
        sdir, from_id="t-big", to_id="t-small", max_bytes=65_536, journal_order=True
    )
    assert len(res.entries) == 1
    assert res.entries[0]["id"] == "t-big"
    assert res.entries[0]["journal_seq"] == 0
    assert wire_size(res.entries[0]) <= 65_536 + 64  # clipped to max_bytes (+ journal_seq key)
    assert res.has_more_in_span is True
    assert res.remaining_rows == 1

    # R1-10: _verify_cursor_offset_hint rejects a line without trailing b"\n"
    unterminated = tmp_path / "unterminated.jsonl"
    raw_row = (
        TranscriptEntry(
            id="only-row",
            ts=1.0,
            type="message",
            payload={"role": "user", "content": [{"text": "hi"}]},
        )
        .to_json()
        .encode("utf-8")
    )
    unterminated.write_bytes(raw_row)  # NO trailing newline!
    with unterminated.open("rb") as fh:
        assert transcript_module._verify_cursor_offset_hint(fh, len(raw_row), "only-row", 0) is None


def test_around_id_pre_expands_tool_after_hidden_send_under_hide_cross_session(
    tmp_path: Path,
) -> None:
    """R2-1: ``around_id`` after a hidden ``send`` pre-expands cleanly on indexed and streaming."""
    lines: list[bytes] = [
        _entry_line("u-0", 100.0, "message", {"role": "user", "content": [{"text": "run"}]}),
        _entry_line(
            "ac-s1",
            101.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-s1", "name": "send", "arguments": {}}],
                "stop_reason": "toolUse",
            },
        ),
        _entry_line(
            "tr-s1",
            102.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-s1",
                "tool_name": "send",
                "content": [{"text": "sent"}],
                "provider_payload": {"duration_s": 0.5},
            },
        ),
        _entry_line(
            "ac-b1",
            103.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-b1", "name": "bash", "arguments": {}}],
                "stop_reason": "toolUse",
            },
        ),
        _entry_line(
            "tr-b1",
            104.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-b1",
                "tool_name": "bash",
                "content": [{"text": "bash output"}],
                "provider_payload": {"duration_s": 1.4},
            },
        ),
        _entry_line(
            "ans-0",
            105.0,
            "message",
            {"role": "assistant", "content": [{"text": "all done"}], "stop_reason": "stop"},
        ),
    ]
    sid = "sess-r2-1-around-hide-cross"
    sdir = _write_session_journal(tmp_path, sid, lines)

    # 1. Cold streaming path (no index/companion)
    stream_res = condensed_reader.read_condensed_tail_streaming(
        sdir, around_id="tr-b1", limit_turns=4, hide_cross_session=True
    )
    assert stream_res.condensed_state == "streaming"

    # 2. Indexed SQLite companion path (resident cache cleared so companion is exercised)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    indexed_res = condensed_reader.read_condensed_page(
        sdir, around_id="tr-b1", limit_turns=4, hide_cross_session=True
    )
    assert indexed_res.condensed_state == "indexed"

    for res in (stream_res, indexed_res):
        entry_ids = [e["id"] for e in res.entries]
        assert "tr-b1" in entry_ids, "around_id target must arrive pre-expanded in entries"
        assert "ac-b1" in entry_ids, "owning assistant tool_calls row must arrive with target"
        assert "tr-s1" not in entry_ids, "hidden send tool row must stay excluded"
        assert res.collapsed_segments == [], "pre-expanded segment must not remain collapsed"


def test_wire_collapsed_segments_emit_internal_origin_and_receipt_context_flags(
    tmp_path: Path,
) -> None:
    """B2-residual: both streaming and indexed wire segments carry internal-origin pin flags."""
    from local_operator.server.models.desktop_sessions import CollapsedSegment

    # Journal with both single-receipt peer+generate_image and chained no_reply->peer->failed_bash
    lines: list[bytes] = [
        # Turn 0: peer_message -> bash -> send -> generate_image -> no_reply
        _entry_line(
            "p-img",
            100.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "draw", "sender": {"conversation_name": "PeerA"}},
            },
        ),
        _entry_line(
            "t-prep",
            101.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-prep",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 0.9},
            },
        ),
        _entry_line(
            "t-send-img",
            102.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-send-img",
                "tool_name": "send",
                "content": [{"text": "sent"}],
                "provider_payload": {"duration_s": 0.3},
            },
        ),
        _entry_line(
            "t-gen-img",
            103.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-gen-img",
                "tool_name": "generate_image",
                "content": [{"text": "image ready"}],
                "provider_payload": {"duration_s": 1.8},
            },
        ),
        _entry_line(
            "t-nr-img",
            104.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-nr-img",
                "tool_name": "no_reply",
                "content": [{"text": ""}],
            },
        ),
        # Turn 1: user closes Turn 0 cleanly, then no_reply -> peer -> bash -> failed bash -> answer
        _entry_line("u-chain", 200.0, "message", {"role": "user", "content": [{"text": "go"}]}),
        _entry_line(
            "t-nr-chain",
            201.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-nr-chain",
                "tool_name": "no_reply",
                "content": [{"text": ""}],
            },
        ),
        _entry_line(
            "p-chain",
            202.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "ping", "sender": {"conversation_name": "PeerB"}},
            },
        ),
        _entry_line(
            "t-ok-chain",
            203.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-ok-chain",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
                "provider_payload": {"duration_s": 1.1},
            },
        ),
        _entry_line(
            "t-fail-chain",
            204.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-fail-chain",
                "tool_name": "bash",
                "is_error": True,
                "content": [{"text": "failed"}],
                "provider_payload": {"duration_s": 0.6},
            },
        ),
        _entry_line(
            "ans-chain",
            205.0,
            "message",
            {"role": "assistant", "content": [{"text": "done"}], "stop_reason": "stop"},
        ),
    ]
    sid = "sess-b2-residual-flags"
    sdir = _write_session_journal(tmp_path, sid, lines)

    stream_res = condensed_reader.read_condensed_tail_streaming(sdir, limit_turns=12)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    indexed_res = condensed_reader.read_condensed_page(sdir, limit_turns=12)

    for res in (stream_res, indexed_res):
        entry_ids = {e["id"] for e in res.entries}
        assert "t-gen-img" in entry_ids
        # Failed tool calls roll up cleanly inside their tool group instead of splitting it.
        assert "t-fail-chain" not in entry_ids
        assert len(res.collapsed_segments) == 3

        models = [CollapsedSegment.model_validate(s) for s in res.collapsed_segments]
        seg_peer_lead, seg_peer_tail, seg_chained = models

        assert seg_peer_lead.internal is None
        assert seg_peer_lead.has_internal_origin is True
        assert seg_peer_lead.exits_receipt_context is True

        assert seg_peer_tail.has_internal_origin is False
        assert seg_peer_tail.exits_receipt_context is False

        assert seg_chained.internal is None
        assert seg_chained.action_count == 2
        assert seg_chained.failed_count == 1
        assert seg_chained.has_internal_origin is True
        assert seg_chained.exits_receipt_context is True


def test_condensed_segment_intents_indexed_streaming_and_hide_cross_session(tmp_path: Path) -> None:
    """Indexed and cold-streaming emit identical normalized intents and filter send."""
    from dataclasses import replace

    from local_operator.server.models.desktop_sessions import CollapsedSegment

    long_intent = ("z" * 135) + "..."
    expected_long = "z" * 120
    t = 1_700_010_000.0
    lines: list[bytes] = []

    # Turn 0: 10 tool calls exercising whitespace, trailing punct, case-insensitive dedupe,
    # direct payload["intent"], 120-char cap, and 8-intent cap.
    lines.append(
        _entry_line(
            "u-0",
            t,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Analyze repo"}]},
        )
    )
    turn0_calls: list[tuple[str, dict[str, Any], str | None]] = [
        ("c0-0", {"cmd": "ls", "i": "  Listing   project\nfiles...  "}, None),
        ("c0-1", {"cmd": "ls -la", "i": "listing project files:"}, None),  # case-insensitive dup
        ("c0-2", {"cmd": "cat a"}, "Reading direct payload intent…"),  # tool row direct intent
        ("c0-3", {"cmd": "echo 3", "i": long_intent}, None),
        ("c0-4", {"cmd": "echo 4", "i": "Running unit tests."}, None),
        ("c0-5", {"cmd": "echo 5", "i": "Inspecting index schema:"}, None),
        ("c0-6", {"cmd": "echo 6", "i": "Checking SQLite companion"}, None),
        ("c0-7", {"cmd": "echo 7", "i": "Verifying cold streaming"}, None),
        ("c0-8", {"cmd": "echo 8", "i": "Comparing wire payloads"}, None),
        ("c0-9", {"cmd": "echo 9", "i": "Ninth intent dropped by cap"}, None),
    ]
    for idx, (cid, args, direct_intent) in enumerate(turn0_calls):
        lines.append(
            _entry_line(
                f"ac0-{idx}",
                t + 1.0 + idx * 2.0,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": cid, "name": "bash", "arguments": args}],
                },
            )
        )
        tool_payload: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": cid,
            "tool_name": "bash",
            "content": [{"type": "text", "text": f"out {idx}"}],
            "provider_payload": {"duration_s": 0.5},
        }
        if direct_intent is not None:
            tool_payload["intent"] = direct_intent
        lines.append(_entry_line(f"tr0-{idx}", t + 2.0 + idx * 2.0, "message", tool_payload))
    lines.append(
        _entry_line(
            "ans-0",
            t + 40.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Done 0"}],
                "stop_reason": "stop",
            },
        )
    )

    # Turn 1: mixed send + bash tools (tests hide_cross_session=True never leaks send intents).
    t1 = t + 100.0
    lines.append(
        _entry_line(
            "u-1",
            t1,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Notify peer and verify"}]},
        )
    )
    lines.append(
        _entry_line(
            "ac1-0",
            t1 + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "c1-send",
                        "name": "send",
                        "arguments": {"to": "peer-a", "text": "hi", "i": "Notifying peer agent..."},
                    },
                    {
                        "id": "c1-bash",
                        "name": "bash",
                        "arguments": {"cmd": "pytest", "i": "Running verification:"},
                    },
                ],
            },
        )
    )
    lines.append(
        _entry_line(
            "tr1-send",
            t1 + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c1-send",
                "tool_name": "send",
                "content": [{"type": "text", "text": "sent"}],
                "provider_payload": {"duration_s": 0.8},
            },
        )
    )
    lines.append(
        _entry_line(
            "tr1-bash",
            t1 + 3.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c1-bash",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "passed"}],
                "provider_payload": {"duration_s": 1.4},
            },
        )
    )
    lines.append(
        _entry_line(
            "ans-1",
            t1 + 10.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Done 1"}],
                "stop_reason": "stop",
            },
        )
    )

    # Turn 2: legacy tool calls with NO intents -> intents == [].
    lines.extend(_build_turn_lines(2, num_tools=2, base_ts=t))

    sid = "sess-segment-intents"
    sdir = _write_session_journal(tmp_path, sid, lines)

    expected_turn0 = [
        "Listing project files",
        "Reading direct payload intent",
        expected_long,
        "Running unit tests",
        "Inspecting index schema",
        "Checking SQLite companion",
        "Verifying cold streaming",
        "Comparing wire payloads",
    ]

    # 1. Cold-streaming path (no index yet).
    stream_default = condensed_reader.read_condensed_tail_streaming(sdir, limit_turns=12)
    stream_hidden = condensed_reader.read_condensed_tail_streaming(
        sdir, limit_turns=12, hide_cross_session=True
    )

    # 2. Indexed SQLite companion path.
    idx = _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    indexed_default = condensed_reader.read_condensed_page(sdir, limit_turns=12)
    indexed_hidden = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, hide_cross_session=True
    )
    assert indexed_default.condensed_state == "indexed"
    assert indexed_hidden.condensed_state == "indexed"

    for res in (stream_default, indexed_default):
        segs = [CollapsedSegment.model_validate(s) for s in res.collapsed_segments]
        assert len(segs) == 3
        assert segs[0].intents == expected_turn0
        assert segs[1].intents == ["Notifying peer agent", "Running verification"]
        assert segs[2].intents == []

    for res in (stream_hidden, indexed_hidden):
        segs = [CollapsedSegment.model_validate(s) for s in res.collapsed_segments]
        assert len(segs) == 3
        assert segs[0].intents == expected_turn0
        assert segs[1].intents == ["Running verification"]
        assert segs[2].intents == []

    # 3. Direct _segment_to_wire defense-in-depth with hide_cross_session=True (no re-projection).
    mixed_seg = idx.condensed_runs[1].segments_by_turn[0]
    assert mixed_seg.cross_session_action_count == 1
    wire_split = condensed_reader._segment_to_wire(
        mixed_seg, {}, hide_cross_session=True, include_seqs=True
    )
    assert wire_split is not None
    assert wire_split["intents"] == ["Running verification"]

    # Legacy summary lacking non_cross_session_intents must drop intents rather than leak send.
    legacy_mixed = replace(mixed_seg, non_cross_session_intents=None)
    wire_legacy = condensed_reader._segment_to_wire(
        legacy_mixed, {}, hide_cross_session=True, include_seqs=True
    )
    assert wire_legacy is not None
    assert wire_legacy["intents"] == []


# ---------------------------------------------------------------------------
# Wire-byte page budget, mid-unsettled-run before_id, bounded pread, append-prefix
# ---------------------------------------------------------------------------


def _wire_history_page_dict(
    res: condensed_reader.CondensedPageResult,
    *,
    open_frame: bool = True,
    journal_order: bool = False,
) -> dict[str, Any]:
    """Build the exact ``HistoryPage`` wire dict emitted by DesktopSessionBridge."""
    page: dict[str, Any] = {
        "entries": res.entries,
        "has_more": res.has_more,
        "cursor_missing": res.cursor_missing,
        "has_newer": res.has_newer,
        "condensed": True,
        "condensed_state": res.condensed_state,
        "collapsed_segments": res.collapsed_segments,
        "next_before_id": res.next_before_id,
    }
    if open_frame:
        page["runs"] = []
        page["runs_state"] = "ready" if res.condensed_state == "indexed" else "building"
        page["head_cut"] = False
    if journal_order:
        page["journal_order_state"] = res.journal_order_state or "building"
        if res.journal_generation is not None:
            page["journal_generation"] = res.journal_generation
        if res.journal_ordinals is not None:
            page["journal_ordinals"] = res.journal_ordinals
        if res.journal_missing_ids is not None:
            page["journal_missing_ids"] = res.journal_missing_ids
    if res.inline_ui is not None:
        page["inline_ui"] = res.inline_ui
    return page


def _build_unsettled_giant_lines(
    *,
    num_tool_pairs: int,
    payload_chars: int,
    older_settled_turns: int = 0,
    fill_char: str = "x",
    base_ts: float = 1_700_100_000.0,
) -> tuple[list[bytes], list[str]]:
    """Build optional settled turns followed by one large unsettled tail run.

    Returns ``(journal_lines, expected_unsettled_paintable_ids)``.
    """
    lines: list[bytes] = []
    for t_idx in range(older_settled_turns):
        lines.extend(_build_turn_lines(t_idx, num_tools=2, settled=True, base_ts=base_ts))

    tail_ts = base_ts + (older_settled_turns + 1) * 1000.0
    unsettled_ids: list[str] = []
    lines.append(
        _entry_line(
            "u-giant",
            tail_ts,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Run giant live turn"}]},
        )
    )
    unsettled_ids.append("u-giant")
    lines.append(
        _entry_line(
            "att-giant-start",
            tail_ts + 0.1,
            "custom",
            {"custom_type": "attention_started", "details": {"token": "tok-giant"}},
        )
    )
    body_pad = fill_char * payload_chars
    for k in range(num_tool_pairs):
        cid = f"gcall-{k}"
        ac_id = f"gac-{k}"
        tr_id = f"gtr-{k}"
        lines.append(
            _entry_line(
                ac_id,
                tail_ts + 1.0 + k * 2.0,
                "message",
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"Step {k}"}],
                    "tool_calls": [{"id": cid, "name": "bash", "arguments": {"cmd": f"run {k}"}}],
                },
            )
        )
        lines.append(
            _entry_line(
                tr_id,
                tail_ts + 2.0 + k * 2.0,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": "bash",
                    "content": [{"type": "text", "text": f"out-{k}:{body_pad}"}],
                    "is_error": False,
                    "provider_payload": {"duration_s": 0.25},
                },
            )
        )
        unsettled_ids.extend([ac_id, tr_id])
    return lines, unsettled_ids


def test_oversized_unsettled_tail_bounded_across_all_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A >8.5 MiB unsettled tail run stays <= 1.5 MiB on snapshot and <= 4 MiB on /history
    across SQLite companion, resident index, and cold streaming, with bounded pread."""
    from local_operator.session.row_clip import wire_size

    # 1,100 tool pairs (~2,201 paintable rows, ~7.8 KiB per tool result) -> ~8.9 MiB raw,
    # well past Electron's 8 MiB per-record SSE IPC cap if left unbounded.
    lines, expected_ids = _build_unsettled_giant_lines(
        num_tool_pairs=1100,
        payload_chars=7800,
        older_settled_turns=1,
    )
    raw_bytes = sum(len(ln) for ln in lines)
    assert raw_bytes > 8_500_000, f"fixture should exceed Electron 8 MiB cap, got {raw_bytes}"

    sid = "sess-giant-unsettled"
    sdir = _write_session_journal(tmp_path, sid, lines)

    # 1. Cold streaming fallback (before index exists): snapshot & history wire budgets.
    stream_snap = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert stream_snap.condensed_state == "streaming"
    assert stream_snap.has_more is True
    assert stream_snap.entries
    assert stream_snap.entries[-1]["id"] == expected_ids[-1]
    assert stream_snap.next_before_id == stream_snap.entries[0]["id"]
    stream_snap_wire = wire_size(_wire_history_page_dict(stream_snap, journal_order=True))
    assert stream_snap_wire <= condensed_reader.CONDENSED_SNAPSHOT_MAX_WIRE_BYTES

    # 2. Build v9 index + SQLite companion; clear resident index to test SQLite path.
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    pread_row_counts: list[int] = []
    orig_pread = condensed_reader._pread_entries_by_seq

    def _counting_pread(*args: Any, **kwargs: Any) -> dict[int, TranscriptEntry]:
        ranges = args[1] if len(args) > 1 else kwargs["ranges_by_seq"]
        pread_row_counts.append(len(ranges))
        return orig_pread(*args, **kwargs)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _counting_pread)

    # Request an extra order_id from the dropped older turn to verify requested order_ids survive
    # while unrequested dropped rows are pruned from journal_ordinals.
    sql_snap = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        order_ids=["u-0", "nonexistent-id"],
        snapshot_budget=True,
    )
    assert sql_snap.condensed_state == "indexed"
    assert sql_snap.has_more is True
    assert sql_snap.entries
    assert sql_snap.entries[-1]["id"] == expected_ids[-1]
    assert sql_snap.next_before_id == sql_snap.entries[0]["id"]
    assert sql_snap.next_before_id != "u-0"
    assert sql_snap.next_before_id != "u-giant"
    sql_snap_wire = wire_size(_wire_history_page_dict(sql_snap, journal_order=True))
    assert sql_snap_wire <= condensed_reader.CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
    # Bounded pread: stopped well before reading all 2,200+ rows of the unsettled run!
    assert sum(pread_row_counts) < 800, f"pread was unbounded: {sum(pread_row_counts)} rows"

    # Journal ordinals must hold ONLY surviving items + explicitly requested order_ids.
    assert sql_snap.journal_ordinals is not None
    surviving_ids = {row["id"] for row in sql_snap.entries} | {
        seg["span_start_id"] for seg in sql_snap.collapsed_segments
    }
    assert set(sql_snap.journal_ordinals) == surviving_ids | {"u-0"}
    assert "u-giant" not in sql_snap.journal_ordinals
    assert "gtr-0" not in sql_snap.journal_ordinals
    assert sql_snap.journal_missing_ids == ["nonexistent-id"]

    # Explicit /history budget (4 MiB) admits more rows than 1.5 MiB snapshot
    # while staying <= 4 MiB.
    sql_hist = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=False,
    )
    assert sql_hist.condensed_state == "indexed"
    assert sql_hist.has_more is True
    assert len(sql_hist.entries) > len(sql_snap.entries)
    sql_hist_wire = wire_size(_wire_history_page_dict(sql_hist, journal_order=True))
    assert sql_hist_wire <= condensed_reader.CONDENSED_HISTORY_MAX_WIRE_BYTES

    # 3. Resident in-memory TranscriptIndex path (SQLite companion bypassed).
    idx = ti.refresh_index(tmp_path, sid)
    assert idx is not None
    ti._remember(ti._key(tmp_path, sid), idx, None)
    assert ti.resident(tmp_path, sid) is idx
    monkeypatch.setattr(
        index_read_model,
        "condensed_window",
        lambda *_a, **_kw: index_read_model.Result("missing"),
    )
    res_snap = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert res_snap.condensed_state == "indexed"
    assert res_snap.has_more is True
    assert [e["id"] for e in res_snap.entries] == [e["id"] for e in sql_snap.entries]
    assert res_snap.next_before_id == sql_snap.next_before_id
    assert (
        wire_size(_wire_history_page_dict(res_snap, journal_order=True))
        <= condensed_reader.CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
    )


def test_backward_pagination_inside_unsettled_run_sqlite_resident_and_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """before_id pagination inside an oversized unsettled run is strictly < cursor_seq,
    emits zero duplicates / zero gaps across settled+unsettled runs, and terminates cleanly."""
    from local_operator.session.row_clip import wire_size

    lines, unsettled_ids = _build_unsettled_giant_lines(
        num_tool_pairs=60,
        payload_chars=900,
        older_settled_turns=2,
    )
    sid = "sess-paginate-unsettled"
    sdir = _write_session_journal(tmp_path, sid, lines)
    budget = 28_000  # forces ~5-6 pages across the unsettled run + older settled turns

    def _walk_all_pages(mode: str) -> tuple[list[str], set[str], int]:
        collected_entry_ids: list[str] = []
        collected_seg_run_keys: set[str] = set()
        before_id: str | None = None
        seen_cursors: set[str] = set()
        pages = 0
        seq_by_id: dict[str, int] = {}

        while True:
            pages += 1
            assert pages <= 40, f"{mode}: pagination failed to terminate (loop?)"
            res = condensed_reader.read_condensed_page(
                sdir,
                before_id=before_id,
                limit_turns=12,
                live=True,
                session_id=sid,
                journal_order=(mode != "streaming"),
                max_wire_bytes=budget,
            )
            if mode == "streaming":
                assert res.condensed_state == "streaming"
            else:
                assert res.condensed_state == "indexed"

            item_count = len(res.entries) + len(res.collapsed_segments)
            if item_count > 1:
                assert (
                    wire_size(_wire_history_page_dict(res, journal_order=(mode != "streaming")))
                    <= budget
                )

            if mode != "streaming":
                for row in res.entries:
                    seq_by_id[row["id"]] = row["journal_seq"]
                for seg in res.collapsed_segments:
                    seq_by_id[seg["span_start_id"]] = seg["first_seq"]
                if before_id is not None:
                    cur_seq = seq_by_id[before_id]
                    for row in res.entries:
                        assert (
                            row["journal_seq"] < cur_seq
                        ), f"{mode}: emitted row >= cursor_seq ({row['journal_seq']} >= {cur_seq})"
                    for seg in res.collapsed_segments:
                        assert seg["last_seq"] < cur_seq

            page_ids = [row["id"] for row in res.entries]
            # Newest pages come first; prepend to reconstruct chronological order.
            collected_entry_ids = page_ids + collected_entry_ids
            for seg in res.collapsed_segments:
                collected_seg_run_keys.add(seg["run_key"])

            if not res.has_more:
                break
            assert res.next_before_id is not None
            assert res.next_before_id not in seen_cursors, f"{mode}: repeated cursor"
            seen_cursors.add(res.next_before_id)
            before_id = res.next_before_id

        return collected_entry_ids, collected_seg_run_keys, pages

    # 1. Cold streaming path (no index yet).
    stream_ids, stream_segs, stream_pages = _walk_all_pages("streaming")
    assert stream_pages >= 3
    assert len(stream_ids) == len(set(stream_ids)), "streaming had duplicate entry IDs"
    assert "u-0" in stream_ids and "ans-0" in stream_ids
    assert "u-1" in stream_ids and "ans-1" in stream_ids
    assert "u-giant" in stream_ids and unsettled_ids[-1] in stream_ids
    assert {"ans-0", "ans-1"}.issubset(stream_segs)

    # 2. SQLite companion path (resident cleared).
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    sql_ids, sql_segs, sql_pages = _walk_all_pages("sqlite")
    assert sql_pages >= 4
    assert len(sql_ids) == len(set(sql_ids)), "sqlite had duplicate entry IDs"
    # Every single paintable row of the unsettled run was recovered in exact order!
    unsettled_recovered = [
        eid for eid in sql_ids if eid == "u-giant" or eid.startswith(("gac-", "gtr-"))
    ]
    assert unsettled_recovered == unsettled_ids
    assert "u-0" in sql_ids and "ans-0" in sql_ids
    assert "u-1" in sql_ids and "ans-1" in sql_ids
    assert sql_segs == {"ans-0", "ans-1"}

    # 3. Resident in-memory TranscriptIndex path.
    idx = ti.refresh_index(tmp_path, sid)
    assert idx is not None
    ti._remember(ti._key(tmp_path, sid), idx, None)
    assert ti.resident(tmp_path, sid) is idx
    monkeypatch.setattr(
        index_read_model,
        "condensed_window",
        lambda *_a, **_kw: index_read_model.Result("missing"),
    )
    res_ids, res_segs, res_pages = _walk_all_pages("resident")
    assert res_pages == sql_pages
    assert res_ids == sql_ids
    assert res_segs == sql_segs


_REPLAY_PEER_ID = "peer-replay"


def _peer_card_payload(body: str = "Check staging") -> dict[str, Any]:
    return {
        "kind": "custom",
        "custom_type": "peer_message",
        "details": {
            "body": body,
            "text": body,
            "sender": {"conversation_name": "Scout", "pid": "4210"},
        },
    }


def _replay_hole_lines(
    variant: str,
    *,
    num_tool_pairs: int = 60,
    rows_after: int = 30,
) -> tuple[list[bytes], int, list[str]]:
    """Unfinished turn with a peer card (and a ``variant`` re-append) ``rows_after`` before EOF.

    Returns ``(lines, first_copy_seq, unsettled_ids_in_journal_order)``; the
    unsettled ids list each durable id ONCE (the canonical row) for ``adj``.
    """
    base, unsettled = _build_unsettled_giant_lines(
        num_tool_pairs=num_tool_pairs, payload_chars=200, older_settled_turns=2
    )
    pos = len(base) - rows_after
    prev_ts = float(json.loads(base[pos - 1])["ts"])
    ts = prev_ts + 0.25
    first = _entry_line(_REPLAY_PEER_ID, ts, "message", _peer_card_payload())
    twin = _entry_line(_REPLAY_PEER_ID, ts + 0.5, "message", _peer_card_payload())
    inserted: list[bytes]
    if variant == "adj":
        inserted = [first, twin]
    elif variant == "adj_ts_len":
        # Only ``ts`` differs but with a different float precision, so the two
        # serialized lines differ in BYTE LENGTH; equality is on parsed objects.
        inserted = [
            _entry_line(_REPLAY_PEER_ID, ts + 0.123456, "message", _peer_card_payload()),
            twin,
        ]
        assert len(inserted[0]) != len(inserted[1])
    elif variant == "same_len_distinct":
        # Equal byte lengths, different content: length is never a witness.
        inserted = [
            first,
            _entry_line(_REPLAY_PEER_ID, ts + 0.5, "message", _peer_card_payload("Check stagINg")),
        ]
        assert len(inserted[0]) == len(inserted[1])
    elif variant == "control":
        inserted = [
            first,
            _entry_line(f"{_REPLAY_PEER_ID}-r", ts + 0.5, "message", _peer_card_payload()),
        ]
    elif variant == "distinct":
        inserted = [
            first,
            _entry_line(_REPLAY_PEER_ID, ts + 0.5, "message", _peer_card_payload("Changed")),
        ]
    elif variant == "int_vs_float":
        # Strict type-safe equality: ``1`` vs ``1.0`` in a non-ts field never merges.
        p1, p2 = _peer_card_payload(), _peer_card_payload()
        p1["details"]["seq"] = 1
        p2["details"]["seq"] = 1.0
        inserted = [
            _entry_line(_REPLAY_PEER_ID, ts, "message", p1),
            _entry_line(_REPLAY_PEER_ID, ts + 0.5, "message", p2),
        ]
    elif variant == "triple":
        inserted = [
            first,
            twin,
            _entry_line(_REPLAY_PEER_ID, ts + 1.0, "message", _peer_card_payload()),
        ]
    elif variant == "nonadjacent":
        filler = _entry_line(
            "mid-filler",
            ts + 0.3,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": "Thinking"}]},
        )
        inserted = [first, filler, twin]
    elif variant == "custom_type_row":
        # Same card shape but a top-level ``type:"custom"`` row: not a message.
        inserted = [
            _entry_line(_REPLAY_PEER_ID, ts, "custom", _peer_card_payload()),
            _entry_line(_REPLAY_PEER_ID, ts + 0.5, "custom", _peer_card_payload()),
        ]
    elif variant == "hub_message":
        p = _peer_card_payload()
        p["custom_type"] = "hub_message"
        inserted = [
            _entry_line(_REPLAY_PEER_ID, ts, "message", p),
            _entry_line(_REPLAY_PEER_ID, ts + 0.5, "message", p),
        ]
    elif variant == "tool_row":
        # A ts-only replay of a real tool result row (type message, role tool).
        tool = json.loads(base[pos - 1])
        assert tool["payload"].get("role") == "tool"
        inserted = [
            _entry_line(tool["id"], float(tool["ts"]) + 0.5, "message", tool["payload"]),
        ]
        lines = base[:pos] + inserted + base[pos:]
        return lines, pos - 1, unsettled
    elif variant.startswith(("ct_", "ts_")):
        # Malformed shapes written as raw JSON (``TranscriptEntry`` would
        # normalise them): an unhashable ``custom_type`` must fail closed, never
        # raise, and an absent/non-numeric ``ts`` is outside "only ts differs".
        hole_obj, twin_obj = json.loads(first), json.loads(twin)
        if variant in ("ct_list_both", "ct_dict_both", "ct_list_hole_only"):
            bad_ct: Any = ["peer_message"] if "list" in variant else {"t": "peer_message"}
            hole_obj["payload"]["custom_type"] = bad_ct
            if variant != "ct_list_hole_only":
                twin_obj["payload"]["custom_type"] = bad_ct
        elif variant in ("ts_absent_hole", "ts_absent_both"):
            del hole_obj["ts"]
            if variant == "ts_absent_both":
                del twin_obj["ts"]
        else:
            bad_ts: dict[str, Any] = {
                "ts_null_hole": None,
                "ts_str_hole": "1765.5",
                "ts_bool_hole": True,
                "ts_nested_hole": {"t": 1.0},
            }
            hole_obj["ts"] = bad_ts[variant]
        inserted = [_raw_json_line(hole_obj), _raw_json_line(twin_obj)]
    else:  # pragma: no cover - test helper misuse
        raise AssertionError(variant)
    lines = base[:pos] + inserted + base[pos:]
    # ``unsettled`` follows journal order; splice the (canonical) peer card in.
    anchor_idx = unsettled.index(json.loads(base[pos - 1])["id"]) + 1
    expected = list(unsettled)
    if variant in ("adj", "adj_ts_len", "control"):
        extra = [_REPLAY_PEER_ID] + ([f"{_REPLAY_PEER_ID}-r"] if variant == "control" else [])
        expected[anchor_idx:anchor_idx] = extra
    return lines, pos, expected


def _raw_json_line(obj: dict[str, Any]) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


def _node_seqs(root: Path, sid: str) -> dict[int, str]:
    hdr = index_read_model.header(root, sid)
    assert hdr.state == "ready" and hdr.value is not None
    with closing(sqlite3.connect(hdr.value.path)) as conn:
        return {int(s): str(i) for s, i in conn.execute("SELECT seq, id FROM nodes")}


def _build_replay_companion(root: Path, sid: str, lines: list[bytes], *, build: str, hole: int):
    """Publish a companion by a FULL scan, or a prefix build + appended SUFFIX refresh."""
    if build == "full":
        sdir = _write_session_journal(root, sid, lines)
        _build_index_and_companion(root, sid)
    else:
        # Index rows ..hole first, then append the twin and the rest and refresh
        # (``_try_incremental_build`` DELETEs the earlier occurrence).
        sdir = _write_session_journal(root, sid, lines[: hole + 1])
        _build_index_and_companion(root, sid)
        with (sdir / TRANSCRIPT_FILENAME).open("ab") as fh:
            fh.write(b"".join(lines[hole + 1 :]))
        _build_index_and_companion(root, sid)
    ti._reset_for_tests()
    return sdir


def _no_streaming(*_a: Any, **_kw: Any) -> Any:
    raise AssertionError("indexed page must not fall back to cold streaming")


@pytest.mark.parametrize("variant", ["adj", "adj_ts_len"])
@pytest.mark.parametrize("build", ["full", "suffix"])
def test_adjacent_ts_only_replay_hole_stays_on_indexed_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, build: str, variant: str
) -> None:
    """A peer card persisted twice back-to-back (only ``ts`` differs) leaves a ``nodes``
    hole; the raw unsettled loader witnesses it and serves ONE canonical row at h+1."""
    from local_operator.session.row_clip import wire_size

    lines, hole, expected_ids = _replay_hole_lines(variant)
    sid = f"sess-replay-{build}-{variant}"
    sdir = _build_replay_companion(tmp_path, sid, lines, build=build, hole=hole)
    nodes = _node_seqs(tmp_path, sid)
    assert hole not in nodes and nodes[hole + 1] == _REPLAY_PEER_ID
    assert sorted(set(range(len(lines))) - set(nodes)) == [hole]

    witnessed: list[tuple[int, bool]] = []
    orig_witness = condensed_reader._witness_adjacent_replay_hole

    def _spy(journal: Path, s: int, **kw: Any) -> bool:
        out = orig_witness(journal, s, **kw)
        witnessed.append((s, out))
        return out

    monkeypatch.setattr(condensed_reader, "_witness_adjacent_replay_hole", _spy)
    monkeypatch.setattr(condensed_reader, "read_condensed_tail_streaming", _no_streaming)

    # Typed (journal_order, order_ids) pairs rather than a ``**kwargs`` dict, so
    # pyright checks each argument against ``read_condensed_page``'s signature.
    order_modes: tuple[tuple[bool, list[str] | None], ...] = (
        (False, None),
        (True, None),
        (True, [_REPLAY_PEER_ID]),
    )
    for hide in (False, True):
        for journal_order, order_ids in order_modes:
            tail = condensed_reader.read_condensed_page(
                sdir,
                limit_turns=12,
                live=True,
                session_id=sid,
                hide_cross_session=hide,
                journal_order=journal_order,
                order_ids=order_ids,
            )
            assert tail.condensed_state == "indexed"
            assert tail.needs_index_refresh is False
            ids = [e["id"] for e in tail.entries]
            if hide:
                # ``peer_message`` is the cross-session hidden set: absent, not duplicated.
                assert _REPLAY_PEER_ID not in ids
            else:
                assert ids.count(_REPLAY_PEER_ID) == 1
                row = tail.entries[ids.index(_REPLAY_PEER_ID)]
                if journal_order:
                    assert tail.journal_order_state == "ready"
                    assert row["journal_seq"] == hole + 1
                else:
                    assert "journal_seq" not in row
                assert ids[ids.index(_REPLAY_PEER_ID) - 1] == json.loads(lines[hole - 1])["id"]
            if order_ids is not None:
                assert tail.journal_ordinals is not None
                assert tail.journal_ordinals[_REPLAY_PEER_ID] == hole + 1
            assert len(ids) == len(set(ids))
    assert witnessed and all(s == hole and ok for s, ok in witnessed)

    # Cursor ON the surviving canonical row: strictly older rows, never X again.
    below = condensed_reader.read_condensed_page(
        sdir, before_id=_REPLAY_PEER_ID, limit_turns=12, session_id=sid, journal_order=True
    )
    assert below.condensed_state == "indexed"
    assert _REPLAY_PEER_ID not in [e["id"] for e in below.entries]
    assert all(e["journal_seq"] < hole for e in below.entries)

    # Truncation landing AT the hole: a tiny budget from the row after X yields
    # just X, then the walk continues below it without re-emitting X.
    after_id = json.loads(lines[hole + 2])["id"]
    tiny = condensed_reader.read_condensed_page(
        sdir,
        before_id=after_id,
        limit_turns=12,
        session_id=sid,
        journal_order=True,
        max_wire_bytes=1,
    )
    assert [e["id"] for e in tiny.entries] == [_REPLAY_PEER_ID]
    assert tiny.next_before_id == _REPLAY_PEER_ID and tiny.has_more is True

    # Full cursor walks from the tail (two budgets, both hide modes, SQLite and
    # resident): terminate, never repeat a cursor, no duplicates, no misses.
    def _walk(budget: int, hide: bool) -> list[str]:
        collected: list[str] = []
        before: str | None = None
        seen: set[str] = set()
        for _ in range(400):
            res = condensed_reader.read_condensed_page(
                sdir,
                before_id=before,
                limit_turns=12,
                live=True,
                session_id=sid,
                journal_order=True,
                max_wire_bytes=budget,
                hide_cross_session=hide,
            )
            assert res.condensed_state == "indexed" and res.needs_index_refresh is False
            if len(res.entries) + len(res.collapsed_segments) > 1:
                assert wire_size(_wire_history_page_dict(res, journal_order=True)) <= budget
            collected = [e["id"] for e in res.entries] + collected
            if not res.has_more:
                return collected
            assert res.next_before_id is not None and res.next_before_id not in seen
            seen.add(res.next_before_id)
            before = res.next_before_id
        raise AssertionError("pagination did not terminate")

    def _check_walks() -> list[list[str]]:
        walks = []
        for budget in (6_000, 40_000):
            for hide in (False, True):
                got = _walk(budget, hide)
                assert len(got) == len(set(got)), "duplicate ids across pages"
                unsettled = [
                    e for e in got if e == "u-giant" or e.startswith(("gac-", "gtr-", "peer"))
                ]
                want = [e for e in expected_ids if not (hide and e == _REPLAY_PEER_ID)]
                assert unsettled == want
                walks.append(got)
        return walks

    sql_walks = _check_walks()
    # Resident in-memory index path (SQLite window bypassed), same output.
    idx = ti.refresh_index(tmp_path, sid)
    assert idx is not None and idx.journal_rows[_REPLAY_PEER_ID] == hole + 1
    ti._remember(ti._key(tmp_path, sid), idx, None)
    monkeypatch.setattr(
        index_read_model, "condensed_window", lambda *_a, **_kw: index_read_model.Result("missing")
    )
    assert _check_walks() == sql_walks


def test_adjacent_replay_hole_on_raw_batch_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hole is the TOP seq of the second 256-row batch; its canonical twin sits at the
    bottom of the first (newer) batch and is not re-emitted or skipped."""
    batch = condensed_reader._RAW_RUN_BATCH_ROWS
    # Canonical X = last_seq - (batch - 1): first batch is [last-255, last].
    lines, hole, expected_ids = _replay_hole_lines("adj", num_tool_pairs=300, rows_after=batch - 1)
    last_seq = len(lines) - 1
    assert hole + 1 == last_seq - (batch - 1)
    sid = "sess-replay-boundary"
    sdir = _build_replay_companion(tmp_path, sid, lines, build="full", hole=hole)
    pread_batches: list[tuple[int, int]] = []
    orig_pread = condensed_reader._pread_entries_by_seq

    def _pread_spy(*a: Any, **kw: Any) -> dict[int, TranscriptEntry]:
        pread_batches.append((min(a[1]), max(a[1])))
        return orig_pread(*a, **kw)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _pread_spy)
    monkeypatch.setattr(condensed_reader, "read_condensed_tail_streaming", _no_streaming)
    page = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, journal_order=True
    )
    assert page.condensed_state == "indexed" and page.needs_index_refresh is False
    # Newest batch ends exactly at X; the next batch tops out just BELOW the hole.
    assert pread_batches[:2] == [(hole + 1, last_seq), (hole - batch + 1, hole - 1)]
    ids = [e["id"] for e in page.entries]
    assert ids.count(_REPLAY_PEER_ID) == 1
    assert page.entries[ids.index(_REPLAY_PEER_ID)]["journal_seq"] == hole + 1
    unsettled = [e for e in ids if e == "u-giant" or e.startswith(("gac-", "gtr-", "peer"))]
    assert unsettled == expected_ids[-len(unsettled) :]
    assert len(unsettled) > batch
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "variant",
    [
        "distinct",
        "same_len_distinct",
        "int_vs_float",
        "triple",
        "nonadjacent",
        "custom_type_row",
        "hub_message",
        "tool_row",
        "corrupt_line",
        "truncated_line",
        "blank_line",
        "boundary_shift",
        # Review round 1: malformed custom_type (unhashable) and ts shapes.
        "ct_list_both",
        "ct_dict_both",
        "ct_list_hole_only",
        "ts_absent_hole",
        "ts_absent_both",
        "ts_null_hole",
        "ts_str_hole",
        "ts_bool_hole",
        "ts_nested_hole",
    ],
)
def test_unwitnessed_replay_hole_still_falls_back_to_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """Every case outside the witnessed ts-only adjacent replay keeps the existing
    ``_CompanionMismatch`` -> cold streaming route."""
    base_variant = (
        "adj"
        if variant in ("corrupt_line", "truncated_line", "blank_line", "boundary_shift")
        else variant
    )
    lines, hole, _ = _replay_hole_lines(base_variant)
    sid = f"sess-replay-neg-{variant}"
    sdir = _build_replay_companion(tmp_path, sid, lines, build="full", hole=hole)
    journal = sdir / TRANSCRIPT_FILENAME
    nodes = _node_seqs(tmp_path, sid)
    assert hole not in nodes, "fixture must leave the interior hole"

    if variant in ("corrupt_line", "truncated_line", "blank_line"):
        # Same-length in-place rewrite (inode, size and mtime preserved), so the
        # companion stays current and only the witness can reject the hole.
        data = journal.read_bytes()
        start = sum(len(ln) for ln in lines[:hole])
        old = lines[hole]
        if variant == "corrupt_line":
            new = old.replace(b"Check staging", b"Check stagINg", 1)
        elif variant == "truncated_line":
            new = old[: len(old) // 2] + b" " * (len(old) - len(old) // 2 - 1) + b"\n"
        else:
            new = b" " * (len(old) - 1) + b"\n"
        assert len(new) == len(old) and new != old
        st = journal.stat()
        with journal.open("r+b") as fh:
            fh.seek(start)
            fh.write(new)
        os.utime(journal, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert journal.stat().st_ino == st.st_ino and journal.read_bytes() != data
    elif variant == "boundary_shift":
        # Companion claims h-1 ends 8 bytes early: [e0, s1) is no longer one line.
        hdr = index_read_model.header(tmp_path, sid)
        assert hdr.value is not None
        with closing(sqlite3.connect(hdr.value.path)) as conn:
            conn.execute("UPDATE nodes SET byte_end = byte_end - 8 WHERE seq = ?", (hole - 1,))
            conn.commit()

    witnessed: list[tuple[int, bool]] = []
    orig_witness = condensed_reader._witness_adjacent_replay_hole

    def _spy(journal_: Path, s: int, **kw: Any) -> bool:
        out = orig_witness(journal_, s, **kw)
        witnessed.append((s, out))
        return out

    streamed: list[bool] = []
    orig_stream = condensed_reader.read_condensed_tail_streaming

    def _stream_spy(*a: Any, **kw: Any) -> Any:
        streamed.append(True)
        return orig_stream(*a, **kw)

    monkeypatch.setattr(condensed_reader, "_witness_adjacent_replay_hole", _spy)
    monkeypatch.setattr(condensed_reader, "read_condensed_tail_streaming", _stream_spy)
    page = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, journal_order=True
    )
    assert page.condensed_state == "streaming" and streamed == [True]
    assert page.needs_index_refresh is True
    assert witnessed and witnessed[0] == (hole, False)


def test_distinct_id_neighbour_control_never_consults_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CONTROL: distinct neighbour ids leave no hole; both rows render, witness unused."""
    lines, hole, expected_ids = _replay_hole_lines("control")
    sid = "sess-replay-control"
    sdir = _build_replay_companion(tmp_path, sid, lines, build="full", hole=hole)
    assert sorted(set(range(len(lines))) - set(_node_seqs(tmp_path, sid))) == []

    def _boom(*_a: Any, **_kw: Any) -> bool:
        raise AssertionError("witness must not run without a hole")

    monkeypatch.setattr(condensed_reader, "_witness_adjacent_replay_hole", _boom)
    monkeypatch.setattr(condensed_reader, "read_condensed_tail_streaming", _no_streaming)
    page = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, journal_order=True
    )
    assert page.condensed_state == "indexed"
    ids = [e["id"] for e in page.entries]
    assert ids[ids.index(_REPLAY_PEER_ID) + 1] == f"{_REPLAY_PEER_ID}-r"
    assert page.entries[ids.index(_REPLAY_PEER_ID)]["journal_seq"] == hole


def test_around_id_bounded_in_unsettled_run_and_large_collapsed_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """around_id retains its anchor, expands outward within max_wire_bytes, and sets
    honest has_more/has_newer in both a giant unsettled run and a large pre-expanded segment."""
    from local_operator.session.row_clip import wire_size

    # Part A: Giant unsettled run (400 tool pairs = 801 paintable rows).
    lines, unsettled_ids = _build_unsettled_giant_lines(
        num_tool_pairs=400,
        payload_chars=600,
        older_settled_turns=1,
    )
    sid_a = "sess-around-unsettled"
    sdir_a = _write_session_journal(tmp_path, sid_a, lines)
    anchor_mid = "gtr-200"
    budget = 24_000

    # Streaming around_id inside unsettled run
    stream_mid = condensed_reader.read_condensed_page(
        sdir_a,
        around_id=anchor_mid,
        limit_turns=6,
        live=True,
        session_id=sid_a,
        max_wire_bytes=budget,
    )
    assert stream_mid.condensed_state == "streaming"
    assert anchor_mid in [e["id"] for e in stream_mid.entries]
    assert stream_mid.has_more is True
    assert stream_mid.has_newer is True
    assert wire_size(_wire_history_page_dict(stream_mid)) <= budget

    # Indexed SQLite companion around_id inside unsettled run + bounded pread check
    _build_index_and_companion(tmp_path, sid_a)
    ti._reset_for_tests()
    pread_counts: list[int] = []
    orig_pread = condensed_reader._pread_entries_by_seq

    def _counting_pread(*args: Any, **kwargs: Any) -> dict[int, TranscriptEntry]:
        ranges = args[1] if len(args) > 1 else kwargs["ranges_by_seq"]
        pread_counts.append(len(ranges))
        return orig_pread(*args, **kwargs)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _counting_pread)

    idx_mid = condensed_reader.read_condensed_page(
        sdir_a,
        around_id=anchor_mid,
        limit_turns=6,
        live=True,
        session_id=sid_a,
        journal_order=True,
        max_wire_bytes=budget,
    )
    assert idx_mid.condensed_state == "indexed"
    mid_ids = [e["id"] for e in idx_mid.entries]
    assert anchor_mid in mid_ids
    assert idx_mid.has_more is True
    assert idx_mid.has_newer is True
    assert idx_mid.next_before_id == mid_ids[0]
    assert wire_size(_wire_history_page_dict(idx_mid, journal_order=True)) <= budget
    # Outward batch loader stopped around the center instead of preading all 800+ rows!
    assert sum(pread_counts) <= 300, f"around_id pread too many rows: {sum(pread_counts)}"

    # Anchor at the newest end -> has_newer=False, has_more=True.
    idx_end = condensed_reader.read_condensed_page(
        sdir_a,
        around_id=unsettled_ids[-1],
        limit_turns=6,
        live=True,
        session_id=sid_a,
        max_wire_bytes=budget,
    )
    assert unsettled_ids[-1] in [e["id"] for e in idx_end.entries]
    assert idx_end.has_more is True
    assert idx_end.has_newer is False

    # Part B: Large settled collapsed segment (350 tool pairs = 700 rows inside 1 segment).
    seg_lines: list[bytes] = []
    seg_lines.extend(_build_turn_lines(0, num_tools=2, settled=True))
    t1 = 1_700_200_000.0
    seg_lines.append(
        _entry_line(
            "u-bigseg",
            t1,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Big settled turn"}]},
        )
    )
    seg_pad = "z" * 600
    for k in range(350):
        cid = f"sc-{k}"
        seg_lines.append(
            _entry_line(
                f"sac-{k}",
                t1 + 1.0 + k * 2.0,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": cid, "name": "bash", "arguments": {"cmd": f"c {k}"}}],
                },
            )
        )
        seg_lines.append(
            _entry_line(
                f"str-{k}",
                t1 + 2.0 + k * 2.0,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": "bash",
                    "content": [{"type": "text", "text": f"segout-{k}:{seg_pad}"}],
                    "is_error": False,
                    "provider_payload": {"duration_s": 0.1},
                },
            )
        )
    seg_lines.append(
        _entry_line(
            "ans-bigseg",
            t1 + 900.0,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": "Done big seg"}]},
        )
    )
    seg_lines.append(
        _entry_line(
            "att-bigseg-end",
            t1 + 901.0,
            "custom",
            {
                "custom_type": "completion_attention",
                "details": {"anchor": "ans-bigseg", "kind": "closed"},
            },
        )
    )
    seg_lines.extend(_build_turn_lines(2, num_tools=2, settled=True, base_ts=t1 + 2000.0))

    sid_b = "sess-around-bigseg"
    sdir_b = _write_session_journal(tmp_path, sid_b, seg_lines)
    _build_index_and_companion(tmp_path, sid_b)
    ti._reset_for_tests()
    pread_counts.clear()

    seg_mid = condensed_reader.read_condensed_page(
        sdir_b,
        around_id="str-175",
        limit_turns=6,
        live=False,
        session_id=sid_b,
        journal_order=True,
        max_wire_bytes=budget,
    )
    assert seg_mid.condensed_state == "indexed"
    assert "str-175" in [e["id"] for e in seg_mid.entries]
    assert seg_mid.has_more is True
    assert seg_mid.has_newer is True
    assert seg_mid.next_before_id == seg_mid.entries[0]["id"]
    assert wire_size(_wire_history_page_dict(seg_mid, journal_order=True)) <= budget
    # Verify contiguous window with zero holes across the pre-expanded segment!
    seqs = [e["journal_seq"] for e in seg_mid.entries]
    assert seqs == sorted(seqs)
    assert "u-bigseg" not in [e["id"] for e in seg_mid.entries]
    assert "ans-bigseg" not in [e["id"] for e in seg_mid.entries]
    assert sum(pread_counts) <= 300


def test_payload_sizing_tracks_copied_row_mutations() -> None:
    from local_operator.session.open_frame import StripMemo
    from local_operator.session.row_clip import clip_row, wire_size

    memo = StripMemo()
    stripped = {
        "id": 'id-"雪',
        "type": "message",
        "payload": {"role": "tool", "content": [{"type": "text", "text": "🌊\n" * 500}]},
    }
    assert condensed_reader._entry_wire_size(stripped, memo) == wire_size(stripped)
    row = dict(stripped)
    for changes in ({"journal_seq": 99}, {"journal_seq": 100}, {"invocation_start": True}):
        row.update(changes)
        assert condensed_reader._entry_wire_size(row, memo) == wire_size(row)

    clipped = clip_row(stripped, session_id=None, reason="open_frame_cap", budget=512)
    assert "truncated" in clipped
    row.update(clipped)
    assert condensed_reader._entry_wire_size(row, memo) == wire_size(row)
    assert condensed_reader._entry_wire_size(stripped, memo) == wire_size(stripped)


@pytest.mark.parametrize("indexed", [False, True])
def test_page_sizes_payload_once_and_counts_late_stamps_at_exact_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indexed: bool
) -> None:
    from local_operator.session import row_clip

    lines, _ = _build_unsettled_giant_lines(num_tool_pairs=2, payload_chars=7, fill_char="🌊")
    # One-row batches put both the forward and the retroactive invocation
    # marker in a different batch from the row they decorate.
    lines[4:4] = [
        _entry_line(
            "job",
            1_700_101_003.0,
            "message",
            {"kind": "custom", "custom_type": "job_result", "details": {"text": "done"}},
        ),
        _entry_line(
            "marker",
            1_700_101_003.5,
            "custom",
            {"custom_type": "attention_started", "details": {"opener": "job_result"}},
        ),
    ]
    sid = "sess-wire-reuse"
    sdir = _write_session_journal(tmp_path, sid, lines)
    if indexed:
        _build_index_and_companion(tmp_path, sid)
        ti._reset_for_tests()
    monkeypatch.setattr(condensed_reader, "_RAW_RUN_BATCH_ROWS", 1)
    encode = row_clip.wire_json
    encodings = 0

    def count_payload(value: Any) -> str:
        nonlocal encodings
        encoded = encode(value)
        if "out-0:" in encoded:
            encodings += 1
        return encoded

    with monkeypatch.context() as spy:
        spy.setattr(row_clip, "wire_json", count_payload)
        page = condensed_reader.read_condensed_page(sdir, live=True, journal_order=True)
    assert encodings == 1
    assert page.condensed_state == ("indexed" if indexed else "streaming")
    assert [e["id"] for e in page.entries if e.get("invocation_start")] == ["gac-0", "job"]

    # Price the actual final rows independently, including both stamps and the
    # ordinal map. One fewer byte must move the cursor by exactly one entry.
    budget = condensed_reader._condensed_page_base_wire_bytes(
        condensed_state=page.condensed_state,
        journal_order=True,
        include_ordinals=indexed,
        journal_generation=page.journal_generation,
        requested_ordinals=None,
        missing_ids=None,
        max_id_wire_len=0,
    )
    budget += sum(len(encode(row)) + 1 for row in page.entries)
    budget += sum(len(encode({k: v})) - 1 for k, v in (page.journal_ordinals or {}).items())
    for delta in (-1, 0, 1):
        result = condensed_reader.read_condensed_page(
            sdir, live=True, journal_order=True, max_wire_bytes=budget + delta
        )
        assert result.entries == (page.entries[1:] if delta < 0 else page.entries)
        assert result.has_more == (delta < 0)
        assert result.next_before_id == ("gac-0" if delta < 0 else "u-giant")


def test_wire_budget_measures_escaped_ascii_not_utf8_bytes(tmp_path: Path) -> None:
    """Non-ASCII (emoji/Cyrillic) \\uXXXX expansion is counted in SSE wire bytes, not UTF-8."""
    from local_operator.session.row_clip import wire_size

    # 30 tool pairs with 200 emojis each: each emoji is 4 UTF-8 bytes -> 12 wire bytes (3x)!
    # Total UTF-8 payload across rows ~30 KiB, while ASCII wire payload is ~90 KiB.
    lines, _ = _build_unsettled_giant_lines(
        num_tool_pairs=30,
        payload_chars=200,
        fill_char="\U0001f600",
    )
    sid = "sess-nonascii-wire"
    sdir = _write_session_journal(tmp_path, sid, lines)
    budget = 40_000  # larger than UTF-8 size (~30 KiB) but smaller than wire size (~90 KiB)!

    # Cold streaming path
    stream_res = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, max_wire_bytes=budget
    )
    assert stream_res.condensed_state == "streaming"
    assert stream_res.has_more is True
    assert wire_size(_wire_history_page_dict(stream_res)) <= budget

    # Indexed SQLite companion path
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    idx_res = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        max_wire_bytes=budget,
    )
    assert idx_res.condensed_state == "indexed"
    assert idx_res.has_more is True
    assert wire_size(_wire_history_page_dict(idx_res, journal_order=True)) <= budget
    assert [e["id"] for e in idx_res.entries] == [e["id"] for e in stream_res.entries]


def test_single_oversized_newest_entry_always_admitted(tmp_path: Path) -> None:
    """Even when the newest entry is clipped to 1.5 MiB (exceeding max_wire_bytes with envelope),
    it is always admitted so a condensed page is never empty when paintable rows exist."""
    t = 1_700_300_000.0
    lines = [
        _entry_line(
            "u-huge",
            t,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Read big blob"}]},
        ),
        _entry_line(
            "ac-huge",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-huge", "name": "bash", "arguments": {"cmd": "cat"}}],
            },
        ),
        _entry_line(
            "tr-huge",
            t + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-huge",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "A" * 2_500_000}],
                "is_error": False,
            },
        ),
    ]
    sid = "sess-single-huge"
    sdir = _write_session_journal(tmp_path, sid, lines)

    for indexed in (False, True):
        if indexed:
            _build_index_and_companion(tmp_path, sid)
            ti._reset_for_tests()
        page1 = condensed_reader.read_condensed_page(
            sdir,
            limit_turns=12,
            live=True,
            session_id=sid,
            journal_order=indexed,
            snapshot_budget=True,
        )
        assert [e["id"] for e in page1.entries] == ["tr-huge"]
        assert page1.entries[0]["truncated"]["reason"] == "open_frame_cap"
        assert page1.has_more is True
        assert page1.next_before_id == "tr-huge"

        # Next backward page recovers the older rows cleanly.
        page2 = condensed_reader.read_condensed_page(
            sdir,
            before_id=page1.next_before_id,
            limit_turns=12,
            live=True,
            session_id=sid,
            journal_order=indexed,
            snapshot_budget=False,
        )
        assert "u-huge" in [e["id"] for e in page2.entries]
        assert "tr-huge" not in [e["id"] for e in page2.entries]
        assert page2.has_more is False


def test_inline_ui_surviving_only_and_trims_when_pushing_over_budget(tmp_path: Path) -> None:
    """inline_ui is attached strictly for surviving entries and trims older items if it
    pushes a multi-item condensed page past max_wire_bytes."""
    from local_operator.session.row_clip import wire_size

    t = 1_700_400_000.0
    widget_old = (
        "Old chart.\n\n```lop-ui\n"
        '{"type":"bar","title":"OldMetric","data":[["A",1],["B",2]]}\n'
        "```\nDone."
    )
    # Build a larger valid widget (32 rows = inline_ui_text._MAX_ROWS) on the newest row
    # so the sidecar alone pushes a multi-item page past tight_budget.
    big_rows = ",".join(f'["Metric-Label-{i:02d}-{"Z" * 40}",{i}]' for i in range(32))
    widget_new = (
        "New chart.\n\n```lop-ui\n"
        f'{{"type":"bar","title":"NewMetric","data":[{big_rows}]}}\n'
        "```\nEnd."
    )

    def _marked_line(eid: str, ts: float, text: str, raw_src: str) -> bytes:
        entry = TranscriptEntry(
            id=eid,
            ts=ts,
            type="message",
            payload={"role": "assistant", "content": [{"type": "text", "text": text}]},
            inline_ui_source_version=1,
            inline_ui_source_blocks=((0, raw_src),),
        )
        return entry.to_json().encode("utf-8") + b"\n"

    lines = [
        _entry_line(
            "u-ui",
            t,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Show charts " + "q" * 1500}]},
        ),
        _marked_line("a-old", t + 1.0, "Old chart.\n\n\nDone." + "p" * 1500, widget_old),
        _entry_line(
            "a-mid",
            t + 2.0,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": "Middle " + "m" * 1500}]},
        ),
        _marked_line("a-new", t + 3.0, "New chart.\n\n\nEnd.", widget_new),
    ]
    sid = "sess-inline-ui-budget"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    # Measure total with inline_ui vs without: pick a tight budget that fits 2 entries + envelope
    # (~4.5 KiB) WITHOUT the ~3.5 KiB inline_ui sidecar, forcing inline_ui trimming of older items.
    unbounded = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, inline_ui=True, max_wire_bytes=200_000
    )
    assert unbounded.inline_ui is not None
    assert set(unbounded.inline_ui["messages"]) == {"a-old", "a-new"}

    full_wire = wire_size(_wire_history_page_dict(unbounded))
    # Budget smaller than full page, large enough for [a-mid, a-new] + a-new's sidecar (or [a-new]).
    tight_budget = full_wire - 2000
    trimmed = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        inline_ui=True,
        max_wire_bytes=tight_budget,
    )
    assert trimmed.has_more is True
    assert "a-new" in [e["id"] for e in trimmed.entries]
    assert "a-old" not in [e["id"] for e in trimmed.entries]
    assert trimmed.inline_ui is not None
    # Dropped a-old must NEVER linger in inline_ui sidecar!
    assert set(trimmed.inline_ui["messages"]).issubset({e["id"] for e in trimmed.entries})
    assert "a-old" not in trimmed.inline_ui["messages"]
    assert "a-new" in trimmed.inline_ui["messages"]
    if len(trimmed.entries) > 1:
        assert wire_size(_wire_history_page_dict(trimmed, journal_order=True)) <= tight_budget


def test_append_prefix_fast_path_unsettled_tail_vs_new_user_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Append-prefix hybrid extends an unsettled live tail without preading historical rows,
    and a starts_run user row after a huge tail run falls back to bounded streaming
    instead of re-projecting the whole run inline."""
    from local_operator.session.row_clip import wire_size

    lines, _ = _build_unsettled_giant_lines(num_tool_pairs=600, payload_chars=2500)
    sid = "sess-append-fastpath"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    journal = sdir / TRANSCRIPT_FILENAME
    t_app = 1_700_900_000.0
    # 1. Append non-user tool rows to the unsettled tail on the same inode.
    appended_tools = [
        _entry_line(
            "gac-app-0",
            t_app,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Appended step"}],
                "tool_calls": [{"id": "c-app-0", "name": "bash", "arguments": {"cmd": "ls"}}],
            },
        ),
        _entry_line(
            "gtr-app-0",
            t_app + 1.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-app-0",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "appended tool result"}],
                "is_error": False,
            },
        ),
    ]
    with journal.open("ab") as fh:
        fh.write(b"".join(appended_tools))

    pread_counts: list[int] = []
    orig_pread = condensed_reader._pread_entries_by_seq

    def _counting_pread(*args: Any, **kwargs: Any) -> dict[int, TranscriptEntry]:
        ranges = args[1] if len(args) > 1 else kwargs["ranges_by_seq"]
        pread_counts.append(len(ranges))
        return orig_pread(*args, **kwargs)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _counting_pread)

    fast_page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        max_wire_bytes=200_000,
    )
    assert fast_page.condensed_state == "indexed"
    assert fast_page.needs_index_refresh is True
    assert fast_page.has_more is True
    assert fast_page.entries[-2]["id"] == "gac-app-0"
    assert fast_page.entries[-1]["id"] == "gtr-app-0"
    assert fast_page.next_before_id == fast_page.entries[0]["id"]
    assert wire_size(_wire_history_page_dict(fast_page, journal_order=True)) <= 200_000
    # Fast-path MUST NOT re-read all 1,200+ historical rows of the unsettled run!
    assert sum(pread_counts) <= 300, f"append-prefix fast-path pread {sum(pread_counts)} rows"

    # 2. Now append a closing answer + new user turn -> the giant last run exceeds
    # the inline re-projection row bound, so the read takes the bounded streaming
    # fallback; the old run still settles into collapsed_segments while the new
    # turn stays raw, without re-reading the giant run inline!
    pread_counts.clear()
    appended_new_turn = [
        _entry_line(
            "ans-giant",
            t_app + 10.0,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": "Finished giant run"}]},
        ),
        _entry_line(
            "u-next",
            t_app + 20.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Start fresh turn"}]},
        ),
        _entry_line(
            "ac-next",
            t_app + 21.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Working on fresh turn"}],
                "tool_calls": [{"id": "c-next", "name": "bash", "arguments": {"cmd": "pwd"}}],
            },
        ),
    ]
    with journal.open("ab") as fh:
        fh.write(b"".join(appended_new_turn))

    split_page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert split_page.condensed_state == "streaming"
    assert split_page.needs_index_refresh is True
    assert sum(pread_counts) == 0, "bounded bailout must not pread the giant last run"
    split_ids = [e["id"] for e in split_page.entries]
    assert "ans-giant" in split_ids
    assert "u-next" in split_ids
    assert "ac-next" in split_ids
    # Old giant run settled & collapsed (not dumped raw!), keeping total wire bytes tiny!
    assert any(seg["run_key"] == "ans-giant" for seg in split_page.collapsed_segments)
    assert "gtr-0" not in split_ids
    assert (
        wire_size(_wire_history_page_dict(split_page, journal_order=True))
        <= condensed_reader.CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
    )


def test_append_prefix_large_last_run_bails_to_bounded_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A last companion run above the row bound is not re-projected inline on append.

    Re-projecting the last run decodes and re-condenses every row of it (seconds
    on the multi-thousand-row runs active journals carry). Above
    ``_APPEND_REPROJECT_MAX_ROWS`` the read bails to the bounded cold streaming
    fallback (zero indexed preads of that run), still requests a refresh, and
    serves the same page content the old inline re-projection returned.
    """
    lines = _build_turn_lines(0, num_tools=100)  # 304-row settled run (> bound)
    sid = "sess-append-bound-large"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    journal = sdir / TRANSCRIPT_FILENAME
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "u-next",
                1_700_999_000.0,
                "message",
                {"role": "user", "content": [{"type": "text", "text": "next"}]},
            )
        )

    pread_counts: list[int] = []
    orig_pread = condensed_reader._pread_entries_by_seq

    def _counting_pread(*args: Any, **kwargs: Any) -> dict[int, TranscriptEntry]:
        ranges = args[1] if len(args) > 1 else kwargs["ranges_by_seq"]
        pread_counts.append(len(ranges))
        return orig_pread(*args, **kwargs)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _counting_pread)

    page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert page.condensed_state == "streaming"
    assert page.needs_index_refresh is True
    assert page.source_is_plain is True
    assert pread_counts == [], "bounded bailout must not pread the last companion run"
    ids = [e["id"] for e in page.entries]
    assert ids[-1] == "u-next"
    assert len(ids) == len(set(ids))
    assert page.has_more is False
    assert page.next_before_id == ids[0]
    assert any(seg.get("run_key") == "ans-0" for seg in page.collapsed_segments)

    # The old inline re-projection (bound raised) serves the same page content.
    def _semantic(result: condensed_reader.CondensedPageResult) -> tuple[Any, ...]:
        return (
            [e["id"] for e in result.entries],
            [
                (
                    seg.get("run_key"),
                    seg.get("first_id"),
                    seg.get("span_start_id"),
                    seg.get("span_end_id"),
                    seg.get("action_count"),
                )
                for seg in result.collapsed_segments
            ],
            result.has_more,
            result.next_before_id,
        )

    pread_counts.clear()
    monkeypatch.setattr(condensed_reader, "_APPEND_REPROJECT_MAX_ROWS", 10**9)
    old = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert old.condensed_state == "indexed"
    assert sum(pread_counts) >= 304
    assert _semantic(page) == _semantic(old)


def test_append_prefix_small_run_keeps_inline_reprojection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A last run below the row bound still re-projects inline and matches a fresh companion."""
    lines: list[bytes] = []
    for i in range(3):
        lines.extend(_build_turn_lines(i, num_tools=2))
    sid = "sess-append-small-reproject"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    with (sdir / TRANSCRIPT_FILENAME).open("ab") as fh:
        fh.write(b"".join(_build_turn_lines(3, num_tools=3)))

    plain = condensed_reader._plain_journal_sig(sdir)
    assert plain is not None
    selection = index_read_model.condensed_window(
        tmp_path,
        sid,
        before_id=None,
        around_id=None,
        limit_turns=12,
        display_mode="by-turn",
        source=plain[1],
        prefix_ok=True,
        defer_older_runs=False,
    ).value
    assert selection is not None and selection.is_prefix
    last_run = selection.runs[-1]
    last_span = last_run.last_seq - last_run.first_seq + 1
    assert 1 < last_span < condensed_reader._APPEND_REPROJECT_MAX_ROWS

    pread_counts: list[int] = []
    orig_pread = condensed_reader._pread_entries_by_seq

    def _counting_pread(*args: Any, **kwargs: Any) -> dict[int, TranscriptEntry]:
        ranges = args[1] if len(args) > 1 else kwargs["ranges_by_seq"]
        pread_counts.append(len(ranges))
        return orig_pread(*args, **kwargs)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _counting_pread)

    page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert page.condensed_state == "indexed"
    assert page.needs_index_refresh is True
    assert pread_counts and pread_counts[0] == last_span
    ids = [e["id"] for e in page.entries]
    assert "u-3" in ids and "ans-3" in ids
    seg_t3 = [seg for seg in page.collapsed_segments if seg.get("run_key") == "ans-3"]
    assert len(seg_t3) == 1 and seg_t3[0]["action_count"] == 3

    # The inline re-projection is identical in content to a fresh full companion.
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    exact = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert exact.condensed_state == "indexed"
    assert exact.needs_index_refresh is False
    assert page.entries == exact.entries
    assert page.collapsed_segments == exact.collapsed_segments
    assert page.has_more == exact.has_more
    assert page.next_before_id == exact.next_before_id


def test_append_prefix_reprojection_bound_is_inclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A last run spanning exactly the bound still re-projects; one row more bails out."""
    lines = _build_turn_lines(0, num_tools=20)
    sid = "sess-append-bound-edge"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    journal = sdir / TRANSCRIPT_FILENAME
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "u-next",
                1_700_999_000.0,
                "message",
                {"role": "user", "content": [{"type": "text", "text": "next"}]},
            )
        )
    plain = condensed_reader._plain_journal_sig(sdir)
    assert plain is not None
    selection = index_read_model.condensed_window(
        tmp_path,
        sid,
        before_id=None,
        around_id=None,
        limit_turns=12,
        display_mode="by-turn",
        source=plain[1],
        prefix_ok=True,
        defer_older_runs=False,
    ).value
    assert selection is not None and selection.is_prefix
    last_run = selection.runs[-1]
    last_span = last_run.last_seq - last_run.first_seq + 1
    assert last_span > 1

    pread_counts: list[int] = []
    orig_pread = condensed_reader._pread_entries_by_seq

    def _counting_pread(*args: Any, **kwargs: Any) -> dict[int, TranscriptEntry]:
        ranges = args[1] if len(args) > 1 else kwargs["ranges_by_seq"]
        pread_counts.append(len(ranges))
        return orig_pread(*args, **kwargs)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _counting_pread)

    monkeypatch.setattr(condensed_reader, "_APPEND_REPROJECT_MAX_ROWS", last_span)
    at_bound = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert at_bound.condensed_state == "indexed"
    assert pread_counts and pread_counts[0] == last_span

    pread_counts.clear()
    monkeypatch.setattr(condensed_reader, "_APPEND_REPROJECT_MAX_ROWS", last_span - 1)
    over_bound = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert over_bound.condensed_state == "streaming"
    assert pread_counts == []
    assert [e["id"] for e in over_bound.entries] == [e["id"] for e in at_bound.entries]
    assert over_bound.has_more == at_bound.has_more
    assert over_bound.next_before_id == at_bound.next_before_id
    assert over_bound.needs_index_refresh is True


def test_append_prefix_large_run_bounded_fallback_is_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two identical reads after a large-run append are byte-identical.

    The row-bound bailout must not inherit the cold fallback's wall-clock stop:
    the walk is bounded by the requested turns / BOF / the snapshot scan bytes,
    so repeated reads return the same page, the same ``has_more`` and the same
    ``next_before_id`` both when the whole journal fits and when the scan cap
    stops mid-history (``has_more`` reflects the older rows left behind).
    """
    lines = _build_turn_lines(0, num_tools=100)  # 304-row settled run (> bound)
    sid = "sess-append-bound-deterministic"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    journal = sdir / TRANSCRIPT_FILENAME
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "u-next",
                1_700_999_000.0,
                "message",
                {"role": "user", "content": [{"type": "text", "text": "next"}]},
            )
        )

    # 1. Whole journal fits the snapshot walk: everything is represented.
    first = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, journal_order=True, snapshot_budget=True
    )
    second = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, journal_order=True, snapshot_budget=True
    )
    assert first.condensed_state == "streaming"
    assert _page_json(first) == _page_json(second)
    assert first.has_more is False
    ids = [e["id"] for e in first.entries]
    assert ids[-1] == "u-next"
    assert len(ids) == len(set(ids))
    assert first.next_before_id == ids[0]

    # 2. Scan cap stops before BOF: the same page both times and has_more True
    #    (older rows really remain outside the scanned window).
    monkeypatch.setattr(condensed_reader, "CONDENSED_SNAPSHOT_BUDGET_BYTES", 4096)
    capped_first = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, journal_order=True, snapshot_budget=True
    )
    capped_second = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, journal_order=True, snapshot_budget=True
    )
    assert capped_first.condensed_state == "streaming"
    assert _page_json(capped_first) == _page_json(capped_second)
    assert capped_first.has_more is True
    assert capped_first.entries[-1]["id"] == "u-next"
    covered_ids = {e["id"] for e in capped_first.entries}
    for seg in capped_first.collapsed_segments:
        covered_ids.update(
            i for i in (seg.get("first_id"), seg.get("span_start_id")) if isinstance(i, str)
        )
    assert capped_first.next_before_id in covered_ids


def test_append_prefix_large_run_history_budget_keeps_inline_reprojection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row-bound bailout is gated to snapshot-budget reads; a 4 MiB history
    budget read keeps the inline re-projection and its richer collapsed page."""
    lines = _build_turn_lines(0, num_tools=100)
    sid = "sess-append-bound-history-budget"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    journal = sdir / TRANSCRIPT_FILENAME
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "u-next",
                1_700_999_000.0,
                "message",
                {"role": "user", "content": [{"type": "text", "text": "next"}]},
            )
        )

    pread_counts: list[int] = []
    orig_pread = condensed_reader._pread_entries_by_seq

    def _counting_pread(*args: Any, **kwargs: Any) -> dict[int, TranscriptEntry]:
        ranges = args[1] if len(args) > 1 else kwargs["ranges_by_seq"]
        pread_counts.append(len(ranges))
        return orig_pread(*args, **kwargs)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _counting_pread)
    page = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, live=True, session_id=sid, journal_order=True
    )
    assert page.condensed_state == "indexed"
    assert page.needs_index_refresh is True
    assert pread_counts and pread_counts[0] == 304
    ids = [e["id"] for e in page.entries]
    assert "u-next" in ids and "ans-0" in ids
    assert any(seg.get("run_key") == "ans-0" for seg in page.collapsed_segments)


def test_bridge_sender_name_rejects_malformed_non_string_fields(tmp_path: Path) -> None:
    """R-MINOR-2: non-string values in bridge sender metadata never stringify to 'True'/'{}'."""
    from local_operator.session.condensed_projection import _bridge_sender_name

    assert (
        _bridge_sender_name(
            {
                "bridge_receipt": {"sender": {"name": True}},
                "sender": {"name": {"nested": 1}, "conversation_name": 42},
                "label": 123,
            }
        )
        == ""
    )
    assert (
        _bridge_sender_name(
            {
                "bridge_receipt": {"sender": {"name": True}},
                "sender": {"name": "Priya Shah"},
            }
        )
        == "Priya Shah"
    )

    # Full indexed condensed reader round-trip: malformed bridge sender omits receipt_sender
    sid = "sess-bridge-nonstring-sender"
    lines = [
        _entry_line("u-0", 100.0, "message", {"role": "user", "content": [{"text": "Hi"}]}),
        _entry_line(
            "a-0",
            101.0,
            "message",
            {
                "role": "assistant",
                "content": [{"text": "Ready."}],
                "stop_reason": "stop",
            },
        ),
        _entry_line(
            "b-0",
            102.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "team_bridge_message",
                "details": {
                    "text": "Malformed sender payload",
                    "bridge_receipt": {"v": 1, "sender": {"name": True}},
                    "sender": {"name": {"bad": 1}},
                    "label": 999,
                },
            },
        ),
        _entry_line(
            "nr-0",
            103.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-nr-0",
                "tool_name": "no_reply",
                "content": [{"text": ""}],
            },
        ),
    ]
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    page = condensed_reader.read_condensed_page(sdir, limit_turns=12, session_id=sid)
    assert page.condensed_state == "indexed"
    assert len(page.collapsed_segments) == 1
    assert "receipt_sender" not in page.collapsed_segments[0]


@pytest.mark.parametrize("visibility", [False, True])
def test_background_review_survives_cold_and_indexed_condensed_history(
    tmp_path: Path, visibility: bool
) -> None:
    """The desktop must receive the reviewable result and owner, not a thumbnail alone."""
    sid = "1a9efacade01"
    digest = "a" * 32
    proposal = (
        {"mode": "visibility", "target": "both", "delta": -10}
        if visibility
        else {"attachment": digest, "target": "both", "opacity": 28}
    )
    details = {"key": "desktop.background", "background": proposal}
    args = {"op": "propose", "key": details["key"], "value": proposal}
    call = {"id": "proposal", "name": "setting", "arguments": args}
    content = [{"text": json.dumps({"status": "pending", "background": proposal})}]
    if not visibility:
        content.append({"kind": "image", "content_type": "image/png", "attachment": digest})
    result = {
        "role": "tool",
        "tool_name": "setting",
        "tool_call_id": "proposal",
        "content": content,
        "provider_payload": {"details": details},
    }
    # The surrounding tools still belong to separate collapsed groups.
    lines = _build_turn_lines(0, num_tools=2)
    lines[5:5] = [
        _entry_line(
            "owner",
            1_700_000_002.2,
            "message",
            {"role": "assistant", "content": [], "tool_calls": [call]},
        ),
        _entry_line("review", 1_700_000_002.3, "message", result),
    ]
    sdir = _write_session_journal(tmp_path, sid, lines)
    cold = condensed_reader.read_condensed_tail_streaming(
        sdir, session_id=sid, journal_order=True, inline_ui=True, limit_turns=12
    )
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    indexed = condensed_reader.read_condensed_page(
        sdir, session_id=sid, journal_order=True, inline_ui=True, limit_turns=12
    )
    assert cold.condensed_state == "streaming" and indexed.condensed_state == "indexed"
    for page in (cold, indexed):
        entries = {row["id"]: row["payload"] for row in page.entries}
        assert entries["owner"]["tool_calls"] == [call]
        assert entries["review"] == result
        assert "tres-0-0" not in entries and "tres-0-1" not in entries
        assert [seg["media_count"] for seg in page.collapsed_segments] == [0, 0]


def test_indexed_condensed_page_pins_queued_asks_and_rejects_stale_projection(
    tmp_path: Path,
) -> None:
    """Queued local & relayed asks stay visible (with owners) and split collapsed segments;
    bumping ``index_read_model.PROJECTION`` rejects stale v2 companions."""
    sid = "sess-inline-asks"
    t = 1_700_000_000.0
    lines: list[bytes] = [
        _entry_line("u-0", t, "message", {"role": "user", "content": [{"text": "Proceed"}]}),
        _entry_line(
            "ac-t1",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-t1", "name": "read", "arguments": {"path": "a.py"}}],
            },
        ),
        _entry_line(
            "tr-t1",
            t + 1.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-t1",
                "tool_name": "read",
                "content": [{"text": "x"}],
            },
        ),
        _entry_line(
            "ac-ask1",
            t + 2.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {"id": "c-ask1", "name": "ask", "arguments": {"questions": [{"id": "q1"}]}}
                ],
            },
        ),
        _entry_line(
            "tr-ask1",
            t + 2.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-ask1",
                "tool_name": "ask",
                "content": [{"text": "queued a-2560"}],
                "provider_payload": {"details": {"ask_id": "a-2560", "status": "queued"}},
            },
        ),
        _entry_line(
            "ac-err",
            t + 3.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-err", "name": "ask", "arguments": {}}],
            },
        ),
        _entry_line(
            "tr-err",
            t + 3.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-err",
                "tool_name": "ask",
                "is_error": True,
                "content": [{"text": "invalid ask"}],
            },
        ),
        _entry_line(
            "ac-relay",
            t + 4.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {"id": "c-relay", "name": "ask", "arguments": {"relay": "other:a-1"}}
                ],
            },
        ),
        _entry_line(
            "tr-relay",
            t + 4.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-relay",
                "tool_name": "ask",
                "content": [{"text": "relayed a-f214"}],
                "provider_payload": {
                    "details": {
                        "ask_id": "a-f214",
                        "status": "queued",
                        "relay": {"session_id": "other", "ask_id": "a-1"},
                    }
                },
            },
        ),
        _entry_line(
            "ac-t2",
            t + 5.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-t2", "name": "bash", "arguments": {"command": "true"}}],
            },
        ),
        _entry_line(
            "tr-t2",
            t + 5.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-t2",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
            },
        ),
        _entry_line(
            "ans-0",
            t + 6.0,
            "message",
            {"role": "assistant", "content": [{"text": "Done."}], "stop_reason": "stop"},
        ),
    ]
    sdir = _write_session_journal(tmp_path, sid, lines)
    assert index_read_model.PROJECTION == 3
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    page = condensed_reader.read_condensed_page(sdir, limit_turns=12, session_id=sid)
    assert page.condensed_state == "indexed"
    entry_ids = [e["id"] for e in page.entries]
    # Both queued asks AND their owning assistant tool_calls rows stay visible.
    for required in ("u-0", "ac-ask1", "tr-ask1", "ac-relay", "tr-relay", "ans-0"):
        assert required in entry_ids, (required, entry_ids)
    # Regular tools and the refused/errored ask stay collapsed into 3 split segments.
    assert "tr-t1" not in entry_ids
    assert "tr-err" not in entry_ids
    assert "tr-t2" not in entry_ids
    assert len(page.collapsed_segments) == 3
    assert [(s["span_start_id"], s["span_end_id"]) for s in page.collapsed_segments] == [
        ("ac-t1", "tr-t1"),
        ("ac-err", "tr-err"),
        ("ac-t2", "tr-t2"),
    ]

    # Downgrade companion meta["projection"] back to stale v2 and verify rejection.
    comp_dir = index_read_model._directory(tmp_path) / sid
    sqlite_files = list(comp_dir.glob("*.sqlite"))
    assert sqlite_files
    conn = sqlite3.connect(sqlite_files[0])
    try:
        meta_obj = json.loads(conn.execute("SELECT payload FROM meta").fetchone()[0])
        assert meta_obj["projection"] == 3
        meta_obj["projection"] = 2
        conn.execute("UPDATE meta SET payload=?", (json.dumps(meta_obj),))
        conn.commit()
    finally:
        conn.close()
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    stale_win = index_read_model.condensed_window(tmp_path, sid, limit_turns=12)
    assert stale_win.value is None
    assert stale_win.reason == "unsupported projection"


def test_internal_episode_non_queued_asks_collapse_while_queued_asks_stay_visible(
    tmp_path: Path,
) -> None:
    """Inside internal peer episodes, withdrawn/remote-resurfaced/non-error refused
    ``ask`` calls stay collapsed while queued asks remain pinned visible."""
    t = 1_700_000_000.0
    non_queued_lines: list[bytes] = [
        _entry_line("u-0", t, "message", {"role": "user", "content": [{"text": "Monitor"}]}),
        _entry_line(
            "p-0",
            t + 1.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "check status", "sender": {"conversation_name": "Scout"}},
            },
        ),
        _entry_line(
            "ac-wd",
            t + 2.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-wd", "name": "ask", "arguments": {"questions": []}}],
            },
        ),
        _entry_line(
            "tr-wd",
            t + 2.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-wd",
                "tool_name": "ask",
                "content": [{"text": "withdrawn"}],
                "provider_payload": {"details": {"ask_id": "a-wd1", "status": "withdrawn"}},
            },
        ),
        _entry_line(
            "ac-res",
            t + 3.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-res", "name": "ask", "arguments": {"relay": "s:a"}}],
            },
        ),
        _entry_line(
            "tr-res",
            t + 3.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-res",
                "tool_name": "ask",
                "content": [{"text": "resurfaced remotely"}],
                "provider_payload": {
                    "details": {
                        "status": "resurfaced",
                        "relay": {"session_id": "s", "ask_id": "a", "remote": True},
                    }
                },
            },
        ),
        _entry_line(
            "ac-ref",
            t + 4.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-ref", "name": "ask", "arguments": {}}],
            },
        ),
        _entry_line(
            "tr-ref",
            t + 4.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-ref",
                "tool_name": "ask",
                "content": [{"text": "refused"}],
                "provider_payload": {"details": {"ask_id": "a-ref1", "refused": True}},
            },
        ),
        _entry_line(
            "ac-bash",
            t + 5.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-bash", "name": "bash", "arguments": {"command": "true"}}],
            },
        ),
        _entry_line(
            "tr-bash",
            t + 5.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-bash",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
            },
        ),
        _entry_line(
            "ans-0",
            t + 6.0,
            "message",
            {"role": "assistant", "content": [{"text": "All clear."}], "stop_reason": "stop"},
        ),
    ]
    sid_non_q = "sess-internal-ep-non-queued-asks"
    sdir_non_q = _write_session_journal(tmp_path, sid_non_q, non_queued_lines)
    stream_non_q = condensed_reader.read_condensed_tail_streaming(sdir_non_q, limit_turns=12)
    _build_index_and_companion(tmp_path, sid_non_q)
    ti._reset_for_tests()
    idx_non_q = condensed_reader.read_condensed_page(
        sdir_non_q, limit_turns=12, session_id=sid_non_q
    )
    assert idx_non_q.condensed_state == "indexed"

    for page in (stream_non_q, idx_non_q):
        entry_ids = [e["id"] for e in page.entries]
        assert entry_ids == ["u-0", "ans-0"], entry_ids
        assert [(s["span_start_id"], s["span_end_id"]) for s in page.collapsed_segments] == [
            ("p-0", "tr-bash")
        ]

    queued_lines: list[bytes] = [
        _entry_line("u-0", t, "message", {"role": "user", "content": [{"text": "Monitor"}]}),
        _entry_line(
            "p-0",
            t + 1.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "need decision", "sender": {"conversation_name": "Scout"}},
            },
        ),
        _entry_line(
            "ac-q",
            t + 2.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {"id": "c-q", "name": "ask", "arguments": {"questions": [{"id": "q1"}]}}
                ],
            },
        ),
        _entry_line(
            "tr-q",
            t + 2.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-q",
                "tool_name": "ask",
                "content": [{"text": "queued a-q1"}],
                "provider_payload": {"details": {"ask_id": "a-q1", "status": "queued"}},
            },
        ),
        _entry_line(
            "ac-bash",
            t + 3.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-bash", "name": "bash", "arguments": {"command": "true"}}],
            },
        ),
        _entry_line(
            "tr-bash",
            t + 3.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-bash",
                "tool_name": "bash",
                "content": [{"text": "ok"}],
            },
        ),
        _entry_line(
            "ans-0",
            t + 4.0,
            "message",
            {"role": "assistant", "content": [{"text": "Asked user."}], "stop_reason": "stop"},
        ),
    ]
    sid_q = "sess-internal-ep-queued-ask"
    sdir_q = _write_session_journal(tmp_path, sid_q, queued_lines)
    stream_q = condensed_reader.read_condensed_tail_streaming(sdir_q, limit_turns=12)
    _build_index_and_companion(tmp_path, sid_q)
    ti._reset_for_tests()
    idx_q = condensed_reader.read_condensed_page(sdir_q, limit_turns=12, session_id=sid_q)
    assert idx_q.condensed_state == "indexed"

    for page in (stream_q, idx_q):
        entry_ids = [e["id"] for e in page.entries]
        assert entry_ids == ["u-0", "p-0", "ac-q", "tr-q", "ans-0"], entry_ids
        assert [(s["span_start_id"], s["span_end_id"]) for s in page.collapsed_segments] == [
            ("ac-bash", "tr-bash")
        ]


def test_mixed_parallel_tool_batch_with_ask_keeps_entries_and_segments_disjoint(
    tmp_path: Path,
) -> None:
    """Mixed parallel batches ``assistant(tool_calls=[read, ask])`` and ``[ask, read]``
    keep the owning assistant row in ``entries`` for ``argsByCall`` without overlapping
    any collapsed segment in ``seq`` or ``id``, preserving expand and pagination."""
    t = 1_700_000_000.0

    def _turn_two(offset_s: float) -> list[bytes]:
        return [
            _entry_line(
                "u-1", t + offset_s, "message", {"role": "user", "content": [{"text": "Next"}]}
            ),
            _entry_line(
                "ans-1",
                t + offset_s + 1.0,
                "message",
                {"role": "assistant", "content": [{"text": "Done 2."}], "stop_reason": "stop"},
            ),
        ]

    # Case 1: assistant(tool_calls=[read, ask]) -> tr-r1 (collapsed) -> tr-a1 (visible)
    read_ask_lines: list[bytes] = [
        _entry_line("u-0", t, "message", {"role": "user", "content": [{"text": "Check & ask"}]}),
        _entry_line(
            "ac-mix",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {"id": "c-r1", "name": "read", "arguments": {"path": "config.yaml"}},
                    {
                        "id": "c-a1",
                        "name": "ask",
                        "arguments": {"questions": [{"id": "q1", "question": "Ship?"}]},
                    },
                ],
            },
        ),
        _entry_line(
            "tr-r1",
            t + 1.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-r1",
                "tool_name": "read",
                "content": [{"text": "env: prod"}],
            },
        ),
        _entry_line(
            "tr-a1",
            t + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-a1",
                "tool_name": "ask",
                "content": [{"text": "queued a-mix1"}],
                "provider_payload": {"details": {"ask_id": "a-mix1", "status": "queued"}},
            },
        ),
        _entry_line(
            "ac-r2",
            t + 2.5,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-r2", "name": "read", "arguments": {"path": "README.md"}}],
            },
        ),
        _entry_line(
            "tr-r2",
            t + 3.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-r2",
                "tool_name": "read",
                "content": [{"text": "readme"}],
            },
        ),
        _entry_line(
            "ans-0",
            t + 3.5,
            "message",
            {"role": "assistant", "content": [{"text": "Done 1."}], "stop_reason": "stop"},
        ),
        *_turn_two(10.0),
    ]
    sid_ra = "sess-mixed-read-ask"
    sdir_ra = _write_session_journal(tmp_path, sid_ra, read_ask_lines)
    stream_ra = condensed_reader.read_condensed_tail_streaming(sdir_ra, limit_turns=12)
    _build_index_and_companion(tmp_path, sid_ra)
    ti._reset_for_tests()
    idx_ra = condensed_reader.read_condensed_page(
        sdir_ra, limit_turns=12, session_id=sid_ra, journal_order=True
    )
    assert idx_ra.condensed_state == "indexed"

    for page in (stream_ra, idx_ra):
        entry_ids = [e["id"] for e in page.entries]
        assert entry_ids == ["u-0", "ac-mix", "tr-a1", "ans-0", "u-1", "ans-1"], entry_ids
        ac_mix = next(e for e in page.entries if e["id"] == "ac-mix")
        assert [tc["id"] for tc in ac_mix["payload"]["tool_calls"]] == ["c-r1", "c-a1"]
        seg_bounds = [
            (s["span_start_id"], s["span_end_id"], s["row_count"]) for s in page.collapsed_segments
        ]
        assert seg_bounds == [
            ("tr-r1", "tr-r1", 1),
            ("ac-r2", "tr-r2", 2),
        ]
        # Disjoint IDs across entries and collapsed segment bounds
        entry_id_set = set(entry_ids)
        for seg in page.collapsed_segments:
            assert seg["span_start_id"] not in entry_id_set
            assert seg["span_end_id"] not in entry_id_set

    # Strict seq disjointness on the indexed journal_order page
    entry_seqs = {e["id"]: e["journal_seq"] for e in idx_ra.entries}
    assert [(s["first_seq"], s["last_seq"]) for s in idx_ra.collapsed_segments] == [(2, 2), (4, 5)]
    for seg in idx_ra.collapsed_segments:
        for eid, seq in entry_seqs.items():
            assert not (seg["first_seq"] <= seq <= seg["last_seq"]), (eid, seq, seg)

    # Lazy expand of segment 0 returns ONLY tr-r1 (never duplicating visible ac-mix)
    span_ra = condensed_reader.read_history_span(sdir_ra, from_id="tr-r1", to_id="tr-r1")
    assert [e["id"] for e in span_ra.entries] == ["tr-r1"]

    # Backward pagination across turns, mid-turn cursors, and around_id jump
    p_tail = condensed_reader.read_condensed_page(
        sdir_ra, limit_turns=1, session_id=sid_ra, journal_order=True
    )
    assert [e["id"] for e in p_tail.entries] == ["u-1", "ans-1"]
    assert p_tail.next_before_id == "u-1"
    p_prev = condensed_reader.read_condensed_page(
        sdir_ra,
        before_id=p_tail.next_before_id,
        limit_turns=1,
        session_id=sid_ra,
        journal_order=True,
    )
    assert [e["id"] for e in p_prev.entries] == ["u-0", "ac-mix", "tr-a1", "ans-0"]
    assert [(s["span_start_id"], s["span_end_id"]) for s in p_prev.collapsed_segments] == [
        ("tr-r1", "tr-r1"),
        ("ac-r2", "tr-r2"),
    ]
    assert p_prev.next_before_id == "u-0"
    p_mid_ac = condensed_reader.read_condensed_page(
        sdir_ra, before_id="ac-mix", limit_turns=1, session_id=sid_ra, journal_order=True
    )
    assert [e["id"] for e in p_mid_ac.entries] == ["u-0"]
    assert p_mid_ac.collapsed_segments == []
    assert p_mid_ac.next_before_id == "u-0"
    p_mid_ask = condensed_reader.read_condensed_page(
        sdir_ra, before_id="tr-a1", limit_turns=1, session_id=sid_ra, journal_order=True
    )
    assert [e["id"] for e in p_mid_ask.entries] == ["u-0"]
    assert [(s["span_start_id"], s["span_end_id"]) for s in p_mid_ask.collapsed_segments] == [
        ("ac-mix", "tr-r1")
    ]
    assert p_mid_ask.next_before_id == "u-0"
    p_around = condensed_reader.read_condensed_page(
        sdir_ra, around_id="tr-r1", limit_turns=12, session_id=sid_ra, journal_order=True
    )
    assert [e["id"] for e in p_around.entries] == [
        "u-0",
        "ac-mix",
        "tr-r1",
        "tr-a1",
        "ans-0",
        "u-1",
        "ans-1",
    ]
    assert [(s["span_start_id"], s["span_end_id"]) for s in p_around.collapsed_segments] == [
        ("ac-r2", "tr-r2")
    ]

    # Case 2: assistant(tool_calls=[ask, read]) -> tr-a1 (visible) -> tr-r1 (collapsed)
    ask_read_lines: list[bytes] = [
        _entry_line("u-0", t, "message", {"role": "user", "content": [{"text": "Ask & check"}]}),
        _entry_line(
            "ac-mix",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "c-a1",
                        "name": "ask",
                        "arguments": {"questions": [{"id": "q1", "question": "Ship?"}]},
                    },
                    {"id": "c-r1", "name": "read", "arguments": {"path": "config.yaml"}},
                ],
            },
        ),
        _entry_line(
            "tr-a1",
            t + 1.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-a1",
                "tool_name": "ask",
                "content": [{"text": "queued a-mix2"}],
                "provider_payload": {"details": {"ask_id": "a-mix2", "status": "queued"}},
            },
        ),
        _entry_line(
            "tr-r1",
            t + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-r1",
                "tool_name": "read",
                "content": [{"text": "env: prod"}],
            },
        ),
        _entry_line(
            "ac-r2",
            t + 2.5,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-r2", "name": "read", "arguments": {"path": "README.md"}}],
            },
        ),
        _entry_line(
            "tr-r2",
            t + 3.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-r2",
                "tool_name": "read",
                "content": [{"text": "readme"}],
            },
        ),
        _entry_line(
            "ans-0",
            t + 3.5,
            "message",
            {"role": "assistant", "content": [{"text": "Done 1."}], "stop_reason": "stop"},
        ),
        *_turn_two(10.0),
    ]
    sid_ar = "sess-mixed-ask-read"
    sdir_ar = _write_session_journal(tmp_path, sid_ar, ask_read_lines)
    stream_ar = condensed_reader.read_condensed_tail_streaming(sdir_ar, limit_turns=12)
    _build_index_and_companion(tmp_path, sid_ar)
    ti._reset_for_tests()
    idx_ar = condensed_reader.read_condensed_page(
        sdir_ar, limit_turns=12, session_id=sid_ar, journal_order=True
    )
    assert idx_ar.condensed_state == "indexed"

    for page in (stream_ar, idx_ar):
        entry_ids = [e["id"] for e in page.entries]
        assert entry_ids == ["u-0", "ac-mix", "tr-a1", "ans-0", "u-1", "ans-1"], entry_ids
        ac_mix = next(e for e in page.entries if e["id"] == "ac-mix")
        assert [tc["id"] for tc in ac_mix["payload"]["tool_calls"]] == ["c-a1", "c-r1"]
        ar_seg_bounds = [
            (s["span_start_id"], s["span_end_id"], s["row_count"]) for s in page.collapsed_segments
        ]
        assert ar_seg_bounds == [("tr-r1", "tr-r2", 3)]

    ar_entry_seqs = {e["id"]: e["journal_seq"] for e in idx_ar.entries}
    assert [(s["first_seq"], s["last_seq"]) for s in idx_ar.collapsed_segments] == [(3, 5)]
    for seg in idx_ar.collapsed_segments:
        for eid, seq in ar_entry_seqs.items():
            assert not (seg["first_seq"] <= seq <= seg["last_seq"]), (eid, seq, seg)


def test_v15_separates_consecutive_wake_and_job_invocations_and_upgrades_from_v14(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streaming, indexed v15, and ``read_history_span`` keep consecutive wake and
    job invocations separated with isolated intents/durations, and a stale v14
    cache degrades cleanly and rebuilds to v15 while preserving ``naming``."""
    sid = "sess-v15-wake-invocations"
    t0 = 1_700_000_000.0
    t_later = t0 + 4 * 3600.0  # 4 hours later
    lines = [
        _entry_line(
            "u-0",
            t0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Monitor builds"}]},
        ),
        _entry_line(
            "ans-0",
            t0 + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Watching."}],
                "stop_reason": "stop",
            },
        ),
        # Wake 1 (hidden wake): attention_started -> empty assistant -> tool (duration 2.0s)
        _entry_line(
            "att-1",
            t0 + 10.0,
            "custom",
            {"custom_type": "attention_started", "details": {"token": "tok-1", "opener": "wake"}},
        ),
        _entry_line(
            "ac-1",
            t0 + 11.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "call-w1",
                        "name": "bash",
                        "arguments": {"cmd": "check-1", "i": "Checking morning queue"},
                    }
                ],
            },
        ),
        _entry_line(
            "tr-1",
            t0 + 13.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-w1",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "morning ok"}],
                "provider_payload": {"duration_s": 2.0},
            },
        ),
        # Wake 2 (4h later, opener == "job_result" AFTER already-durable job_result) -> answers!
        _entry_line(
            "jr-2",
            t_later,
            "message",
            {
                "kind": "custom",
                "custom_type": "job_result",
                "details": {"text": "Nightly job finished"},
            },
        ),
        _entry_line(
            "att-2",
            t_later + 0.2,
            "custom",
            {
                "custom_type": "attention_started",
                "details": {"token": "tok-2", "opener": "job_result", "input_count": 1},
            },
        ),
        _entry_line(
            "ac-2",
            t_later + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "call-w2",
                        "name": "read",
                        "arguments": {"path": "report.txt", "i": "Reading nightly report"},
                    }
                ],
            },
        ),
        _entry_line(
            "tr-2",
            t_later + 4.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-w2",
                "tool_name": "read",
                "content": [{"type": "text", "text": "report body"}],
                "provider_payload": {"duration_s": 3.0},
            },
        ),
        _entry_line(
            "ans-2",
            t_later + 5.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Nightly report looks clean."}],
                "stop_reason": "stop",
            },
        ),
        _entry_line(
            "ca-2",
            t_later + 5.5,
            "custom",
            {
                "custom_type": "completion_attention",
                "details": {"token": "tok-2", "kind": "closed"},
            },
        ),
    ]
    sdir = _write_session_journal(tmp_path, sid, lines)

    # 1. Streaming condensed read separates the two invocations cleanly.
    stream_page = condensed_reader.read_condensed_tail_streaming(sdir, limit_turns=12)
    assert len(stream_page.collapsed_segments) == 2
    s_wake1, s_wake2 = stream_page.collapsed_segments
    assert s_wake1["intents"] == ["Checking morning queue"]
    assert s_wake1["worked_seconds"] == pytest.approx(2.0)
    assert s_wake2["intents"] == ["Reading nightly report"]
    assert s_wake2["worked_seconds"] == pytest.approx(3.0)
    assert s_wake2["label_kind"] == {"kind": "job"}

    # 2. v14 cache degrades to streaming, requests refresh, rebuilds to v15 preserving naming.
    with monkeypatch.context() as v14:
        v14.setattr(ti, "TRANSCRIPT_INDEX_VERSION", 14)
        _build_index_and_companion(tmp_path, sid)
    idx_file = ti.index_path(tmp_path, sid)
    raw_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert raw_doc["version"] == 14
    raw_doc["naming"] = {
        "prompt_version": ti.NAMING_PROMPT_VERSION,
        "items": {
            "u-0": {"title": "Preserved V14 Title", "state": "ready", "fingerprint": "fp-v14"}
        },
    }
    idx_file.write_text(json.dumps(raw_doc), encoding="utf-8")

    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    degraded = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
    assert degraded.condensed_state == "streaming"
    assert degraded.needs_index_refresh is True
    assert len(degraded.collapsed_segments) == 2

    rebuilt = _build_index_and_companion(tmp_path, sid)
    assert rebuilt.naming["items"]["u-0"]["title"] == "Preserved V14 Title"
    rebuilt_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert rebuilt_doc["version"] == ti.TRANSCRIPT_INDEX_VERSION

    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    indexed = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
    assert indexed.condensed_state == "indexed"
    assert indexed.needs_index_refresh is False
    assert [
        (s["intents"], s["worked_seconds"], s["label_kind"]) for s in indexed.collapsed_segments
    ] == [
        (["Checking morning queue"], pytest.approx(2.0), None),
        (["Reading nightly report"], pytest.approx(3.0), {"kind": "job"}),
    ]

    # 3. read_history_span stamps sparse invocation_start on tr-1 and jr-2 when hydrating.
    span_res = condensed_reader.read_history_span(
        sdir,
        from_id="att-1",
        to_id="tr-2",
        session_id=sid,
    )
    span_by_id = {row["id"]: row for row in span_res.entries}
    assert span_by_id["tr-1"].get("invocation_start") is True
    assert span_by_id["jr-2"].get("invocation_start") is True
    assert "invocation_start" not in span_by_id["ac-1"]
    assert "invocation_start" not in span_by_id["tr-2"]


def test_read_history_span_pagination_preserves_invocation_start_across_page_seams(
    tmp_path: Path,
) -> None:
    """MAJOR-4: paginating ``read_history_span`` via ``next_after_id`` preserves
    ``invocation_start`` both on direct ``would_exceed`` cuts and across
    hidden-wake / assistant-to-tool rollbacks, without double-stamping consumed
    ``opener == 'job_result'`` markers."""
    sid = "sess-span-pagination-inv"
    t0 = 1_700_000_000.0
    lines = [
        _entry_line(
            "sw-1",
            t0,
            "message",
            {"kind": "custom", "custom_type": "wake_prompt", "details": {"text": "Wake 1"}},
        ),
        _entry_line(
            "sac-1",
            t0 + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "sc-1", "name": "bash", "arguments": {"cmd": "echo 1"}}],
            },
        ),
        _entry_line(
            "str-1",
            t0 + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "sc-1",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "1"}],
            },
        ),
        # Boundary 1: direct limit=3 cut right after att-2 before sw-2
        _entry_line(
            "att-2",
            t0 + 10.0,
            "custom",
            {"custom_type": "attention_started", "details": {"token": "tok-2", "opener": "wake"}},
        ),
        _entry_line(
            "sw-2",
            t0 + 11.0,
            "message",
            {"kind": "custom", "custom_type": "wake_prompt", "details": {"text": "Wake 2"}},
        ),
        _entry_line(
            "sac-2",
            t0 + 12.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "sc-2", "name": "read", "arguments": {"path": "a.py"}}],
            },
        ),
        _entry_line(
            "str-2",
            t0 + 13.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "sc-2",
                "tool_name": "read",
                "content": [{"type": "text", "text": "a"}],
            },
        ),
        # Boundary 2: hidden wake + empty assistant rolled back across att-3 + w-hid
        _entry_line(
            "att-3",
            t0 + 20.0,
            "custom",
            {"custom_type": "attention_started", "details": {"token": "tok-3", "opener": "wake"}},
        ),
        _entry_line(
            "w-hid",
            t0 + 20.5,
            "message",
            {
                "kind": "custom",
                "custom_type": "wake_prompt",
                "details": {"text": "patience", "hidden": True},
            },
        ),
        _entry_line(
            "sac-3",
            t0 + 21.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "sc-3", "name": "grep", "arguments": {"pattern": "x"}}],
            },
        ),
        _entry_line(
            "str-3",
            t0 + 22.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "sc-3",
                "tool_name": "grep",
                "content": [{"type": "text", "text": "match"}],
            },
        ),
        # Boundary 3: opener == "job_result" consumed on page 1 must NOT double-stamp page 2
        _entry_line(
            "sjr-4",
            t0 + 30.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "job_result",
                "details": {"text": "Build ok"},
            },
        ),
        _entry_line(
            "att-4",
            t0 + 30.2,
            "custom",
            {
                "custom_type": "attention_started",
                "details": {"token": "tok-4", "opener": "job_result", "input_count": 1},
            },
        ),
        _entry_line(
            "sac-4",
            t0 + 31.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "sc-4", "name": "edit", "arguments": {"path": "b.py"}}],
            },
        ),
        _entry_line(
            "str-4",
            t0 + 32.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "sc-4",
                "tool_name": "edit",
                "content": [{"type": "text", "text": "edited"}],
            },
        ),
        # Boundary 4: non-tool-call "skip" row (empty assistant without tool_calls)
        # followed by assistant text hitting ``would_exceed`` must roll back before att-5.
        _entry_line(
            "att-5",
            t0 + 40.0,
            "custom",
            {"custom_type": "attention_started", "details": {"token": "tok-5", "opener": "wake"}},
        ),
        _entry_line(
            "empty-5",
            t0 + 41.0,
            "message",
            {"role": "assistant", "content": []},
        ),
        _entry_line(
            "ans-5",
            t0 + 42.0,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": "Wake 5 reply"}]},
        ),
    ]
    sdir = _write_session_journal(tmp_path, sid, lines)

    # Case A: direct limit=3 cut across att-2 -> sw-2 keeps invocation_start on page 2.
    p1 = condensed_reader.read_history_span(
        sdir, from_id="sw-1", to_id="str-2", limit=3, session_id=sid
    )
    assert [e["id"] for e in p1.entries] == ["sw-1", "sac-1", "str-1"]
    assert p1.has_more_in_span is True
    assert p1.next_after_id == "str-1"
    p2 = condensed_reader.read_history_span(
        sdir, from_id="sw-1", to_id="str-2", after_id=p1.next_after_id, limit=3, session_id=sid
    )
    assert [e["id"] for e in p2.entries] == ["sw-2", "sac-2", "str-2"]
    assert p2.entries[0].get("invocation_start") is True

    # Case B: assistant-to-tool rollback across att-3 + hidden w-hid -> str-3 gets invocation_start.
    rb1 = condensed_reader.read_history_span(
        sdir, from_id="sw-2", to_id="str-3", limit=4, session_id=sid
    )
    # sw-2, sac-2, str-2 fit; sac-3 fits as 4th, then str-3 overflows and rolls back sac-3 to str-2!
    assert [e["id"] for e in rb1.entries] == ["sw-2", "sac-2", "str-2"]
    assert rb1.has_more_in_span is True
    assert rb1.next_after_id == "str-2"
    rb2 = condensed_reader.read_history_span(
        sdir, from_id="sw-2", to_id="str-3", after_id=rb1.next_after_id, limit=4, session_id=sid
    )
    assert [e["id"] for e in rb2.entries] == ["sac-3", "str-3"]
    assert "invocation_start" not in rb2.entries[0]
    assert rb2.entries[1].get("invocation_start") is True

    # Case C: consumed opener == "job_result" stamps sjr-4 on page 1 and does NOT stamp str-4 on p2.
    jr1 = condensed_reader.read_history_span(
        sdir, from_id="sac-3", to_id="str-4", limit=3, session_id=sid
    )
    assert [e["id"] for e in jr1.entries] == ["sac-3", "str-3", "sjr-4"]
    assert jr1.entries[2].get("invocation_start") is True
    assert jr1.next_after_id == "att-4"
    jr2 = condensed_reader.read_history_span(
        sdir, from_id="sac-3", to_id="str-4", after_id=jr1.next_after_id, limit=3, session_id=sid
    )
    assert [e["id"] for e in jr2.entries] == ["sac-4", "str-4"]
    assert "invocation_start" not in jr2.entries[0]
    assert "invocation_start" not in jr2.entries[1]

    # Case D: non-tool-call "skip" row emitted after att-5 rolls back when ans-5 overflows.
    sk1 = condensed_reader.read_history_span(
        sdir, from_id="sac-4", to_id="ans-5", limit=3, session_id=sid
    )
    assert [e["id"] for e in sk1.entries] == ["sac-4", "str-4"]
    assert sk1.has_more_in_span is True
    assert sk1.next_after_id == "str-4"
    sk2 = condensed_reader.read_history_span(
        sdir, from_id="sac-4", to_id="ans-5", after_id=sk1.next_after_id, limit=3, session_id=sid
    )
    assert [e["id"] for e in sk2.entries] == ["empty-5", "ans-5"]
    assert "invocation_start" not in sk2.entries[0]
    assert sk2.entries[1].get("invocation_start") is True


def test_v16_periodic_wake_grouping_sparse_invocation_start_and_v15_upgrade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A visible incident splits the initial wake from the quiet group. Agent-only
    guidance does not paint. The grouped wake pages emit sparse
    ``invocation_start`` on split/wake wire ``CollapsedSegment``s while omitting it on
    ordinary user turns, and cleanly rebuilds v15 caches preserving ``naming``."""
    from local_operator.server.models.desktop_sessions import CollapsedSegment

    sid = "sess-v16-wake-grouping"
    t0 = 1_700_000_000.0
    lines: list[bytes] = [
        # Turn 0: ordinary user turn (must omit wire `invocation_start`)
        _entry_line("u-plain", t0, "message", {"role": "user", "content": "Check repo"}),
        _entry_line(
            "ac-plain",
            t0 + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "call-plain",
                        "name": "read",
                        "arguments": {"path": "README.md", "i": "Reading README"},
                    }
                ],
                "stop_reason": "toolUse",
            },
        ),
        _entry_line(
            "tr-plain",
            t0 + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-plain",
                "tool_name": "read",
                "content": [{"type": "text", "text": "ok"}],
                "provider_payload": {"duration_s": 2.0},
            },
        ),
        _entry_line(
            "ans-plain",
            t0 + 3.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Repo looks clean."}],
                "stop_reason": "stop",
            },
        ),
        # Turn 1: user prompt + answer + wake 0 -> pinned notice + 6 periodic wakes + answer wake
        _entry_line("u-watch", t0 + 100.0, "message", {"role": "user", "content": "Watch feeds"}),
        _entry_line(
            "ans-watch",
            t0 + 101.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Watching."}],
                "stop_reason": "stop",
            },
        ),
        _entry_line(
            "att-0",
            t0 + 105.0,
            "custom",
            {"custom_type": "attention_started", "details": {"token": "tok-0", "opener": "wake"}},
        ),
        _entry_line(
            "wake-0",
            t0 + 105.5,
            "message",
            {"kind": "custom", "custom_type": "wake_prompt", "details": {"text": "Initial wake"}},
        ),
        _entry_line(
            "ac-0",
            t0 + 106.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "call-w0",
                        "name": "bash",
                        "arguments": {"command": "true", "i": "Bootstrapping"},
                    }
                ],
                "stop_reason": "toolUse",
            },
        ),
        _entry_line(
            "tr-0",
            t0 + 108.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-w0",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "ok"}],
                "provider_payload": {"duration_s": 2.0},
            },
        ),
        _entry_line(
            "ac-nr-0",
            t0 + 108.5,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "call-nr0", "name": "no_reply", "arguments": {}}],
                "stop_reason": "toolUse",
            },
        ),
        _entry_line(
            "nr-0",
            t0 + 109.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-nr0",
                "tool_name": "no_reply",
                "content": [{"type": "text", "text": ""}],
            },
        ),
        _entry_line(
            "mcp-unavail",
            t0 + 110.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "session_mcp_unavailable",
                "details": {"text": "MCP tool unavailable"},
            },
        ),
        _entry_line(
            "model-switch",
            t0 + 111.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "session_model_switch",
                "details": {"text": "Model switched"},
            },
        ),
        _entry_line(
            "incident",
            t0 + 112.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "session_incident",
                "details": {"text": "The previous turn was interrupted"},
            },
        ),
    ]
    for idx in range(1, 7):
        wt = t0 + idx * 1800.0
        lines.extend(
            [
                _entry_line(
                    f"att-{idx}",
                    wt,
                    "custom",
                    {
                        "custom_type": "attention_started",
                        "details": {"token": f"tok-{idx}", "opener": "wake"},
                    },
                ),
                _entry_line(
                    f"wake-{idx}",
                    wt + 0.5,
                    "message",
                    {
                        "kind": "custom",
                        "custom_type": "wake_prompt",
                        "details": {"text": f"Periodic wake {idx}"},
                    },
                ),
                _entry_line(
                    f"ac-{idx}",
                    wt + 1.0,
                    "message",
                    {
                        "role": "assistant",
                        "content": [],
                        "tool_calls": [
                            {
                                "id": f"call-w{idx}",
                                "name": "bash",
                                "arguments": {"command": "true", "i": f"Checking batch {idx}"},
                            }
                        ],
                        "stop_reason": "toolUse",
                    },
                ),
                _entry_line(
                    f"tr-{idx}",
                    wt + 4.0,
                    "message",
                    {
                        "role": "tool",
                        "tool_call_id": f"call-w{idx}",
                        "tool_name": "bash",
                        "content": [{"type": "text", "text": "ok"}],
                        "provider_payload": {"duration_s": 3.0},
                    },
                ),
                _entry_line(
                    f"ac-nr-{idx}",
                    wt + 4.5,
                    "message",
                    {
                        "role": "assistant",
                        "content": [],
                        "tool_calls": [
                            {"id": f"call-nr{idx}", "name": "no_reply", "arguments": {}}
                        ],
                        "stop_reason": "toolUse",
                    },
                ),
                _entry_line(
                    f"nr-{idx}",
                    wt + 5.0,
                    "message",
                    {
                        "role": "tool",
                        "tool_call_id": f"call-nr{idx}",
                        "tool_name": "no_reply",
                        "content": [{"type": "text", "text": ""}],
                    },
                ),
            ]
        )
    t7 = t0 + 7 * 1800.0
    lines.extend(
        [
            _entry_line(
                "att-7",
                t7,
                "custom",
                {
                    "custom_type": "attention_started",
                    "details": {"token": "tok-7", "opener": "wake"},
                },
            ),
            _entry_line(
                "wake-7",
                t7 + 0.5,
                "message",
                {
                    "kind": "custom",
                    "custom_type": "wake_prompt",
                    "details": {"text": "Final alert wake"},
                },
            ),
            _entry_line(
                "ac-7",
                t7 + 1.0,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [
                        {
                            "id": "call-w7",
                            "name": "read",
                            "arguments": {"path": "alert.log", "i": "Reading alert log"},
                        }
                    ],
                    "stop_reason": "toolUse",
                },
            ),
            _entry_line(
                "tr-7",
                t7 + 6.0,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": "call-w7",
                    "tool_name": "read",
                    "content": [{"type": "text", "text": "alert"}],
                    "provider_payload": {"duration_s": 5.0},
                },
            ),
            _entry_line(
                "ans-7",
                t7 + 7.0,
                "message",
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Alert resolved."}],
                    "stop_reason": "stop",
                },
            ),
            _entry_line(
                "ca-7",
                t7 + 7.5,
                "custom",
                {
                    "custom_type": "completion_attention",
                    "details": {"token": "tok-7", "kind": "closed"},
                },
            ),
        ]
    )
    sdir = _write_session_journal(tmp_path, sid, lines)

    def _assert_wire_shape(page: Any) -> None:
        entry_ids = [e["id"] for e in page.entries]
        assert "mcp-unavail" not in entry_ids
        assert "model-switch" not in entry_ids
        assert "incident" in entry_ids
        assert "ans-7" in entry_ids
        # Exactly 4 collapsed segments total:
        # 1 plain turn + 1 initial wake + 1 QuietGroup(6 wakes) after pinned notice + 1 answer wake
        assert len(page.collapsed_segments) == 4
        s_plain, s_w0, s_group, s_ans = page.collapsed_segments

        # Validate wire Pydantic model serialization & sparseness of `invocation_start`
        dumped_plain = CollapsedSegment.model_validate(s_plain).model_dump()
        dumped_w0 = CollapsedSegment.model_validate(s_w0).model_dump()
        dumped_group = CollapsedSegment.model_validate(s_group).model_dump()
        dumped_ans = CollapsedSegment.model_validate(s_ans).model_dump()
        assert "invocation_start" not in s_plain
        assert "invocation_start" not in dumped_plain
        assert s_w0["invocation_start"] is True
        assert dumped_w0["invocation_start"] is True
        assert s_group["invocation_start"] is True
        assert dumped_group["invocation_start"] is True
        assert s_group["group"] is not None
        assert s_group["group"]["family"] == "wake"
        assert s_group["group"]["count"] == 6
        assert s_group["worked_seconds"] == pytest.approx(18.0)
        assert s_ans["invocation_start"] is True
        assert dumped_ans["invocation_start"] is True
        assert s_ans["label_kind"] == {"kind": "wake"}
        assert s_ans["intents"] == ["Reading alert log"]
        assert s_ans["worked_seconds"] == pytest.approx(5.0)

    # 1. Cold streaming path matches expected v16 grouped shape.
    stream_page = condensed_reader.read_condensed_tail_streaming(sdir, limit_turns=12)
    _assert_wire_shape(stream_page)

    # 2. Stale v15 cache degrades to streaming and rebuilds with naming intact.
    with monkeypatch.context() as v15:
        v15.setattr(ti, "TRANSCRIPT_INDEX_VERSION", 15)
        _build_index_and_companion(tmp_path, sid)
    idx_file = ti.index_path(tmp_path, sid)
    raw_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert raw_doc["version"] == 15
    raw_doc["naming"] = {
        "prompt_version": ti.NAMING_PROMPT_VERSION,
        "items": {
            "u-plain": {
                "title": "Preserved V15 Title",
                "state": "ready",
                "fingerprint": "fp-v15",
            }
        },
    }
    idx_file.write_text(json.dumps(raw_doc), encoding="utf-8")

    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    degraded = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
    assert degraded.condensed_state == "streaming"
    assert degraded.needs_index_refresh is True
    _assert_wire_shape(degraded)

    rebuilt = _build_index_and_companion(tmp_path, sid)
    assert rebuilt.naming["items"]["u-plain"]["title"] == "Preserved V15 Title"
    rebuilt_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert rebuilt_doc["version"] == ti.TRANSCRIPT_INDEX_VERSION

    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    indexed = condensed_reader.read_condensed_page(sdir, session_id=sid, limit_turns=12)
    assert indexed.condensed_state == "indexed"
    assert indexed.needs_index_refresh is False
    _assert_wire_shape(indexed)


# ---------------------------------------------------------------------------
# Deferred older runs (``condensed_window(defer_older_runs=True)``): a page
# whose newest raw run fills the budget never decodes or fetches older runs;
# every other page is byte-identical to the eager selector.
# ---------------------------------------------------------------------------


def _defer_settled_turn(t: int, *, groups: int, base_ts: float) -> list[bytes]:
    """A settled turn whose tool pairs are split by narration, so segments form."""
    ts = base_ts + t * 1000.0
    lines = [
        _entry_line(
            f"du-{t}",
            ts,
            "message",
            {"role": "user", "content": [{"type": "text", "text": f"Task {t}"}]},
        ),
        _entry_line(
            f"dua-{t}", ts + 0.1, "custom", {"custom_type": "attention_started", "details": {}}
        ),
    ]
    k = 0
    for g in range(groups):
        lines.append(
            _entry_line(
                f"dn-{t}-{g}",
                ts + 1 + k,
                "message",
                {"role": "assistant", "content": [{"type": "text", "text": f"Next {t}.{g}"}]},
            )
        )
        for p in range(2):
            cid = f"dc-{t}-{g}-{p}"
            content: list[dict[str, Any]] = [{"type": "text", "text": f"out {cid} " + "o" * 300}]
            if g == 0 and p == 0:
                content.append(
                    {
                        "type": "image",
                        "attachment": f"dig-{t}",
                        "mime_type": "image/png",
                        "width": 4,
                        "height": 4,
                    }
                )
            lines.append(
                _entry_line(
                    f"dac-{t}-{g}-{p}",
                    ts + 1.1 + k,
                    "message",
                    {
                        "role": "assistant",
                        "content": [],
                        "tool_calls": [{"id": cid, "name": "bash", "arguments": {"cmd": "x"}}],
                    },
                )
            )
            lines.append(
                _entry_line(
                    f"dtr-{t}-{g}-{p}",
                    ts + 1.2 + k,
                    "message",
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "tool_name": "bash",
                        "content": content,
                        "is_error": False,
                    },
                )
            )
            lines.append(
                _entry_line(
                    f"dsp-{t}-{g}-{p}",
                    ts + 1.3 + k,
                    "custom",
                    {
                        "custom_type": SESSION_SPEND_CUSTOM_TYPE,
                        "details": {"version": 1, "micro": 10 + k, "calls": 1, "priced_calls": 1},
                    },
                )
            )
            k += 1
    lines.append(
        _entry_line(
            f"dans-{t}",
            ts + 900,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": f"Done {t}"}]},
        )
    )
    lines.append(
        _entry_line(
            f"dend-{t}",
            ts + 901,
            "custom",
            {
                "custom_type": "completion_attention",
                "details": {"anchor": f"dans-{t}", "kind": "closed"},
            },
        )
    )
    return lines


def _defer_lines(*, settled_turns: int, tail_pairs: int, payload_chars: int = 600) -> list[bytes]:
    lines: list[bytes] = []
    for t in range(settled_turns):
        lines.extend(_defer_settled_turn(t, groups=3, base_ts=1_700_000_000.0))
    if tail_pairs:
        tail, _ids = _build_unsettled_giant_lines(
            num_tool_pairs=tail_pairs,
            payload_chars=payload_chars,
            base_ts=1_700_000_000.0 + (settled_turns + 1) * 1000.0,
        )
        lines.extend(tail)
    return lines


#: name -> (settled turns, tail pairs, wire budget). MAIN: 14 settled turns (more
#: than the 12-run window, so ``has_more`` comes from positions too) plus a raw tail
#: that saturates the reduced budget for many pages. C2K: same turns, a tail that
#: NEVER saturates (every page materializes). C0S: no settled runs at all.
_DEFER_SHAPES: dict[str, tuple[int, int, int]] = {
    "main": (14, 300, 40_000),
    "c2k": (14, 20, 4 * 1024 * 1024),
    "c0s": (0, 300, 40_000),
}


def _defer_fixture(root: Path, shape: str) -> tuple[Path, str]:
    settled_turns, tail_pairs, _budget = _DEFER_SHAPES[shape]
    sid = f"sess-defer-{shape}"
    sdir = _write_session_journal(
        root, sid, _defer_lines(settled_turns=settled_turns, tail_pairs=tail_pairs)
    )
    _build_index_and_companion(root, sid)
    return sdir, sid


def _page_json(res: condensed_reader.CondensedPageResult) -> str:
    from dataclasses import asdict

    data = asdict(res)
    data["journal_generation"] = None
    return json.dumps(data, sort_keys=True, default=repr)


def _force_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable both deferrals, retaining the same oracle on pre-optimization bases."""
    orig = index_read_model.condensed_window

    def _eager(*a: Any, **kw: Any) -> index_read_model.Result:
        kw.pop("defer_older_runs", None)
        kw.pop("raw_batch_rows", None)
        return orig(*a, **kw)

    monkeypatch.setattr(index_read_model, "condensed_window", _eager)


def _cold_reset() -> None:
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    page_cache.reset_page_cache()
    replay_cache.replay_cache().clear()


def _defer_walk(
    sdir: Path,
    sid: str,
    *,
    budget: int,
    display_mode: Any = "by-turn",
    hide: bool = False,
    order: str = "none",
    cold: bool = False,
    newest_id: str = "",
) -> list[str]:
    """Snapshot plus every ``before_id`` page until exhausted, serialized."""
    pages: list[str] = []
    loaded: list[str] = []
    before: str | None = None
    for _ in range(400):
        if cold:
            _cold_reset()
        order_ids: list[str] | None = None
        if before is not None and order == "batch":
            # Client-shaped: already-loaded ids, newest page first, capped.
            order_ids = list(reversed(loaded))[:127]
        elif before is not None and order == "single":
            order_ids = [newest_id]
        res = condensed_reader.read_condensed_page(
            sdir,
            before_id=before,
            limit_turns=12,
            display_mode=display_mode,
            hide_cross_session=hide,
            session_id=sid,
            journal_order=order != "none",
            order_ids=order_ids,
            max_wire_bytes=budget,
        )
        pages.append(_page_json(res))
        loaded.extend(str(e["id"]) for e in res.entries)
        if not res.has_more or res.next_before_id is None:
            return pages
        assert res.next_before_id != before
        before = res.next_before_id
    raise AssertionError("pagination did not terminate")


@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("shape", ["main", "c2k", "c0s"])
def test_defer_older_runs_full_walks_byte_identical_to_eager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, cold: bool
) -> None:
    """Every page of every walk (modes x hide x order) serializes identically."""
    sdir, sid = _defer_fixture(tmp_path, shape)
    budget = _DEFER_SHAPES[shape][2]
    newest_id = json.loads((sdir / TRANSCRIPT_FILENAME).read_bytes().splitlines()[-1])["id"]
    monkeypatch.setattr(condensed_reader, "read_condensed_tail_streaming", _no_streaming)
    combos = [
        (mode, hide, order)
        for mode in ("by-turn", "by-response")
        for hide in (False, True)
        for order in ("none", "batch", "single")
    ]
    deferred_walks = {
        c: _defer_walk(
            sdir,
            sid,
            budget=budget,
            display_mode=c[0],
            hide=c[1],
            order=c[2],
            cold=cold,
            newest_id=newest_id,
        )
        for c in combos
    }
    with monkeypatch.context() as m:
        _force_eager(m)
        _cold_reset()
        for c in combos:
            eager = _defer_walk(
                sdir,
                sid,
                budget=budget,
                display_mode=c[0],
                hide=c[1],
                order=c[2],
                cold=cold,
                newest_id=newest_id,
            )
            assert eager == deferred_walks[c], c
    if shape != "c2k":
        assert len(deferred_walks[("by-turn", False, "none")]) > 3, "tail must span pages"


class _DeferCounters:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.decodes = 0
        self.statements: list[str] = []
        self.handles: list[sqlite3.Connection] = []
        self.loads: list[tuple[int, int, str, int]] = []
        self.materialized = 0
        orig_run = index_read_model._condensed_run
        orig_connect = sqlite3.connect
        orig_load = condensed_reader._load_and_strip_span_bounded
        orig_mat = index_read_model.materialize_deferred_runs

        def _run(payload: Any) -> Any:
            self.decodes += 1
            return orig_run(payload)

        def _connect(*a: Any, **kw: Any) -> sqlite3.Connection:
            conn = orig_connect(*a, **kw)
            self.handles.append(conn)
            conn.set_trace_callback(self.statements.append)
            return conn

        def _load(journal: Path, **kw: Any) -> Any:
            self.loads.append((kw["span_lo"], kw["span_hi"], kw["direction"], kw["budget_bytes"]))
            return orig_load(journal, **kw)

        def _mat(deferred: Any) -> Any:
            self.materialized += 1
            return orig_mat(deferred)

        monkeypatch.setattr(index_read_model, "_condensed_run", _run)
        monkeypatch.setattr(sqlite3, "connect", _connect)
        monkeypatch.setattr(condensed_reader, "_load_and_strip_span_bounded", _load)
        monkeypatch.setattr(index_read_model, "materialize_deferred_runs", _mat)

    def reset(self) -> None:
        self.decodes = 0
        self.statements.clear()
        self.handles.clear()
        self.loads.clear()
        self.materialized = 0

    @property
    def in_selects(self) -> int:
        return sum(1 for s in self.statements if "WHERE seq IN (" in s and "FROM nodes" in s)

    @property
    def node_selects(self) -> list[str]:
        return sorted(s for s in self.statements if "FROM nodes" in s)


@pytest.mark.parametrize("before", [None, "gtr-280"])
@pytest.mark.parametrize(
    "shape,budget", [("main", 40_000), ("c0s", 40_000), ("c0s", 200_000), ("c0s", None)]
)
def test_raw_range_sql_tracks_consumed_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: str | None,
    shape: str,
    budget: int | None,
) -> None:
    """The only contiguous node reads are the batches actually pread, not the turn."""
    sdir, sid = _defer_fixture(tmp_path, shape)
    direct = index_read_model.condensed_window(tmp_path, sid, before_id=before).value
    run = direct.runs[-1]
    hi = run.last_seq if before is None else direct.cursor_seq - 1
    assert not run.settled and set(range(run.first_seq, hi + 1)) <= direct.node_ranges.keys()
    assert hi - run.first_seq + 1 > 2 * condensed_reader._RAW_RUN_BATCH_ROWS
    counters = _DeferCounters(monkeypatch)
    preads: list[tuple[int, int]] = []
    orig_pread = condensed_reader._pread_entries_by_seq

    def _pread(journal: Path, ranges: Any, **kw: Any) -> Any:
        preads.append((min(ranges), max(ranges)))
        return orig_pread(journal, ranges, **kw)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _pread)
    monkeypatch.setattr(condensed_reader, "read_condensed_tail_streaming", _no_streaming)

    def _read() -> condensed_reader.CondensedPageResult:
        return condensed_reader.read_condensed_page(
            sdir, before_id=before, session_id=sid, max_wire_bytes=budget, journal_order=True
        )

    got = _read()
    assert got.condensed_state == "indexed"
    batch = condensed_reader._RAW_RUN_BATCH_ROWS
    if budget is None:
        assert not got.has_more
        assert preads == [
            (max(run.first_seq, end - batch + 1), end)
            for end in range(hi, run.first_seq - 1, -batch)
        ]
    else:
        assert got.has_more and got.next_before_id
        # Exercise both budget exits: before opening a reader, and after
        # consuming one additional batch with a third batch still available.
        expected_batches = 1 if budget == 40_000 else 2
        assert preads == [
            (hi - (i + 1) * batch + 1, hi - i * batch) for i in range(expected_batches)
        ]
    assert counters.materialized == 0 and counters.in_selects == 0
    assert len(counters.handles) == (1 if len(preads) == 1 else 2)
    for db in counters.handles:
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")
    selects = [s for s in counters.statements if "SELECT id, seq, byte_start, byte_end" in s]
    assert len(selects) == len(preads)
    for (lo, end), sql in zip(preads, selects, strict=True):
        assert f"WHERE seq BETWEEN {lo} AND {end} " in sql
    checks = [s for s in counters.node_selects if "SELECT 1 FROM nodes" in s]
    assert len(checks) == 1
    assert f"WHERE seq BETWEEN {run.first_seq} AND {preads[0][0] - 1} " in checks[0]
    with monkeypatch.context() as m:
        _force_eager(m)
        counters.reset()
        assert _read() == got
        assert any(
            f"WHERE seq BETWEEN {run.first_seq} AND {hi} " in s for s in counters.node_selects
        )


@pytest.mark.parametrize("race", ["initial_open", "batch_open", "generation", "generation_close"])
def test_raw_range_replacement_never_combines_publications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, race: str
) -> None:
    sdir, sid = _defer_fixture(tmp_path, "c0s")
    path = index_read_model.header(tmp_path, sid).value.path
    opens: list[sqlite3.Connection] = []
    selections: list[Any] = []
    connect = sqlite3.connect
    window = index_read_model.condensed_window

    def _connect(*a: Any, **kw: Any) -> sqlite3.Connection:
        db = connect(*a, **kw)
        if str(a[0]).startswith(path.as_uri()):
            opens.append(db)
            if len(opens) == {"initial_open": 1, "batch_open": 2}.get(race):
                # Same token and bytes, different inode, AFTER SQLite opened it.
                copy = path.with_suffix(".copy")
                copy.write_bytes(path.read_bytes())
                os.replace(copy, path)
        return db

    def _window(*a: Any, **kw: Any) -> index_read_model.Result:
        result = window(*a, **kw)
        selections.append(result.value.raw_ranges)
        return result

    with monkeypatch.context() as m:
        m.setattr(sqlite3, "connect", _connect)
        m.setattr(index_read_model, "condensed_window", _window)
        if race in ("generation", "generation_close"):
            meta = index_read_model._witnessed_meta
            checks = 0

            def _meta(db: sqlite3.Connection) -> Any:
                nonlocal checks
                checks += 1
                signature, generation = meta(db)
                if race == "generation" or checks > 1:
                    generation = "moved"
                return signature, generation

            m.setattr(index_read_model, "_witnessed_meta", _meta)
        got = condensed_reader.read_condensed_page(sdir, session_id=sid, journal_order=True)
    assert got.condensed_state == "indexed" and selections[0] is not None
    if race == "initial_open":
        # Initial select + retry, then one scoped handle for both remaining batches.
        assert len(opens) == 3 and len(selections) == 1
    else:
        assert selections[1:] == [None], "one fresh eager selection, not a partial retry"
    for db in opens:
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")
    _force_eager(monkeypatch)
    assert got == condensed_reader.read_condensed_page(sdir, session_id=sid, journal_order=True)


def test_raw_range_cancellation_closes_batch_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir, sid = _defer_fixture(tmp_path, "c0s")
    counters = _DeferCounters(monkeypatch)
    pread = condensed_reader._pread_entries_by_seq

    def cancel(*a: Any, **kw: Any) -> Any:
        if len(counters.handles) == 2:
            raise asyncio.CancelledError
        return pread(*a, **kw)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", cancel)
    with pytest.raises(asyncio.CancelledError):
        condensed_reader.read_condensed_page(sdir, session_id=sid)
    assert len(counters.handles) == 2
    for db in counters.handles:
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")


@pytest.mark.parametrize(
    "mutation,budget",
    [
        ("DELETE FROM nodes WHERE seq=300", None),  # hole in the second batch
        ("UPDATE nodes SET id=CAST(X'80' AS TEXT) WHERE seq=0", 40_000),
        ("UPDATE nodes SET id=CAST(X'610080' AS TEXT) WHERE seq=0", 40_000),
        ("UPDATE nodes SET byte_start=-1 WHERE seq=0", 40_000),  # never consumed
        ("UPDATE nodes SET byte_end=byte_start WHERE seq=600", 40_000),
    ],
)
def test_raw_range_hole_or_bad_coordinates_keep_eager_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, budget: int | None
) -> None:
    sdir, sid = _defer_fixture(tmp_path, "c0s")
    path = index_read_model.header(tmp_path, sid).value.path
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(mutation).rowcount == 1
        db.commit()
    ti._reset_for_tests()
    got = condensed_reader.read_condensed_page(sdir, session_id=sid, max_wire_bytes=budget)
    assert got.condensed_state == "streaming"
    _force_eager(monkeypatch)
    assert got == condensed_reader.read_condensed_page(sdir, session_id=sid, max_wire_bytes=budget)


def test_raw_range_resident_recovers_unproven_hole_like_eager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "sess-resident-hole"
    lines, _ = _build_unsettled_giant_lines(num_tool_pairs=300, payload_chars=200)
    sdir = _write_session_journal(tmp_path, sid, lines)
    idx = _build_index_and_companion(tmp_path, sid)
    ti._remember(ti._key(tmp_path, sid), idx, None)
    assert ti.resident(tmp_path, sid) is not None
    with closing(sqlite3.connect(index_read_model.header(tmp_path, sid).value.path)) as db:
        assert db.execute("DELETE FROM nodes WHERE seq=300").rowcount == 1
        db.commit()
    with monkeypatch.context() as m:
        _force_eager(m)
        expected = condensed_reader.read_condensed_page(sdir, session_id=sid, journal_order=True)
    assert expected.condensed_state == "indexed"
    assert any(row["journal_seq"] == 300 for row in expected.entries)
    got = condensed_reader.read_condensed_page(sdir, session_id=sid, journal_order=True)
    assert got == expected


def _second_page(sdir: Path, sid: str, budget: int) -> tuple[str, str]:
    """``(snapshot next_before_id, newest raw run's first id)`` for an earlier page."""
    snap = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, session_id=sid, max_wire_bytes=budget
    )
    assert snap.has_more and snap.next_before_id is not None
    return snap.next_before_id, "u-giant"


def test_defer_older_runs_saturated_page_decodes_once_and_skips_older_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir, sid = _defer_fixture(tmp_path, "main")
    budget = _DEFER_SHAPES["main"][2]
    before, _ = _second_page(sdir, sid, budget)
    counters = _DeferCounters(monkeypatch)
    for cold in (True, False):
        if cold:
            _cold_reset()
        counters.reset()
        page = condensed_reader.read_condensed_page(
            sdir, before_id=before, limit_turns=12, session_id=sid, max_wire_bytes=budget
        )
        assert page.condensed_state == "indexed" and page.has_more
        assert counters.decodes == 1, "only the newest selected run is decoded"
        assert counters.in_selects == 0, "older runs' visible/media seqs never selected"
        assert counters.materialized == 0
    # Eager control on the same page: all 12 selected runs decoded, IN-fetched.
    with monkeypatch.context() as m:
        _force_eager(m)
        counters.reset()
        eager = condensed_reader.read_condensed_page(
            sdir, before_id=before, limit_turns=12, session_id=sid, max_wire_bytes=budget
        )
        assert counters.decodes == 12 and counters.in_selects > 0
    assert _page_json(eager) == _page_json(page)


def test_defer_older_runs_unsaturated_page_matches_eager_work_and_loads_newest_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir, sid = _defer_fixture(tmp_path, "c2k")
    counters = _DeferCounters(monkeypatch)

    def _read() -> str:
        return _page_json(
            condensed_reader.read_condensed_page(sdir, limit_turns=12, session_id=sid)
        )

    counters.reset()
    got = _read()
    deferred = (counters.decodes, counters.node_selects, list(counters.loads))
    assert counters.materialized == 1
    with monkeypatch.context() as m:
        _force_eager(m)
        counters.reset()
        want = _read()
        eager = (counters.decodes, counters.node_selects, list(counters.loads))
    assert got == want
    assert deferred == eager, "same decodes, same node SQL, same raw loads"
    newest_loads = [ld for ld in deferred[2] if ld[2] == "backward"]
    assert len(newest_loads) == 1, "the newest raw run is loaded once, never reloaded"


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_defer_older_runs_exact_saturation_uses_logical_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delta: int
) -> None:
    """The newest raw run's stripped bytes EXACTLY at, one under and one over the
    budget: flags, ``has_more``, ``next_before_id`` and omitted flags match eager."""
    sid = "sess-defer-exact"
    sdir = _write_session_journal(
        tmp_path, sid, _defer_lines(settled_turns=3, tail_pairs=20, payload_chars=200)
    )
    _build_index_and_companion(tmp_path, sid)
    observed: list[tuple[int, int, bool]] = []
    orig_load = condensed_reader._load_and_strip_span_bounded

    def _load(journal: Path, **kw: Any) -> Any:
        out = orig_load(journal, **kw)
        observed.append((kw["budget_bytes"], out[3], out[4]))
        return out

    monkeypatch.setattr(condensed_reader, "_load_and_strip_span_bounded", _load)
    # Same options as the budgeted reads below: ``journal_order`` changes wire bytes.
    condensed_reader.read_condensed_page(sdir, limit_turns=12, session_id=sid, journal_order=True)
    raw_bytes = observed[0][1]
    assert observed[0][2] is False, "whole newest run fits the default budget"
    budget = raw_bytes + delta

    observed.clear()
    mats: list[int] = []
    orig_mat = index_read_model.materialize_deferred_runs
    monkeypatch.setattr(
        index_read_model,
        "materialize_deferred_runs",
        lambda d: (mats.append(1), orig_mat(d))[1],
    )
    got = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, session_id=sid, max_wire_bytes=budget, journal_order=True
    )
    if delta == 0:
        # The edge itself: the run fits exactly (no omitted rows), so only the
        # logical ``idx > 0`` test can (and must) saturate, as eager does.
        assert observed[0] == (budget, budget, False)
        assert mats == [] and got.has_more
    elif delta == 1:
        # Budget-aware tail suffix: the newest older run's cost already fills the
        # one remaining byte, so older runs are skipped without eager
        # materialization (the page must still match the eager oracle below).
        assert mats == []
    with monkeypatch.context() as m:
        _force_eager(m)
        want = condensed_reader.read_condensed_page(
            sdir, limit_turns=12, session_id=sid, max_wire_bytes=budget, journal_order=True
        )
    assert (got.has_more, got.next_before_id, got.has_newer) == (
        want.has_more,
        want.next_before_id,
        want.has_newer,
    )
    assert _page_json(got) == _page_json(want)


def test_defer_older_runs_tail_budget_skips_older_runs_that_cannot_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A compact first-paint tail budget stops decoding once the newer runs fill it.

    Six settled turns sit behind a tiny raw tail, so the newest raw run alone
    does not saturate the budget: the budget-aware tail suffix must decode/pread
    only the newest older runs whose wire cost reaches the budget, skip the rest,
    and still serve bytes identical to the eager assembly.
    """
    sid = "sess-defer-tail-suffix"
    sdir = _write_session_journal(
        tmp_path, sid, _defer_lines(settled_turns=14, tail_pairs=2, payload_chars=600)
    )
    _build_index_and_companion(tmp_path, sid)
    budget = 15_000
    counters = _DeferCounters(monkeypatch)
    got = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, session_id=sid, max_wire_bytes=budget
    )
    deferred = (counters.decodes, counters.materialized)
    assert got.condensed_state == "indexed" and got.has_more
    with monkeypatch.context() as m:
        _force_eager(m)
        counters.reset()
        want = condensed_reader.read_condensed_page(
            sdir, limit_turns=12, session_id=sid, max_wire_bytes=budget
        )
        eager = (counters.decodes, counters.materialized)
    assert _page_json(got) == _page_json(want)
    assert deferred[1] == 0, "the tail suffix never calls the eager materializer"
    assert deferred[0] < eager[0], "older deferred runs were not decoded"


@pytest.mark.parametrize("older_turns", [0, 2])
@pytest.mark.parametrize("order", [False, True])
def test_deferred_tail_suffix_trims_giant_settled_run_to_fitting_items(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    older_turns: int,
    order: bool,
) -> None:
    """A giant settled run behind a small unsettled tail is never read in full.

    The newest deferred run alone fills the remaining page budget, so the
    budget-aware tail suffix trims it to the newest items that can still enter
    ``_bound_condensed_page`` instead of preading/stripping its whole visible
    set; the served page stays byte-identical to the eager assembly (including
    the single-deferred-run shape, where ``older_turns == 0``).
    """
    sid = f"sess-defer-tail-trim-{older_turns}-{int(order)}"
    lines: list[bytes] = []
    for t in range(older_turns):
        lines.extend(_defer_settled_turn(t, groups=1, base_ts=1_700_000_000.0))
    lines.extend(_defer_settled_turn(older_turns, groups=150, base_ts=1_700_000_000.0))
    tail, _ = _build_unsettled_giant_lines(
        num_tool_pairs=1,
        payload_chars=120,
        base_ts=1_700_000_000.0 + (older_turns + 5) * 1000.0,
    )
    lines.extend(tail)
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)

    stripped_rows = 0
    pread_rows = 0
    orig_strip = condensed_reader._strip_and_clip_entries
    orig_pread = condensed_reader._pread_entries_by_seq

    def _strip(raw_entries: Any, **kw: Any) -> Any:
        nonlocal stripped_rows
        stripped_rows += len(raw_entries)
        return orig_strip(raw_entries, **kw)

    def _pread(journal: Path, ranges_by_seq: Any, **kw: Any) -> Any:
        nonlocal pread_rows
        pread_rows += len(ranges_by_seq)
        return orig_pread(journal, ranges_by_seq, **kw)

    monkeypatch.setattr(condensed_reader, "_strip_and_clip_entries", _strip)
    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _pread)
    budget = 8_000
    got = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        session_id=sid,
        max_wire_bytes=budget,
        journal_order=order,
    )
    assert got.condensed_state == "indexed" and got.has_more
    trimmed_stripped, trimmed_pread = stripped_rows, pread_rows
    with monkeypatch.context() as m:
        _force_eager(m)
        # Also disable the settled-run bound (deferred tail-suffix trim and the
        # older-run seqs walk) so the control is the untrimmed eager assembly.
        m.setattr(condensed_reader, "_settled_run_tail_cost", lambda *a, **k: (0, None))
        stripped_rows = 0
        pread_rows = 0
        want = condensed_reader.read_condensed_page(
            sdir,
            limit_turns=12,
            session_id=sid,
            max_wire_bytes=budget,
            journal_order=order,
        )
    assert _page_json(got) == _page_json(want)
    # The giant settled run holds 153 visible entries + 150 segments; the eager
    # assembly preads/strips every visible entry of it, while the trimmed read
    # only touches the newest batch that can still fit the 8 KiB page.
    assert stripped_rows >= 150
    assert trimmed_stripped < stripped_rows // 2
    assert trimmed_pread < pread_rows // 2


@pytest.mark.parametrize("race", ["delete", "replace", "generation"])
def test_defer_older_runs_witness_race_redoes_once_eagerly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, race: str
) -> None:
    sdir, sid = _defer_fixture(tmp_path, "c2k")
    calls: list[tuple[bool, Any]] = []
    orig_window = index_read_model.condensed_window
    orig_mat = index_read_model.materialize_deferred_runs

    def _window(*a: Any, **kw: Any) -> index_read_model.Result:
        res = orig_window(*a, **kw)
        calls.append((bool(kw.get("defer_older_runs")), res.value))
        return res

    def _mat(deferred: Any) -> Any:
        path = deferred.witness.path
        if race == "delete":
            os.unlink(path)
        elif race == "replace":
            copy = path.with_name(path.name + ".copy")
            copy.write_bytes(path.read_bytes())
            os.replace(copy, path)
        else:
            deferred = replace(
                deferred, witness=replace(deferred.witness, journal_generation="moved")
            )
        return orig_mat(deferred)

    monkeypatch.setattr(index_read_model, "condensed_window", _window)
    monkeypatch.setattr(index_read_model, "materialize_deferred_runs", _mat)
    streamed: list[int] = []
    orig_stream = condensed_reader.read_condensed_tail_streaming

    def _stream(*a: Any, **kw: Any) -> Any:
        streamed.append(1)
        return orig_stream(*a, **kw)

    monkeypatch.setattr(condensed_reader, "read_condensed_tail_streaming", _stream)
    got = condensed_reader.read_condensed_page(
        sdir, limit_turns=12, session_id=sid, journal_order=True
    )
    assert [c[0] for c in calls] == [True, False], "exactly one eager redo"
    if race != "delete":
        redo = calls[1][1]
        assert isinstance(redo, index_read_model.CondensedWindowSelection)
        assert redo.deferred_older is None
        assert streamed == [], "a lost witness alone never falls to cold streaming"
        assert got.condensed_state == "indexed"
        assert got.journal_generation == redo.journal_generation
        assert got.source_signature == redo.source
    # Identical to a clean eager read of the same (post-race) state.
    with monkeypatch.context() as m:
        m.setattr(index_read_model, "materialize_deferred_runs", orig_mat)
        _force_eager(m)
        want = condensed_reader.read_condensed_page(
            sdir, limit_turns=12, session_id=sid, journal_order=True
        )
    assert _page_json(got) == _page_json(want)


@pytest.mark.parametrize("resident", [True, False])
@pytest.mark.parametrize("exc", [ValueError, sqlite3.OperationalError])
def test_defer_older_runs_materialize_error_takes_eager_select_error_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: type[Exception], resident: bool
) -> None:
    """An error decoding/fetching the older runs lands where the same error inside the
    eager selector lands (``Result("corrupt")`` -> resident index, else streaming)."""
    sdir, sid = _defer_fixture(tmp_path, "c2k")
    ti._reset_for_tests()
    if resident:
        idx = ti.refresh_index(tmp_path, sid)
        assert idx is not None
        ti._remember(ti._key(tmp_path, sid), idx, None)
        assert ti.resident(tmp_path, sid) is not None
    orig_fetch = index_read_model._fetch_run_ranges

    def _fetch(db: Any, runs: Any, **kw: Any) -> Any:
        runs = list(runs)
        if any(r.settled for r in runs):
            raise exc("synthetic older-run failure")
        return orig_fetch(db, runs, **kw)

    monkeypatch.setattr(index_read_model, "_fetch_run_ranges", _fetch)
    routes: list[str] = []
    orig_stream = condensed_reader.read_condensed_tail_streaming

    def _stream(*a: Any, **kw: Any) -> Any:
        routes.append("streaming")
        return orig_stream(*a, **kw)

    monkeypatch.setattr(condensed_reader, "read_condensed_tail_streaming", _stream)
    got = condensed_reader.read_condensed_page(sdir, limit_turns=12, session_id=sid)
    got_routes = list(routes)
    routes.clear()
    with monkeypatch.context() as m:
        _force_eager(m)
        want = condensed_reader.read_condensed_page(sdir, limit_turns=12, session_id=sid)
    assert got_routes == routes == ([] if resident else ["streaming"])
    assert got.condensed_state == want.condensed_state
    assert _page_json(got) == _page_json(want)


def test_defer_older_runs_unchanged_paths_never_defer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``around_id`` stays eager; ``is_prefix=True`` and settled plain tails
    now defer older runs via PK-only deferral with exact parity to eager."""
    selections: list[Any] = []
    orig_window = index_read_model.condensed_window

    def _window(*a: Any, **kw: Any) -> index_read_model.Result:
        res = orig_window(*a, **kw)
        selections.append(res.value)
        return res

    monkeypatch.setattr(index_read_model, "condensed_window", _window)

    def _both(
        sdir: Path,
        sid: str,
        *,
        expect_deferred: bool = False,
        expect_raw_ranges: bool = False,
        **kw: Any,
    ) -> None:
        selections.clear()
        got = condensed_reader.read_condensed_page(sdir, limit_turns=12, session_id=sid, **kw)
        assert selections and all(
            (
                (getattr(s, "deferred_older", None) is not None)
                if expect_deferred
                else (getattr(s, "deferred_older", None) is None)
            )
            and (
                (getattr(s, "raw_ranges", None) is not None)
                if expect_raw_ranges
                else (getattr(s, "raw_ranges", None) is None)
            )
            for s in selections
        ), kw
        with monkeypatch.context() as m:
            _force_eager(m)
            want = condensed_reader.read_condensed_page(sdir, limit_turns=12, session_id=sid, **kw)
        assert _page_json(got) == _page_json(want)

    sdir, sid = _defer_fixture(tmp_path, "main")
    _both(sdir, sid, around_id="gtr-150", max_wire_bytes=40_000)
    _both(sdir, sid, around_id="dtr-3-1-0")
    # Append-prefix: rows appended after the publication (same inode). Phase 14
    # defers older runs AND enables tail-only ``raw_ranges`` on unsettled tail
    # runs under ``is_prefix=True``, with exact parity and strictly fewer decodes.
    with (sdir / TRANSCRIPT_FILENAME).open("ab") as fh:
        fh.write(
            _entry_line(
                "appended-1",
                1_800_000_000.0,
                "message",
                {"role": "assistant", "content": [{"type": "text", "text": "late"}]},
            )
        )
    with monkeypatch.context() as bound_ctx:
        bound_ctx.setattr(condensed_reader, "_APPEND_REPROJECT_MAX_ROWS", 10**9)
        counters = _DeferCounters(bound_ctx)
        _both(sdir, sid, expect_deferred=True, expect_raw_ranges=True, max_wire_bytes=40_000)
        assert selections[0].is_prefix and selections[0].deferred_older.witness.is_prefix
        counters.reset()
        condensed_reader.read_condensed_page(
            sdir, limit_turns=12, session_id=sid, max_wire_bytes=40_000
        )
        assert counters.decodes == 1, "is_prefix saturated tail decodes only the newest run"
        _both(
            sdir,
            sid,
            expect_deferred=True,
            expect_raw_ranges=True,
            live=True,
            max_wire_bytes=40_000,
        )
    assert selections[0].is_prefix
    # A settled newest run on a plain tail read now defers older runs too (with
    # and without ``force_tail_raw``), matching eager byte-for-byte.
    sid2 = "sess-defer-settled"
    sdir2 = _write_session_journal(tmp_path, sid2, _defer_lines(settled_turns=14, tail_pairs=0))
    _build_index_and_companion(tmp_path, sid2)
    _both(sdir2, sid2, expect_deferred=True)
    _both(sdir2, sid2, expect_deferred=True, live=True)


def test_defer_older_runs_settled_newest_decodes_exactly_like_eager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1 (#5270): a settled newest run must not be decoded twice.

    Asking to defer decodes the newest run to test ``settled``; when it IS settled
    (every ordinary settled-tail open, and every page past a raw tail) that decode
    must be reused, so the read costs exactly the eager path's decodes (N, not N+1).
    """
    sid = "sess-defer-settled-count"
    sdir = _write_session_journal(tmp_path, sid, _defer_lines(settled_turns=14, tail_pairs=0))
    _build_index_and_companion(tmp_path, sid)
    counters = _DeferCounters(monkeypatch)

    def _decodes(**kw: Any) -> tuple[int, str]:
        counters.reset()
        page = condensed_reader.read_condensed_page(sdir, limit_turns=12, session_id=sid, **kw)
        return counters.decodes, _page_json(page)

    for kw in ({}, {"live": True}):
        deferred_n, deferred_json = _decodes(**kw)
        with monkeypatch.context() as m:
            _force_eager(m)
            eager_n, eager_json = _decodes(**kw)
        assert deferred_json == eager_json
        assert eager_n == 12 and deferred_n == eager_n, (kw, deferred_n, eager_n)

    snap = condensed_reader.read_condensed_page(sdir, limit_turns=2, session_id=sid)
    assert snap.next_before_id is not None
    deferred_n, deferred_json = _decodes(before_id=snap.next_before_id)
    with monkeypatch.context() as m:
        _force_eager(m)
        eager_n, eager_json = _decodes(before_id=snap.next_before_id)
    assert deferred_json == eager_json
    assert deferred_n == eager_n, (deferred_n, eager_n)


@pytest.mark.parametrize("variant", ["adj", "corrupt_line"])
def test_defer_older_runs_replay_and_corrupt_holes_match_eager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """A #5268 witnessed replay hole stays indexed; a corrupt hole keeps streaming."""
    lines, hole, _ = _replay_hole_lines("adj")
    sid = f"sess-defer-hole-{variant}"
    sdir = _build_replay_companion(tmp_path, sid, lines, build="full", hole=hole)
    journal = sdir / TRANSCRIPT_FILENAME
    if variant == "corrupt_line":
        start = sum(len(ln) for ln in lines[:hole])
        old = lines[hole]
        new = old.replace(b"Check staging", b"Check stagINg", 1)
        assert len(new) == len(old) and new != old
        st = journal.stat()
        with journal.open("r+b") as fh:
            fh.seek(start)
            fh.write(new)
        os.utime(journal, ns=(st.st_atime_ns, st.st_mtime_ns))
    else:
        monkeypatch.setattr(condensed_reader, "read_condensed_tail_streaming", _no_streaming)
    for budget in (6_000, 40_000):
        for hide in (False, True):
            got = _defer_walk(
                sdir, sid, budget=budget, hide=hide, order="single", newest_id=_REPLAY_PEER_ID
            )
            with monkeypatch.context() as m:
                _force_eager(m)
                want = _defer_walk(
                    sdir, sid, budget=budget, hide=hide, order="single", newest_id=_REPLAY_PEER_ID
                )
            assert got == want, (budget, hide)
            states = {json.loads(p)["condensed_state"] for p in got}
            if variant == "corrupt_line":
                # Pages reaching the corrupt hole keep the cold-streaming route.
                assert "streaming" in states
            else:
                assert states == {"indexed"}


def test_condensed_provider_only_transcript_matches_base_entry_count_without_null_tombstones(
    tmp_path: Path,
) -> None:
    """Provider-only turns never trim extra entries or emit durable None tombstones."""
    from local_operator.session.row_clip import wire_size

    sdir = tmp_path / "sess-provider-only"
    sdir.mkdir()
    card = '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}\n```'
    base_ts = 1_700_000_000.0
    lines: list[bytes] = []
    assistant_ids: list[str] = []
    for turn in range(4):
        t = base_ts + turn * 100.0
        lines.append(
            _entry_line(
                f"u-{turn}",
                t,
                "message",
                {"role": "user", "content": [{"type": "text", "text": f"Check Notion {turn}"}]},
            )
        )
        source = f"Sign in for turn {turn}.\n\n{card}\nRetry."
        visible = (
            f"Sign in for turn {turn}.\n\nOpen Settings \u2192 Integrations to log in.\n\nRetry."
        )
        aid = f"a-{turn}"
        assistant_ids.append(aid)
        lines.append(
            TranscriptEntry(
                id=aid,
                ts=t + 1.0,
                type="message",
                payload={"role": "assistant", "content": [{"type": "text", "text": visible}]},
                inline_ui_source_version=1,
                inline_ui_source_blocks=((0, source),),
            )
            .to_json()
            .encode("utf-8")
            + b"\n"
        )
    (sdir / TRANSCRIPT_FILENAME).write_bytes(b"".join(lines))

    roomy_base = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=4,
        session_id="sess-provider-only",
        inline_ui=True,
        inline_ui_provider_login=False,
    )
    roomy_capable = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=4,
        session_id="sess-provider-only",
        inline_ui=True,
        inline_ui_provider_login=True,
    )
    assert len(roomy_base.entries) == 8
    assert [e["id"] for e in roomy_capable.entries] == [e["id"] for e in roomy_base.entries]
    assert roomy_base.inline_ui is None
    assert roomy_capable.inline_ui is not None
    assert set(roomy_capable.inline_ui["messages"]) == set(assistant_ids)

    # Set max_wire_bytes tight enough to fit all 4 turns for base, while leaving
    # less headroom than a 4-row null-retraction envelope (~80 bytes), proving
    # base and capable keep the exact same 8 entries with zero durable tombstones.
    base_overhead = condensed_reader._condensed_page_base_wire_bytes(
        condensed_state=roomy_base.condensed_state,
        journal_order=False,
        include_ordinals=False,
        journal_generation=None,
        requested_ordinals={},
        missing_ids=[],
        max_id_wire_len=max(wire_size(e["id"]) for e in roomy_base.entries),
    )
    base_entries_bytes = base_overhead + sum(wire_size(e) + 1 for e in roomy_base.entries)
    tight_budget = base_entries_bytes + 8
    tight_base = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=4,
        session_id="sess-provider-only",
        inline_ui=True,
        inline_ui_provider_login=False,
        max_wire_bytes=tight_budget,
    )
    tight_capable = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=4,
        session_id="sess-provider-only",
        inline_ui=True,
        inline_ui_provider_login=True,
        max_wire_bytes=tight_budget,
    )
    assert len(tight_base.entries) == 8
    assert len(tight_capable.entries) == len(tight_base.entries)
    assert [e["id"] for e in tight_capable.entries] == [e["id"] for e in tight_base.entries]
    assert tight_base.inline_ui is None
    if tight_capable.inline_ui is not None:
        assert all(v is not None for v in tight_capable.inline_ui["messages"].values())
    else:
        assert tight_capable.inline_ui is None

    # History span must also never emit stray durable None rows when provider
    # cards do not fit inside ``max_bytes``.
    roomy_span = condensed_reader.read_history_span(
        sdir,
        from_id="u-0",
        to_id="a-3",
        session_id="sess-provider-only",
        inline_ui=True,
        inline_ui_provider_login=True,
        max_bytes=64 * 1024,
    )
    assert roomy_span.inline_ui is not None
    assert set(roomy_span.inline_ui["messages"]) == set(assistant_ids)

    base_span = condensed_reader.read_history_span(
        sdir,
        from_id="u-0",
        to_id="a-3",
        session_id="sess-provider-only",
        inline_ui=True,
        inline_ui_provider_login=False,
        max_bytes=64 * 1024,
    )
    assert base_span.inline_ui is None
    span_base_bytes = wire_size(
        {
            "entries": base_span.entries,
            "has_more_in_span": base_span.has_more_in_span,
            "next_after_id": base_span.next_after_id,
            "remaining_rows": base_span.remaining_rows,
            "journal_generation": base_span.journal_generation,
            "journal_order_state": base_span.journal_order_state,
        }
    )
    tight_span = condensed_reader.read_history_span(
        sdir,
        from_id="u-0",
        to_id="a-3",
        session_id="sess-provider-only",
        inline_ui=True,
        inline_ui_provider_login=True,
        max_bytes=max(condensed_reader.SPAN_MIN_MAX_BYTES, span_base_bytes),
    )
    if tight_span.inline_ui is not None:
        assert all(v is not None for v in tight_span.inline_ui["messages"].values())


def test_first_paint_snapshot_wire_cap_is_capped_and_paginates_the_rest(tmp_path: Path) -> None:
    """The first-paint condensed snapshot page is capped at
    ``CONDENSED_SNAPSHOT_MAX_WIRE_BYTES`` (256 KiB), NOT the 1.5 MiB
    ``OPEN_FRAME_MAX_BYTES`` ceiling, and tells the renderer so via
    ``has_more`` / ``next_before_id``.

    WHAT IT PINS. The snapshot frame is the one a desktop click waits on: a
    12-turn condensed page of a tool-heavy journal measured 679 rows / 1.44 MB
    of wire bytes, 145-192 ms of CPU for the read alone (0.6-1.5 s wall on a
    loaded host) and the renderer then parses and paints the same 1.4 MB. The
    snapshot keeps the newest rows, forces ``has_more``, anchors
    ``next_before_id`` on the earliest surviving row, and leaves the rest to
    ordinary ``/history`` paging, which keeps its own 4 MiB budget.
    """
    from local_operator.session import open_frame
    from local_operator.session.row_clip import wire_size

    assert condensed_reader.CONDENSED_SNAPSHOT_MAX_WIRE_BYTES < open_frame.OPEN_FRAME_MAX_BYTES

    # 12 settled turns of a 30 KB answer each: ~360 KB of paintable rows, well
    # past the 256 KiB first-paint budget but far below the 4 MiB /history one.
    lines: list[bytes] = []
    expected_ids: list[str] = []
    base = 1_700_200_000.0
    for turn in range(12):
        t = base + turn * 100.0
        lines.append(
            _entry_line(
                f"u-{turn}",
                t,
                "message",
                {"role": "user", "content": [{"type": "text", "text": f"ask {turn}"}]},
            )
        )
        lines.append(
            _entry_line(
                f"ans-{turn}",
                t + 3.0,
                "message",
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"ans {turn} " + "a" * 30_000}],
                },
            )
        )
        lines.append(
            _entry_line(
                f"att-end-{turn}",
                t + 3.5,
                "custom",
                {
                    "custom_type": "completion_attention",
                    "details": {"anchor": f"ans-{turn}", "kind": "closed"},
                },
            )
        )
        expected_ids.extend([f"u-{turn}", f"ans-{turn}", f"att-end-{turn}"])

    sid = "sess-first-paint-cap"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    snap = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert snap.condensed_state == "indexed"
    snap_wire = wire_size(_wire_history_page_dict(snap, journal_order=True))
    assert snap_wire <= condensed_reader.CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
    assert snap.has_more is True
    admitted = [e["id"] for e in snap.entries]
    assert admitted and admitted[-1] == expected_ids[-1]  # the newest row is kept
    assert snap.next_before_id == admitted[0]  # earliest surviving row anchors the cursor
    assert len(admitted) < len(expected_ids)  # older rows moved to /history

    # /history keeps its own (4 MiB) budget and admits what the snapshot omitted.
    hist = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=False,
    )
    hist_wire = wire_size(_wire_history_page_dict(hist, journal_order=True))
    assert hist_wire <= condensed_reader.CONDENSED_HISTORY_MAX_WIRE_BYTES
    assert len(hist.entries) > len(admitted)
    assert hist_wire > condensed_reader.CONDENSED_SNAPSHOT_MAX_WIRE_BYTES

    # Walking the snapshot's cursor back the way the renderer pages — /history
    # pages with the 4 MiB history budget, not the first-paint snapshot one —
    # recovers every row, once, in order.
    seen = list(admitted)
    cursor: str | None = snap.next_before_id
    for _ in range(12):
        if cursor is None:
            break
        page = condensed_reader.read_condensed_page(
            sdir,
            before_id=cursor,
            limit_turns=12,
            live=True,
            session_id=sid,
            journal_order=True,
            snapshot_budget=False,
        )
        ids = [e["id"] for e in page.entries]
        assert ids and ids[-1] != cursor
        seen = ids + seen
        cursor = page.next_before_id if page.has_more else None
    assert seen == expected_ids


def _live_tail_lines(pairs: int, payload: str, *, start_ts: float = 1_700_000_000.0) -> list[bytes]:
    lines: list[bytes] = [
        _entry_line(
            "u-live",
            start_ts,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "go"}]},
        ),
        _entry_line(
            "att-live",
            start_ts + 0.05,
            "custom",
            {"custom_type": "attention_started", "details": {"turn": 0}},
        ),
    ]
    for k in range(pairs):
        cid = f"call-live-{k}"
        lines.append(
            _entry_line(
                f"ac-live-{k}",
                start_ts + 1.0 + k * 2.0,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": cid, "name": "bash", "arguments": {"op": "run"}}],
                },
            )
        )
        lines.append(
            _entry_line(
                f"tr-live-{k}",
                start_ts + 2.0 + k * 2.0,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": "bash",
                    "content": [{"type": "text", "text": payload}],
                    "is_error": False,
                },
            )
        )
        if k % 9 == 0:
            lines.append(
                _entry_line(
                    f"att-mid-{k}",
                    start_ts + 2.5 + k * 2.0,
                    "custom",
                    {"custom_type": "attention_started", "details": {"turn": k + 1}},
                )
            )
    return lines


def test_bounded_raw_live_tail_matches_generic_path_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bounded raw live-tail fast path is byte-identical to the generic walk."""
    sid = "a1b2c3d4e5f6"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True)
    payload = "x" * 6000
    (sdir / TRANSCRIPT_FILENAME).write_bytes(b"".join(_live_tail_lines(60, payload)))
    kwargs: dict[str, Any] = dict(
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        supplements=True,
        diff_bindings=False,
        snapshot_budget=True,
        max_wire_bytes=None,
    )
    calls: list[bool] = []
    real_fast = condensed_reader._bounded_raw_tail_snapshot

    def spy_fast(*args: Any, **k: Any) -> Any:
        out = real_fast(*args, **k)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", spy_fast)
    fast = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert calls and any(calls), "fast bounded raw-tail path was not exercised"
    assert fast.condensed_state == "streaming"
    assert fast.has_more is True
    ids = [row["id"] for row in fast.entries]
    assert ids and len(ids) == len(set(ids))
    ts = [row["ts"] for row in fast.entries]
    assert ts == sorted(ts), "kept rows are not in chronological order"
    # An invocation marker inside the kept tail must stamp the same flags.
    assert any(row.get("invocation_start") is True for row in fast.entries)

    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", lambda *a, **k: None)
    generic = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert fast == generic


def test_append_prefix_live_tail_bailout_skips_full_suffix_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale companion past the re-projection bound answers without parsing the suffix."""
    sid = "b1c2d3e4f5a6"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True)
    old_lines: list[bytes] = [
        _entry_line(
            "u-old",
            1_700_000_000.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "old"}]},
        )
    ]
    ts = 1_700_000_001.0
    for k in range(140):
        cid = f"call-old-{k}"
        old_lines.append(
            _entry_line(
                f"ac-old-{k}",
                ts + k * 2.0,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": cid, "name": "bash", "arguments": {"op": "run"}}],
                },
            )
        )
        old_lines.append(
            _entry_line(
                f"tr-old-{k}",
                ts + k * 2.0 + 0.5,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": "bash",
                    "content": [{"type": "text", "text": f"out {k}"}],
                    "is_error": False,
                },
            )
        )
    old_lines.append(
        _entry_line(
            "ans-old",
            ts + 400.0,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
        )
    )
    old_lines.append(
        _entry_line(
            "ca-old",
            ts + 401.0,
            "custom",
            {
                "custom_type": "completion_attention",
                "details": {"anchor": "ans-old", "kind": "closed"},
            },
        )
    )
    journal = sdir / TRANSCRIPT_FILENAME
    journal.write_bytes(b"".join(old_lines))
    idx = ti.refresh_index(tmp_path, sid)
    assert idx is not None
    assert index_read_model.publish(tmp_path, sid, idx)
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    # Append a new live active run after the settled long companion tail.
    with journal.open("ab") as handle:
        handle.write(b"".join(_live_tail_lines(60, "y" * 6000, start_ts=ts + 500.0)))

    def no_suffix_parse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("full appended-suffix parse must be skipped for the bailout page")

    monkeypatch.setattr(condensed_reader, "_read_appended_suffix", no_suffix_parse)
    kwargs: dict[str, Any] = dict(
        limit_turns=12,
        live=True,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
        max_wire_bytes=None,
    )
    fast = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert fast.condensed_state == "streaming"
    assert fast.has_more is True and fast.source_signature is not None
    ids = [row["id"] for row in fast.entries]
    assert ids and len(ids) == len(set(ids))
    assert any(i.startswith("tr-live-") for i in ids)

    # Forced generic path (no fast page anywhere) must produce the same page.
    monkeypatch.undo()
    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", lambda *a, **k: None)
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    generic = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert fast == generic


def test_bounded_raw_tail_honors_wall_deadline_in_inner_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bounded fast path shares the generic walk's fake-clock deadline stop."""
    sid = "a1da00000013"
    sdir = tmp_path / sid
    sdir.mkdir()
    big = "B" * 70_000
    lines = [
        json.dumps(
            {
                "id": f"e{i}",
                "ts": float(1000 + i),
                "type": "message",
                "payload": {
                    "role": "tool_result",
                    "tool_call_id": f"t{i}",
                    "tool_name": "sh",
                    "content": [{"type": "text", "text": big}],
                    "is_error": False,
                },
            }
        )
        + "\n"
        for i in range(6)
    ]
    (sdir / TRANSCRIPT_FILENAME).write_text("".join(lines), encoding="utf-8")

    calls = 0

    def _fake_monotonic() -> float:
        nonlocal calls
        calls += 1
        return 100.0 if calls <= 1 else 200.0

    entered: list[Any] = []
    real_fast = condensed_reader._bounded_raw_tail_snapshot

    def spy_fast(*args: Any, **kwargs: Any) -> Any:
        out = real_fast(*args, **kwargs)
        entered.append(out)
        return out

    monkeypatch.setattr(condensed_reader.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", spy_fast)
    res = condensed_reader.read_condensed_tail_streaming(
        sdir, limit_turns=40, max_seconds=0.05, live=True
    )
    # The fast path was entered for this live snapshot-shaped tail read and
    # declined via the wall deadline; the generic walker then stopped at the
    # same deadline sample with the wall_budget_hit flag set.
    assert entered == [None]
    assert res.wall_budget_hit is True
    assert len(res.entries) <= 1


def test_cold_append_prefix_settled_large_run_new_turn_and_metadata_skip_path3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 1a: cold append-prefix with settled >256-row last run stays indexed.

    Both (i) a new settled turn (optionally preceded by silent metadata) and
    (ii) a pure non-structural custom suffix leave ``runs[-1]`` unchanged, so
    a cold open partitions only ``suffix_entries`` in O(suffix) instead of
    bailing out to Path 3 streaming, with 100% byte-identical output.
    """
    lines: list[bytes] = []
    # Turn 0 has >256 rows (100 tool calls -> 304 rows) and is settled.
    lines.extend(_build_turn_lines(0, num_tools=100))
    sid = "sess-cold-append-1a"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    journal = sdir / TRANSCRIPT_FILENAME

    # Case (ii): pure non-structural custom suffix (unanchored completion_attention
    # + disabled supplement_v1) on a cold open must leave runs[-1] untouched.
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "meta-ca-unanchored",
                1_700_050_000.0,
                "custom",
                {"custom_type": "completion_attention", "details": {"kind": "closed"}},
            )
        )
        fh.write(
            _entry_line(
                "meta-supp-disabled",
                1_700_050_001.0,
                "custom",
                {"custom_type": "supplement_v1", "details": {"anchor": "ans-0"}},
            )
        )

    pread_counts: list[int] = []
    orig_pread = condensed_reader._pread_entries_by_seq

    def _counting_pread(*args: Any, **kwargs: Any) -> dict[int, TranscriptEntry]:
        ranges = args[1] if len(args) > 1 else kwargs["ranges_by_seq"]
        pread_counts.append(len(ranges))
        return orig_pread(*args, **kwargs)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", _counting_pread)
    meta_page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
        supplements=False,
        snapshot_budget=True,
    )
    assert meta_page.condensed_state == "indexed"
    assert meta_page.needs_index_refresh is True
    assert all(c < 256 for c in pread_counts), f"unexpected full last-run pread: {pread_counts}"

    # Case (i): rebuild companion at current offset, then append a silent marker
    # followed by a complete settled turn 1.
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    with journal.open("ab") as fh:
        fh.write(
            _entry_line(
                "meta-spend-pre",
                1_700_090_000.0,
                "custom",
                {
                    "custom_type": SESSION_SPEND_CUSTOM_TYPE,
                    "details": {"version": 1, "micro": 42, "calls": 1, "priced_calls": 1},
                },
            )
        )
        fh.write(b"".join(_build_turn_lines(1, num_tools=4, base_ts=1_700_100_000.0)))

    pread_counts.clear()
    fast_page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert fast_page.condensed_state == "indexed"
    assert fast_page.needs_index_refresh is True
    assert all(c < 256 for c in pread_counts), f"must not pread 304-row run: {pread_counts}"
    ids = [e["id"] for e in fast_page.entries]
    assert "u-0" in ids and "ans-0" in ids and "u-1" in ids and "ans-1" in ids
    assert any(seg.get("run_key") == "ans-1" for seg in fast_page.collapsed_segments)

    # Byte-identical against full inline re-projection AND against a fresh companion.
    monkeypatch.setattr(condensed_reader, "_APPEND_REPROJECT_MAX_ROWS", 10**9)
    reproj_page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert fast_page.entries == reproj_page.entries
    assert fast_page.collapsed_segments == reproj_page.collapsed_segments
    assert fast_page.has_more == reproj_page.has_more
    assert fast_page.next_before_id == reproj_page.next_before_id

    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    exact_page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert fast_page.entries == exact_page.entries
    assert fast_page.collapsed_segments == exact_page.collapsed_segments
    assert fast_page.has_more == exact_page.has_more
    assert fast_page.next_before_id == exact_page.next_before_id


def test_append_bound_stream_max_seconds_is_capped_and_honors_wall_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 1b: _APPEND_BOUND_STREAM_MAX_SECONDS is finite (0.250 s) and bounds slow bailouts."""
    assert condensed_reader._APPEND_BOUND_STREAM_MAX_SECONDS == pytest.approx(0.250)

    lines = _build_turn_lines(0, num_tools=100)  # 304 rows > _APPEND_REPROJECT_MAX_ROWS
    sid = "sess-append-wall-cap"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()
    with (sdir / TRANSCRIPT_FILENAME).open("ab") as fh:
        # Bare user row (no attention_started) triggers _AppendReprojectBoundFallback.
        fh.write(
            _entry_line(
                "u-next",
                1_700_999_000.0,
                "message",
                {"role": "user", "content": [{"type": "text", "text": "next"}]},
            )
        )

    # Simulate severe host contention advancing monotonic clock past 0.250 s.
    clock_calls = 0

    def _slow_monotonic() -> float:
        nonlocal clock_calls
        clock_calls += 1
        return 100.0 if clock_calls <= 1 else 101.0

    monkeypatch.setattr(condensed_reader.time, "monotonic", _slow_monotonic)
    page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    assert page.condensed_state == "streaming"
    assert page.wall_budget_hit is True
    assert page.needs_index_refresh is True
    assert page.entries and page.entries[-1]["id"] == "u-next"


def test_path3_live_false_unsettled_tail_uses_raw_fast_path_byte_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 1c-(1): live=False unsettled tail with attention_started uses fast raw path."""
    sid = "sess-path3-unsettled-live-false"
    sdir = _write_session_journal(
        tmp_path,
        sid,
        _live_tail_lines(60, "z" * 6000),
    )
    kwargs: dict[str, Any] = dict(
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )

    fast_hits: list[bool] = []
    real_fast = condensed_reader._bounded_raw_tail_snapshot

    def _spy_fast(*args: Any, **k: Any) -> Any:
        out = real_fast(*args, **k)
        fast_hits.append(out is not None)
        return out

    monkeypatch.setattr(condensed_reader, "CONDENSED_SNAPSHOT_BUDGET_S", 10.0)
    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", _spy_fast)
    fast = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert fast_hits and any(fast_hits), "live=False unsettled tail must use raw fast path"
    assert fast.condensed_state == "streaming"
    assert fast.collapsed_segments == []
    assert fast.has_more is True

    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", lambda *a, **k: None)
    generic = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert fast == generic


def test_path3_live_false_settled_multi_turn_early_wire_stop_is_fast_and_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 1c-(2): live=False settled multi-turn journal stops early once wire_budget fills."""
    lines: list[bytes] = []
    big_answer = "A" * 160_000
    for turn in range(12):
        turn_lines = _build_turn_lines(turn, num_tools=40, base_ts=1_700_000_000.0 + turn * 1000.0)
        # Replace final answer text with a 160 KiB answer so turns 10+11 exceed 256 KiB.
        replaced: list[bytes] = []
        for raw in turn_lines:
            if f'"ans-{turn}"'.encode() in raw and b'"role":"assistant"' in raw:
                replaced.append(
                    _entry_line(
                        f"ans-{turn}",
                        1_700_000_000.0 + turn * 1000.0 + 60.0,
                        "message",
                        {"role": "assistant", "content": [{"type": "text", "text": big_answer}]},
                    )
                )
            else:
                replaced.append(raw)
        lines.extend(replaced)

    sid = "sess-path3-settled-early-stop"
    sdir = _write_session_journal(tmp_path, sid, lines)

    kwargs: dict[str, Any] = dict(
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )

    raw_fast_results: list[bool] = []
    real_raw_fast = condensed_reader._bounded_raw_tail_snapshot

    def _spy_raw_fast(*args: Any, **k: Any) -> Any:
        out = real_raw_fast(*args, **k)
        raw_fast_results.append(out is not None)
        return out

    early_stop_hits: list[bool] = []
    real_early_stop = condensed_reader._try_streaming_early_wire_stop

    def _spy_early_stop(*args: Any, **k: Any) -> Any:
        out = real_early_stop(*args, **k)
        early_stop_hits.append(out is not None)
        return out

    run_boundaries_seen = 0
    real_boundary = condensed_reader._is_run_boundary_entry

    def _counting_boundary(entry: TranscriptEntry) -> tuple[bool, bool, bool]:
        nonlocal run_boundaries_seen
        res = real_boundary(entry)
        if res[0]:
            run_boundaries_seen += 1
        return res

    monkeypatch.setattr(condensed_reader, "CONDENSED_SNAPSHOT_BUDGET_S", 10.0)
    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", _spy_raw_fast)
    monkeypatch.setattr(condensed_reader, "_try_streaming_early_wire_stop", _spy_early_stop)
    monkeypatch.setattr(condensed_reader, "_is_run_boundary_entry", _counting_boundary)

    fast = condensed_reader.read_condensed_page(sdir, **kwargs)

    # Settled tail MUST decline raw fast path (preserving collapsed bars!) and
    # stop early in the generic backward walker after scanning only 2 turns.
    assert raw_fast_results == [False]
    assert early_stop_hits and any(early_stop_hits)
    assert (
        run_boundaries_seen <= 3
    ), f"expected early stop before turn 12, saw {run_boundaries_seen}"
    assert fast.condensed_state == "streaming"
    assert fast.has_more is True
    assert fast.collapsed_segments, "settled collapsed segments must be preserved when live=False"
    assert any(seg.get("run_key") == "ans-11" for seg in fast.collapsed_segments)

    # Compare against full generic walk (early stop disabled) for 100% byte-identity.
    monkeypatch.setattr(condensed_reader, "_try_streaming_early_wire_stop", lambda *a, **k: None)
    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", lambda *a, **k: None)
    generic = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert fast == generic


@pytest.mark.parametrize("display_mode", ["by-turn", "by-response"])
def test_path3_early_wire_stop_thinking_only_assistant_before_steer_matches_generic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    display_mode: Any,
) -> None:
    """Thinking-only assistant before a user steer does NOT close the older run.

    Regression for Round 1 MAJOR #1: ``_preceding_line_closes_older_run`` must
    require ``paints_something(rec)`` so a thinking-only or empty-text assistant
    message (``tool_calls=None``, ``streaming=False``) never falsely claims the
    older run closed and diverges ``collapsed_segments[0]`` (``stamp_ts``,
    ``carries_turn_head``) from the full generic walk.
    """
    base_ts = 1_700_000_000.0
    lines: list[bytes] = []
    # Prior settled turns 0..3 so older lines remain before the steered run.
    for turn in range(4):
        lines.extend(_build_turn_lines(turn, num_tools=3, base_ts=base_ts + turn * 1000.0))

    # Open turn 4 with work + a thinking-only assistant message (non-painting,
    # NOT closing the run), then a user steer with tools + large final answer
    # so the steered suffix alone exceeds the 256 KiB snapshot wire budget.
    t = base_ts + 5000.0
    lines.append(
        _entry_line(
            "u-4",
            t,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Start turn 4"}]},
        )
    )
    lines.append(
        _entry_line(
            "att-start-4",
            t + 0.1,
            "custom",
            {"custom_type": "attention_started", "details": {"token": "tok-4"}},
        )
    )
    lines.append(
        _entry_line(
            "acall-4-0",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {"id": "call-4-0", "name": "bash", "arguments": {"op": "run", "cmd": "ls"}}
                ],
            },
        )
    )
    lines.append(
        _entry_line(
            "tres-4-0",
            t + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-4-0",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "ok"}],
                "is_error": False,
            },
        )
    )
    thinking_line = _entry_line(
        "think-4",
        t + 3.0,
        "message",
        {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "pondering next step..."}],
            "streaming": False,
        },
    )
    lines.append(thinking_line)
    # Direct unit assertion: thinking-only assistant does NOT prove prior run closed.
    assert (
        condensed_reader._preceding_line_closes_older_run(
            [b"", thinking_line], 0, hide_cross_session=False
        )
        is False
    )

    # User steer while turn 4 is still open (large user text + tools + large answer).
    lines.append(
        _entry_line(
            "u-4-steer",
            t + 10.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "S" * 140_000}]},
        )
    )
    lines.append(
        _entry_line(
            "att-start-4-steer",
            t + 10.1,
            "custom",
            {"custom_type": "attention_started", "details": {"token": "tok-4-steer"}},
        )
    )
    lines.append(
        _entry_line(
            "acall-4-1",
            t + 11.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {"id": "call-4-1", "name": "bash", "arguments": {"op": "run", "cmd": "pwd"}}
                ],
            },
        )
    )
    lines.append(
        _entry_line(
            "tres-4-1",
            t + 12.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-4-1",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "/work"}],
                "is_error": False,
            },
        )
    )
    lines.append(
        _entry_line(
            "ans-4",
            t + 20.0,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": "R" * 140_000}]},
        )
    )
    lines.append(
        _entry_line(
            "att-end-4",
            t + 20.5,
            "custom",
            {
                "custom_type": "completion_attention",
                "details": {"token": "tok-4-steer", "anchor": "ans-4", "kind": "closed"},
            },
        )
    )

    sid = f"sess-thinking-steer-{display_mode}"
    sdir = _write_session_journal(tmp_path, sid, lines)
    monkeypatch.setattr(condensed_reader, "CONDENSED_SNAPSHOT_BUDGET_S", 10.0)

    kwargs: dict[str, Any] = dict(
        limit_turns=12,
        display_mode=display_mode,
        live=False,
        session_id=sid,
        journal_order=True,
        snapshot_budget=True,
    )
    fast = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert fast.condensed_state == "streaming"

    monkeypatch.setattr(condensed_reader, "_try_streaming_early_wire_stop", lambda *a, **k: None)
    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", lambda *a, **k: None)
    generic = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert fast == generic


def _cross_settled_turn(t: int, *, groups: int, base_ts: float) -> list[bytes]:
    """A settled turn with one cross-session peer/send episode injected."""
    base = _defer_settled_turn(t, groups=groups, base_ts=base_ts)
    ts = base_ts + t * 1000.0
    cross = [
        _entry_line(
            f"px-{t}",
            ts + 0.2,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {"body": "peer ping", "sender": {"conversation_name": "PeerX"}},
            },
        ),
        _entry_line(
            f"xac-{t}",
            ts + 0.3,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {"id": f"xc-{t}", "name": "send", "arguments": {"to": "peer", "text": "hi"}}
                ],
            },
        ),
        _entry_line(
            f"xtr-{t}",
            ts + 0.4,
            "message",
            {
                "role": "tool",
                "tool_call_id": f"xc-{t}",
                "tool_name": "send",
                "content": [{"type": "text", "text": "sent"}],
                "is_error": False,
            },
        ),
    ]
    return base[:-2] + cross + base[-2:]


def test_hide_cross_reprojection_memo_reuses_and_invalidates_on_new_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Memoized hide-cross run projections stay byte-identical and follow the publication."""
    sid = "sess-hide-cross-memo"
    lines: list[bytes] = []
    lines.extend(_build_turn_lines(0, num_tools=6, with_cross_session=True, settled=True))
    lines.extend(_build_turn_lines(1, num_tools=4, with_cross_session=True, settled=True))
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)

    calls: list[int] = []
    real_rows = condensed_reader._raw_run_rows_from_entries

    def spy_rows(*args: Any, **kw: Any) -> Any:
        calls.append(1)
        return real_rows(*args, **kw)

    monkeypatch.setattr(condensed_reader, "_raw_run_rows_from_entries", spy_rows)
    kwargs: dict[str, Any] = dict(limit_turns=12, session_id=sid, hide_cross_session=True)
    cold = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert cold.condensed_state == "indexed"
    assert calls, "first read must run the hide-cross re-projection"
    calls.clear()
    warm = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert calls == [], "memo hit must not re-derive the run rows"
    assert _page_json(warm) == _page_json(cold)

    # Control: with the memo cleared the exact same page is recomputed.
    condensed_reader._reset_hide_cross_reproject_cache()
    fresh = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert calls and _page_json(fresh) == _page_json(cold)

    # A new publication (appended turn + republished companion) changes the key.
    calls.clear()
    with (sdir / TRANSCRIPT_FILENAME).open("ab") as fh:
        fh.write(b"".join(_build_turn_lines(2, num_tools=4, with_cross_session=True, settled=True)))
    _build_index_and_companion(tmp_path, sid)
    changed = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert calls, "a changed publication must re-project"
    assert _page_json(changed) != _page_json(cold)
    condensed_reader._reset_hide_cross_reproject_cache()
    reference = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert _page_json(changed) == _page_json(reference)


def test_settled_tail_trim_matches_untrimmed_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trimming a giant settled tail run serves the byte-identical page."""
    sid = "sess-settled-trim-parity"
    lines = _defer_settled_turn(0, groups=150, base_ts=1_700_000_000.0)
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    trimmed_any: list[bool] = []
    real_cost = condensed_reader._settled_run_tail_cost

    def spy_cost(*args: Any, **kw: Any) -> Any:
        cost, trimmed = real_cost(*args, **kw)
        trimmed_any.append(trimmed is not None)
        return cost, trimmed

    monkeypatch.setattr(condensed_reader, "_settled_run_tail_cost", spy_cost)
    kwargs: dict[str, Any] = dict(
        limit_turns=12,
        session_id=sid,
        max_wire_bytes=8_000,
        journal_order=True,
        snapshot_budget=True,
    )
    got = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert got.condensed_state == "indexed" and got.has_more
    assert any(trimmed_any), "the settled-tail trim never triggered"
    with monkeypatch.context() as m:
        m.setattr(condensed_reader, "_settled_run_tail_cost", lambda *a, **k: (0, None))
        want = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert _page_json(got) == _page_json(want)


@pytest.mark.parametrize("hide", [False, True])
def test_settled_tail_trim_with_hide_cross_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hide: bool
) -> None:
    """Hide-cross reprojection + settled-tail trim stays byte-identical to untrimmed."""
    sid = f"sess-settled-trim-hide-{int(hide)}"
    lines = _cross_settled_turn(0, groups=120, base_ts=1_700_000_000.0)
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    kwargs: dict[str, Any] = dict(
        limit_turns=12,
        session_id=sid,
        max_wire_bytes=8_000,
        journal_order=True,
        hide_cross_session=hide,
    )
    got = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert got.condensed_state == "indexed" and got.has_more
    with monkeypatch.context() as m:
        condensed_reader._reset_hide_cross_reproject_cache()
        m.setattr(condensed_reader, "_settled_run_tail_cost", lambda *a, **k: (0, None))
        want = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert _page_json(got) == _page_json(want)
    # Full-page control: hide-cross changes the page (re-projection ran), and
    # the trimmed page above equals the untrimmed one for both modes.
    full_kwargs = {**kwargs, "max_wire_bytes": 4 * 1024 * 1024}
    full = condensed_reader.read_condensed_page(sdir, **full_kwargs)
    other = condensed_reader.read_condensed_page(
        sdir, **{**full_kwargs, "hide_cross_session": not hide}
    )
    assert _page_json(full) != _page_json(other)


def test_settled_older_runs_past_the_wire_budget_are_never_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The settled ``seqs_to_load`` walk stops once the newest runs fill the budget.

    Five settled single-turn runs; the newest run fits the budget whole and the
    next older one crosses it (trimmed to its newest items). The three older
    runs can never enter the page, so their seqs are never pread/stripped and
    the page stays byte-identical to the eager (unbounded) load.
    """
    sid = "sess-settled-multi-run-bound"
    lines: list[bytes] = []
    for turn in range(5):
        lines.extend(_defer_settled_turn(turn, groups=8, base_ts=1_700_000_000.0))
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)

    loaded: list[int] = []
    real_pread = condensed_reader._pread_entries_by_seq

    def spy_pread(journal: Any, ranges: Any, **kw: Any) -> Any:
        loaded.append(len(ranges))
        return real_pread(journal, ranges, **kw)

    monkeypatch.setattr(condensed_reader, "_pread_entries_by_seq", spy_pread)
    cost_calls: list[tuple[int, int, bool]] = []
    real_cost = condensed_reader._settled_run_tail_cost

    def spy_cost(run: Any, **kw: Any) -> Any:
        cost, trimmed = real_cost(run, **kw)
        cost_calls.append((run.first_seq, cost, trimmed is not None))
        return cost, trimmed

    monkeypatch.setattr(condensed_reader, "_settled_run_tail_cost", spy_cost)
    kwargs: dict[str, Any] = dict(
        limit_turns=12,
        session_id=sid,
        max_wire_bytes=12_000,
        snapshot_budget=True,
    )
    got = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert got.condensed_state == "indexed" and got.has_more
    bounded_pread = sum(loaded)
    # The newest run fit whole (tail trim recorded its lower bound); the next
    # older run crossed the remaining budget and was trimmed there, so the
    # newest-first walk stopped after two runs and skipped the three older ones.
    assert len(cost_calls) == 2, cost_calls
    assert cost_calls[0][2] is False
    assert cost_calls[1][2] is True
    assert cost_calls[0][1] < 12_000
    assert cost_calls[1][1] >= 12_000 - cost_calls[0][1]

    # Control: disabling the settled-run bound (tail trim + older-run walk)
    # restores the eager load of every selected run; the pages are identical.
    loaded.clear()
    with monkeypatch.context() as m:
        m.setattr(condensed_reader, "_settled_run_tail_cost", lambda *a, **k: (0, None))
        want = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert _page_json(got) == _page_json(want)
    assert bounded_pread < sum(loaded), "the older runs' seqs were still pread"


def test_hide_cross_bounded_raw_tail_matches_generic_and_filters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hide-cross raw-tail fast path stays byte-identical and hides cross rows."""
    sid = "sess-hide-cross-raw-tail"
    lines = _live_tail_lines(60, "x" * 6000)
    lines.extend(
        [
            _entry_line(
                "px-tail",
                1_700_000_500.0,
                "message",
                {
                    "kind": "custom",
                    "custom_type": "peer_message",
                    "details": {"body": "peer tail", "sender": {"conversation_name": "PeerT"}},
                },
            ),
            _entry_line(
                "xac-tail",
                1_700_000_501.0,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [
                        {"id": "xc-tail", "name": "send", "arguments": {"to": "p", "text": "x"}}
                    ],
                },
            ),
            _entry_line(
                "xtr-tail",
                1_700_000_502.0,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": "xc-tail",
                    "tool_name": "send",
                    "content": [{"type": "text", "text": "sent"}],
                    "is_error": False,
                },
            ),
        ]
    )
    sdir = _write_session_journal(tmp_path, sid, lines)
    kwargs: dict[str, Any] = dict(
        limit_turns=12,
        live=True,
        session_id=sid,
        hide_cross_session=True,
        journal_order=True,
        supplements=True,
        snapshot_budget=True,
    )
    calls: list[bool] = []
    real_fast = condensed_reader._bounded_raw_tail_snapshot

    def spy_fast(*args: Any, **k: Any) -> Any:
        out = real_fast(*args, **k)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", spy_fast)
    fast = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert calls and any(calls), "hide-cross must keep the bounded raw-tail fast path"
    assert fast.condensed_state == "streaming" and fast.has_more
    ids = [row["id"] for row in fast.entries]
    assert "px-tail" not in ids and "xtr-tail" not in ids

    monkeypatch.setattr(condensed_reader, "_bounded_raw_tail_snapshot", lambda *a, **k: None)
    generic = condensed_reader.read_condensed_page(sdir, **kwargs)
    assert fast == generic

    # Control: without hide-cross the cross-session rows stay visible.
    shown = condensed_reader.read_condensed_page(sdir, **{**kwargs, "hide_cross_session": False})
    shown_ids = {row["id"] for row in shown.entries}
    assert "px-tail" in shown_ids or "xtr-tail" in shown_ids

    # Indexed path agrees on the page content (fast path is not a different page).
    sid_idx = "sess-hide-cross-raw-tail-idx"
    sdir_idx = _write_session_journal(tmp_path, sid_idx, lines)
    _build_index_and_companion(tmp_path, sid_idx)
    indexed = condensed_reader.read_condensed_page(sdir_idx, **{**kwargs, "session_id": sid_idx})
    assert indexed.condensed_state == "indexed"
    assert [e["id"] for e in indexed.entries] == ids
    assert indexed.next_before_id == fast.next_before_id
    assert indexed.has_more == fast.has_more


def test_append_continuation_of_unsettled_tail_live_false_stays_indexed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-closing append inside an unsettled tail stays indexed for live=False."""
    sid = "sess-append-cont"
    lines = _live_tail_lines(40, "y" * 800)
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    cont = [
        _entry_line(
            "ac-cont",
            1_700_000_200.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-cont", "name": "bash", "arguments": {"op": "run"}}],
            },
        ),
        _entry_line(
            "tr-cont",
            1_700_000_201.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-cont",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "continued"}],
                "is_error": False,
            },
        ),
    ]
    with (sdir / TRANSCRIPT_FILENAME).open("ab") as fh:
        fh.write(b"".join(cont))

    sid_ref = "sess-append-cont-ref"
    sdir_ref = _write_session_journal(tmp_path, sid_ref, lines + cont)
    _build_index_and_companion(tmp_path, sid_ref)

    for hide in (False, True):
        got = condensed_reader.read_condensed_page(
            sdir,
            limit_turns=12,
            session_id=sid,
            live=False,
            hide_cross_session=hide,
            snapshot_budget=True,
        )
        assert got.condensed_state == "indexed"
        assert "tr-cont" in [e["id"] for e in got.entries]
        ref = condensed_reader.read_condensed_page(
            sdir_ref,
            limit_turns=12,
            session_id=sid_ref,
            live=False,
            hide_cross_session=hide,
            snapshot_budget=True,
        )
        assert ref.condensed_state == "indexed"
        assert got.entries == ref.entries
        assert got.collapsed_segments == ref.collapsed_segments
        assert got.next_before_id == ref.next_before_id
        assert got.has_more == ref.has_more


def test_condensed_page_reports_wire_bound_and_assemble_cpu_phase(tmp_path: Path) -> None:
    """The assembled page carries its wire-size bound and the assemble CPU phase."""
    from local_operator.session.row_clip import wire_size

    lines: list[bytes] = []
    for i in range(4):
        lines.extend(_build_turn_lines(i, num_tools=2))
    sid = "sess-wire-bound"
    sdir = _write_session_journal(tmp_path, sid, lines)
    _build_index_and_companion(tmp_path, sid)
    ti._reset_for_tests()

    phases: list[Any] = []
    page = condensed_reader.read_condensed_page(
        sdir,
        limit_turns=2,
        phases_out=phases,
        max_wire_bytes=condensed_reader.CONDENSED_SNAPSHOT_MAX_WIRE_BYTES,
    )
    assert page.condensed_state == "indexed"
    assert page.wire_bytes is not None and page.wire_bytes > 0
    assert page.wire_bytes <= condensed_reader.CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
    # The bound is an upper bound of the page's own serialized wire size.
    assert wire_size(page.entries) + wire_size(page.collapsed_segments) <= page.wire_bytes
    [phases_result] = phases
    assert phases_result.state == "indexed"
    assert phases_result.assemble_s >= 0.0
    assert phases_result.assemble_cpu_s > 0.0
    assert phases_result.assemble_cpu_s <= phases_result.assemble_s + 0.05


def test_size_condensed_page_bounds_from_the_known_wire_size_without_a_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Page-cache accounting is a bound from ``wire_bytes``; retained_bytes never runs."""
    from local_operator.session import condensed_page_cache as cpc
    from local_operator.session import page_cache

    def no_walk(*_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("size_condensed_page walked retained_bytes on the foreground path")

    monkeypatch.setattr(page_cache, "retained_bytes", no_walk)
    page = condensed_reader.CondensedPageResult(
        entries=[{"id": "x"}],
        collapsed_segments=[],
        has_more=False,
        cursor_missing=False,
        has_newer=None,
        next_before_id=None,
        condensed_state="indexed",
        wire_bytes=1000,
    )
    assert cpc.size_condensed_page(page) == cpc._RETAINED_BASE_BYTES + 3 * 1000
    assert cpc.size_condensed_page(replace(page, wire_bytes=None)) == cpc._RETAINED_BASE_BYTES
    over = replace(page, wire_bytes=cpc.condensed_page_cache().admit_limit)
    assert cpc.size_condensed_page(over) is None
