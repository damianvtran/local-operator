"""Tests for condensed_reader, O(1) cursor seeks, cold_tail_facts, and v8->v9 migration."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from local_operator.session import (
    condensed_reader,
    index_read_model,
    page_cache,
    replay_cache,
    transcript as transcript_module,
    transcript_index as ti,
)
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
    yield
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    page_cache.reset_page_cache()
    replay_cache.replay_cache().clear()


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


def test_v8_to_v9_index_upgrade_preserves_naming(tmp_path: Path) -> None:
    """Discarding a v8 index cache preserves ``naming`` into the rebuilt v9 index."""
    sid = "sess-v8-upgrade"
    _write_session_journal(tmp_path, sid, _build_turn_lines(0, num_tools=2))
    # First build a real v9 index so we have the exact on-disk shape, then
    # downgrade its version to 8 with custom naming items and strip v9 fields.
    idx = ti.refresh_index(tmp_path, sid)
    assert idx is not None
    idx_file = ti.index_path(tmp_path, sid)
    raw_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert raw_doc["version"] == ti.TRANSCRIPT_INDEX_VERSION == 9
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

    # Reset resident cache and rebuild — v8 is discarded, v9 is built with naming preserved!
    ti._reset_for_tests()
    rebuilt = ti.refresh_index(tmp_path, sid)
    assert rebuilt is not None
    assert rebuilt.naming["items"]["u-0"]["title"] == "Preserved Checkpoint Title"
    assert len(rebuilt.condensed_runs) == 1
    rebuilt_doc = json.loads(idx_file.read_text(encoding="utf-8"))
    assert rebuilt_doc["version"] == 9
    assert rebuilt_doc["naming"]["items"]["u-0"]["title"] == "Preserved Checkpoint Title"
