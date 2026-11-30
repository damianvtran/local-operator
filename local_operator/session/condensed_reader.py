"""Condensed transcript page reader and O(1) lazy span expander.

WHY THIS MODULE EXISTS. A dense tool-heavy conversation (30-40 turns × 100-180
tool calls, 10-150 MiB on disk) contains thousands of raw journal rows that the
desktop UI immediately collapses into one summary bar per turn. Serving those
rows raw on open meant paging 6+ times through 100-row windows and transferring
megabytes through HTTP, SSE, Electron main IPC, and React just to paint a single
half-turn.

This module is the ONE backend reader behind:
1. ``read_condensed_page(...)`` — serves ``limit_turns`` complete condensed
   turns in a single O(limit) request: only visible user/answer/pinned rows in
   ``entries`` plus compact ``collapsed_segments`` carrying exact bar keys,
   language-neutral ``action_buckets``, quiet-group summaries, and hydrated
   attachment media refs. Resolution hierarchy:
     (a) SQLite companion (``index_read_model.condensed_window``), including
         verified append-prefix hybrid up to 8 MiB on the same inode;
     (b) Resident in-memory ``TranscriptIndex`` when valid for the live file;
     (c) Bounded cold backward streaming fallback (256 KiB chunks, pre-parse
         head skip for non-paintable custom rows, 8 MiB / 80 ms snapshot budget
         or 16 MiB / 150 ms explicit ``/history`` budget) returning
         ``condensed_state="streaming"`` while background v9 index refresh runs.
2. ``read_history_span(...)`` — powers ``GET .../history/span`` for lazy bar
   expansion. Seeks in O(1) via witnessed ``nodes(byte_start, byte_end)`` (with
   silent fallback to ``_locate_cursor_row`` on any miss/mismatch), streams
   bounded forward through ``to_id`` inclusive, applies ``visible_transcript_rows``
   -> ``strip_entry`` -> ``clip_row(..., reason="history_cap")``, and cuts
   cleanly before assistant ``tool_calls`` boundaries so tool calls stay paired
   with their tool results across chunks.

CONSTRAINTS & INVARIANTS:
- Pure read-only over the journal and companion: never mutates the journal,
  never creates directories, and never raises from a corrupt companion (always
  falls back cleanly to verified journal reads).
- Positive-collapse fail-safe: unknown entry types and legacy inline-base64
  media rows are never collapsed; they arrive verbatim in ``entries``.
- Active / unsettled tail runs are never collapsed: when ``live=True`` or
  ``run.settled is False``, all paintable rows of that run are served verbatim.
- ``next_before_id`` is always the earliest raw journal entry id covered by the
  returned page (across runs, entries, and collapsed segments) so backward
  pagination neither skips nor duplicates rows.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from local_operator.harness.intent import INTENT_FIELD, sanitize_intent
from local_operator.harness.rows import visible_transcript_rows
from local_operator.session import compression, index_read_model
from local_operator.session import transcript_index as ti
from local_operator.session.condensed_projection import (
    CondensedRunSummary,
    CondensedSegmentSummary,
    CondenseRecord,
    RawRunRow,
    durable_record_from_entry,
    extract_media_refs,
    is_cross_session_record,
    is_quiet_turn_close,
    is_statement_row,
    is_terminal_marker,
    paints_something,
    project_run,
)
from local_operator.session.open_frame import OPEN_FRAME_MAX_BYTES, StripMemo, clip_row
from local_operator.session.row_clip import wire_size
from local_operator.session.runtime.inline_ui_egress import attach_journal_inline_ui
from local_operator.session.transcript import (
    TranscriptEntry,
    _iter_complete_lines_backward,
    _locate_cursor_row,
    _resolved_transcript_path,
)

#: Chunk size for bounded cold backward streaming (256 KiB).
CONDENSED_STREAM_CHUNK_BYTES = 256 * 1024
#: Hard budgets for cold backward streaming on snapshot vs explicit ``/history``.
CONDENSED_SNAPSHOT_BUDGET_BYTES = 8 * 1024 * 1024
CONDENSED_SNAPSHOT_BUDGET_S = 0.080
CONDENSED_HISTORY_BUDGET_BYTES = 16 * 1024 * 1024
CONDENSED_HISTORY_BUDGET_S = 0.150
#: Maximum appended tail delta on the same inode handled by the append-prefix hybrid.
CONDENSED_PREFIX_MAX_BYTES = 8 * 1024 * 1024
#: Default and maximum turn limits for condensed pages.
CONDENSED_DEFAULT_LIMIT = 12
CONDENSED_MAX_LIMIT = 50
#: Default and hard bounds for lazy ``/history/span`` expansion.
SPAN_DEFAULT_LIMIT = 400
SPAN_MAX_LIMIT = 500
SPAN_DEFAULT_MAX_BYTES = OPEN_FRAME_MAX_BYTES  # 1.5 MiB
SPAN_MIN_MAX_BYTES = 65_536
SPAN_MAX_MAX_BYTES = 4 * 1024 * 1024
#: Safety ceiling for unindexed forward span reads when ``to_id`` is missing.
_SPAN_MAX_RAW_READ_BYTES = 16 * 1024 * 1024
#: Maximum single raw line we pread from an index byte range (guards against corrupt spans).
_MAX_INDEXED_ROW_BYTES = 32 * 1024 * 1024
#: Maximum byte gap to coalesce adjacent ``pread`` ranges into one ``read()``.
_COALESCE_GAP_BYTES = 8 * 1024

#: Non-paintable top-level ``type:"custom"`` markers safe to skip BEFORE
#: ``json.loads`` during cold backward streaming. Notice ``completion_attention``,
#: ``attention_started``, ``supplement_v1`` and ``tool_call_diff_binding_v1``
#: are DELIBERATELY EXCLUDED so run settlement and painted custom rows are
#: always parsed.
_COLD_SKIP_CUSTOM_TYPES: tuple[bytes, ...] = (
    b'"frontend_state_checkpoint_v1"',
    b'"todo_snapshot"',
    b'"wake_schedules"',
    b'"monitor_schedules"',
    b'"session_spend.v1"',
    b'"subagent_roster"',
    b'"system_prefix"',
    b'"selected_model"',
    b'"active_model_route"',
    b'"conversation_name"',
    b'"session_state"',
)


class _CompanionMismatch(Exception):
    """Raised internally when a companion byte range fails journal verification."""


@dataclass(frozen=True)
class CondensedPageResult:
    """Result of :func:`read_condensed_page` ready for Desktop API serialization."""

    entries: list[dict[str, Any]]
    collapsed_segments: list[dict[str, Any]]
    has_more: bool
    cursor_missing: bool
    has_newer: bool | None
    next_before_id: str | None
    condensed_state: Literal["indexed", "streaming"]
    journal_generation: str | None = None
    journal_order_state: str | None = None
    journal_ordinals: dict[str, int] | None = None
    journal_missing_ids: list[str] | None = None
    inline_ui: dict[str, Any] | None = None
    needs_index_refresh: bool = False
    source_signature: tuple[int, int, float] | None = None


@dataclass(frozen=True)
class HistorySpanResult:
    """Result of :func:`read_history_span` matching wire ``HistorySpanPage``."""

    entries: list[dict[str, Any]]
    has_more_in_span: bool
    next_after_id: str | None
    remaining_rows: int = 0
    journal_generation: str | None = None
    journal_order_state: str | None = None
    inline_ui: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Internal helpers: witness checks, pread, wire stripping, media hydration
# ---------------------------------------------------------------------------


def _store_coords(directory: Path) -> tuple[Path, str] | None:
    """Return ``(config_root, session_id)`` when ``directory`` sits in ``<root>/sessions/<sid>``."""
    if directory.parent.name != "sessions":
        return None
    return directory.parent.parent, directory.name


def _plain_journal_sig(directory: Path) -> tuple[Path, tuple[int, int, float]] | None:
    """Return ``(path, (ino, size, mtime))`` for a plain (non-archived) journal, or ``None``."""
    path, codec = compression.transcript_source(directory)
    if codec is not None:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    return path, (st.st_ino, st.st_size, st.st_mtime)


def _wire_entry_dict(entry: TranscriptEntry) -> dict[str, Any]:
    return {
        "id": entry.id,
        "ts": entry.ts,
        "type": entry.type,
        "payload": entry.payload,
        "ts_source": "entry",
    }


def _pread_entries_by_seq(
    journal: Path,
    ranges_by_seq: Mapping[int, tuple[str, int, int]],
    *,
    expected_inode: int | None = None,
    file_size: int | None = None,
) -> dict[int, TranscriptEntry]:
    """Read and verify exact journal lines by ``(expected_id, byte_start, byte_end)``.

    Coalesces contiguous or near-contiguous ranges (gap <= 8 KiB) into single
    sequential reads so raw unsettled tails or pre-expanded segments pay one
    syscall instead of N seeks. Raises :class:`_CompanionMismatch` if any line
    cannot be read or parses to a different entry id.
    """
    if not ranges_by_seq:
        return {}
    ordered = sorted(ranges_by_seq.items(), key=lambda kv: kv[1][1])
    out: dict[int, TranscriptEntry] = {}
    try:
        with journal.open("rb") as handle:
            st = os.fstat(handle.fileno())
            if expected_inode is not None and st.st_ino != expected_inode:
                raise _CompanionMismatch("inode moved")
            limit_size = st.st_size if file_size is None else min(st.st_size, file_size)
            # Group into coalesced read spans.
            groups: list[list[tuple[int, str, int, int]]] = []
            for seq, (eid, bstart, bend) in ordered:
                if (
                    not (0 <= bstart < bend <= limit_size)
                    or (bend - bstart) > _MAX_INDEXED_ROW_BYTES
                ):
                    raise _CompanionMismatch("range out of bounds")
                if groups and bstart - groups[-1][-1][3] <= _COALESCE_GAP_BYTES:
                    groups[-1].append((seq, eid, bstart, bend))
                else:
                    groups.append([(seq, eid, bstart, bend)])
            for group in groups:
                g_start = group[0][2]
                g_end = group[-1][3]
                handle.seek(g_start)
                buf = handle.read(g_end - g_start)
                if len(buf) != g_end - g_start:
                    raise _CompanionMismatch("short read")
                for seq, eid, bstart, bend in group:
                    raw = buf[bstart - g_start : bend - g_start]
                    if raw.endswith(b"\n"):
                        raw = raw[:-1]
                    if raw.endswith(b"\r"):
                        raw = raw[:-1]
                    entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
                    if entry is None or entry.id != eid:
                        raise _CompanionMismatch(f"entry id mismatch at seq {seq}")
                    out[seq] = entry
    except (OSError, UnicodeError, ValueError) as exc:
        raise _CompanionMismatch(str(exc)) from exc
    return out


def _strip_and_clip_entries(
    raw_entries: Sequence[tuple[int | None, TranscriptEntry]],
    *,
    session_id: str | None,
    supplements: bool,
    diff_bindings: bool,
    journal_order: bool,
    clip_reason: Literal["open_frame_cap", "history_cap"] = "open_frame_cap",
    memo: StripMemo | None = None,
) -> tuple[list[dict[str, Any]], list[TranscriptEntry]]:
    """Convert raw entries to stripped, clipped desktop wire rows.

    Returns ``(wire_entries, surviving_raw_entries)`` in chronological order.
    """
    if not raw_entries:
        return [], []
    binding_view = session_id if diff_bindings and session_id else None
    strip_memo = memo or StripMemo(supplements=supplements, diff_bindings=binding_view)
    seq_by_id: dict[str, int] = {}
    raw_by_id: dict[str, TranscriptEntry] = {}
    wire_candidates: list[dict[str, Any]] = []
    for seq, entry in raw_entries:
        if seq is not None:
            seq_by_id[entry.id] = seq
        raw_by_id[entry.id] = entry
        wire_candidates.append(_wire_entry_dict(entry))

    visible = visible_transcript_rows(wire_candidates)
    served: list[dict[str, Any]] = []
    surviving_raw: list[TranscriptEntry] = []
    for row in visible:
        stripped = strip_memo(row)
        if stripped is None:
            continue
        # Measure size on the unmutated memoized dict before copying and adding
        # ``journal_seq`` so ``StripMemo._wire_sizes`` never caches a mutated dict.
        if strip_memo.wire_size(stripped) > OPEN_FRAME_MAX_BYTES:
            out_row = dict(
                clip_row(
                    stripped,
                    full=row,
                    session_id=session_id,
                    reason=clip_reason,
                    budget=OPEN_FRAME_MAX_BYTES,
                )
            )
        else:
            out_row = dict(stripped)
        eid = str(out_row.get("id") or "")
        if journal_order and eid in seq_by_id:
            out_row["journal_seq"] = seq_by_id[eid]
        served.append(out_row)
        raw_match = raw_by_id.get(eid)
        if raw_match is not None:
            surviving_raw.append(raw_match)
    return served, surviving_raw


def _segment_media_payload(
    seg: CondensedSegmentSummary,
    raw_by_seq: Mapping[int, TranscriptEntry],
) -> list[dict[str, Any]]:
    """Hydrate attachment-backed picture media refs for one collapsed segment.

    Base64 data URLs are never placed in ``CollapsedSegment.media`` — rows with
    legacy inline base64 media stay pinned verbatim in ``entries``.
    """
    if not seg.media_seqs:
        return []
    media_out: list[dict[str, Any]] = []
    for seq in seg.media_seqs:
        entry = raw_by_seq.get(seq)
        if entry is None or not isinstance(entry.payload, Mapping):
            continue
        payload = entry.payload
        rec_id = entry.id
        if entry.type == "message" and str(payload.get("role") or "") == "tool":
            tcid = payload.get("tool_call_id")
            if isinstance(tcid, str) and tcid:
                rec_id = f"tool:{tcid}"
        refs, _has_inline = extract_media_refs(payload, rec_id)
        for ref in refs:
            if not ref.is_picture or not ref.attachment:
                continue
            item: dict[str, Any] = {
                "id": ref.id,
                "attachment": ref.attachment,
                "mime_type": ref.mime_type,
            }
            if ref.kind is not None:
                item["kind"] = ref.kind
            if ref.width is not None:
                item["width"] = ref.width
            if ref.height is not None:
                item["height"] = ref.height
            if ref.size_bytes is not None:
                item["size_bytes"] = ref.size_bytes
            if ref.duration_s is not None:
                item["duration_s"] = ref.duration_s
            if ref.name is not None:
                item["name"] = ref.name
            if ref.source_url is not None:
                item["source_url"] = ref.source_url
            media_out.append(item)
    return media_out


def _segment_to_wire(
    seg: CondensedSegmentSummary,
    raw_by_seq: Mapping[int, TranscriptEntry],
    *,
    hide_cross_session: bool,
    include_seqs: bool,
) -> dict[str, Any] | None:
    """Convert one :class:`CondensedSegmentSummary` into the wire ``CollapsedSegment`` dict."""
    if hide_cross_session and seg.all_cross_session:
        return None
    action_count = seg.action_count
    worked_seconds = seg.worked_seconds
    cross_actions = seg.cross_session_action_count
    cross_worked = seg.cross_session_worked_seconds
    buckets = list(seg.action_buckets)
    intents = list(seg.intents)
    if hide_cross_session and cross_actions > 0:
        action_count = max(0, action_count - cross_actions)
        if worked_seconds is not None and cross_worked is not None:
            rem = round(max(0.0, worked_seconds - cross_worked), 6)
            worked_seconds = rem if (action_count > 0 and rem > 0) else None
        buckets = [b for b in buckets if b.name != "send"]
        if seg.non_cross_session_intents is not None:
            intents = list(seg.non_cross_session_intents)
        elif intents:
            # Legacy summaries without ``non_cross_session_intents`` cannot prove
            # which intents belonged to hidden ``send`` calls; drop rather than leak.
            intents = []
        # Zero cross-session deltas once already applied server-side so a client
        # applying local ``hideCrossSession`` subtraction never double-subtracts.
        cross_actions = 0
        cross_worked = None

    media = _segment_media_payload(seg, raw_by_seq)
    media_count = len(media) if seg.media_seqs else seg.media_count
    return {
        "id": seg.id,
        "run_key": seg.run_key,
        "segment_key": seg.segment_key,
        "first_id": seg.first_id,
        "span_start_id": seg.span_start_id,
        "span_end_id": seg.span_end_id,
        "first_seq": seg.first_seq if include_seqs else None,
        "last_seq": seg.last_seq if include_seqs else None,
        "first_ts": seg.first_ts,
        "last_ts": seg.last_ts,
        "row_count": seg.row_count,
        "paintable_count": seg.paintable_count,
        "saw_work": seg.saw_work,
        "is_step": seg.is_step,
        "closes_quietly": seg.closes_quietly,
        "quiet_close_id": seg.quiet_close_id,
        "after_answer": seg.after_answer,
        "completed": seg.completed,
        "has_narration_rows": seg.has_narration_rows,
        "all_cross_session": seg.all_cross_session,
        "label_kind": dict(seg.label_kind) if seg.label_kind is not None else None,
        "action_count": action_count,
        "failed_count": seg.failed_count,
        "worked_seconds": worked_seconds,
        "partial": seg.partial,
        "complete": seg.complete,
        "cross_session_action_count": cross_actions,
        "cross_session_worked_seconds": cross_worked,
        "action_buckets": [b.to_dict() for b in buckets],
        "intents": intents,
        "group": dict(seg.group) if seg.group is not None else None,
        "internal": dict(seg.internal) if seg.internal is not None else None,
        "media": media,
        "media_count": media_count,
        "stamp_ts": seg.stamp_ts,
        "carries_turn_head": seg.carries_turn_head,
        "has_internal_origin": seg.has_internal_origin,
        "exits_receipt_context": seg.exits_receipt_context,
    }


def _raw_run_rows_from_entries(
    entries_with_seq: Sequence[tuple[int, TranscriptEntry]],
    *,
    supplements: bool = True,
    diff_bindings: bool = False,
) -> list[RawRunRow]:
    """Build :class:`RawRunRow` list from chronological ``(seq, TranscriptEntry)`` pairs."""
    call_ops: dict[str, str] = {}
    call_intents: dict[str, str] = {}
    raw_rows: list[RawRunRow] = []
    for seq, entry in entries_with_seq:
        wire = _wire_entry_dict(entry)
        declared_ids: list[str] = []
        if entry.type == "message" and isinstance(entry.payload, Mapping):
            if str(entry.payload.get("role") or "") == "assistant":
                tcs = entry.payload.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if not isinstance(tc, Mapping):
                            continue
                        cid = tc.get("id")
                        if isinstance(cid, str) and cid:
                            declared_ids.append(cid)
                            args = tc.get("arguments")
                            if isinstance(args, Mapping):
                                op = args.get("op")
                                if isinstance(op, str) and op.strip():
                                    call_ops[cid] = op.strip().lower()
                                intent = sanitize_intent(args.get(INTENT_FIELD))
                                if intent:
                                    call_intents[cid] = intent
        rec = durable_record_from_entry(
            wire,
            seq=seq,
            call_ops=call_ops,
            call_intents=call_intents,
            supplements=supplements,
            diff_bindings=diff_bindings,
        )
        raw_rows.append(
            RawRunRow(
                seq=seq,
                entry_id=entry.id,
                ts_s=float(entry.ts),
                record=rec,
                declared_call_ids=tuple(declared_ids),
            )
        )
    return raw_rows


def _run_needs_hide_cross_reprojection(run: CondensedRunSummary, display_mode: str) -> bool:
    """Whether ``run`` carries any cross-session content needing full re-projection.

    Under ``hide_cross_session=True``, simply dropping ``all_cross_session``
    segments or subtracting ``cross_session_action_count`` cannot accurately
    recompute failed ``send`` subtraction from ``failed_count``, single-receipt
    peer internal episodes (``label_kind == {"kind": "peer"}`` / ``internal``),
    or segment spans/labels after peer receipts disappear. Re-projecting any
    run with cross-session rows guarantees bit-for-bit parity with client
    ``visibleRecords(records, true)`` (B3).
    """
    if run.cross_session_visible_seqs:
        return True
    segs = (
        run.segments_by_response
        if (display_mode == "by-response" and run.segments_by_response is not None)
        else run.segments_by_turn
    )
    for seg in segs:
        if seg.all_cross_session or seg.has_cross_session or seg.cross_session_action_count > 0:
            return True
        if seg.label_kind is not None and seg.label_kind.get("kind") == "peer":
            return True
        if seg.group is not None and seg.group.get("family") in ("peer", "mixed"):
            return True
        if seg.internal is not None:
            return True
    return False


def _reproject_run_hide_cross(
    entries_with_seq: Sequence[tuple[int, TranscriptEntry]],
    *,
    settled: bool,
    is_tail_run: bool,
    older_rows_exist: bool,
    supplements: bool,
    diff_bindings: bool,
) -> CondensedRunSummary | None:
    """Re-project a single run after filtering cross-session records.

    Matches client ``visibleRecords(records, true)`` bit-for-bit, including
    failed ``send`` subtraction, peer internal episodes, mixed quiet groups,
    and dropping orphaned empty ``assistant(tool_calls=[send])`` rows.
    """
    raw_rows = _raw_run_rows_from_entries(
        entries_with_seq, supplements=supplements, diff_bindings=diff_bindings
    )
    dropped_call_ids: set[str] = {
        rr.record.tool_call_id
        for rr in raw_rows
        if rr.record is not None
        and rr.record.kind == "tool"
        and is_cross_session_record(rr.record)
        and rr.record.tool_call_id
    }
    filtered_rows: list[RawRunRow] = []
    for rr in raw_rows:
        drop_record = False
        if rr.record is not None:
            if is_cross_session_record(rr.record):
                drop_record = True
            elif (
                rr.record.kind == "assistant"
                and not paints_something(rr.record)
                and rr.declared_call_ids
                and all(cid in dropped_call_ids for cid in rr.declared_call_ids)
            ):
                drop_record = True
        if drop_record:
            filtered_rows.append(
                RawRunRow(
                    seq=rr.seq,
                    entry_id=rr.entry_id,
                    ts_s=rr.ts_s,
                    record=None,
                    declared_call_ids=rr.declared_call_ids,
                )
            )
        else:
            filtered_rows.append(rr)
    return project_run(
        filtered_rows,
        settled=settled,
        is_tail_run=is_tail_run,
        older_rows_exist=older_rows_exist,
    )


def _resident_condensed_window(
    index: ti.TranscriptIndex,
    *,
    live_source: tuple[int, int, float],
    before_id: str | None,
    around_id: str | None,
    limit_turns: int,
    display_mode: str,
) -> index_read_model.CondensedWindowSelection | None:
    """Build an in-memory :class:`CondensedWindowSelection` from a resident v9 index."""
    sig = index.sig
    inode = sig.get("inode")
    size = sig.get("size")
    mtime = sig.get("mtime")
    if (
        not isinstance(inode, int)
        or not isinstance(size, int)
        or not isinstance(mtime, (int, float))
    ):
        return None
    if inode != live_source[0] or size > live_source[1]:
        return None
    is_prefix = size < live_source[1] or float(mtime) != live_source[2]
    if is_prefix and size == live_source[1]:
        # Equal size with different mtime: refuse (possible in-place rewrite).
        return None
    if is_prefix and (live_source[1] - size) > CONDENSED_PREFIX_MAX_BYTES:
        return None
    covered_end = size
    covered_last_id = str(sig.get("last_id") or "")
    all_runs = index.condensed_runs
    total_runs = len(all_runs)
    generation = index.journal_generation or ""
    if total_runs == 0:
        if before_id is not None or around_id is not None:
            return None
        return index_read_model.CondensedWindowSelection(
            runs=[],
            node_ranges={},
            pre_expand_span_ids=(),
            target_seq=None,
            cursor_seq=None,
            has_more=False,
            has_newer=False,
            journal_generation=generation,
            source=(inode, size, float(mtime)),
            is_prefix=is_prefix,
            covered_end=covered_end,
            covered_rows=index.scan.rows,
            covered_last_id=covered_last_id,
            total_runs=0,
            selected_positions=(),
        )

    seq_to_id: dict[int, str] | None = None

    def _ensure_seq_map() -> dict[int, str]:
        nonlocal seq_to_id
        if seq_to_id is None:
            seq_to_id = {seq: eid for eid, seq in index.journal_rows.items()}
        return seq_to_id

    target_seq: int | None = None
    cursor_seq: int | None = None
    if around_id is not None:
        target_seq = index.journal_rows.get(around_id)
        if target_seq is None:
            return None
        center_pos = 0
        for pos, run in enumerate(all_runs):
            if run.first_seq <= target_seq:
                center_pos = pos
            else:
                break
        half = max(0, (limit_turns - 1) // 2)
        start_pos = max(0, center_pos - half)
        end_pos = min(total_runs - 1, start_pos + limit_turns - 1)
        start_pos = max(0, end_pos - limit_turns + 1)
        positions = list(range(start_pos, end_pos + 1))
    elif before_id is not None:
        cursor_seq = index.journal_rows.get(before_id)
        if cursor_seq is None:
            return None
        eligible = [pos for pos, run in enumerate(all_runs) if run.first_seq < cursor_seq]
        positions = eligible[-limit_turns:]
    else:
        start_pos = max(0, total_runs - limit_turns)
        positions = list(range(start_pos, total_runs))

    runs = [all_runs[p] for p in positions]
    node_ranges: dict[int, tuple[str, int, int]] = {}
    needed_seqs: set[int] = set()
    pre_expand_span_ids: list[str] = []

    def _add_seq(seq: int) -> None:
        if seq in node_ranges:
            return
        smap = _ensure_seq_map()
        eid = smap.get(seq)
        if eid is None:
            return
        span = index.journal_ranges.get(eid)
        if span is not None and 0 <= span[0] < span[1] <= covered_end:
            node_ranges[seq] = (eid, span[0], span[1])

    for run in runs:
        if not run.settled:
            for s in range(run.first_seq, run.last_seq + 1):
                _add_seq(s)
            continue
        if cursor_seq is not None and run.first_seq < cursor_seq <= run.last_seq:
            for s in range(run.first_seq, cursor_seq):
                _add_seq(s)
            continue
        needed_seqs.update(run.visible_seqs_by_turn)
        if display_mode == "by-response":
            needed_seqs.update(run.narration_seqs)
        segs = (
            run.segments_by_response
            if (display_mode == "by-response" and run.segments_by_response is not None)
            else run.segments_by_turn
        )
        for seg in segs:
            needed_seqs.update(seg.media_seqs)
            if (
                target_seq is not None
                and seg.first_seq is not None
                and seg.last_seq is not None
                and seg.first_seq <= target_seq <= seg.last_seq
            ):
                pre_expand_span_ids.append(seg.id)
                for s in range(seg.first_seq, seg.last_seq + 1):
                    _add_seq(s)

    for s in needed_seqs:
        _add_seq(s)

    has_more = bool(positions and positions[0] > 0)
    if positions and positions[0] == 0 and runs and runs[0].first_seq > 0:
        has_more = False
    if around_id is not None:
        has_newer = bool(positions and positions[-1] < total_runs - 1)
    elif before_id is not None:
        has_newer = True
    else:
        has_newer = False

    return index_read_model.CondensedWindowSelection(
        runs=runs,
        node_ranges=node_ranges,
        pre_expand_span_ids=tuple(pre_expand_span_ids),
        target_seq=target_seq,
        cursor_seq=cursor_seq,
        has_more=has_more,
        has_newer=has_newer,
        journal_generation=generation,
        source=(inode, size, float(mtime)),
        is_prefix=is_prefix,
        covered_end=covered_end,
        covered_rows=index.scan.rows,
        covered_last_id=covered_last_id,
        total_runs=total_runs,
        selected_positions=tuple(positions),
    )


def _fetch_seq_range_from_store(
    root: Path | None,
    sid: str | None,
    resident_index: ti.TranscriptIndex | None,
    journal: Path,
    seq_lo: int,
    seq_hi: int,
    *,
    covered_end: int,
    live_inode: int,
    existing_ranges: Mapping[int, tuple[str, int, int]],
) -> dict[int, tuple[str, int, int]]:
    """Fetch ``seq -> (id, byte_start, byte_end)`` for ``[seq_lo..seq_hi]``."""
    out: dict[int, tuple[str, int, int]] = {}
    missing = [s for s in range(seq_lo, seq_hi + 1) if s not in existing_ranges]
    for s in range(seq_lo, seq_hi + 1):
        if s in existing_ranges:
            out[s] = existing_ranges[s]
    if not missing:
        return out
    if resident_index is not None:
        seq_to_id = {seq: eid for eid, seq in resident_index.journal_rows.items()}
        for s in missing:
            eid = seq_to_id.get(s)
            if eid is not None:
                span = resident_index.journal_ranges.get(eid)
                if span is not None and 0 <= span[0] < span[1] <= covered_end:
                    out[s] = (eid, span[0], span[1])
        if len(out) == (seq_hi - seq_lo + 1):
            return out
    if root is not None and sid is not None:
        # Read contiguous node range from the witnessed SQLite companion.
        def _select_range(
            db: Any, pub: Any, _meta: dict[str, Any]
        ) -> dict[int, tuple[str, int, int]]:
            if pub.signature[0] != live_inode or pub.signature[1] != covered_end:
                raise ValueError("signature moved")
            found: dict[int, tuple[str, int, int]] = {}
            for nid, nseq, bstart, bend in db.execute(
                "SELECT id, seq, byte_start, byte_end FROM nodes "
                "WHERE seq BETWEEN ? AND ? ORDER BY seq ASC",
                (seq_lo, seq_hi),
            ):
                s_i, e_i = int(bstart), int(bend)
                if not (0 <= s_i < e_i <= covered_end):
                    raise ValueError("byte range out of bounds")
                found[int(nseq)] = (str(nid), s_i, e_i)
            return found

        res = index_read_model._read(root, sid, _select_range, prefix_ok=True)
        if res.state == "ready" and isinstance(res.value, dict):
            out.update(res.value)
    return out


def _read_appended_suffix(
    journal: Path,
    *,
    covered_end: int,
    covered_rows: int,
    covered_last_id: str,
    live_inode: int,
    live_size: int,
) -> tuple[list[tuple[int, TranscriptEntry, int, int]], list[ti._Row]]:
    """Verify append prefix and read all complete rows in ``[covered_end, live_size)``.

    Returns ``(entries_with_ranges, classified_rows)`` or raises
    :class:`_CompanionMismatch` if the journal moved or contains a torn line.
    """
    if covered_end > 0 and covered_last_id:
        if not ti._verify_tail(journal, covered_end, covered_last_id):
            raise _CompanionMismatch("prefix boundary witness mismatch")
    delta = live_size - covered_end
    if delta <= 0 or delta > CONDENSED_PREFIX_MAX_BYTES:
        raise _CompanionMismatch("delta out of append-prefix bound")
    try:
        with journal.open("rb") as handle:
            if os.fstat(handle.fileno()).st_ino != live_inode:
                raise _CompanionMismatch("inode moved")
            handle.seek(covered_end)
            data = handle.read(delta)
    except OSError as exc:
        raise _CompanionMismatch(str(exc)) from exc
    if len(data) != delta or not data.endswith(b"\n"):
        raise _CompanionMismatch("torn appended suffix")

    entries_out: list[tuple[int, TranscriptEntry, int, int]] = []
    classified: list[ti._Row] = []
    offset = covered_end
    seq = covered_rows
    for raw in data[:-1].split(b"\n"):
        end_off = offset + len(raw) + 1
        if not raw.strip():
            seq += 1
            offset = end_off
            continue
        entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
        if entry is None:
            raise _CompanionMismatch("malformed line in appended suffix")
        row = ti._classify(seq, offset, end_off, raw[: ti._ROW_HEAD_BYTES], raw)
        entries_out.append((seq, entry, offset, end_off))
        classified.append(row)
        seq += 1
        offset = end_off
    return entries_out, classified


def _is_run_boundary_entry(entry: TranscriptEntry) -> tuple[bool, bool, bool]:
    """Return ``(starts_run, closes_run, is_attention_start)`` in O(1) without full projection."""
    etype = entry.type
    payload = entry.payload
    if etype == "custom" and isinstance(payload, Mapping):
        ctype = payload.get("custom_type")
        if ctype == "attention_started":
            return False, False, True
        if ctype == "completion_attention":
            return False, True, False
        return False, False, False
    if etype == "message" and isinstance(payload, Mapping):
        role = payload.get("role")
        if role == "user":
            # Only inspect full projection on actual user rows to filter harness chrome/receipts.
            rec = durable_record_from_entry(_wire_entry_dict(entry))
            return (rec is not None and rec.kind == "user"), False, False
        if role == "tool" and payload.get("tool_name") == "no_reply":
            rec = durable_record_from_entry(_wire_entry_dict(entry))
            return False, (rec is not None and is_quiet_turn_close(rec)), False
    return False, False, False


def _partition_entries_into_runs(
    entries_with_seq: Sequence[tuple[int, TranscriptEntry]],
    *,
    supplements: bool,
    diff_bindings: bool,
    older_rows_exist: bool,
    live_tail: bool,
    tail_at_eof: bool,
) -> list[CondensedRunSummary]:
    """Group chronological ``(seq, TranscriptEntry)`` pairs into condensed runs.

    Projects directly from already-parsed ``TranscriptEntry`` objects (zero
    JSON re-encode / re-decode) using the exact same ``walk_turns`` closure
    predicates and token-bound attention-settlement rules as
    ``transcript_index._Derivation._track_condensed_run``.
    """
    if not entries_with_seq:
        return []
    raw_rows = _raw_run_rows_from_entries(
        entries_with_seq, supplements=supplements, diff_bindings=diff_bindings
    )

    runs_out: list[CondensedRunSummary] = []
    cur_rows: list[RawRunRow] = []
    saw_work = False
    saw_terminal = False
    saw_quiet_close = False
    last_painter: CondenseRecord | None = None
    last_work_seq = -1
    att_starts: dict[str, int] = {}
    att_markers: list[tuple[int, str]] = []
    opened_from_user = False

    def _is_closed() -> bool:
        if not cur_rows:
            return True
        settled_tail = (
            last_painter is not None
            and last_painter.kind == "assistant"
            and not last_painter.streaming
            and not last_painter.calls_tools
        )
        nothing_has_run_yet = (not opened_from_user) and (not saw_work)
        return saw_terminal or saw_quiet_close or settled_tail or nothing_has_run_yet

    def _flush(*, is_tail: bool, settled: bool) -> None:
        nonlocal cur_rows, saw_work, saw_terminal, saw_quiet_close
        nonlocal last_painter, last_work_seq, opened_from_user
        if not cur_rows:
            return
        summary = project_run(
            cur_rows,
            settled=settled,
            is_tail_run=is_tail,
            older_rows_exist=older_rows_exist or bool(runs_out),
        )
        if summary is not None:
            runs_out.append(summary)
        cur_rows = []
        saw_work = False
        saw_terminal = False
        saw_quiet_close = False
        last_painter = None
        last_work_seq = -1
        opened_from_user = False

    for (seq, entry), rr in zip(entries_with_seq, raw_rows):
        if entry.type == "custom" and isinstance(entry.payload, Mapping):
            ctype = entry.payload.get("custom_type")
            details = entry.payload.get("details")
            token = str(details.get("token", "")) if isinstance(details, Mapping) else ""
            if ctype == "attention_started":
                att_starts[token] = seq
            elif ctype == "completion_attention":
                att_markers.append((seq, token))
        rec = rr.record
        if rec is None:
            # Silent / bookkeeping rows (including ``attention_started`` and
            # unanchored ``completion_attention``) never join ``cur_rows``,
            # matching ``transcript_index._Derivation._track_condensed_run``.
            continue
        if rec.kind == "user":
            if not cur_rows or _is_closed():
                _flush(is_tail=False, settled=True)
                opened_from_user = True
            cur_rows.append(rr)
            continue
        if not cur_rows:
            opened_from_user = False
        cur_rows.append(rr)
        if paints_something(rec) and not is_statement_row(rec):
            last_painter = rec
        if is_terminal_marker(rec):
            saw_terminal = True
        if is_quiet_turn_close(rec):
            saw_quiet_close = True
        if rec.kind in ("tool", "assistant"):
            saw_work = True
            last_work_seq = seq

    if cur_rows:
        first_seq = cur_rows[0].seq
        if not tail_at_eof:
            # Non-EOF slice (e.g. ``before_id`` or anchored ``around_id`` with
            # newer turns): any trailing ``attention_started`` belongs to the
            # NEXT turn past the cut and must never de-collapse this settled run.
            tail_settled = True
        elif live_tail:
            tail_settled = False
        else:
            resolvable = [m_seq for m_seq, tok in att_markers if tok in att_starts]
            last_marker_seq = resolvable[-1] if resolvable else -1
            last_start_seq = max(att_starts.values(), default=-1)
            if last_start_seq >= 0 or last_marker_seq >= 0:
                tail_settled = (
                    last_marker_seq > last_start_seq
                    and last_marker_seq >= last_work_seq
                    and last_marker_seq >= first_seq
                )
            else:
                tail_settled = _is_closed() and saw_work
        _flush(is_tail=tail_at_eof, settled=tail_settled)
    return runs_out


def _assemble_indexed_page(
    journal: Path,
    *,
    root: Path | None,
    sid: str | None,
    resident_index: ti.TranscriptIndex | None,
    selection: index_read_model.CondensedWindowSelection,
    live_source: tuple[int, int, float],
    before_id: str | None,
    around_id: str | None,
    limit_turns: int,
    display_mode: str,
    hide_cross_session: bool,
    live: bool,
    session_id: str | None,
    journal_order: bool,
    order_ids: Sequence[str] | None,
    supplements: bool,
    diff_bindings: bool,
    inline_ui: bool,
) -> CondensedPageResult:
    """Materialize a witnessed condensed window (exact or append-prefix hybrid)."""
    live_inode, live_size, _live_mtime = live_source
    runs = list(selection.runs)
    node_ranges = dict(selection.node_ranges)
    pre_expand_ids = set(selection.pre_expand_span_ids)
    has_more = selection.has_more
    has_newer = selection.has_newer
    needs_refresh = selection.is_prefix
    appended_entries: dict[int, TranscriptEntry] = {}
    total_covered_rows = selection.covered_rows
    cursor_seq = selection.cursor_seq
    target_seq = selection.target_seq

    # Append-prefix hybrid: when the live journal has grown past the companion's
    # coverage on the same inode (<= 8 MiB), read ONLY the appended suffix and
    # merge it with the tail run whenever the window reaches the companion tail
    # (tail reads, OR ``around_id`` whose target sits in the suffix OR whose
    # companion window reaches the last companion run so ``has_newer`` and
    # newly appended runs are computed against the combined journal — R1-7).
    if selection.is_prefix and live_size > selection.covered_end:
        need_suffix = (before_id is None and around_id is None) or (
            around_id is not None and (target_seq is None or not selection.has_newer)
        )
        if need_suffix:
            suffix_entries, suffix_rows = _read_appended_suffix(
                journal,
                covered_end=selection.covered_end,
                covered_rows=selection.covered_rows,
                covered_last_id=selection.covered_last_id,
                live_inode=live_inode,
                live_size=live_size,
            )
            total_covered_rows += len(suffix_entries)
            for s, e, bstart, bend in suffix_entries:
                appended_entries[s] = e
                node_ranges[s] = (e.id, bstart, bend)
            if around_id is not None and target_seq is None:
                target_seq = next((s for s, e, _, _ in suffix_entries if e.id == around_id), None)
            # Determine if any appended row moves condensed structure.
            has_structural = any(
                r.kind != "other" or r.condense_record is not None for r in suffix_rows
            )
            if has_structural:
                # Re-project the last companion run together with the appended suffix.
                seed_entries: list[tuple[int, TranscriptEntry]] = []
                prefix_runs = runs[:-1] if runs else []
                older_exists = has_more or bool(prefix_runs)
                if runs:
                    last_run = runs[-1]
                    last_ranges = _fetch_seq_range_from_store(
                        root,
                        sid,
                        resident_index,
                        journal,
                        last_run.first_seq,
                        last_run.last_seq,
                        covered_end=selection.covered_end,
                        live_inode=live_inode,
                        existing_ranges=node_ranges,
                    )
                    if len(last_ranges) < (last_run.last_seq - last_run.first_seq + 1):
                        raise _CompanionMismatch("incomplete last-run ranges")
                    node_ranges.update(last_ranges)
                    last_loaded = _pread_entries_by_seq(
                        journal, last_ranges, expected_inode=live_inode, file_size=live_size
                    )
                    seed_entries.extend(sorted(last_loaded.items(), key=lambda kv: kv[0]))
                seed_entries.extend((s, e) for s, e, _, _ in suffix_entries)
                merged_tail_runs = _partition_entries_into_runs(
                    seed_entries,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                    older_rows_exist=older_exists,
                    live_tail=live,
                    tail_at_eof=True,
                )
                combined = prefix_runs + merged_tail_runs
                if around_id is not None and target_seq is not None and combined:
                    center_pos = 0
                    for pos, run_c in enumerate(combined):
                        if run_c.first_seq <= target_seq:
                            center_pos = pos
                        else:
                            break
                    half = max(0, (limit_turns - 1) // 2)
                    start_pos = max(0, center_pos - half)
                    end_pos = min(len(combined) - 1, start_pos + limit_turns - 1)
                    start_pos = max(0, end_pos - limit_turns + 1)
                    if start_pos > 0:
                        has_more = True
                    has_newer = end_pos < len(combined) - 1
                    runs = combined[start_pos : end_pos + 1]
                    for run_c in runs:
                        segs_c = (
                            run_c.segments_by_response
                            if (
                                display_mode == "by-response"
                                and run_c.segments_by_response is not None
                            )
                            else run_c.segments_by_turn
                        )
                        for seg_c in segs_c:
                            if (
                                seg_c.first_seq is not None
                                and seg_c.last_seq is not None
                                and seg_c.first_seq <= target_seq <= seg_c.last_seq
                            ):
                                pre_expand_ids.add(seg_c.id)
                else:
                    if len(combined) > limit_turns:
                        has_more = True
                        combined = combined[-limit_turns:]
                    runs = combined

    # Empty journal / zero paintable runs.
    if not runs:
        return CondensedPageResult(
            entries=[],
            collapsed_segments=[],
            has_more=False,
            cursor_missing=bool(before_id or around_id),
            has_newer=False if around_id is not None else None,
            next_before_id=None,
            condensed_state="indexed",
            journal_generation=selection.journal_generation if journal_order else None,
            journal_order_state="ready" if journal_order else None,
            journal_ordinals={} if journal_order else None,
            journal_missing_ids=list(order_ids or []) if journal_order else None,
            needs_index_refresh=needs_refresh,
            source_signature=live_source,
        )

    # If the live session is actively streaming/waiting and this page reaches EOF,
    # force the newest run raw (unsettled) even if the companion marked it settled.
    tail_reaches_eof = not has_newer and before_id is None
    force_tail_raw = live and tail_reaches_eof and runs[-1].settled
    if force_tail_raw:
        tail_run = runs[-1]
        tail_ranges = _fetch_seq_range_from_store(
            root,
            sid,
            resident_index,
            journal,
            tail_run.first_seq,
            min(tail_run.last_seq, selection.covered_rows - 1),
            covered_end=selection.covered_end,
            live_inode=live_inode,
            existing_ranges=node_ranges,
        )
        node_ranges.update(tail_ranges)

    # Check if any run needs mid-run re-projection (``before_id`` inside a run)
    # or full cross-session re-projection (``hide_cross_session=True``, B3).
    extra_full_run_seqs: set[int] = set()
    hide_cross_reproj_indices: set[int] = set()
    mid_cut_run_idx: int | None = None
    for idx, run in enumerate(runs):
        if cursor_seq is not None and run.first_seq < cursor_seq <= run.last_seq:
            mid_cut_run_idx = idx
            for s in range(run.first_seq, cursor_seq):
                extra_full_run_seqs.add(s)
        elif (
            hide_cross_session
            and run.settled
            and _run_needs_hide_cross_reprojection(run, display_mode)
        ):
            hide_cross_reproj_indices.add(idx)
            if run.first_seq < selection.covered_rows:
                r_ranges = _fetch_seq_range_from_store(
                    root,
                    sid,
                    resident_index,
                    journal,
                    run.first_seq,
                    min(run.last_seq, selection.covered_rows - 1),
                    covered_end=selection.covered_end,
                    live_inode=live_inode,
                    existing_ranges=node_ranges,
                )
                node_ranges.update(r_ranges)
            for s in range(run.first_seq, run.last_seq + 1):
                extra_full_run_seqs.add(s)

    # Collect all seqs we need to pread from disk (only those not already in appended_entries).
    seqs_to_load: set[int] = set(extra_full_run_seqs)
    for idx, run in enumerate(runs):
        is_raw_tail = (not run.settled) or (force_tail_raw and idx == len(runs) - 1)
        if is_raw_tail:
            for s in range(run.first_seq, run.last_seq + 1):
                seqs_to_load.add(s)
            continue
        seqs_to_load.update(run.visible_seqs_by_turn)
        if display_mode == "by-response":
            seqs_to_load.update(run.narration_seqs)
        segs = (
            run.segments_by_response
            if (display_mode == "by-response" and run.segments_by_response is not None)
            else run.segments_by_turn
        )
        for seg in segs:
            seqs_to_load.update(seg.media_seqs)
            if seg.id in pre_expand_ids and seg.first_seq is not None and seg.last_seq is not None:
                for s in range(seg.first_seq, seg.last_seq + 1):
                    seqs_to_load.add(s)

    # Ensure we have byte ranges for every seq we plan to pread (if any came from
    # merged tail runs or live-tail raw expansion).
    missing_from_ranges = [
        s for s in seqs_to_load if s not in appended_entries and s not in node_ranges
    ]
    if missing_from_ranges:
        lo_m, hi_m = min(missing_from_ranges), max(missing_from_ranges)
        if hi_m < selection.covered_rows:
            fetched = _fetch_seq_range_from_store(
                root,
                sid,
                resident_index,
                journal,
                lo_m,
                hi_m,
                covered_end=selection.covered_end,
                live_inode=live_inode,
                existing_ranges=node_ranges,
            )
            node_ranges.update(fetched)

    ranges_to_pread: dict[int, tuple[str, int, int]] = {}
    for s in seqs_to_load:
        if s in appended_entries:
            continue
        rng = node_ranges.get(s)
        if rng is None:
            raise _CompanionMismatch(f"missing byte range for seq {s}")
        ranges_to_pread[s] = rng

    raw_by_seq: dict[int, TranscriptEntry] = dict(appended_entries)
    if ranges_to_pread:
        raw_by_seq.update(
            _pread_entries_by_seq(
                journal, ranges_to_pread, expected_inode=live_inode, file_size=live_size
            )
        )

    # Now project each run into visible entries + collapsed segments in chronological order.
    visible_raw_pairs: list[tuple[int | None, TranscriptEntry]] = []
    collapsed_out: list[dict[str, Any]] = []
    seen_visible_seqs: set[int] = set()

    for idx, run in enumerate(runs):
        is_raw_tail = (not run.settled) or (force_tail_raw and idx == len(runs) - 1)
        if is_raw_tail:
            for s in range(run.first_seq, run.last_seq + 1):
                entry = raw_by_seq.get(s)
                if entry is None:
                    continue
                if hide_cross_session:
                    rec = durable_record_from_entry(
                        _wire_entry_dict(entry),
                        seq=s,
                        supplements=supplements,
                        diff_bindings=diff_bindings,
                    )
                    if rec is not None and is_cross_session_record(rec):
                        continue
                if s not in seen_visible_seqs:
                    seen_visible_seqs.add(s)
                    visible_raw_pairs.append((s, entry))
            continue

        active_run = run
        reprojected_hide_cross = False
        if idx == mid_cut_run_idx and cursor_seq is not None:
            cut_entries = [
                (s, raw_by_seq[s]) for s in range(run.first_seq, cursor_seq) if s in raw_by_seq
            ]
            if hide_cross_session:
                reproj = _reproject_run_hide_cross(
                    cut_entries,
                    settled=True,
                    is_tail_run=False,
                    older_rows_exist=has_more or idx > 0,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                )
                reprojected_hide_cross = True
            else:
                reproj = project_run(
                    _raw_run_rows_from_entries(
                        cut_entries, supplements=supplements, diff_bindings=diff_bindings
                    ),
                    settled=True,
                    is_tail_run=False,
                    older_rows_exist=has_more or idx > 0,
                )
            if reproj is None:
                continue
            active_run = reproj
        elif idx in hide_cross_reproj_indices:
            full_entries = [
                (s, raw_by_seq[s])
                for s in range(run.first_seq, run.last_seq + 1)
                if s in raw_by_seq
            ]
            reproj = _reproject_run_hide_cross(
                full_entries,
                settled=True,
                is_tail_run=(idx == len(runs) - 1 and tail_reaches_eof),
                older_rows_exist=has_more or idx > 0,
                supplements=supplements,
                diff_bindings=diff_bindings,
            )
            if reproj is None:
                continue
            active_run = reproj
            reprojected_hide_cross = True

        cross_vis = set(active_run.cross_session_visible_seqs) if hide_cross_session else set()
        vis_seqs = set(active_run.visible_seqs_by_turn)
        if display_mode == "by-response":
            vis_seqs.update(active_run.narration_seqs)
        vis_seqs -= cross_vis

        segs = (
            active_run.segments_by_response
            if (display_mode == "by-response" and active_run.segments_by_response is not None)
            else active_run.segments_by_turn
        )
        for seg in segs:
            if (
                seg.first_seq is not None
                and seg.last_seq is not None
                and (
                    seg.id in pre_expand_ids
                    or (target_seq is not None and seg.first_seq <= target_seq <= seg.last_seq)
                )
            ):
                # Pre-expand the segment containing ``around_id`` so the jump target
                # arrives directly in ``entries`` (matching by ``target_seq`` too when
                # ``_reproject_run_hide_cross`` changed ``seg.id`` by stripping leading
                # cross-session rows — R2-1).
                for s in range(seg.first_seq, seg.last_seq + 1):
                    entry_s = raw_by_seq.get(s)
                    if entry_s is None:
                        continue
                    if hide_cross_session:
                        rec_s = durable_record_from_entry(
                            _wire_entry_dict(entry_s),
                            seq=s,
                            supplements=supplements,
                            diff_bindings=diff_bindings,
                        )
                        if rec_s is not None and is_cross_session_record(rec_s):
                            continue
                    vis_seqs.add(s)
                continue
            wire_seg = _segment_to_wire(
                seg,
                raw_by_seq,
                hide_cross_session=hide_cross_session and not reprojected_hide_cross,
                include_seqs=True,
            )
            if wire_seg is not None:
                collapsed_out.append(wire_seg)

        for s in sorted(vis_seqs):
            entry = raw_by_seq.get(s)
            if entry is None or s in seen_visible_seqs:
                continue
            seen_visible_seqs.add(s)
            visible_raw_pairs.append((s, entry))

    visible_raw_pairs.sort(key=lambda pair: pair[0] if pair[0] is not None else -1)
    entries, surviving_raw = _strip_and_clip_entries(
        visible_raw_pairs,
        session_id=session_id,
        supplements=supplements,
        diff_bindings=diff_bindings,
        journal_order=journal_order,
        clip_reason="open_frame_cap",
    )
    collapsed_out.sort(key=lambda seg: (seg["first_seq"] if seg["first_seq"] is not None else -1))

    # Compute exact earliest journal entry id covered by this page.
    next_before_id = _compute_next_before_id(runs, entries, collapsed_out)

    # Journal ordinals & missing ids when ``journal_order=True``.
    ordinals: dict[str, int] | None = None
    missing_ids: list[str] | None = None
    if journal_order:
        ordinals = {}
        for row in entries:
            if isinstance(row.get("journal_seq"), int):
                ordinals[str(row["id"])] = row["journal_seq"]
        for seg in collapsed_out:
            if isinstance(seg.get("first_seq"), int):
                ordinals[str(seg["span_start_id"])] = seg["first_seq"]
        missing_ids = []
        if order_ids:
            needed_order = [oid for oid in order_ids if oid not in ordinals]
            if needed_order:
                _resolve_extra_ordinals(
                    root,
                    sid,
                    resident_index,
                    appended_entries,
                    needed_order,
                    ordinals,
                    missing_ids,
                )

    inline_ui_sidecar: dict[str, Any] | None = None
    if inline_ui:
        tmp_answer: dict[str, Any] = {"entries": entries}
        attach_journal_inline_ui(tmp_answer, surviving_raw)
        if isinstance(tmp_answer.get("inline_ui"), dict):
            inline_ui_sidecar = tmp_answer["inline_ui"]

    return CondensedPageResult(
        entries=entries,
        collapsed_segments=collapsed_out,
        has_more=has_more,
        cursor_missing=False,
        has_newer=has_newer if around_id is not None else None,
        next_before_id=next_before_id,
        condensed_state="indexed",
        journal_generation=selection.journal_generation if journal_order else None,
        journal_order_state="ready" if journal_order else None,
        journal_ordinals=ordinals,
        journal_missing_ids=missing_ids,
        inline_ui=inline_ui_sidecar,
        needs_index_refresh=needs_refresh,
        source_signature=live_source,
    )


def _compute_next_before_id(
    runs: Sequence[CondensedRunSummary],
    entries: Sequence[Mapping[str, Any]],
    collapsed_segments: Sequence[Mapping[str, Any]],
) -> str | None:
    """Earliest journal entry id covered by this condensed page.

    Comparing the oldest run's ``first_id`` against ``entries[0].id`` and
    ``collapsed_segments[0].span_start_id`` guarantees backward pagination
    neither skips nor duplicates rows even when the oldest item is a collapsed
    segment or a cross-session row hidden by ``hide_cross_session=1``.
    """
    candidates: list[tuple[int, str]] = []
    if runs:
        candidates.append((runs[0].first_seq, runs[0].first_id))
    if entries:
        seq = entries[0].get("journal_seq")
        if isinstance(seq, int):
            candidates.append((seq, str(entries[0]["id"])))
    if collapsed_segments:
        seq = collapsed_segments[0].get("first_seq")
        if isinstance(seq, int):
            candidates.append((seq, str(collapsed_segments[0]["span_start_id"])))
    if candidates:
        candidates.sort(key=lambda pair: pair[0])
        return candidates[0][1]
    if runs:
        return runs[0].first_id
    if entries:
        return str(entries[0]["id"])
    if collapsed_segments:
        return str(collapsed_segments[0]["span_start_id"])
    return None


def _resolve_extra_ordinals(
    root: Path | None,
    sid: str | None,
    resident_index: ti.TranscriptIndex | None,
    appended_entries: Mapping[int, TranscriptEntry],
    needed: Sequence[str],
    ordinals: dict[str, int],
    missing_ids: list[str],
) -> None:
    """Resolve requested ``order_ids`` not already present on the served page."""
    appended_by_id = {e.id: s for s, e in appended_entries.items()}
    remaining: list[str] = []
    for oid in needed:
        if oid in appended_by_id:
            ordinals[oid] = appended_by_id[oid]
        elif resident_index is not None and oid in resident_index.journal_rows:
            ordinals[oid] = resident_index.journal_rows[oid]
        else:
            remaining.append(oid)
    if not remaining:
        return
    if root is not None and sid is not None:

        def _lookup(db: Any, _pub: Any, _meta: dict[str, Any]) -> dict[str, int]:
            found: dict[str, int] = {}
            for idx in range(0, len(remaining), 128):
                chunk = remaining[idx : idx + 128]
                slots = ",".join("?" for _ in chunk)
                for nid, nseq in db.execute(
                    f"SELECT id, seq FROM nodes WHERE id IN ({slots})", chunk
                ):
                    found[str(nid)] = int(nseq)
            return found

        res = index_read_model._read(root, sid, _lookup, prefix_ok=True)
        if res.state == "ready" and isinstance(res.value, dict):
            ordinals.update(res.value)
    for oid in remaining:
        if oid not in ordinals:
            missing_ids.append(oid)


# ---------------------------------------------------------------------------
# Path 3: Bounded Cold Backward Streaming Fallback
# ---------------------------------------------------------------------------


def _locate_entry_span(
    handle: Any, end_of_file: int, cursor_id: str
) -> tuple[int, int, TranscriptEntry] | None:
    """Locate ``cursor_id`` and return ``(row_start, row_end, TranscriptEntry)``.

    ``transcript._locate_cursor_row`` returns ``row_end`` (the byte offset right
    after the cursor row's terminating newline). This helper walks back to the
    preceding newline to recover ``row_start`` and decodes the verified row.
    """
    row_end = _locate_cursor_row(handle, end_of_file, cursor_id)
    if row_end is None or row_end <= 0:
        return None
    # Walk backward from just before the terminating newline to find line start.
    pos = row_end - 1
    handle.seek(pos)
    if handle.read(1) == b"\n":
        pos -= 1
    chunk_size = 64 * 1024
    line_start = 0
    while pos >= 0:
        read_from = max(0, pos - chunk_size + 1)
        handle.seek(read_from)
        buf = handle.read(pos - read_from + 1)
        nl = buf.rfind(b"\n")
        if nl != -1:
            line_start = read_from + nl + 1
            break
        if read_from == 0:
            line_start = 0
            break
        pos = read_from - 1
    if row_end - line_start > _MAX_INDEXED_ROW_BYTES:
        return None
    handle.seek(line_start)
    raw = handle.read(row_end - line_start)
    if raw.endswith(b"\n"):
        raw = raw[:-1]
    if raw.endswith(b"\r"):
        raw = raw[:-1]
    entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
    if entry is None or entry.id != cursor_id:
        return None
    return line_start, row_end, entry


def _can_head_skip_cold_line(raw: bytes) -> bool:
    """Fast pre-parse skip for known non-paintable ``type:"custom"`` rows.

    Returns ``True`` ONLY when the raw line is provably a non-paintable
    bookkeeping custom row (never ``completion_attention``, ``attention_started``,
    ``supplement_v1``, or ``tool_call_diff_binding_v1``).
    """
    head = raw[: ti._ROW_HEAD_BYTES]
    if b'"type":"custom"' not in head and b'"type": "custom"' not in head:
        return False
    return any(needle in head for needle in _COLD_SKIP_CUSTOM_TYPES)


def read_condensed_tail_streaming(
    directory: str | Path,
    *,
    before_id: str | None = None,
    around_id: str | None = None,
    limit_turns: int = CONDENSED_DEFAULT_LIMIT,
    display_mode: Literal["by-turn", "by-response"] = "by-turn",
    hide_cross_session: bool = False,
    live: bool = False,
    session_id: str | None = None,
    journal_order: bool = False,
    supplements: bool = False,
    diff_bindings: bool = False,
    inline_ui: bool = False,
    max_bytes: int = CONDENSED_SNAPSHOT_BUDGET_BYTES,
    max_seconds: float = CONDENSED_SNAPSHOT_BUDGET_S,
) -> CondensedPageResult:
    """Bounded cold backward streaming fallback when no valid index exists.

    Walks backward in 256 KiB chunks, skipping non-paintable bookkeeping custom
    rows before ``json.loads``, until ``limit_turns`` complete runs are
    accumulated OR ``max_bytes`` / ``max_seconds`` is reached. Runs the exact
    same ``condensed_projection.project_run`` over the accumulated runs and
    returns ``condensed_state="streaming"`` with ``needs_index_refresh=True``.
    """
    path = _resolved_transcript_path(directory)
    if path is None:
        return CondensedPageResult(
            entries=[],
            collapsed_segments=[],
            has_more=False,
            cursor_missing=bool(before_id or around_id),
            has_newer=False if around_id is not None else None,
            next_before_id=None,
            condensed_state="streaming",
            journal_order_state="building" if journal_order else None,
            needs_index_refresh=False,
        )

    started = time.monotonic()
    deadline = started + max(0.01, max_seconds)
    limit_clamped = max(1, min(int(limit_turns), CONDENSED_MAX_LIMIT))
    source_sig: tuple[int, int, float] | None = None

    with path.open("rb") as handle:
        st = os.fstat(handle.fileno())
        end_of_file = st.st_size
        source_sig = (st.st_ino, st.st_size, st.st_mtime)

        scan_end = end_of_file
        forward_entries: list[TranscriptEntry] = []
        has_newer: bool | None = None
        tail_at_eof = before_id is None and around_id is None

        if around_id is not None:
            located = _locate_entry_span(handle, end_of_file, around_id)
            if located is None:
                return CondensedPageResult(
                    entries=[],
                    collapsed_segments=[],
                    has_more=False,
                    cursor_missing=True,
                    has_newer=None,
                    next_before_id=None,
                    condensed_state="streaming",
                    journal_order_state="building" if journal_order else None,
                    needs_index_refresh=True,
                    source_signature=source_sig,
                )
            anchor_start, anchor_end, anchor_entry = located
            scan_end = anchor_start
            forward_entries.append(anchor_entry)
            # Read bounded forward runs after ``around_id``.
            half_after = max(1, limit_clamped // 2)
            fwd_runs = 0
            fwd_bytes = 0
            fwd_budget = max_bytes // 2
            handle.seek(anchor_end)
            has_newer = False
            while handle.tell() < end_of_file:
                raw_line = handle.readline()
                if not raw_line:
                    break
                fwd_bytes += len(raw_line)
                if not raw_line.strip() or _can_head_skip_cold_line(raw_line):
                    if fwd_bytes >= fwd_budget or time.monotonic() >= deadline:
                        has_newer = handle.tell() < end_of_file
                        break
                    continue
                entry = TranscriptEntry.from_json(raw_line.decode("utf-8", errors="replace"))
                if entry is None:
                    continue
                starts_run, _, _ = _is_run_boundary_entry(entry)
                if starts_run and len(forward_entries) > 1:
                    fwd_runs += 1
                    if fwd_runs > half_after:
                        has_newer = True
                        break
                forward_entries.append(entry)
                if fwd_bytes >= fwd_budget or time.monotonic() >= deadline:
                    has_newer = handle.tell() < end_of_file
                    break
            tail_at_eof = not has_newer
        elif before_id is not None:
            located = _locate_entry_span(handle, end_of_file, before_id)
            if located is None:
                return CondensedPageResult(
                    entries=[],
                    collapsed_segments=[],
                    has_more=False,
                    cursor_missing=True,
                    has_newer=None,
                    next_before_id=None,
                    condensed_state="streaming",
                    journal_order_state="building" if journal_order else None,
                    needs_index_refresh=True,
                    source_signature=source_sig,
                )
            scan_end = located[0]
            tail_at_eof = False

        # Backward streaming walk in 256 KiB chunks.
        target_back_runs = (
            max(1, limit_clamped - max(1, limit_clamped // 2))
            if around_id is not None
            else limit_clamped
        )
        backward_rev: list[TranscriptEntry] = []
        run_heads_seen = 0
        reached_bof = scan_end == 0
        hit_budget = False
        bytes_scanned = 0
        stop_walk = False

        if scan_end > 0:
            for chunk_start, lines in _iter_complete_lines_backward(
                handle,
                scan_end,
                chunk_bytes=CONDENSED_STREAM_CHUNK_BYTES,
                max_bytes=max_bytes,
            ):
                bytes_scanned = scan_end - chunk_start
                stop_line_idx = -1
                for line_idx, raw in enumerate(lines):
                    if not raw.strip() or _can_head_skip_cold_line(raw):
                        continue
                    entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
                    if entry is None:
                        continue
                    backward_rev.append(entry)
                    starts_run, _, _ = _is_run_boundary_entry(entry)
                    if starts_run:
                        run_heads_seen += 1
                        if run_heads_seen >= target_back_runs:
                            stop_walk = True
                            stop_line_idx = line_idx
                            # Include an immediately preceding ``attention_started``
                            # in this chunk so token-bound settlement and ``reached_bof``
                            # see the real ``[attention_started][user]`` pair.
                            peek_idx = line_idx + 1
                            while peek_idx < len(lines) and not lines[peek_idx].strip():
                                peek_idx += 1
                            if peek_idx < len(lines):
                                peek_raw = lines[peek_idx]
                                if b'"attention_started"' in peek_raw[: ti._ROW_HEAD_BYTES]:
                                    peek_entry = TranscriptEntry.from_json(
                                        peek_raw.decode("utf-8", errors="replace")
                                    )
                                    if (
                                        peek_entry is not None
                                        and peek_entry.type == "custom"
                                        and isinstance(peek_entry.payload, Mapping)
                                        and peek_entry.payload.get("custom_type")
                                        == "attention_started"
                                    ):
                                        backward_rev.append(peek_entry)
                                        stop_line_idx = peek_idx
                            break
                if stop_walk:
                    # Only reached BOF if this chunk started at byte 0 AND no
                    # non-empty older lines remain after ``stop_line_idx`` in it.
                    older_in_chunk = any(ln.strip() for ln in lines[stop_line_idx + 1 :])
                    reached_bof = chunk_start == 0 and not older_in_chunk
                    break
                if chunk_start == 0:
                    reached_bof = True
                    break
                if bytes_scanned >= max_bytes or time.monotonic() >= deadline:
                    hit_budget = True
                    break
            else:
                if bytes_scanned >= max_bytes and scan_end > max_bytes:
                    hit_budget = True

    backward_rev.reverse()
    all_entries = backward_rev + forward_entries
    if not all_entries:
        return CondensedPageResult(
            entries=[],
            collapsed_segments=[],
            has_more=not reached_bof,
            cursor_missing=False,
            has_newer=has_newer,
            next_before_id=None,
            condensed_state="streaming",
            journal_order_state="building" if journal_order else None,
            needs_index_refresh=True,
            source_signature=source_sig,
        )

    has_more = (not reached_bof) or hit_budget
    entries_with_seq = [(idx, e) for idx, e in enumerate(all_entries)]
    raw_by_seq = {idx: e for idx, e in entries_with_seq}
    runs = _partition_entries_into_runs(
        entries_with_seq,
        supplements=supplements,
        diff_bindings=diff_bindings,
        older_rows_exist=has_more,
        live_tail=live,
        tail_at_eof=tail_at_eof,
    )
    if len(runs) > limit_clamped:
        has_more = True
        if around_id is None:
            runs = runs[-limit_clamped:]
        else:
            # Keep window centered on ``around_id``.
            target_idx = next(
                (i for i, (_, e) in enumerate(entries_with_seq) if e.id == around_id), 0
            )
            center_r = 0
            for r_idx, r in enumerate(runs):
                if r.first_seq <= target_idx:
                    center_r = r_idx
            half = max(0, (limit_clamped - 1) // 2)
            s_r = max(0, center_r - half)
            e_r = min(len(runs) - 1, s_r + limit_clamped - 1)
            s_r = max(0, e_r - limit_clamped + 1)
            if e_r < len(runs) - 1:
                has_newer = True
            if s_r > 0:
                has_more = True
            runs = runs[s_r : e_r + 1]

    # Locate ``around_id`` seq in local slice for pre-expansion.
    local_target_seq: int | None = None
    if around_id is not None:
        local_target_seq = next((s for s, e in entries_with_seq if e.id == around_id), None)

    visible_raw_pairs: list[tuple[int | None, TranscriptEntry]] = []
    collapsed_out: list[dict[str, Any]] = []
    seen_seqs: set[int] = set()

    for r_idx, run in enumerate(runs):
        active_run = run
        if (
            hide_cross_session
            and run.settled
            and _run_needs_hide_cross_reprojection(run, display_mode)
        ):
            run_entries = [
                (s, raw_by_seq[s])
                for s in range(run.first_seq, run.last_seq + 1)
                if s in raw_by_seq
            ]
            reproj = _reproject_run_hide_cross(
                run_entries,
                settled=True,
                is_tail_run=(r_idx == len(runs) - 1 and tail_at_eof),
                older_rows_exist=has_more or r_idx > 0,
                supplements=supplements,
                diff_bindings=diff_bindings,
            )
            if reproj is None:
                continue
            active_run = reproj

        if not active_run.settled:
            for s in range(active_run.first_seq, active_run.last_seq + 1):
                entry = raw_by_seq.get(s)
                if entry is None or s in seen_seqs:
                    continue
                if hide_cross_session:
                    rec = durable_record_from_entry(
                        _wire_entry_dict(entry),
                        seq=s,
                        supplements=supplements,
                        diff_bindings=diff_bindings,
                    )
                    if rec is not None and is_cross_session_record(rec):
                        continue
                seen_seqs.add(s)
                visible_raw_pairs.append((None, entry))
            continue

        cross_vis = set(active_run.cross_session_visible_seqs) if hide_cross_session else set()
        vis_seqs = set(active_run.visible_seqs_by_turn)
        if display_mode == "by-response":
            vis_seqs.update(active_run.narration_seqs)
        vis_seqs -= cross_vis

        segs = (
            active_run.segments_by_response
            if (display_mode == "by-response" and active_run.segments_by_response is not None)
            else active_run.segments_by_turn
        )
        already_reprojected = active_run is not run
        for seg in segs:
            if (
                local_target_seq is not None
                and seg.first_seq is not None
                and seg.last_seq is not None
                and seg.first_seq <= local_target_seq <= seg.last_seq
            ):
                for s in range(seg.first_seq, seg.last_seq + 1):
                    entry_s = raw_by_seq.get(s)
                    if entry_s is None:
                        continue
                    if hide_cross_session:
                        rec_s = durable_record_from_entry(
                            _wire_entry_dict(entry_s),
                            seq=s,
                            supplements=supplements,
                            diff_bindings=diff_bindings,
                        )
                        if rec_s is not None and is_cross_session_record(rec_s):
                            continue
                    vis_seqs.add(s)
                continue
            wire_seg = _segment_to_wire(
                seg,
                raw_by_seq,
                hide_cross_session=hide_cross_session and not already_reprojected,
                include_seqs=False,
            )
            if wire_seg is not None:
                collapsed_out.append(wire_seg)

        for s in sorted(vis_seqs):
            entry = raw_by_seq.get(s)
            if entry is None or s in seen_seqs:
                continue
            seen_seqs.add(s)
            visible_raw_pairs.append((None, entry))

    entries, surviving_raw = _strip_and_clip_entries(
        visible_raw_pairs,
        session_id=session_id,
        supplements=supplements,
        diff_bindings=diff_bindings,
        journal_order=False,
        clip_reason="open_frame_cap",
    )

    # Earliest raw entry id covered by the streamed window.
    next_before_id: str | None = None
    if runs:
        next_before_id = runs[0].first_id
    elif all_entries:
        next_before_id = all_entries[0].id

    inline_ui_sidecar: dict[str, Any] | None = None
    if inline_ui:
        tmp_answer: dict[str, Any] = {"entries": entries}
        attach_journal_inline_ui(tmp_answer, surviving_raw)
        if isinstance(tmp_answer.get("inline_ui"), dict):
            inline_ui_sidecar = tmp_answer["inline_ui"]

    return CondensedPageResult(
        entries=entries,
        collapsed_segments=collapsed_out,
        has_more=has_more,
        cursor_missing=False,
        has_newer=has_newer,
        next_before_id=next_before_id,
        condensed_state="streaming",
        journal_generation=None,
        journal_order_state="building" if journal_order else None,
        inline_ui=inline_ui_sidecar,
        needs_index_refresh=True,
        source_signature=source_sig,
    )


# ---------------------------------------------------------------------------
# Public Entry Point 1: read_condensed_page
# ---------------------------------------------------------------------------


def read_condensed_page(
    directory: str | Path,
    *,
    before_id: str | None = None,
    around_id: str | None = None,
    limit_turns: int = CONDENSED_DEFAULT_LIMIT,
    display_mode: Literal["by-turn", "by-response"] = "by-turn",
    hide_cross_session: bool = False,
    live: bool = False,
    session_id: str | None = None,
    journal_order: bool = False,
    order_ids: Sequence[str] | None = None,
    supplements: bool = False,
    diff_bindings: bool = False,
    inline_ui: bool = False,
    snapshot_budget: bool = False,
) -> CondensedPageResult:
    """Read one condensed transcript page via SQLite companion, resident index, or streaming.

    Safe to call from a worker thread (``asyncio.to_thread``). Never mutates the
    journal or writes index files on the request hot path.
    """
    session_dir = Path(directory)
    limit_clamped = max(1, min(int(limit_turns), CONDENSED_MAX_LIMIT))
    plain = _plain_journal_sig(session_dir)
    coords = _store_coords(session_dir)

    if plain is not None and coords is not None:
        journal, live_source = plain
        root, sid = coords
        resident_idx = ti.resident(root, sid)
        # Path 1: SQLite companion (exact or append-prefix hybrid).
        selection: index_read_model.CondensedWindowSelection | None = None
        try:
            res = index_read_model.condensed_window(
                root,
                sid,
                before_id=before_id,
                around_id=around_id,
                limit_turns=limit_clamped,
                display_mode=display_mode,
                source=live_source,
                prefix_ok=True,
            )
            if res.state == "ready" and isinstance(
                res.value, index_read_model.CondensedWindowSelection
            ):
                selection = res.value
        except Exception:  # noqa: BLE001 — fall through to resident / streaming
            selection = None

        # Path 2: Resident in-memory TranscriptIndex.
        if selection is None and resident_idx is not None:
            try:
                selection = _resident_condensed_window(
                    resident_idx,
                    live_source=live_source,
                    before_id=before_id,
                    around_id=around_id,
                    limit_turns=limit_clamped,
                    display_mode=display_mode,
                )
            except Exception:  # noqa: BLE001
                selection = None

        if selection is not None:
            try:
                return _assemble_indexed_page(
                    journal,
                    root=root,
                    sid=sid,
                    resident_index=resident_idx,
                    selection=selection,
                    live_source=live_source,
                    before_id=before_id,
                    around_id=around_id,
                    limit_turns=limit_clamped,
                    display_mode=display_mode,
                    hide_cross_session=hide_cross_session,
                    live=live,
                    session_id=session_id or sid,
                    journal_order=journal_order,
                    order_ids=order_ids,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                    inline_ui=inline_ui,
                )
            except _CompanionMismatch:
                # Corrupt or racing companion -> fall back transparently to streaming.
                pass

    # Path 3: Bounded cold backward streaming fallback.
    return read_condensed_tail_streaming(
        session_dir,
        before_id=before_id,
        around_id=around_id,
        limit_turns=limit_clamped,
        display_mode=display_mode,
        hide_cross_session=hide_cross_session,
        live=live,
        session_id=session_id or (coords[1] if coords else None),
        journal_order=journal_order,
        supplements=supplements,
        diff_bindings=diff_bindings,
        inline_ui=inline_ui,
        max_bytes=(
            CONDENSED_SNAPSHOT_BUDGET_BYTES if snapshot_budget else CONDENSED_HISTORY_BUDGET_BYTES
        ),
        max_seconds=(
            CONDENSED_SNAPSHOT_BUDGET_S if snapshot_budget else CONDENSED_HISTORY_BUDGET_S
        ),
    )


# ---------------------------------------------------------------------------
# Public Entry Point 2: read_history_span (Lazy Bar Expand)
# ---------------------------------------------------------------------------


def _resolve_span_node(
    root: Path | None,
    sid: str | None,
    resident_index: ti.TranscriptIndex | None,
    entry_id: str,
    live_source: tuple[int, int, float] | None,
) -> tuple[int, int, int | None, str | None] | None:
    """Return ``(byte_start, byte_end, seq, journal_generation)`` for ``entry_id``, or ``None``."""
    if resident_index is not None and live_source is not None:
        sig = resident_index.sig
        if (
            sig.get("inode") == live_source[0]
            and isinstance(sig.get("size"), int)
            and sig["size"] <= live_source[1]
        ):
            span = resident_index.journal_ranges.get(entry_id)
            seq = resident_index.journal_rows.get(entry_id)
            if span is not None and 0 <= span[0] < span[1] <= live_source[1]:
                return span[0], span[1], seq, resident_index.journal_generation
    if root is not None and sid is not None:

        def _select_node(
            db: Any, pub: Any, meta: dict[str, Any]
        ) -> tuple[int, int, int, str] | None:
            if live_source is not None:
                index_read_model._prefix_source(pub, live_source, True)
            row = db.execute(
                "SELECT byte_start, byte_end, seq FROM nodes WHERE id=?", (entry_id,)
            ).fetchone()
            if row is None:
                return None
            bstart, bend, seq = int(row[0]), int(row[1]), int(row[2])
            if not (0 <= bstart < bend <= pub.signature[1]):
                raise ValueError("node byte range out of bounds")
            return bstart, bend, seq, str(meta["journal_generation"])

        try:
            res = index_read_model._read(root, sid, _select_node, prefix_ok=True)
            if res.state == "ready" and isinstance(res.value, tuple):
                return res.value
        except Exception:  # noqa: BLE001
            return None
    return None


def _verify_entry_at_offset(
    handle: Any, end_of_file: int, offset: int, expected_id: str
) -> tuple[int, int, TranscriptEntry] | None:
    """Verify a line boundary at ``offset`` parses to ``expected_id``."""
    if offset < 0 or offset >= end_of_file:
        return None
    if offset > 0:
        handle.seek(offset - 1)
        if handle.read(1) != b"\n":
            return None
    handle.seek(offset)
    raw = handle.readline(_MAX_INDEXED_ROW_BYTES + 1)
    if not raw or len(raw) > _MAX_INDEXED_ROW_BYTES:
        return None
    end_off = offset + len(raw)
    line = raw[:-1] if raw.endswith(b"\n") else raw
    if line.endswith(b"\r"):
        line = line[:-1]
    entry = TranscriptEntry.from_json(line.decode("utf-8", errors="replace"))
    if entry is None or entry.id != expected_id:
        return None
    return offset, end_off, entry


def _has_assistant_tool_calls(row: Mapping[str, Any]) -> bool:
    if row.get("type") != "message":
        return False
    payload = row.get("payload")
    if not isinstance(payload, Mapping):
        return False
    if payload.get("role") != "assistant":
        return False
    tcs = payload.get("tool_calls")
    return isinstance(tcs, list) and len(tcs) > 0


def _is_tool_row(row: Mapping[str, Any]) -> bool:
    if row.get("type") != "message":
        return False
    payload = row.get("payload")
    return isinstance(payload, Mapping) and payload.get("role") == "tool"


def read_history_span(
    directory: str | Path,
    *,
    from_id: str,
    to_id: str,
    after_id: str | None = None,
    limit: int = SPAN_DEFAULT_LIMIT,
    max_bytes: int = SPAN_DEFAULT_MAX_BYTES,
    session_id: str | None = None,
    journal_order: bool = False,
    supplements: bool = False,
    diff_bindings: bool = False,
    inline_ui: bool = False,
) -> HistorySpanResult:
    """Read a bounded forward slice of raw rows in ``[from_id..to_id]`` inclusive.

    Powers ``GET /v1/desktop/sessions/{id}/history/span`` for lazy bar expand:
    1. Resolves ``after_id or from_id`` (and ``to_id``) in O(1) via witnessed
       ``nodes(byte_start, byte_end)`` or resident ``TranscriptIndex.journal_ranges``,
       verifying the line at the hinted offset parses to the expected id (silently
       falling back to ``_locate_cursor_row`` on any miss/mismatch).
    2. Streams forward, applying ``visible_transcript_rows`` -> ``strip_entry``
       -> ``clip_row(..., reason="history_cap", budget=OPEN_FRAME_MAX_BYTES)``.
    3. Cuts cleanly right BEFORE an assistant ``tool_calls`` row when approaching
       ``limit`` or ``max_bytes`` (unless that would emit 0 rows) so tool calls
       stay paired with their tool results across chunks.
    """
    session_dir = Path(directory)
    path = _resolved_transcript_path(session_dir)
    if path is None:
        return HistorySpanResult(
            entries=[],
            has_more_in_span=False,
            next_after_id=None,
            remaining_rows=0,
            journal_order_state="unavailable" if journal_order else None,
        )

    limit_clamped = max(1, min(int(limit), SPAN_MAX_LIMIT))
    max_bytes_clamped = max(SPAN_MIN_MAX_BYTES, min(int(max_bytes), SPAN_MAX_MAX_BYTES))
    coords = _store_coords(session_dir)
    root, sid = coords if coords is not None else (None, None)
    eff_sid = session_id or sid
    plain = _plain_journal_sig(session_dir)
    live_source = plain[1] if plain is not None else None
    resident_idx = ti.resident(root, sid) if (root is not None and sid is not None) else None

    start_cursor = after_id or from_id
    start_hint = _resolve_span_node(root, sid, resident_idx, start_cursor, live_source)
    end_hint = _resolve_span_node(root, sid, resident_idx, to_id, live_source)

    journal_gen: str | None = None
    start_seq: int | None = None
    end_seq: int | None = None
    end_byte_cap: int | None = None
    if start_hint is not None:
        start_seq = start_hint[2]
        journal_gen = start_hint[3]
    if end_hint is not None:
        end_seq = end_hint[2]
        if journal_gen is None:
            journal_gen = end_hint[3]

    binding_view = eff_sid if diff_bindings and eff_sid else None
    strip_memo = StripMemo(supplements=supplements, diff_bindings=binding_view)

    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        end_of_file = handle.tell()

        # Step 1: Locate start row (O(1) verified hint -> backward scan fallback).
        start_loc = (
            _verify_entry_at_offset(handle, end_of_file, start_hint[0], start_cursor)
            if start_hint is not None
            else None
        )
        if start_loc is None:
            start_seq = None
            located = _locate_entry_span(handle, end_of_file, start_cursor)
            if located is None:
                return HistorySpanResult(
                    entries=[],
                    has_more_in_span=False,
                    next_after_id=None,
                    remaining_rows=0,
                    journal_generation=journal_gen if (journal_order and journal_gen) else None,
                    journal_order_state=(
                        ("ready" if journal_gen else "building") if journal_order else None
                    ),
                )
            start_loc = located

        # Verify optional ``to_id`` hint; on unindexed sessions or hint miss,
        # locate ``to_id`` before streaming so missing or inverted spans return
        # cleanly empty instead of streaming unrelated rows to EOF (R1-5).
        end_loc: tuple[int, int, TranscriptEntry] | None = None
        if end_hint is not None:
            end_loc = _verify_entry_at_offset(handle, end_of_file, end_hint[0], to_id)
            if end_loc is None:
                end_seq = None
        if end_loc is None:
            end_loc = _locate_entry_span(handle, end_of_file, to_id)
            if end_loc is None:
                return HistorySpanResult(
                    entries=[],
                    has_more_in_span=False,
                    next_after_id=None,
                    remaining_rows=0,
                    journal_generation=journal_gen if (journal_order and journal_gen) else None,
                    journal_order_state=(
                        ("ready" if (journal_gen and start_seq is not None) else "building")
                        if journal_order
                        else None
                    ),
                )
        end_byte_cap = end_loc[1]

        # Continuation ``after_id`` is EXCLUSIVE; initial ``from_id`` is INCLUSIVE.
        if after_id is not None:
            if after_id == to_id:
                return HistorySpanResult(
                    entries=[],
                    has_more_in_span=False,
                    next_after_id=None,
                    remaining_rows=0,
                    journal_generation=journal_gen if (journal_order and journal_gen) else None,
                    journal_order_state=(
                        ("ready" if (journal_gen and start_seq is not None) else "building")
                        if journal_order
                        else None
                    ),
                )
            cur_offset = start_loc[1]
            cur_seq = (start_seq + 1) if start_seq is not None else None
        else:
            cur_offset = start_loc[0]
            cur_seq = start_seq

        if end_loc[0] < cur_offset or cur_offset >= end_byte_cap:
            return HistorySpanResult(
                entries=[],
                has_more_in_span=False,
                next_after_id=None,
                remaining_rows=0,
                journal_generation=journal_gen if (journal_order and journal_gen) else None,
                journal_order_state=(
                    ("ready" if (journal_gen and start_seq is not None) else "building")
                    if journal_order
                    else None
                ),
            )

        # Step 2: Bounded forward stream through ``to_id`` inclusive.
        handle.seek(cur_offset)
        read_limit_offset = min(end_of_file, end_byte_cap, cur_offset + _SPAN_MAX_RAW_READ_BYTES)
        row_clip_budget = min(OPEN_FRAME_MAX_BYTES, max_bytes_clamped)

        # Track emitted stripped rows alongside their originating raw row id/seq
        # so an assistant-to-tool-result rollback knows the exact preceding raw id.
        emitted_rows: list[dict[str, Any]] = []
        emitted_raw_entries: list[TranscriptEntry] = []
        emitted_meta: list[tuple[str, int | None, str | None]] = []
        # tuple per emitted stripped row: (raw_entry_id, raw_seq, prev_raw_id_before_this_row)
        total_wire_bytes = 0
        prev_raw_id: str | None = after_id
        prev_raw_seq: int | None = start_seq if after_id is not None else None
        reached_to_id = False
        has_more_in_span = False
        next_after_id: str | None = None
        last_emitted_seq: int | None = None
        buffered_remaining = 0

        while handle.tell() < read_limit_offset:
            raw_line = handle.readline()
            if not raw_line:
                break
            # Advance ``cur_seq`` on EVERY physical line (including blank and
            # malformed lines) to match ``transcript_index._RowReader`` strictly
            # and never drift ``journal_seq`` (R1-5).
            this_seq = cur_seq
            if cur_seq is not None:
                cur_seq += 1
            if not raw_line.strip():
                continue
            entry = TranscriptEntry.from_json(raw_line.decode("utf-8", errors="replace"))
            if entry is None:
                continue
            is_end_row = entry.id == to_id

            wire = _wire_entry_dict(entry)
            stripped: dict[str, Any] | None = None
            if visible_transcript_rows([wire]):
                s_row = strip_memo(wire)
                if s_row is not None:
                    # Measure on unmutated ``s_row`` before copying/attaching
                    # ``journal_seq``, and clip against ``min(OPEN_FRAME_MAX_BYTES, max_bytes)``
                    # (R1-9).
                    if strip_memo.wire_size(s_row) > row_clip_budget:
                        out_row = dict(
                            clip_row(
                                s_row,
                                full=wire,
                                session_id=eff_sid,
                                reason="history_cap",
                                budget=row_clip_budget,
                            )
                        )
                    else:
                        out_row = dict(s_row)
                    if journal_order and this_seq is not None:
                        out_row["journal_seq"] = this_seq
                    stripped = out_row

            if stripped is not None:
                row_size = wire_size(stripped)
                would_exceed = bool(emitted_rows) and (
                    len(emitted_rows) >= limit_clamped
                    or total_wire_bytes + row_size > max_bytes_clamped
                )
                if would_exceed:
                    # Assistant-to-tool-result atomicity: if the overflowing row
                    # is a tool result and the immediately preceding emitted row
                    # (or contiguous assistant+tool group) starts with an
                    # assistant row carrying ``tool_calls``:
                    # - if earlier rows exist (``probe > 0``), cut cleanly right
                    #   BEFORE that assistant row;
                    # - if that assistant row is at index 0 (``probe == 0``, e.g.
                    #   one assistant row followed by a single 1.5 MiB clipped
                    #   tool result), admit this tool result as long as total
                    #   bytes stay <= ``SPAN_MAX_MAX_BYTES`` (4 MiB) so an
                    #   assistant ``tool_calls`` row is never stranded alone!
                    cut_idx = len(emitted_rows)
                    admit_paired_tool = False
                    if _is_tool_row(stripped):
                        probe = len(emitted_rows) - 1
                        while probe >= 0 and _is_tool_row(emitted_rows[probe]):
                            probe -= 1
                        if probe > 0 and _has_assistant_tool_calls(emitted_rows[probe]):
                            cut_idx = probe
                        elif (
                            probe == 0
                            and _has_assistant_tool_calls(emitted_rows[0])
                            and total_wire_bytes + row_size <= SPAN_MAX_MAX_BYTES
                            and len(emitted_rows) < SPAN_MAX_LIMIT
                        ):
                            admit_paired_tool = True
                    if not admit_paired_tool:
                        if cut_idx < len(emitted_rows):
                            # Roll back to ``cut_idx - 1``; the raw id right before
                            # the rolled-back assistant row becomes ``next_after_id``.
                            rolled_count = len(emitted_rows) - cut_idx
                            rolled_prev_raw = emitted_meta[cut_idx][2]
                            emitted_rows = emitted_rows[:cut_idx]
                            emitted_raw_entries = emitted_raw_entries[:cut_idx]
                            emitted_meta = emitted_meta[:cut_idx]
                            next_after_id = rolled_prev_raw or emitted_meta[-1][0]
                            last_emitted_seq = emitted_meta[-1][1]
                            buffered_remaining = 1 + rolled_count
                        else:
                            next_after_id = prev_raw_id
                            last_emitted_seq = prev_raw_seq
                            buffered_remaining = 1
                        has_more_in_span = True
                        break

                emitted_rows.append(stripped)
                emitted_raw_entries.append(entry)
                emitted_meta.append((entry.id, this_seq, prev_raw_id))
                total_wire_bytes += row_size

            prev_raw_id = entry.id
            prev_raw_seq = this_seq
            if is_end_row:
                reached_to_id = True
                break

        # Compute non-null integer ``remaining_rows`` (always >= 1 when
        # ``has_more_in_span`` is True, and 0 when False — R1-2 / B1).
        remaining_rows = 0
        if has_more_in_span:
            if end_seq is not None and last_emitted_seq is not None:
                remaining_rows = max(1, end_seq - last_emitted_seq)
            else:
                pos_now = handle.tell()
                span_left = max(0, end_byte_cap - pos_now)
                if span_left == 0:
                    remaining_rows = max(1, buffered_remaining)
                elif span_left <= 4 * 1024 * 1024:
                    rest = handle.read(span_left)
                    remaining_rows = max(
                        1,
                        buffered_remaining + sum(1 for ln in rest.splitlines() if ln.strip()),
                    )
                else:
                    # Bounded 4 MiB lookahead lower bound + 1 for unread tail through ``to_id``.
                    sample = handle.read(4 * 1024 * 1024)
                    counted = sum(1 for ln in sample.splitlines() if ln.strip())
                    remaining_rows = max(1, buffered_remaining + counted + 1)
        elif not reached_to_id and handle.tell() < end_byte_cap:
            # Hit ``_SPAN_MAX_RAW_READ_BYTES`` before reaching ``to_id``.
            if prev_raw_id is not None:
                has_more_in_span = True
                next_after_id = prev_raw_id
                if end_seq is not None and prev_raw_seq is not None:
                    remaining_rows = max(1, end_seq - prev_raw_seq)
                else:
                    pos_now = handle.tell()
                    span_left = max(0, end_byte_cap - pos_now)
                    sample = handle.read(min(span_left, 4 * 1024 * 1024))
                    counted = sum(1 for ln in sample.splitlines() if ln.strip())
                    extra = 1 if span_left > len(sample) else 0
                    remaining_rows = max(1, counted + extra)

    inline_ui_sidecar: dict[str, Any] | None = None
    if inline_ui:
        tmp_answer: dict[str, Any] = {"entries": emitted_rows}
        attach_journal_inline_ui(tmp_answer, emitted_raw_entries)
        if isinstance(tmp_answer.get("inline_ui"), dict):
            inline_ui_sidecar = tmp_answer["inline_ui"]

    order_ready = journal_order and journal_gen is not None and start_seq is not None
    return HistorySpanResult(
        entries=emitted_rows,
        has_more_in_span=has_more_in_span,
        next_after_id=next_after_id,
        remaining_rows=remaining_rows,
        journal_generation=journal_gen if order_ready else None,
        journal_order_state=("ready" if order_ready else "building") if journal_order else None,
        inline_ui=inline_ui_sidecar,
    )


__all__ = [
    "CONDENSED_DEFAULT_LIMIT",
    "CONDENSED_HISTORY_BUDGET_BYTES",
    "CONDENSED_HISTORY_BUDGET_S",
    "CONDENSED_MAX_LIMIT",
    "CONDENSED_PREFIX_MAX_BYTES",
    "CONDENSED_SNAPSHOT_BUDGET_BYTES",
    "CONDENSED_SNAPSHOT_BUDGET_S",
    "CONDENSED_STREAM_CHUNK_BYTES",
    "CondensedPageResult",
    "HistorySpanResult",
    "SPAN_DEFAULT_LIMIT",
    "SPAN_DEFAULT_MAX_BYTES",
    "SPAN_MAX_LIMIT",
    "SPAN_MAX_MAX_BYTES",
    "SPAN_MIN_MAX_BYTES",
    "read_condensed_page",
    "read_condensed_tail_streaming",
    "read_history_span",
]
