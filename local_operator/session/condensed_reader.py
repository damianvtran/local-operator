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

import json
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal

from local_operator.harness.intent import INTENT_FIELD, sanitize_intent
from local_operator.harness.rows import (
    is_visible_transcript_row,
    visible_transcript_rows,
)
from local_operator.session import compression, index_read_model, open_io
from local_operator.session import row_clip as _row_clip
from local_operator.session import transcript_index as ti
from local_operator.session.condensed_projection import (
    CondensedRunSummary,
    CondensedSegmentSummary,
    CondenseRecord,
    RawRunRow,
    condensed_run_bytes,
    durable_record_from_entry,
    extract_media_refs,
    find_preceding_job_result_raw_index,
    is_cross_session_record,
    is_invocation_start_candidate,
    is_invocation_user_clear,
    is_quiet_turn_close,
    is_statement_row,
    is_terminal_marker,
    paints_something,
    project_run,
)
from local_operator.session.open_frame import (
    OPEN_FRAME_MAX_BYTES,
    StripMemo,
    attention_started_info,
    clip_row,
    find_preceding_job_result_index,
    invocation_boundary_action,
)
from local_operator.session.row_clip import HISTORY_MAX_BYTES, wire_size
from local_operator.session.runtime.inline_ui_egress import (
    _MAX_SIDECAR_BYTES,
    journal_inline_ui,
    passive_widget_cost,
    restore_provider_carrier,
    strip_null_inline_ui_rows,
)
from local_operator.session.transcript import (
    _TAIL_ANCHOR_MAX_SUFFIX_BYTES,
    TranscriptEntry,
    _iter_complete_lines_backward,
    _locate_cursor_row,
    _locate_cursor_row_in_bytes,
    _resolved_transcript_path,
    _tail_digest,
)

#: Chunk size for bounded cold backward streaming (256 KiB).
CONDENSED_STREAM_CHUNK_BYTES = 256 * 1024
#: Hard budgets for cold backward streaming on snapshot vs explicit ``/history``.
CONDENSED_SNAPSHOT_BUDGET_BYTES = 8 * 1024 * 1024
CONDENSED_SNAPSHOT_BUDGET_S = 0.080
CONDENSED_HISTORY_BUDGET_BYTES = 16 * 1024 * 1024
CONDENSED_HISTORY_BUDGET_S = 0.150
#: Total SSE wire-byte page budgets for condensed pages (compact ASCII JSON via
#: ``row_clip.wire_size``). The SNAPSHOT (first-paint) page is capped at 256 KiB
#: instead of the 1.5 MiB ``OPEN_FRAME_MAX_BYTES`` ceiling: this frame is what a
#: click waits on, and a 12-turn condensed page on a tool-heavy journal measured
#: 679 rows / 1.44 MB of wire bytes (145-192 ms CPU for the read alone, 0.6-1.5 s
#: wall on a loaded host -- plus the renderer's parse and paint of the same
#: 1.4 MB). Served newest-first, the page still admits the newest row (never
#: empty), omits older items with ``has_more: true`` and anchors
#: ``next_before_id`` on the earliest surviving item, so the rest arrives through
#: ordinary ``/history`` paging, which keeps its own 4 MiB budget below.
CONDENSED_SNAPSHOT_MAX_WIRE_BYTES: Final = 256 * 1024
CONDENSED_HISTORY_MAX_WIRE_BYTES: Final = HISTORY_MAX_BYTES
#: Maximum appended tail delta on the same inode handled by the append-prefix hybrid.
CONDENSED_PREFIX_MAX_BYTES = 8 * 1024 * 1024
#: Unindexed append-delta threshold above which snapshot tail opens on an
#: unsettled tail run read only the tail window of the suffix (instead of
#: synchronously JSON-parsing/classifying up to 8 MiB forward from ``covered_end``).
_SUFFIX_TAIL_BOUND_THRESHOLD_BYTES: Final = CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
#: Default and maximum turn limits for condensed pages.
CONDENSED_DEFAULT_LIMIT = 12
CONDENSED_MAX_LIMIT = 50
#: Painted ITEMS (kept entries + collapsed segments) a SNAPSHOT condensed page
#: serves: the conversation-switch mount window. A snapshot is the first frame a
#: click paints, so its history page is sized to what that first paint shows
#: (~60-80 rows), not to the wire byte budget alone (256 KiB of small rows
#: measured 171-400 rows on the operator's sessions). Older items stay one
#: ``has_more`` + ``next_before_id`` page away: the client's existing
#: ``requestOlder`` / ``/history`` backfill continues from the earliest surviving
#: item with no gap or duplicate. Explicit ``/history`` pages stay bounded only
#: by their own byte budget and ``limit`` (``max_items`` is None there).
CONDENSED_SNAPSHOT_MAX_ITEMS: Final = 80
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
#: Batch size (raw journal rows) for bounded pread/strip inside huge raw runs
#: and large pre-expanded segments so a multi-thousand-row unsettled turn does
#: not pread and strip rows that cannot fit within ``max_wire_bytes``.
_RAW_RUN_BATCH_ROWS: Final = 256
#: Largest row span of the last companion run the append-prefix hybrid will
#: re-project (decode every row, rebuild durable records, re-condense) just to
#: merge an appended suffix on a compact first-paint page (wire budget <=
#: ``CONDENSED_SNAPSHOT_MAX_WIRE_BYTES``, 256 KiB). Inline re-projection cost
#: grows with rows x payload size: on the large-payload active journals this
#: bounds (2k-20k-row runs, 29-52 MB) it measured ~0.1-0.5 ms/row and stalled
#: opens for 0.7-5 s, while the deterministic streaming decodes a bounded
#: snapshot scan window. The trade-off is not monotonic on small-payload
#: journals (~0.05-0.1 ms/row inline): a synthetic 600-pair run costs ~51 ms
#: inline vs ~73 ms streaming and a 1000-pair run ~77 vs ~169 ms, crossing over
#: around 300-400 rows; 256 targets the large-payload active journals. Above
#: the bound a snapshot-budget read bails to the deterministic cold tail
#: streaming fallback instead of stalling the open and still requests a
#: background index refresh. Explicit history-budget reads (wire budget up to
#: ``CONDENSED_HISTORY_MAX_WIRE_BYTES`` = 4 MiB) keep the inline re-projection
#: so their richer collapsed page is unchanged.
_APPEND_REPROJECT_MAX_ROWS: Final = 256
#: Newest-first item batch size for the deferred tail-suffix cost walk: bounds
#: the pread/strip/segment-wire work spent proving a giant settled run already
#: fills the remaining page wire budget (``_settled_run_tail_cost``).
_TAIL_COST_BATCH_ITEMS: Final = 64
#: Rows collected older than the point a bounded raw live-tail snapshot page
#: saturates its wire budget (``_bounded_raw_tail_snapshot``). They keep any
#: ``attention_started`` marker just older than the kept suffix inside the one
#: strip pass that stamps ``invocation_start``, and their earliest dropped
#: visible row consumes a would-be pending marker exactly as the generic
#: whole-window strip does.
_RAW_TAIL_LOOKBACK_ROWS: Final = 32
#: Wall-clock budget for the append-prefix row-bound bailout's streaming read:
#: finite cap (3x ``CONDENSED_SNAPSHOT_BUDGET_S`` = 250 ms) so unloaded runs
#: and deterministic tests never trip it (staying bounded by ``limit_turns``,
#: BOF, or ``CONDENSED_SNAPSHOT_BUDGET_BYTES``), while under extreme host
#: contention it prevents multi-second stalls by returning a valid
#: ``wall_budget_hit=True`` condensed page within ``<= 250 ms``.
_APPEND_BOUND_STREAM_MAX_SECONDS: Final = 0.250
#: Custom ``type:"message"`` cards whose adjacent ts-only re-append may be
#: witnessed and skipped by :func:`_witness_adjacent_replay_hole`. Only the
#: shape observed in the field (an inbound peer card persisted twice) is
#: admitted; tool rows, attention markers, compaction and every other row
#: kind keep the fail-closed ``_CompanionMismatch`` -> cold-streaming route.
_ADJACENT_REPLAY_CUSTOM_TYPES: Final = frozenset({"peer_message"})
#: Extra bytes a witnessed replay line may carry over its canonical twin. The
#: two lines differ ONLY in the top-level ``ts`` value; a JSON float repr is at
#: most 24 chars and an ISO-8601 stamp ~35, so 64 bytes covers any ts width
#: change while refusing anything that could hide a second line or payload.
#: This is only a read-size bound: the two lines MAY differ in length (e.g.
#: ``1765.5`` vs ``1765.123456``) and equal lengths prove nothing; equality is
#: always decided on the parsed objects with ``ts`` removed.
_ADJACENT_REPLAY_SLACK_BYTES: Final = 64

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


class _AppendReprojectBoundFallback(_CompanionMismatch):
    """Append-prefix last run exceeds the inline re-projection row bound.

    A ``_CompanionMismatch`` subclass so every existing fail-closed route keeps
    treating it as a companion fallback, while :func:`read_condensed_page`
    tells this one apart to serve its cold tail streaming read deterministically
    (no wall-clock stop) instead of the shared wall-clock-budgeted fallback.

    ``fast_page`` optionally carries the exact bounded raw-tail page already
    assembled from the appended suffix (mirroring what the streaming fallback
    would return for the same witness), so the bailout does not re-read the
    suffix a second time.
    """

    def __init__(self, *args: Any, fast_page: CondensedPageResult | None = None) -> None:
        super().__init__(*args)
        self.fast_page = fast_page


class _DeferredRedo(Exception):
    """A deferred selection's publication witness failed while materializing.

    :func:`read_condensed_page` abandons the attempt and redoes the WHOLE indexed
    read once, eagerly, from a fresh source stat: never mixing two publications
    or sources into one page, and never falling to cold streaming for this alone.
    """


class _DeferredSelectFailed(Exception):
    """Materializing deferred runs hit an error the eager selector would have hit.

    In the eager path that error happens inside ``condensed_window``'s selector,
    which ``index_read_model._read`` turns into ``Result("corrupt")`` (or which
    escapes to ``read_condensed_page``'s ``except Exception``): either way Path 1
    yields no selection. This carries the same outcome to the same route.
    """


@dataclass(frozen=True, slots=True)
class CondensedReadPhases:
    """Wall-clock split of one :func:`read_condensed_page` call, for slow-open rows.

    ``state`` is the ``condensed_state`` of the page that answered (``indexed``
    or ``streaming``), and the three marks are seconds spent in each phase:
    ``select_s`` choosing a window (companion SQLite / resident index),
    ``assemble_s`` materializing an indexed page, and ``stream_s`` in the cold
    streaming fallback. Sums to (approximately) the read time the caller times.

    ``select_cpu_s`` is the select phase's OWN thread CPU time
    (``time.thread_time``, same worker thread): on an uncontended frame it tracks
    ``select_s``, and ``select_s - select_cpu_s`` is time the worker was runnable
    but not scheduled (GIL/CPU starvation from another in-process builder).
    ``assemble_cpu_s`` is the assemble phase's own thread CPU time, the same
    split for ``assemble_s`` (a slow assemble vs a starved one).
    ``select_retry`` is how many companion select attempts re-ran after a moved
    publication (0 normally; up to 2 across a deferred redo): a retried
    same-content read now reuses its first selection instead of re-running the
    SQL.
    """

    state: str
    select_s: float
    assemble_s: float
    stream_s: float
    select_cpu_s: float = 0.0
    assemble_cpu_s: float = 0.0
    select_retry: int = 0


#: Process-wide LRU of hide-cross reprojected run summaries keyed by the
#: immutable companion publication identity, the run's seq span and the
#: projection flags. Opening a settled run that carries cross-session rows
#: under ``hide_cross_session=1`` re-reads and re-projects every one of its
#: journal rows on every open (measured 0.3-0.7 s on 10k-20k-row runs) even
#: though the projection is a pure function of an immutable publication: any
#: new companion changes the publication signature/generation in the key, and
#: an append-only journal leaves the covered rows byte-identical. The memo only
#: caches the exact result of :func:`_reproject_run_hide_cross` (including a
#: ``None`` projection), so a hit is byte-identical to recomputing it.
_HIDE_CROSS_REPROJECT_CACHE_MAX_ENTRIES: Final = 32
_HIDE_CROSS_REPROJECT_CACHE_MAX_UNITS: Final = 24 * 1024 * 1024
_HIDE_CROSS_REPROJECT_CACHE_LOCK = threading.Lock()
_HIDE_CROSS_REPROJECT_CACHE: OrderedDict[
    tuple[Any, ...], tuple[CondensedRunSummary | None, int]
] = OrderedDict()
_HIDE_CROSS_REPROJECT_CACHE_UNITS = 0


def _reset_hide_cross_reproject_cache() -> None:
    """Drop the hide-cross run summary memo (tests; keyed by publication otherwise)."""
    global _HIDE_CROSS_REPROJECT_CACHE_UNITS
    with _HIDE_CROSS_REPROJECT_CACHE_LOCK:
        _HIDE_CROSS_REPROJECT_CACHE.clear()
        _HIDE_CROSS_REPROJECT_CACHE_UNITS = 0


def _reproject_summary_units(summary: CondensedRunSummary | None) -> int:
    """Retained-byte weight of one memoised summary (the budget is bytes).

    Uses :func:`condensed_run_bytes` so the budget tracks the parsed object
    graph — each ``CondensedSegmentSummary`` plus its ``ActionBucket``s — not
    just a flat per-segment guess that under-counted a real run ~4x.
    """
    if summary is None:
        return 16
    return condensed_run_bytes(summary)


def _reproject_run_cache_key(
    view_key: tuple[Any, ...] | None,
    *,
    first_seq: int,
    last_seq: int,
    settled: bool,
    is_tail_run: bool,
    older_rows_exist: bool,
    supplements: bool,
    diff_bindings: bool,
) -> tuple[Any, ...] | None:
    if view_key is None:
        return None
    return (
        view_key,
        first_seq,
        last_seq,
        settled,
        is_tail_run,
        older_rows_exist,
        supplements,
        diff_bindings,
    )


def _cached_hide_cross_reprojection(
    key: tuple[Any, ...] | None,
) -> tuple[bool, CondensedRunSummary | None]:
    """Look up a memoized hide-cross reprojection; ``(hit, value)``."""
    if key is None:
        return False, None
    with _HIDE_CROSS_REPROJECT_CACHE_LOCK:
        hit = _HIDE_CROSS_REPROJECT_CACHE.get(key)
        if hit is None:
            return False, None
        _HIDE_CROSS_REPROJECT_CACHE.move_to_end(key)
        return True, hit[0]


def _store_hide_cross_reprojection(
    key: tuple[Any, ...] | None, summary: CondensedRunSummary | None
) -> None:
    global _HIDE_CROSS_REPROJECT_CACHE_UNITS
    if key is None:
        return
    units = _reproject_summary_units(summary)
    if units > _HIDE_CROSS_REPROJECT_CACHE_MAX_UNITS:
        return
    with _HIDE_CROSS_REPROJECT_CACHE_LOCK:
        existing = _HIDE_CROSS_REPROJECT_CACHE.pop(key, None)
        if existing is not None:
            _HIDE_CROSS_REPROJECT_CACHE_UNITS -= existing[1]
        _HIDE_CROSS_REPROJECT_CACHE[key] = (summary, units)
        _HIDE_CROSS_REPROJECT_CACHE_UNITS += units
        while (
            len(_HIDE_CROSS_REPROJECT_CACHE) > _HIDE_CROSS_REPROJECT_CACHE_MAX_ENTRIES
            or _HIDE_CROSS_REPROJECT_CACHE_UNITS > _HIDE_CROSS_REPROJECT_CACHE_MAX_UNITS
        ):
            _old_key, (_old_val, old_units) = _HIDE_CROSS_REPROJECT_CACHE.popitem(last=False)
            _HIDE_CROSS_REPROJECT_CACHE_UNITS -= old_units


def _materialize_deferred(
    deferred: index_read_model.DeferredOlderRuns,
    *,
    cancel: threading.Event | None = None,
) -> tuple[list[CondensedRunSummary], dict[int, tuple[str, int, int]]]:
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    try:
        return index_read_model.materialize_deferred_runs(deferred)
    except open_io.FlightCancelled:
        raise
    except index_read_model.DeferredWitnessLost as exc:
        raise _DeferredRedo(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — mapped to the eager select-error route
        raise _DeferredSelectFailed(str(exc)) from exc


def _materialize_raw_ranges(
    fetch: index_read_model.RawRangeFetch,
    lo: int,
    hi: int,
    *,
    cancel: threading.Event | None = None,
) -> dict[int, tuple[str, int, int]]:
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    try:
        return fetch(lo, hi)
    except open_io.FlightCancelled:
        raise
    except index_read_model.DeferredWitnessLost as exc:
        raise _DeferredRedo(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — same path as an eager range query failure
        raise _DeferredSelectFailed(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class CondensedAppendAnchor:
    """Verified byte suffix of the plain journal an assembled page was read from.

    Same contract as :class:`~local_operator.session.transcript.TailAnchor`:
    ``[suffix_start, size)`` spans the oldest run the page's window covers
    through the file's end at the read, and ``digest`` is blake2b over exactly
    those bytes. An append leaves that range byte-identical, so a later read on
    the same inode with a longer file that still hashes to ``digest`` knows
    every row the cached page was built from is unchanged. Any rewrite,
    truncation, rotation or inode swap fails the check and rebuilds.
    """

    source_signature: tuple[int, int, float]
    suffix_start: int
    size: int
    digest: bytes


@dataclass(frozen=True, slots=True)
class CondensedAppendBase:
    """The reusable half of a cached condensed page: its window runs + anchor."""

    runs: tuple[CondensedRunSummary, ...]
    anchor: CondensedAppendAnchor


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
    # Indexed pages read the plain journal; streaming can read a materialized
    # archive and must not compare that file's inode to the plain journal's.
    source_is_plain: bool | None = None
    archive_generation: compression.ArchiveGeneration | None = None
    source_absent: bool = False
    #: The streaming fallback stopped because the WALL-CLOCK budget elapsed (not
    #: a deterministic row/byte cap). Such a page may differ between two reads of
    #: the same witness on a slower/faster host, so it must not be cached by
    #: witness; the streaming page cache excludes it.
    wall_budget_hit: bool = False
    #: Conservative upper bound on this page's serialized SSE wire bytes, known
    #: from the assembly's own bounding step (``_bound_condensed_page``). The
    #: page cache accounts retained bytes from this bound (3x wire + fixed
    #: overhead) instead of walking the object graph on the open path. ``None``
    #: on the empty early returns, which have no bounded items to account.
    #: Excluded from equality: it is accounting metadata, not page content.
    wire_bytes: int | None = field(default=None, compare=False)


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
    cancel: threading.Event | None = None,
) -> dict[int, TranscriptEntry]:
    """Read and verify exact journal lines by ``(expected_id, byte_start, byte_end)``.

    Coalesces contiguous or near-contiguous ranges (gap <= 8 KiB) into single
    sequential reads so raw unsettled tails or pre-expanded segments pay one
    syscall instead of N seeks. Raises :class:`_CompanionMismatch` if any line
    cannot be read or parses to a different entry id.
    """
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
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
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                g_start = group[0][2]
                g_end = group[-1][3]
                handle.seek(g_start)
                buf = handle.read(g_end - g_start)
                if len(buf) != g_end - g_start:
                    raise _CompanionMismatch("short read")
                for item_idx, (seq, eid, bstart, bend) in enumerate(group):
                    if cancel is not None and (item_idx & 31) == 0 and cancel.is_set():
                        raise open_io.FlightCancelled()
                    raw = buf[bstart - g_start : bend - g_start]
                    if raw.endswith(b"\n"):
                        raw = raw[:-1]
                    if raw.endswith(b"\r"):
                        raw = raw[:-1]
                    entry = TranscriptEntry.from_json_bytes(raw)
                    if entry is None or entry.id != eid:
                        raise _CompanionMismatch(f"entry id mismatch at seq {seq}")
                    out[seq] = entry
    except (OSError, UnicodeError, ValueError) as exc:
        raise _CompanionMismatch(str(exc)) from exc
    return out


_KNOWN_ENVELOPE_KEY_BYTES: Final[dict[str, int]] = {
    "id": 5,  # "id":
    "ts": 5,  # "ts":
    "ts_source": 12,  # "ts_source":
    "type": 7,  # "type":
    "payload": 10,  # "payload":
    "journal_seq": 14,  # "journal_seq":
    "invocation_start": 19,  # "invocation_start":
    "truncated": 12,  # "truncated":
}


_KNOWN_TYPE_VALUE_BYTES: Final[dict[str, int]] = {
    "message": 9,  # "message"
    "custom": 8,  # "custom"
    "compaction": 12,  # "compaction"
}

_MISSING: Final[object] = object()


def _cache_entry_wire_size(row: dict[str, Any], size: int, memo: StripMemo) -> None:
    """Record a computed wire size on ``memo`` guarded by every envelope field."""
    rget = row.get
    jseq = rget("journal_seq", _MISSING)
    inv = rget("invocation_start", _MISSING)
    eid = rget("id", _MISSING)
    ts = rget("ts", _MISSING)
    etype = rget("type", _MISSING)
    ts_src = rget("ts_source", _MISSING)
    memo._entry_sizes[id(row)] = (
        row,
        len(row),
        rget("payload", _MISSING),
        rget("truncated", _MISSING),
        (type(jseq), jseq),
        (type(inv), inv),
        (type(eid), eid),
        (type(ts), ts),
        (type(etype), etype),
        (type(ts_src), ts_src),
        size,
    )


def _measure_entry_wire_size(row: Mapping[str, Any], memo: StripMemo) -> tuple[int, bool]:
    """Compute exact compact wire bytes of ``row`` and whether all keys are known."""
    payload = row.get("payload")
    if type(payload) is not dict:
        return wire_size(row), False
    payload_bytes = memo.wire_size(payload)
    # Compact JSON object: "{" + "}" + (n - 1) commas = len(row) + 1 bytes
    # since "payload" guarantees len(row) >= 1.
    total = len(row) + 1
    all_known = True
    for key, val in row.items():
        if key == "payload":
            total += 10 + payload_bytes
            continue
        if type(key) is not str:
            return wire_size({**row, "payload": 0}) - 1 + payload_bytes, False
        key_bytes = _KNOWN_ENVELOPE_KEY_BYTES.get(key)
        if key_bytes is not None:
            total += key_bytes
        else:
            all_known = False
            total += wire_size(key) + 1
        val_type = type(val)
        if val_type is str:
            if key == "type":
                tv = _KNOWN_TYPE_VALUE_BYTES.get(val)
                total += tv if tv is not None else wire_size(val)
            elif key == "id":
                total += memo.id_wire_size(val)
            else:
                total += wire_size(val)
        elif val_type is int:
            total += len(str(val))
        elif val_type is bool:
            total += 4 if val else 5
        elif val is None:
            total += 4
        elif val_type is float and math.isfinite(val):
            total += len(repr(val))
        else:
            total += wire_size(val)
    return total, all_known


def _entry_wire_size(row: Mapping[str, Any], memo: StripMemo, *, cache: bool = True) -> int:
    """Measure a row exactly, encoding its potentially large payload only once.

    The stripped row and its shallow copy share a read-only payload. The full
    entry size is also memoized on ``memo`` guarded by every known envelope
    field (length, payload/truncated identity, ``journal_seq``,
    ``invocation_start``, ``id``, ``ts``, ``type``, ``ts_source``), so mutating
    any envelope key (e.g. stamping ``journal_seq`` or ``invocation_start`` in
    ``_flatten``) automatically invalidates the cached measurement. Clipping
    replaces the payload, so it naturally gets a fresh measurement.
    """
    is_dict = type(row) is dict
    default_wire = _row_clip.wire_json is _row_clip._DEFAULT_WIRE_JSON
    if is_dict and default_wire:
        hit = memo._entry_sizes.get(id(row))
        if hit is not None and hit[0] is row and hit[1] == len(row):
            rget = row.get
            jseq = rget("journal_seq", _MISSING)
            inv = rget("invocation_start", _MISSING)
            eid = rget("id", _MISSING)
            ts = rget("ts", _MISSING)
            etype = rget("type", _MISSING)
            ts_src = rget("ts_source", _MISSING)
            if (
                hit[2] is rget("payload", _MISSING)
                and hit[3] is rget("truncated", _MISSING)
                and hit[4][0] is type(jseq)
                and hit[4][1] == jseq
                and hit[5][0] is type(inv)
                and hit[5][1] == inv
                and hit[6][0] is type(eid)
                and hit[6][1] == eid
                and hit[7][0] is type(ts)
                and hit[7][1] == ts
                and hit[8][0] is type(etype)
                and hit[8][1] == etype
                and hit[9][0] is type(ts_src)
                and hit[9][1] == ts_src
            ):
                return hit[10]
    total, all_known = _measure_entry_wire_size(row, memo)
    if cache and all_known and is_dict and default_wire:
        _cache_entry_wire_size(row, total, memo)
    return total


def _memo_wire_entry_dict(entry: TranscriptEntry, memo: StripMemo) -> dict[str, Any]:
    """Request-scoped read-only desktop wire dict for ``entry``."""
    hit = memo._wire_entries.get(id(entry))
    if hit is not None and hit[0] is entry:
        return hit[1]
    wire = _wire_entry_dict(entry)
    memo._wire_entries[id(entry)] = (entry, wire)
    return wire


def _strip_and_clip_entries(
    raw_entries: Sequence[tuple[int | None, TranscriptEntry]],
    *,
    session_id: str | None,
    journal_order: bool,
    clip_reason: Literal["open_frame_cap", "history_cap"] = "open_frame_cap",
    memo: StripMemo,
    skip_attention_markers: bool = False,
    cancel: threading.Event | None = None,
) -> tuple[list[dict[str, Any]], list[TranscriptEntry], list[int]]:
    """Convert raw entries to stripped, clipped desktop wire rows.

    Returns ``(wire_entries, surviving_raw_entries, surviving_seqs)`` in
    chronological order (guaranteed same length).
    """
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    if not raw_entries:
        return [], [], []
    seq_by_id: dict[str, int] = {}
    sort_seq_by_id: dict[str, int] = {}
    raw_by_id: dict[str, TranscriptEntry] = {}
    wire_candidates: list[dict[str, Any]] = []
    for idx, (seq, entry) in enumerate(raw_entries):
        if cancel is not None and (idx & 31) == 0 and cancel.is_set():
            raise open_io.FlightCancelled()
        if seq is not None:
            seq_by_id[entry.id] = seq
        sort_seq_by_id[entry.id] = seq if seq is not None else idx
        raw_by_id[entry.id] = entry
        wire_candidates.append(_memo_wire_entry_dict(entry, memo))

    visible = visible_transcript_rows(wire_candidates)
    served: list[dict[str, Any]] = []
    surviving_raw: list[TranscriptEntry] = []
    surviving_seqs: list[int] = []
    pending_invocation_start = False
    default_wire = _row_clip.wire_json is _row_clip._DEFAULT_WIRE_JSON
    for row_idx, row in enumerate(visible):
        if cancel is not None and (row_idx & 31) == 0 and cancel.is_set():
            raise open_io.FlightCancelled()
        if not skip_attention_markers:
            att = attention_started_info(row)
            if att is not None:
                opener, input_count = att
                if opener == "job_result":
                    target = find_preceding_job_result_index(served, max_back=input_count)
                    if target is not None:
                        served[target]["invocation_start"] = True
                        pending_invocation_start = False
                        continue
                pending_invocation_start = True
                continue
        stripped = memo(row, already_visible=True)
        if stripped is None:
            continue
        # ``stripped`` is copied immediately into ``out_row`` and not measured
        # again, so measure directly and carry its computed size straight onto
        # ``out_row`` without allocating a key-check generator.
        stripped_size, all_known = _measure_entry_wire_size(stripped, memo)
        carried_size: int | None = None
        if stripped_size > OPEN_FRAME_MAX_BYTES:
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
            if default_wire and all_known:
                carried_size = stripped_size
        if pending_invocation_start:
            action = invocation_boundary_action(out_row)
            if action == "stamp":
                had_inv = "invocation_start" in out_row
                out_row["invocation_start"] = True
                if carried_size is not None:
                    # ,"invocation_start":true = 1 + 19 + 4 = 24 bytes
                    carried_size = (carried_size + 24) if not had_inv else None
                pending_invocation_start = False
            elif action == "clear":
                pending_invocation_start = False
        eid = str(out_row.get("id") or "")
        raw_match = raw_by_id.get(eid)
        if raw_match is None:
            continue
        if journal_order and eid in seq_by_id:
            jseq = seq_by_id[eid]
            had_jseq = "journal_seq" in out_row
            out_row["journal_seq"] = jseq
            if carried_size is not None:
                # ,"journal_seq":<digits> = 1 + 14 + len(str(jseq))
                carried_size = (
                    (carried_size + 15 + len(str(jseq)))
                    if (not had_jseq and type(jseq) is int)
                    else None
                )
        if carried_size is not None:
            _cache_entry_wire_size(out_row, carried_size, memo)
        served.append(out_row)
        surviving_raw.append(raw_match)
        surviving_seqs.append(sort_seq_by_id.get(eid, len(surviving_seqs)))
    return served, surviving_raw, surviving_seqs


@dataclass(frozen=True)
class _WirePageItem:
    """One chronologically ordered item (entry or collapsed segment) for wire budgeting."""

    kind: Literal["entry", "segment"]
    seq: int
    end_seq: int
    item_id: str
    payload: dict[str, Any]
    raw_entry: TranscriptEntry | None
    wire_bytes: int
    ordinal_id: str | None
    ordinal_seq: int | None
    ordinal_bytes: int


@dataclass(frozen=True)
class _BoundedCondensedPage:
    """Output of :func:`_bound_condensed_page` after wire-byte capping."""

    entries: list[dict[str, Any]]
    collapsed_segments: list[dict[str, Any]]
    capped_older: bool
    capped_newer: bool
    earliest_item_id: str | None
    journal_ordinals: dict[str, int] | None
    inline_ui: dict[str, Any] | None
    wire_bytes: int = field(default=0, compare=False)


def _condensed_page_base_wire_bytes(
    *,
    condensed_state: Literal["indexed", "streaming"],
    journal_order: bool,
    include_ordinals: bool,
    journal_generation: str | None,
    requested_ordinals: Mapping[str, int] | None,
    missing_ids: Sequence[str] | None,
    max_id_wire_len: int,
) -> int:
    """Conservative wire size of a serialized ``HistoryPage`` envelope without items/inline_ui.

    Uses longest boolean/state spellings (``false``, ``streaming``, ``building``)
    and reserves ``open_frame`` keys + ``next_before_id`` length so incremental
    accounting stays a strict upper bound on the actual SSE wire payload.
    """
    skeleton: dict[str, Any] = {
        "entries": [],
        "has_more": False,
        "cursor_missing": False,
        "has_newer": False,
        "condensed": True,
        "condensed_state": condensed_state,
        "collapsed_segments": [],
        "next_before_id": "x" * max(64, max_id_wire_len),
        "runs": [],
        "runs_state": "building",
        "head_cut": False,
    }
    if journal_order:
        skeleton["journal_order_state"] = "building"
        if journal_generation is not None:
            skeleton["journal_generation"] = journal_generation
        if include_ordinals:
            skeleton["journal_ordinals"] = dict(requested_ordinals or {})
            skeleton["journal_missing_ids"] = list(missing_ids or [])
    return wire_size(skeleton)


# Only the synchronous local desktop adapter binds this for the duration of
# its read. Other surfaces have neither a legacy admission nor a reservation.
widget_admission: ContextVar[Callable[[str, str], bool] | None] = ContextVar(
    "widget_admission", default=None
)
_SIDECAR_HEADER = wire_size({"version": 1, "messages": {}}) - 1
_SIDECAR_FIELD = len(',"inline_ui":')


def _widget_cost(entry: TranscriptEntry, row: dict[str, Any]) -> tuple[int, int]:
    """Price each placement independently, before the shared sidecar can fill."""
    if row.get("truncated"):
        return 0, 0
    if not entry.inline_ui_source_version:
        admit = widget_admission.get()
        return passive_widget_cost(row, admit) if admit is not None else (0, 0)
    if entry.inline_ui_source_blocks:
        # Keep cuts identical for base and capable viewers. Optional login
        # controls can use spare bytes, but never the space owed to grids.
        envelope = journal_inline_ui([entry], {entry.id}, image_grid=True)
        if envelope:
            return wire_size(envelope) - _SIDECAR_HEADER, 0
    return 0, 0


def _widgets_fit(base: int, members: int, delta: int, cap: int) -> bool:
    if not members:
        return base <= cap
    side = _SIDECAR_HEADER + members
    return side <= _MAX_SIDECAR_BYTES and base + _SIDECAR_FIELD + side + delta <= cap


def _marked_sidecar(
    entries: list[TranscriptEntry],
    provider_login: bool,
    image_grid: bool,
    base: int,
    members: int,
    delta: int,
    cap: int,
) -> tuple[dict[str, Any] | None, int]:
    """Materialise survivors once. Only unreserved room belongs to login cards."""
    ids = {raw.id for raw in entries}
    required = journal_inline_ui(entries, ids, image_grid=image_grid)
    if not provider_login:
        return required, members
    original = journal_inline_ui(entries, ids, provider_login=True, image_grid=image_grid)
    if not original or required == original:
        return required, members
    reserved = members - (wire_size(required) - _SIDECAR_HEADER if required else 0)
    restored = restore_provider_carrier(
        {"inline_ui": required} if required else {},
        {"inline_ui": original},
        capable=True,
        fits=lambda candidate: _widgets_fit(
            base, reserved + wire_size(candidate["inline_ui"]) - _SIDECAR_HEADER, delta, cap
        ),
    )
    envelope = strip_null_inline_ui_rows(restored.get("inline_ui"))
    return envelope, reserved + (wire_size(envelope) - _SIDECAR_HEADER if envelope else 0)


def _bound_condensed_page(
    *,
    memo: StripMemo,
    entries: Sequence[dict[str, Any]],
    raw_entries: Sequence[TranscriptEntry],
    entry_seqs: Sequence[int],
    collapsed_with_seqs: Sequence[tuple[int, int, dict[str, Any]]],
    max_wire_bytes: int,
    around_id: str | None,
    target_seq: int | None,
    condensed_state: Literal["indexed", "streaming"],
    journal_order: bool,
    include_ordinals: bool,
    journal_generation: str | None,
    requested_ordinals: Mapping[str, int] | None,
    missing_ids: Sequence[str] | None,
    inline_ui: bool,
    inline_ui_provider_login: bool = False,
    inline_ui_image_grid: bool = False,
    max_items: int | None = None,
) -> _BoundedCondensedPage:
    """Bound a condensed page's total SSE wire bytes (compact ASCII JSON).

    WHY THIS EXISTS. Per-row clipping caps each individual row at 1.5 MiB, but
    a single unsettled turn (or pre-expanded segment) with thousands of raw
    paintable rows can still serialize to 9+ MiB in ``history`` alone —
    exceeding Electron's 8 MiB per-record SSE IPC limit and wedging the session.

    INVARIANTS:
    - Interleaves ``entries`` and ``collapsed_segments`` chronologically by
      sequence ordinal so capping never introduces transcript holes.
    - Non-anchored reads (tail / ``before_id``) keep the newest item (always
      admitted so a page is never empty when paintable rows exist) and walk
      newest-first, setting ``capped_older=True`` if any older item is omitted.
    - Anchored reads (``around_id``) always admit the anchor item (exact match
      or nearest to ``target_seq``) and expand outward alternating older/newer,
      setting ``capped_older`` / ``capped_newer`` honestly on either trimmed side.
    - Total serialized ``HistoryPage`` wire bytes stay ``<= max_wire_bytes``
      whenever more than one item is kept, including ``entries``,
      ``collapsed_segments``, ``journal_ordinals``, ``inline_ui``, and page
      envelope metadata.
    - ``journal_ordinals`` contains only surviving items plus explicitly
      requested ``order_ids``; ``inline_ui`` is computed only on surviving raw
      entries.
    """
    req_ord = dict(requested_ordinals or {})
    items: list[_WirePageItem] = []
    max_id_wire_len = 0
    id_wire = memo.id_wire_size

    for row, raw, seq in zip(entries, raw_entries, entry_seqs, strict=True):
        eid = str(row["id"])
        eid_wire = id_wire(eid)
        if eid_wire > max_id_wire_len:
            max_id_wire_len = eid_wire
        ord_seq = row.get("journal_seq") if include_ordinals else None
        ord_id = eid if isinstance(ord_seq, int) else None
        ord_bytes = 0
        if ord_id is not None and isinstance(ord_seq, int) and ord_id not in req_ord:
            ord_bytes = eid_wire + 1 + len(str(ord_seq)) + 1
        items.append(
            _WirePageItem(
                kind="entry",
                seq=seq,
                end_seq=seq,
                item_id=eid,
                payload=row,
                raw_entry=raw,
                wire_bytes=_entry_wire_size(row, memo) + 1,
                ordinal_id=ord_id,
                ordinal_seq=ord_seq if isinstance(ord_seq, int) else None,
                ordinal_bytes=ord_bytes,
            )
        )

    for seg_first, seg_last, seg_dict in collapsed_with_seqs:
        sid_start = str(seg_dict["span_start_id"])
        sid_wire = id_wire(sid_start)
        if sid_wire > max_id_wire_len:
            max_id_wire_len = sid_wire
        ord_seq = seg_dict.get("first_seq") if include_ordinals else None
        ord_id = sid_start if isinstance(ord_seq, int) else None
        ord_bytes = 0
        if ord_id is not None and isinstance(ord_seq, int) and ord_id not in req_ord:
            ord_bytes = sid_wire + 1 + len(str(ord_seq)) + 1
        items.append(
            _WirePageItem(
                kind="segment",
                seq=seg_first,
                end_seq=seg_last,
                item_id=sid_start,
                payload=seg_dict,
                raw_entry=None,
                wire_bytes=wire_size(seg_dict) + 1,
                ordinal_id=ord_id,
                ordinal_seq=ord_seq if isinstance(ord_seq, int) else None,
                ordinal_bytes=ord_bytes,
            )
        )

    if not items:
        return _BoundedCondensedPage(
            entries=[],
            collapsed_segments=[],
            capped_older=False,
            capped_newer=False,
            earliest_item_id=None,
            journal_ordinals=dict(req_ord) if include_ordinals else None,
            inline_ui=None,
        )

    items.sort(key=lambda it: (it.seq, 0 if it.kind == "entry" else 1))
    base_bytes = _condensed_page_base_wire_bytes(
        condensed_state=condensed_state,
        journal_order=journal_order,
        include_ordinals=include_ordinals,
        journal_generation=journal_generation,
        requested_ordinals=req_ord,
        missing_ids=missing_ids,
        max_id_wire_len=max_id_wire_len,
    )
    item_costs = [it.wire_bytes + it.ordinal_bytes for it in items]

    # Locate the anchor item that is always admitted.
    anchor: int | None = None
    if around_id is not None:
        anchor = next(
            (i for i, it in enumerate(items) if it.kind == "entry" and it.item_id == around_id),
            None,
        )
        if anchor is None and target_seq is not None:
            anchor = next(
                (i for i, it in enumerate(items) if it.seq <= target_seq <= it.end_seq),
                None,
            )
            if anchor is None:
                anchor = min(
                    range(len(items)),
                    key=lambda i: min(
                        abs(items[i].seq - target_seq),
                        abs(items[i].end_seq - target_seq),
                    ),
                )
    if anchor is None:
        anchor = len(items) - 1

    lo = hi = anchor
    total = base_bytes + item_costs[anchor]
    capped_older = False
    capped_newer = False

    if around_id is None:
        while lo > 0:
            if max_items is not None and (hi - lo + 1) >= max_items:
                # The mount window bound (snapshot pages): keep the newest
                # ``max_items`` painted items and let the client's ordinary
                # ``before_id`` backfill page the rest in (``earliest_item_id``
                # below anchors ``next_before_id`` on the oldest survivor).
                capped_older = True
                break
            if total + item_costs[lo - 1] <= max_wire_bytes:
                lo -= 1
                total += item_costs[lo]
            else:
                capped_older = True
                break
    else:
        while True:
            grew = False
            if lo > 0 and not capped_older:
                if total + item_costs[lo - 1] <= max_wire_bytes:
                    lo -= 1
                    total += item_costs[lo]
                    grew = True
                else:
                    capped_older = True
            if hi + 1 < len(items) and not capped_newer:
                if total + item_costs[hi + 1] <= max_wire_bytes:
                    hi += 1
                    total += item_costs[hi]
                    grew = True
                else:
                    capped_newer = True
            if not grew:
                break

    # One price per retained candidate, then constant work per edge removed.
    # Pricing the entire envelope repeatedly both loses its overflow and makes
    # trimming a dense run quadratic. Do not alter cached rows or grant widgets.
    costs: dict[int, tuple[int, int]] = {}
    members = delta = 0
    if inline_ui:
        for idx in range(lo, hi + 1):
            it = items[idx]
            if it.raw_entry is not None:
                charge, change = _widget_cost(it.raw_entry, it.payload)
                if charge:
                    costs[idx] = charge, change
                    members += charge
                    delta += change
    while hi > lo and not _widgets_fit(total, members, delta, max_wire_bytes):
        if around_id is not None and hi - anchor >= anchor - lo:
            dropped = hi
            hi -= 1
            capped_newer = True
        else:
            dropped = lo
            lo += 1
            capped_older = True
        total -= item_costs[dropped]
        charge, change = costs.pop(dropped, (0, 0))
        members -= charge
        delta -= change

    kept = items[lo : hi + 1]
    kept_entries = [it.payload for it in kept if it.kind == "entry"]
    kept_segments = [it.payload for it in kept if it.kind == "segment"]

    kept_ui_raw = [
        it.raw_entry
        for it in kept
        if inline_ui
        and it.raw_entry is not None
        and it.raw_entry.inline_ui_source_blocks
        and not it.payload.get("truncated")
    ]
    inline_ui_sidecar: dict[str, Any] | None = None
    if kept_ui_raw:
        inline_ui_sidecar, members = _marked_sidecar(
            kept_ui_raw,
            inline_ui_provider_login,
            inline_ui_image_grid,
            total,
            members,
            delta,
            max_wire_bytes,
        )

    ordinals_out: dict[str, int] | None = None
    if include_ordinals:
        ordinals_out = {}
        for it in items[lo : hi + 1]:
            if it.ordinal_id is not None and it.ordinal_seq is not None:
                ordinals_out[it.ordinal_id] = it.ordinal_seq
        for oid, oseq in req_ord.items():
            ordinals_out.setdefault(oid, oseq)

    return _BoundedCondensedPage(
        entries=kept_entries,
        collapsed_segments=kept_segments,
        capped_older=capped_older,
        capped_newer=capped_newer,
        earliest_item_id=items[lo].item_id,
        journal_ordinals=ordinals_out,
        inline_ui=inline_ui_sidecar,
        wire_bytes=total
        + max(0, delta)
        + (members + _SIDECAR_HEADER + _SIDECAR_FIELD if members else 0),
    )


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
    wire: dict[str, Any] = {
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
    if seg.receipt_sender is not None and not (hide_cross_session and seg.has_cross_session):
        wire["receipt_sender"] = seg.receipt_sender
    if seg.invocation_start:
        wire["invocation_start"] = True
    return wire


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
    pending_invocation_start = False
    for seq, entry in entries_with_seq:
        wire = _wire_entry_dict(entry)
        att = attention_started_info(wire)
        if att is not None:
            opener, input_count = att
            if opener == "job_result":
                target = find_preceding_job_result_raw_index(raw_rows, max_back=input_count)
                if target is not None:
                    prev_item = raw_rows[target]
                    assert prev_item.record is not None
                    raw_rows[target] = replace(
                        prev_item, record=replace(prev_item.record, invocation_start=True)
                    )
                    pending_invocation_start = False
                else:
                    pending_invocation_start = True
            else:
                pending_invocation_start = True
            raw_rows.append(
                RawRunRow(
                    seq=seq,
                    entry_id=entry.id,
                    ts_s=float(entry.ts),
                    record=None,
                    declared_call_ids=(),
                )
            )
            continue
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
        if rec is not None and pending_invocation_start:
            if is_invocation_user_clear(rec):
                pending_invocation_start = False
            elif is_invocation_start_candidate(rec):
                rec = replace(rec, invocation_start=True)
                pending_invocation_start = False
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
    cache_view: tuple[Any, ...] | None = None,
    seq_span: tuple[int, int] | None = None,
    cancel: threading.Event | None = None,
) -> CondensedRunSummary | None:
    """Re-project a single run after filtering cross-session records.

    Matches client ``visibleRecords(records, true)`` bit-for-bit, including
    failed ``send`` subtraction, peer internal episodes, mixed quiet groups,
    and dropping orphaned empty ``assistant(tool_calls=[send])`` rows.

    ``cache_view`` names the immutable publication the entries were read from
    (plus the run's ``seq_span`` when the entry list may be missing rows), so a
    repeated open of the same publication reuses this exact projection instead
    of decoding and re-collapsing thousands of rows again.
    """
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    if seq_span is not None:
        first_seq, last_seq = seq_span
    else:
        first_seq = entries_with_seq[0][0] if entries_with_seq else -1
        last_seq = entries_with_seq[-1][0] if entries_with_seq else -1
    cache_key = _reproject_run_cache_key(
        cache_view,
        first_seq=first_seq,
        last_seq=last_seq,
        settled=settled,
        is_tail_run=is_tail_run,
        older_rows_exist=older_rows_exist,
        supplements=supplements,
        diff_bindings=diff_bindings,
    )
    if cache_key is not None:
        hit, cached = _cached_hide_cross_reprojection(cache_key)
        if hit:
            return cached
    raw_rows = _raw_run_rows_from_entries(
        entries_with_seq, supplements=supplements, diff_bindings=diff_bindings
    )
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    dropped_call_ids: set[str] = {
        rr.record.tool_call_id
        for rr in raw_rows
        if rr.record is not None
        and rr.record.kind == "tool"
        and is_cross_session_record(rr.record)
        and rr.record.tool_call_id
    }
    filtered_rows: list[RawRunRow] = []
    for rr_idx, rr in enumerate(raw_rows):
        if cancel is not None and (rr_idx & 31) == 0 and cancel.is_set():
            raise open_io.FlightCancelled()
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
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    summary = project_run(
        filtered_rows,
        settled=settled,
        is_tail_run=is_tail_run,
        older_rows_exist=older_rows_exist,
    )
    if cache_key is not None:
        _store_hide_cross_reprojection(cache_key, summary)
    return summary


def _resident_condensed_window(
    index: ti.TranscriptIndex,
    *,
    live_source: tuple[int, int, float],
    before_id: str | None,
    around_id: str | None,
    limit_turns: int,
    display_mode: str,
    cancel: threading.Event | None = None,
) -> index_read_model.CondensedWindowSelection | None:
    """Build an in-memory :class:`CondensedWindowSelection` from a resident v9 index."""
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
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
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        hi_seq = (
            cursor_seq - 1
            if (cursor_seq is not None and run.first_seq < cursor_seq <= run.last_seq)
            else run.last_seq
        )
        if not run.settled:
            for seq_idx, s in enumerate(range(run.first_seq, hi_seq + 1)):
                if cancel is not None and (seq_idx & 255) == 0 and cancel.is_set():
                    raise open_io.FlightCancelled()
                _add_seq(s)
            continue
        if cursor_seq is not None and run.first_seq < cursor_seq <= run.last_seq:
            for seq_idx, s in enumerate(range(run.first_seq, hi_seq + 1)):
                if cancel is not None and (seq_idx & 255) == 0 and cancel.is_set():
                    raise open_io.FlightCancelled()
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


def _witness_adjacent_replay_hole(
    journal: Path,
    hole_seq: int,
    *,
    root: Path | None,
    sid: str | None,
    resident_index: ti.TranscriptIndex | None,
    covered_end: int,
    covered_rows: int,
    live_inode: int,
    live_size: int,
    appended_entries: Mapping[int, TranscriptEntry],
    node_ranges: Mapping[int, tuple[str, int, int]],
    fetch_ranges: index_read_model.RawRangeFetch | None = None,
) -> bool:
    """Prove ``hole_seq`` is an adjacent, ts-only re-append of the row at ``hole_seq + 1``.

    WHY: the index keeps ONE ordinal per durable id (``_scan_full`` last-wins,
    ``nodes.id`` UNIQUE), so a message persisted twice back-to-back leaves an
    interior ``nodes`` hole at the earlier ordinal after both the full build
    and the suffix refresh. The raw unsettled loader then raised
    ``_CompanionMismatch`` on every tail open (and every ``before_id`` page
    spanning the hole) and paid a cold streaming read that also re-armed an
    index refresh which rebuilt the same hole.

    The hole may be skipped only when the journal itself witnesses that the
    hole line is the canonical row's twin. Every check must hold:

    * ``hole_seq - 1`` and ``hole_seq + 1`` both have ranges from the same
      companion publication (bounded ``h-1..h+1`` lookup, never a journal
      scan), so the hole is a single isolated seq; a chain (triple replay)
      leaves ``h-1`` missing too and fails. ``hole_seq == 0`` fails closed.
    * ``[end(h-1), start(h+1))`` is exactly ONE newline-terminated line, no
      larger than its twin plus :data:`_ADJACENT_REPLAY_SLACK_BYTES`.
    * Both lines parse to JSON objects with the same ``id``, which the index
      holds at ``hole_seq + 1`` (unique ``nodes.id`` / resident ``journal_rows``).
    * Both are ``type:"message"`` custom cards in :data:`_ADJACENT_REPLAY_CUSTOM_TYPES`
      (a non-string ``custom_type`` fails closed, never raises).
    * Both carry a numeric top-level ``ts`` (not bool), and after popping ONLY
      that ``ts``, canonical ``json.dumps`` of both are equal (type-strict:
      ``1``, ``1.0`` and ``true`` serialize differently).

    Anything else (distinct payload, non-adjacent duplicate, other row type,
    corrupt/moved/truncated/blank source, out-of-bounds range) returns
    ``False`` and the caller raises exactly as before. Note that cold streaming
    renders BOTH physical rows; the indexed page deliberately shows the one
    canonical row at its later ordinal.
    """
    h = hole_seq
    if h <= 0 or h + 1 >= covered_rows or h in appended_entries or (h + 1) in appended_entries:
        return False
    if fetch_ranges is not None:
        # A neighbour may sit beyond this batch or the cursor. Never combine
        # an observed hole with neighbours from a newer or resident index.
        neighbours = _materialize_raw_ranges(fetch_ranges, h - 1, h + 1)
    else:
        neighbours = _fetch_seq_range_from_store(
            root,
            sid,
            resident_index,
            journal,
            h - 1,
            h + 1,
            covered_end=covered_end,
            live_inode=live_inode,
            existing_ranges={s: node_ranges[s] for s in (h - 1, h + 1) if s in node_ranges},
        )
    below, above = neighbours.get(h - 1), neighbours.get(h + 1)
    if h in neighbours or below is None or above is None:
        return False
    canon_id, s1, e1 = above
    e0 = below[2]
    if resident_index is not None and resident_index.journal_rows.get(canon_id) != h + 1:
        return False
    hole_len = s1 - e0
    if not (
        0 < e0 < s1 < e1 <= min(covered_end, live_size)
        and hole_len <= (e1 - s1) + _ADJACENT_REPLAY_SLACK_BYTES
        and (e1 - e0) <= _MAX_INDEXED_ROW_BYTES
    ):
        return False
    try:
        # Same guards as ``_pread_entries_by_seq``: pinned inode, bounded by
        # the live size the page already witnessed, exact-length read.
        with journal.open("rb") as handle:
            st = os.fstat(handle.fileno())
            if st.st_ino != live_inode or e1 > min(st.st_size, live_size):
                return False
            handle.seek(e0)
            buf = handle.read(e1 - e0)
        if len(buf) != e1 - e0:
            return False
        hole_raw, canon_raw = buf[:hole_len], buf[hole_len:]
        if not (
            hole_raw.endswith(b"\n")
            and hole_raw.count(b"\n") == 1
            and canon_raw.endswith(b"\n")
            and canon_raw.count(b"\n") == 1
        ):
            return False
        hole_obj = json.loads(hole_raw.decode("utf-8"))
        canon_obj = json.loads(canon_raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError, RecursionError):
        return False
    if not (isinstance(hole_obj, dict) and isinstance(canon_obj, dict)):
        return False
    if hole_obj.get("id") != canon_id or canon_obj.get("id") != canon_id:
        return False
    payload = canon_obj.get("payload")
    custom_type = payload.get("custom_type") if isinstance(payload, dict) else None
    if not (
        canon_obj.get("type") == "message"
        and isinstance(payload, dict)
        and payload.get("kind") == "custom"
        # A malformed list/object ``custom_type`` is unhashable: check ``str``
        # first so it fails closed instead of raising ``TypeError`` past
        # ``read_condensed_page`` (which only catches ``_CompanionMismatch``).
        and isinstance(custom_type, str)
        and custom_type in _ADJACENT_REPLAY_CUSTOM_TYPES
    ):
        return False
    # Scope is "only the journal ts differs": both lines must carry the
    # journal's numeric ``ts``. An absent, null, string, bool or nested ``ts``
    # is not that shape, so it fails closed to the existing route.
    for obj in (hole_obj, canon_obj):
        ts_val = obj.pop("ts", None)
        if isinstance(ts_val, bool) or not isinstance(ts_val, (int, float)):
            return False
    try:
        return json.dumps(hole_obj, sort_keys=True, separators=(",", ":")) == json.dumps(
            canon_obj, sort_keys=True, separators=(",", ":")
        )
    except (TypeError, ValueError, RecursionError):
        return False


def _read_appended_suffix(
    journal: Path,
    *,
    covered_end: int,
    covered_rows: int,
    covered_last_id: str,
    live_inode: int,
    live_size: int,
    cancel: threading.Event | None = None,
) -> tuple[list[tuple[int, TranscriptEntry, int, int]], list[ti._Row]]:
    """Verify append prefix and read all complete rows in ``[covered_end, live_size)``.

    Returns ``(entries_with_ranges, classified_rows)`` or raises
    :class:`_CompanionMismatch` if the journal moved or contains a torn line.
    """
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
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
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()

    entries_out: list[tuple[int, TranscriptEntry, int, int]] = []
    classified: list[ti._Row] = []
    offset = covered_end
    seq = covered_rows
    for line_idx, raw in enumerate(data[:-1].split(b"\n")):
        if cancel is not None and (line_idx & 31) == 0 and cancel.is_set():
            raise open_io.FlightCancelled()
        end_off = offset + len(raw) + 1
        if not raw.strip():
            seq += 1
            offset = end_off
            continue
        entry = TranscriptEntry.from_json_bytes(raw)
        if entry is None:
            raise _CompanionMismatch("malformed line in appended suffix")
        row = ti._classify(seq, offset, end_off, raw[: ti._ROW_HEAD_BYTES], raw)
        entries_out.append((seq, entry, offset, end_off))
        classified.append(row)
        seq += 1
        offset = end_off
    return entries_out, classified


def _read_bounded_appended_suffix_page(
    journal: Path,
    *,
    selection: index_read_model.CondensedWindowSelection,
    live_source: tuple[int, int, float],
    max_wire_bytes: int,
    live: bool,
    hide_cross_session: bool,
    session_id: str | None,
    journal_order: bool,
    supplements: bool,
    diff_bindings: bool,
    inline_ui: bool,
    inline_ui_provider_login: bool,
    inline_ui_image_grid: bool,
    max_items: int | None = None,
    cancel: threading.Event | None = None,
) -> CondensedPageResult | None:
    """Serve a snapshot tail page from the newest rows of a large unindexed suffix.

    WHY THIS EXISTS. When an active orchestrator appends a multi-hundred-KiB or
    multi-MiB burst (up to :data:`CONDENSED_PREFIX_MAX_BYTES` = 8 MiB) onto an
    unsettled tail run, a compact first-paint snapshot open
    (``max_wire_bytes <= CONDENSED_SNAPSHOT_MAX_WIRE_BYTES`` = 256 KiB) will
    immediately discard every row older than the newest ~256 KiB anyway.
    Parsing and classifying all 8 MiB forward from ``covered_end`` via
    :func:`_read_appended_suffix` burned hundreds of milliseconds of CPU on
    rows that never reach the wire.

    CONTRACT (100% parity with :func:`_read_appended_suffix` + ``_assemble_indexed_page``):
    - Verifies the exact same prefix boundary witness (``ti._verify_tail``),
      same inode, complete trailing newline, and rejects malformed lines with
      :class:`_CompanionMismatch`.
    - Walks backward from ``live_size`` bounded at ``covered_end`` until the
      newest run's rows strictly saturate ``max_wire_bytes`` (``capped_older``),
      plus ``_RAW_TAIL_LOOKBACK_ROWS`` of context for ``attention_started``.
    - Recovers exact journal ordinals (``covered_rows`` + C-speed ``bytes.count(b"\\n")``
      over ``[covered_end, tail_start_offset)``) so ``condensed_state="indexed"``,
      ``journal_generation``, ``journal_ordinals``, ``has_more=True``, and
      ``next_before_id`` are bit-for-bit identical to the full suffix parse.
    - When ``live=False``, requires an unclosed ``attention_started`` in the
      scanned tail (with zero newer ``completion_attention``) to prove the run
      stays unsettled; any doubt or non-saturation returns ``None`` so the
      caller seamlessly takes :func:`_read_appended_suffix`.
    """
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    covered_end = selection.covered_end
    covered_rows = selection.covered_rows
    covered_last_id = selection.covered_last_id
    live_inode, live_size, _live_mtime = live_source
    delta = live_size - covered_end
    if delta <= 0 or delta > CONDENSED_PREFIX_MAX_BYTES:
        raise _CompanionMismatch("delta out of append-prefix bound")
    if covered_end > 0 and covered_last_id:
        if not ti._verify_tail(journal, covered_end, covered_last_id):
            raise _CompanionMismatch("prefix boundary witness mismatch")

    try:
        with journal.open("rb") as handle:
            st = os.fstat(handle.fileno())
            if st.st_ino != live_inode:
                raise _CompanionMismatch("inode moved")
            if st.st_size < live_size:
                raise _CompanionMismatch("torn appended suffix")
            handle.seek(live_size - 1)
            if handle.read(1) != b"\n":
                raise _CompanionMismatch("torn appended suffix")

            floor = max(0, covered_end - 1)
            scan_limit = (live_size - 1) - floor
            cursor_offset = live_size
            total_scanned_lines = 0
            # Chronologically reversed ``(rev_line_idx, TranscriptEntry)`` rows
            # where ``rev_line_idx == 0`` is the final line ending at ``live_size``.
            rows_rev: list[tuple[int, TranscriptEntry]] = []
            hidden_cross: dict[int, bool] = {}
            visible_est = 0
            next_check = max(1, int(max_wire_bytes * 1.1))
            lookback = -1
            saturated = False
            saw_attention_started = False
            binding_view = session_id if diff_bindings and session_id else None

            def _build_bounded(
                base_seq: int,
                *,
                include_ordinals: bool,
                require_capped: bool,
            ) -> _BoundedCondensedPage | None:
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                if not rows_rev:
                    return None
                pairs: list[tuple[int | None, TranscriptEntry]] = []
                for idx_in_rows, (rev_idx, entry_obj) in enumerate(reversed(rows_rev)):
                    if cancel is not None and (idx_in_rows & 31) == 0 and cancel.is_set():
                        raise open_io.FlightCancelled()
                    seq = base_seq + (total_scanned_lines - 1 - rev_idx)
                    if hide_cross_session:
                        rev_pos = len(rows_rev) - 1 - idx_in_rows
                        hidden = hidden_cross.get(rev_pos)
                        if hidden is None:
                            rec = durable_record_from_entry(
                                _wire_entry_dict(entry_obj),
                                seq=seq,
                                supplements=supplements,
                                diff_bindings=diff_bindings,
                            )
                            hidden = rec is not None and is_cross_session_record(rec)
                            hidden_cross[rev_pos] = hidden
                        if hidden:
                            continue
                    pairs.append((seq, entry_obj))
                memo = StripMemo(supplements=supplements, diff_bindings=binding_view)
                entries, surviving_raw, entry_seqs = _strip_and_clip_entries(
                    pairs,
                    session_id=session_id,
                    journal_order=include_ordinals,
                    clip_reason="open_frame_cap",
                    memo=memo,
                    cancel=cancel,
                )
                if not entries:
                    return None
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                bounded_page = _bound_condensed_page(
                    memo=memo,
                    entries=entries,
                    raw_entries=surviving_raw,
                    entry_seqs=entry_seqs,
                    collapsed_with_seqs=(),
                    max_wire_bytes=max_wire_bytes,
                    around_id=None,
                    target_seq=None,
                    condensed_state="indexed",
                    journal_order=include_ordinals,
                    include_ordinals=include_ordinals,
                    journal_generation=selection.journal_generation if include_ordinals else None,
                    requested_ordinals={} if include_ordinals else None,
                    missing_ids=[] if include_ordinals else None,
                    inline_ui=inline_ui,
                    inline_ui_provider_login=inline_ui_provider_login,
                    inline_ui_image_grid=inline_ui_image_grid,
                    max_items=max_items,
                )
                if require_capped and not bounded_page.capped_older:
                    return None
                return bounded_page

            for _chunk_start, lines in _iter_complete_lines_backward(
                handle,
                live_size - 1,
                chunk_bytes=CONDENSED_STREAM_CHUNK_BYTES,
                max_bytes=scan_limit,
            ):
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                done = False
                for line_idx, raw in enumerate(lines):
                    if cancel is not None and (line_idx & 31) == 0 and cancel.is_set():
                        raise open_io.FlightCancelled()
                    line_start = cursor_offset - (len(raw) + 1)
                    if line_start < covered_end:
                        raise _CompanionMismatch("prefix boundary misalignment")
                    rev_line_idx = total_scanned_lines
                    total_scanned_lines += 1
                    cursor_offset = line_start
                    if not raw.strip() or _can_head_skip_cold_line(raw):
                        if cursor_offset == covered_end:
                            done = True
                            break
                        continue
                    entry = TranscriptEntry.from_json_bytes(raw)
                    if entry is None:
                        raise _CompanionMismatch("malformed line in appended suffix")
                    if entry.type == "custom" and isinstance(entry.payload, Mapping):
                        ctype = entry.payload.get("custom_type")
                        if ctype == "completion_attention":
                            if not live:
                                return None
                        elif ctype == "attention_started":
                            saw_attention_started = True
                    starts_run = _is_run_boundary_entry(entry)[0]
                    rows_rev.append((rev_line_idx, entry))
                    if is_visible_transcript_row(_wire_entry_dict(entry)):
                        visible_est += len(raw) + 32
                    if starts_run or cursor_offset == covered_end:
                        done = True
                        break
                    if not saturated and visible_est >= next_check:
                        probe = _build_bounded(
                            covered_rows,
                            include_ordinals=False,
                            require_capped=True,
                        )
                        if probe is not None:
                            saturated = True
                            lookback = _RAW_TAIL_LOOKBACK_ROWS
                        else:
                            next_check = max(
                                next_check + max(4096, max_wire_bytes // 4),
                                visible_est + 1024,
                            )
                    if saturated and lookback > 0:
                        lookback -= 1
                        if lookback == 0:
                            done = True
                            break
                if done:
                    break

            if not rows_rev:
                return None
            if not live and not saw_attention_started:
                return None

            # Compute exact journal ordinal at ``cursor_offset`` via C-speed
            # newline counting over ``[covered_end, cursor_offset)`` (zero JSON
            # or UTF-8 decode on the discarded suffix prefix).
            prefix_lines = 0
            if journal_order and cursor_offset > covered_end:
                handle.seek(covered_end)
                remaining = cursor_offset - covered_end
                while remaining > 0:
                    if cancel is not None and cancel.is_set():
                        raise open_io.FlightCancelled()
                    buf = handle.read(min(CONDENSED_STREAM_CHUNK_BYTES, remaining))
                    if not buf:
                        raise _CompanionMismatch("truncated prefix during line count")
                    prefix_lines += buf.count(b"\n")
                    remaining -= len(buf)
            base_seq = covered_rows + prefix_lines
    except OSError as exc:
        raise _CompanionMismatch(str(exc)) from exc

    bounded = _build_bounded(
        base_seq,
        include_ordinals=journal_order,
        require_capped=True,
    )
    if bounded is None:
        return None
    return CondensedPageResult(
        entries=bounded.entries,
        collapsed_segments=[],
        has_more=True,
        cursor_missing=False,
        has_newer=None,
        next_before_id=bounded.earliest_item_id,
        condensed_state="indexed",
        journal_generation=selection.journal_generation if journal_order else None,
        journal_order_state="ready" if journal_order else None,
        journal_ordinals=bounded.journal_ordinals,
        journal_missing_ids=[] if journal_order else None,
        inline_ui=bounded.inline_ui,
        needs_index_refresh=True,
        source_signature=live_source,
        source_is_plain=True,
        wire_bytes=bounded.wire_bytes,
    )


def _suffix_extends_unsettled_tail(
    suffix_entries: Sequence[tuple[int, TranscriptEntry, int, int]],
    *,
    supplements: bool,
    diff_bindings: bool,
) -> bool:
    """Whether appending ``suffix_entries`` provably leaves the tail run unsettled.

    An idle-session reader (``live=False``) whose companion predates an append
    inside an UNSETTLED tail run can extend that run's summary without
    re-partitioning thousands of rows only when no appended row can settle it:
    no completion marker and no terminal / quiet-closing / final-assistant row.
    The caller separately rejects any appended user row (run boundary). A pure
    tool / thinking / metadata continuation leaves the tail raw in the generic
    partition exactly as the extended summary treats it.
    """
    for _seq, entry, _bstart, _bend in suffix_entries:
        payload = entry.payload
        if entry.type == "custom" and isinstance(payload, Mapping):
            if payload.get("custom_type") == "completion_attention":
                return False
        if entry.type == "message" and isinstance(payload, Mapping):
            if payload.get("role") == "assistant":
                rec = durable_record_from_entry(
                    _wire_entry_dict(entry),
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                )
                if (
                    rec is not None
                    and rec.kind == "assistant"
                    and not rec.streaming
                    and not rec.calls_tools
                ):
                    return False
            rec = durable_record_from_entry(
                _wire_entry_dict(entry),
                supplements=supplements,
                diff_bindings=diff_bindings,
            )
            if rec is not None and (is_terminal_marker(rec) or is_quiet_turn_close(rec)):
                return False
    return True


def _verify_append_anchor(directory: str | Path, anchor: CondensedAppendAnchor) -> str | None:
    """Check a cached page's append anchor against the live journal.

    Returns ``"unchanged"`` when the journal is the exact witness the cached
    page was read from, ``"append"`` when it is that witness plus appended
    complete lines on the same inode within the append-prefix bound, or ``None``
    for any other move (rewrite, delete, rewind, rotation/compaction, archive,
    torn tail) so the caller rebuilds normally.
    """
    path, codec = compression.transcript_source(Path(directory))
    if codec is not None:
        return None
    try:
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            inode, _size, _mtime = anchor.source_signature
            if opened.st_ino != inode or opened.st_size < anchor.size:
                return None
            if opened.st_size == anchor.size:
                if (
                    opened.st_ino,
                    opened.st_size,
                    opened.st_mtime,
                ) != anchor.source_signature:
                    return None
                status = "unchanged"
            else:
                if opened.st_size - anchor.size > CONDENSED_PREFIX_MAX_BYTES:
                    return None
                status = "append"
            if anchor.suffix_start >= anchor.size:
                return None
            suffix_len = anchor.size - anchor.suffix_start
            handle.seek(anchor.suffix_start)
            suffix = handle.read(suffix_len)
            if len(suffix) != suffix_len or not suffix.endswith(b"\n"):
                return None
            if _tail_digest(suffix) != anchor.digest:
                return None
            if status == "append":
                handle.seek(opened.st_size - 1)
                if handle.read(1) != b"\n":
                    return None
            closed = os.fstat(handle.fileno())
    except OSError:
        return None
    if (closed.st_ino, closed.st_size, closed.st_mtime) != (
        opened.st_ino,
        opened.st_size,
        opened.st_mtime,
    ):
        return None
    return status


def _append_base_for_page(
    journal: Path,
    *,
    runs: Sequence[CondensedRunSummary],
    live_source: tuple[int, int, float],
) -> CondensedAppendBase | None:
    """Anchor the journal suffix covered by ``runs`` for a later append-only move.

    Computed in the read worker (never on the event loop): a plain-journal tail
    page with at least one run gets a blake2b digest from the oldest window
    run's first row through EOF, reusing :class:`~local_operator.session.transcript.TailAnchor`'s
    byte search/digest/bound rules. Returns ``None`` for every page that is not
    safe to extend (archive, oversized suffix, moved file).
    """
    if not runs:
        return None
    inode, size, _mtime = live_source
    if inode <= 0 or size <= 0:
        return None
    path, codec = compression.transcript_source(journal.parent)
    if codec is not None:
        return None
    try:
        with path.open("rb") as handle:
            st = os.fstat(handle.fileno())
            if (st.st_ino, st.st_size, st.st_mtime) != live_source:
                return None
            # Bounded locate only: the anchor rejects any suffix larger than
            # ``_TAIL_ANCHOR_MAX_SUFFIX_BYTES``, so an occurrence beyond that
            # window can never yield a base. Never fall back to an unbounded
            # pass over the whole journal here -- this runs on every cache miss.
            start = _locate_cursor_row_in_bytes(
                handle,
                size,
                runs[0].first_id,
                _TAIL_ANCHOR_MAX_SUFFIX_BYTES,
                want_start=True,
            )
            if start is None or start >= size:
                return None
            handle.seek(start)
            suffix = handle.read(size - start)
            end_st = os.fstat(handle.fileno())
    except OSError:
        return None
    if len(suffix) != size - start or not suffix.endswith(b"\n"):
        return None
    if (end_st.st_ino, end_st.st_size, end_st.st_mtime) != live_source:
        return None
    return CondensedAppendBase(
        runs=tuple(runs),
        anchor=CondensedAppendAnchor(
            source_signature=live_source,
            suffix_start=start,
            size=size,
            digest=_tail_digest(suffix),
        ),
    )


def _non_tail_normalization_is_noop(run: CondensedRunSummary, display_mode: str) -> bool:
    """Whether ``project_run`` with ``is_tail_run=False`` would leave ``run`` as stored.

    Becoming a non-tail run only normalizes a trailing open segment's
    ``segment_key`` (``qg:`` -> ``seg:``) and closes its ``group.open`` flag.
    A summary with neither already projects identically in both positions, so
    its cached wire projection can be reused verbatim. ``display_mode`` matters
    because a fresh non-tail projection drops any legacy ``segments_by_response``
    override: reusing one under ``by-response`` would serve rows the full rebuild
    falls back to ``by-turn`` for. Under ``by-turn`` only ``segments_by_turn`` is
    read; under ``by-response`` a missing override falls back to it too.
    """
    if display_mode == "by-response" and run.segments_by_response is not None:
        return False
    segs = run.segments_by_turn
    if segs is None:
        return True
    for seg in segs:
        grp = seg.group
        if grp is not None and grp.get("open"):
            return False
        if seg.segment_key.startswith("qg:"):
            return False
    return True


def _suffix_appends_new_run(
    suffix_entries: Sequence[tuple[int, TranscriptEntry, int, int]],
    last_run: CondensedRunSummary,
    display_mode: str,
    *,
    allow_unsettled: bool = False,
) -> bool:
    """Whether ``suffix_entries`` append cleanly as new run(s) after ``last_run``.

    Guards keep the append-incremental path byte-identical to the full
    re-projection: any leading silent custom/metadata rows (excluding
    ``completion_attention``, ``supplement_v1``, ``tool_call_diff_binding_v1``,
    and ``attention_started(opener="job_result")`` which could reach back into
    ``last_run``) must be followed by a real user run boundary after a closed,
    settled tail whose non-tail projection is unchanged; the suffix must carry
    no structural rewrite markers (compaction/prune) and must resolve its own
    tool calls and attention markers so cross-boundary partition state cannot
    differ. Any doubt answers False and the caller runs the ordinary rebuild.
    """
    if not suffix_entries:
        return False
    entries = [entry for _seq, entry, _bstart, _bend in suffix_entries]
    first_idx: int | None = None
    for idx, entry in enumerate(entries):
        if entry.type == "custom" and isinstance(entry.payload, Mapping):
            ctype = entry.payload.get("custom_type")
            if ctype in ("completion_attention", "supplement_v1", "tool_call_diff_binding_v1"):
                return False
            if ctype == "attention_started":
                details = entry.payload.get("details")
                if isinstance(details, Mapping) and details.get("opener") == "job_result":
                    return False
            continue
        first_idx = idx
        break
    if first_idx is None:
        return False
    first = entries[first_idx]
    if first.type != "message" or not isinstance(first.payload, Mapping):
        return False
    if str(first.payload.get("role") or "") != "user":
        return False
    starts_run, _closes, _is_start = _is_run_boundary_entry(first)
    if not starts_run:
        return False
    if not last_run.settled:
        return False
    if last_run.closing_answer_id is None and last_run.quiet_close_id is None:
        return False
    if not _non_tail_normalization_is_noop(last_run, display_mode):
        return False
    declared_call_ids: set[str] = set()
    started_tokens: set[str] = set()
    completion_tokens: list[str] = []
    for entry in entries:
        if entry.type in ("compaction", "prune"):
            return False
        payload = entry.payload
        if not isinstance(payload, Mapping):
            continue
        if entry.type == "message":
            role = str(payload.get("role") or "")
            if role == "assistant":
                tcs = payload.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if isinstance(tc, Mapping) and isinstance(tc.get("id"), str):
                            declared_call_ids.add(tc["id"])
            elif role == "tool":
                call_id = payload.get("tool_call_id")
                if not isinstance(call_id, str) or call_id not in declared_call_ids:
                    return False
        elif entry.type == "custom":
            ctype = payload.get("custom_type")
            if ctype in ("attention_started", "completion_attention"):
                details = payload.get("details")
                token = str(details.get("token", "")) if isinstance(details, Mapping) else ""
                if ctype == "attention_started":
                    started_tokens.add(token)
                else:
                    completion_tokens.append(token)
    if not started_tokens or (not allow_unsettled and not completion_tokens):
        return False
    return all(token in started_tokens for token in completion_tokens)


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


def _load_and_strip_span_bounded(
    journal: Path,
    *,
    span_lo: int,
    span_hi: int,
    direction: Literal["backward", "forward", "outward"],
    anchor_seq: int | None,
    budget_bytes: int,
    root: Path | None,
    sid: str | None,
    resident_index: ti.TranscriptIndex | None,
    covered_end: int,
    covered_rows: int,
    live_inode: int,
    live_size: int,
    appended_entries: Mapping[int, TranscriptEntry],
    node_ranges: dict[int, tuple[str, int, int]],
    hide_cross_session: bool,
    session_id: str | None,
    supplements: bool,
    diff_bindings: bool,
    journal_order: bool,
    strip_memo: StripMemo,
    allow_adjacent_replay_holes: bool = False,
    raw_ranges: index_read_model.DeferredRawRanges | None = None,
    cancel: threading.Event | None = None,
) -> tuple[list[dict[str, Any]], list[TranscriptEntry], list[int], int, bool, bool]:
    """Load, filter, strip, and clip rows in ``[span_lo..span_hi]`` in bounded batches.

    Avoids preading and stripping thousands of rows from a giant unsettled run
    or huge pre-expanded segment once surviving stripped wire bytes have
    already filled ``budget_bytes``. Because every surviving entry + page
    envelope adds strictly positive wire bytes, stopping once accumulated
    stripped bytes reach ``budget_bytes`` never drops any row that could fit
    inside :func:`_bound_condensed_page`.

    Returns ``(wire_entries, raw_entries, entry_seqs, wire_bytes, omitted_older, omitted_newer)``
    in strict chronological order.

    ``allow_adjacent_replay_holes`` is passed ONLY by the Step-1 raw/unsettled
    tail loader: there a ``nodes`` hole proven by
    :func:`_witness_adjacent_replay_hole` is skipped (its canonical twin is
    emitted once at the later ordinal) instead of failing the whole page to
    cold streaming. Every other caller keeps the strict missing-range check.
    """
    if span_lo > span_hi:
        return [], [], [], 0, False, False

    def _entry_wire_cost(row: Mapping[str, Any]) -> int:
        cost = _entry_wire_size(row, strip_memo) + 1
        if journal_order and isinstance(row.get("journal_seq"), int):
            cost += strip_memo.id_wire_size(str(row["id"])) + 1 + len(str(row["journal_seq"])) + 1
        return cost

    # Track ``attention_started`` markers seen across EVERY loaded batch so
    # ``_flatten`` stamps ``invocation_start`` cleanly even when a marker sits
    # at one batch's edge and its opening row (or preceding ``job_result``)
    # sits in an adjacent batch.
    att_starts_by_seq: dict[int, tuple[str, int]] = {}

    def _process_batch(
        b_lo: int, b_hi: int, fetch_ranges: index_read_model.RawRangeFetch | None = None
    ) -> tuple[list[dict[str, Any]], list[TranscriptEntry], list[int], int]:
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        if raw_ranges is not None and fetch_ranges is not None:
            # The selector already read the first (newest) batch. Each older
            # batch is visited once, in descending order. After its query, an
            # absent seq is a real hole, not an invitation to try another store.
            hi = min(b_hi, raw_ranges.loaded_from - 1)
            if b_lo <= hi:
                node_ranges.update(_materialize_raw_ranges(fetch_ranges, b_lo, hi, cancel=cancel))
            # Under ``is_prefix=True``, extending an unsettled tail into the
            # appended suffix can cross silent rows in ``(loaded_through, covered_rows)``.
            lo_above = max(b_lo, raw_ranges.loaded_through + 1)
            hi_above = min(b_hi, covered_rows - 1)
            if lo_above <= hi_above:
                node_ranges.update(
                    _materialize_raw_ranges(fetch_ranges, lo_above, hi_above, cancel=cancel)
                )
        else:
            missing = [
                s
                for s in range(b_lo, b_hi + 1)
                if s < covered_rows and s not in appended_entries and s not in node_ranges
            ]
            if missing:
                fetched = _fetch_seq_range_from_store(
                    root,
                    sid,
                    resident_index,
                    journal,
                    min(missing),
                    max(missing),
                    covered_end=covered_end,
                    live_inode=live_inode,
                    existing_ranges=node_ranges,
                )
                node_ranges.update(fetched)

        batch_ranges: dict[int, tuple[str, int, int]] = {}
        for s in range(b_lo, b_hi + 1):
            if s in appended_entries or s >= covered_rows:
                continue
            rng = node_ranges.get(s)
            if rng is None:
                if allow_adjacent_replay_holes and _witness_adjacent_replay_hole(
                    journal,
                    s,
                    root=root,
                    sid=sid,
                    resident_index=resident_index,
                    covered_end=covered_end,
                    covered_rows=covered_rows,
                    live_inode=live_inode,
                    live_size=live_size,
                    appended_entries=appended_entries,
                    node_ranges=node_ranges,
                    fetch_ranges=fetch_ranges,
                ):
                    # Witnessed ts-only twin of ``s + 1``: emit nothing here; the
                    # canonical row is read at its own (later) ordinal.
                    continue
                if fetch_ranges is not None and resident_index is not None:
                    # Eager reads can recover a real hole from the resident
                    # index. Reproduce that path from scratch rather than mix
                    # an unwitnessed repair into this span's pinned ranges.
                    raise _DeferredRedo(f"resident recovery for missing seq {s}")
                raise _CompanionMismatch(f"missing byte range for seq {s}")
            batch_ranges[s] = rng

        batch_raw: dict[int, TranscriptEntry] = {
            s: appended_entries[s] for s in range(b_lo, b_hi + 1) if s in appended_entries
        }
        if batch_ranges:
            batch_raw.update(
                _pread_entries_by_seq(
                    journal,
                    batch_ranges,
                    expected_inode=live_inode,
                    file_size=live_size,
                    cancel=cancel,
                )
            )

        pairs: list[tuple[int | None, TranscriptEntry]] = []
        for s in range(b_lo, b_hi + 1):
            entry = batch_raw.get(s)
            if entry is None:
                continue
            wire_entry: dict[str, Any] | None = None
            if entry.type == "custom":
                wire_entry = _wire_entry_dict(entry)
                att = attention_started_info(wire_entry)
                if att is not None:
                    att_starts_by_seq[s] = att
                    continue
            if hide_cross_session:
                if wire_entry is None:
                    wire_entry = _wire_entry_dict(entry)
                rec = durable_record_from_entry(
                    wire_entry,
                    seq=s,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                )
                if rec is not None and is_cross_session_record(rec):
                    continue
            pairs.append((s, entry))

        w_entries, r_entries, e_seqs = _strip_and_clip_entries(
            pairs,
            session_id=session_id,
            journal_order=journal_order,
            clip_reason="open_frame_cap",
            memo=strip_memo,
            skip_attention_markers=True,
            cancel=cancel,
        )
        b_bytes = sum(_entry_wire_cost(row) for row in w_entries)
        return w_entries, r_entries, e_seqs, b_bytes

    def _flatten(
        chunks: Sequence[tuple[list[dict[str, Any]], list[TranscriptEntry], list[int]]],
    ) -> tuple[list[dict[str, Any]], list[TranscriptEntry], list[int]]:
        out_w: list[dict[str, Any]] = []
        out_r: list[TranscriptEntry] = []
        out_s: list[int] = []
        for w_e, r_e, e_sq in chunks:
            out_w.extend(w_e)
            out_r.extend(r_e)
            out_s.extend(e_sq)
        if att_starts_by_seq and out_w:
            att_ordered = sorted(att_starts_by_seq.items())
            att_idx = 0
            pending = False
            emitted_prefix: list[dict[str, Any]] = []
            for row, seq in zip(out_w, out_s, strict=True):
                while att_idx < len(att_ordered) and att_ordered[att_idx][0] < seq:
                    opener, input_count = att_ordered[att_idx][1]
                    att_idx += 1
                    if opener == "job_result":
                        target = find_preceding_job_result_index(
                            emitted_prefix, max_back=input_count
                        )
                        if target is not None:
                            emitted_prefix[target]["invocation_start"] = True
                            pending = False
                            continue
                    pending = True
                if pending:
                    action = invocation_boundary_action(row)
                    if action == "stamp":
                        row["invocation_start"] = True
                        pending = False
                    elif action == "clear":
                        pending = False
                emitted_prefix.append(row)
            while att_idx < len(att_ordered):
                opener, input_count = att_ordered[att_idx][1]
                att_idx += 1
                if opener == "job_result":
                    target = find_preceding_job_result_index(emitted_prefix, max_back=input_count)
                    if target is not None:
                        emitted_prefix[target]["invocation_start"] = True
        return out_w, out_r, out_s

    if direction == "backward":
        chunks: list[tuple[list[dict[str, Any]], list[TranscriptEntry], list[int]]] = []
        acc_bytes = 0
        cur_hi = span_hi
        omitted_older = False
        reader = (
            index_read_model.raw_range_reader(raw_ranges.witness)
            if raw_ranges is not None
            else nullcontext()
        )
        with reader as fetch_ranges:
            while cur_hi >= span_lo:
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                cur_lo = max(span_lo, cur_hi - _RAW_RUN_BATCH_ROWS + 1)
                w_e, r_e, e_sq, b_bytes = _process_batch(cur_lo, cur_hi, fetch_ranges)
                chunks.append((w_e, r_e, e_sq))
                acc_bytes += b_bytes
                cur_hi = cur_lo - 1
                if acc_bytes >= budget_bytes:
                    omitted_older = cur_hi >= span_lo
                    break
        chunks.reverse()
        out_w, out_r, out_s = _flatten(chunks)
        return out_w, out_r, out_s, acc_bytes, omitted_older, False

    if direction == "forward":
        chunks = []
        acc_bytes = 0
        cur_lo = span_lo
        omitted_newer = False
        while cur_lo <= span_hi:
            cur_hi = min(span_hi, cur_lo + _RAW_RUN_BATCH_ROWS - 1)
            w_e, r_e, e_sq, b_bytes = _process_batch(cur_lo, cur_hi)
            chunks.append((w_e, r_e, e_sq))
            acc_bytes += b_bytes
            cur_lo = cur_hi + 1
            if acc_bytes >= budget_bytes:
                omitted_newer = cur_lo <= span_hi
                break
        out_w, out_r, out_s = _flatten(chunks)
        return out_w, out_r, out_s, acc_bytes, False, omitted_newer

    # ``direction == "outward"``: start with a centered batch around ``anchor_seq``
    # and grow older and newer sides independently until each side alone (plus the
    # anchor) reaches ``budget_bytes`` or the span boundary.
    center = span_hi if anchor_seq is None else max(span_lo, min(span_hi, anchor_seq))
    half = _RAW_RUN_BATCH_ROWS // 2
    lo_loaded = max(span_lo, center - half)
    hi_loaded = min(span_hi, center + half)
    cw, cr, csq, _ = _process_batch(lo_loaded, hi_loaded)
    anchor_bytes = 0
    older_bytes = 0
    newer_bytes = 0
    for row, s in zip(cw, csq, strict=True):
        cost = _entry_wire_cost(row)
        if s < center:
            older_bytes += cost
        elif s > center:
            newer_bytes += cost
        else:
            anchor_bytes += cost

    older_chunks: list[tuple[list[dict[str, Any]], list[TranscriptEntry], list[int]]] = []
    while lo_loaded > span_lo and (anchor_bytes + older_bytes) < budget_bytes:
        b_hi = lo_loaded - 1
        b_lo = max(span_lo, b_hi - _RAW_RUN_BATCH_ROWS + 1)
        w_e, r_e, e_sq, b_bytes = _process_batch(b_lo, b_hi)
        older_chunks.append((w_e, r_e, e_sq))
        older_bytes += b_bytes
        lo_loaded = b_lo

    newer_chunks: list[tuple[list[dict[str, Any]], list[TranscriptEntry], list[int]]] = []
    while hi_loaded < span_hi and (anchor_bytes + newer_bytes) < budget_bytes:
        b_lo = hi_loaded + 1
        b_hi = min(span_hi, b_lo + _RAW_RUN_BATCH_ROWS - 1)
        w_e, r_e, e_sq, b_bytes = _process_batch(b_lo, b_hi)
        newer_chunks.append((w_e, r_e, e_sq))
        newer_bytes += b_bytes
        hi_loaded = b_hi

    older_chunks.reverse()
    all_chunks = [*older_chunks, (cw, cr, csq), *newer_chunks]
    out_w, out_r, out_s = _flatten(all_chunks)
    total_bytes = anchor_bytes + older_bytes + newer_bytes
    return out_w, out_r, out_s, total_bytes, (lo_loaded > span_lo), (hi_loaded < span_hi)


def _settled_run_tail_cost(
    run: CondensedRunSummary,
    *,
    fetch_ranges: Callable[[Sequence[CondensedRunSummary]], dict[int, tuple[str, int, int]]],
    journal: Path,
    root: Path | None,
    sid: str | None,
    resident_index: ti.TranscriptIndex | None,
    covered_end: int,
    covered_rows: int,
    live_inode: int,
    live_size: int,
    appended_entries: Mapping[int, TranscriptEntry],
    node_ranges: dict[int, tuple[str, int, int]],
    display_mode: str,
    session_id: str | None,
    supplements: bool,
    diff_bindings: bool,
    journal_order: bool,
    strip_memo: StripMemo,
    budget: int | None = None,
    raw_entry_cache: dict[int, TranscriptEntry] | None = None,
    cancel: threading.Event | None = None,
) -> tuple[int, CondensedRunSummary | None]:
    """Conservative wire cost of one settled run for the tail-budget short-circuit.

    Mirrors the plain tail projection in :func:`_assemble_indexed_page` (no
    cursor, anchor or cross-session reprojection) and returns a LOWER BOUND on
    the item cost :func:`_bound_condensed_page` assigns those items: the page
    envelope and journal-order ordinal bytes are omitted, and a cross-run
    ``invocation_start`` stamp can only add bytes. If the newest runs' bound
    already reaches ``max_wire_bytes`` the older deferred runs cannot enter the
    page, so they need never be decoded, pread or stripped.

    With ``budget`` set the walk runs NEWEST ITEM FIRST and stops as soon as the
    accumulated bound reaches it: ``_bound_condensed_page`` also walks items
    newest-first and rejects the first item the remaining budget cannot fit, so
    once this run's newest items alone reach ``budget`` every older item of the
    run is trimmed before it can be pread, stripped or segment-wired. Returns
    ``(cost, trimmed_run)`` where ``trimmed_run`` keeps only those newest items
    (``None`` when the whole run stayed under ``budget``: the eager shape). The
    cut is only taken when no item id outgrows the page envelope's 64-byte
    ``next_before_id`` reservation, so the trimmed page stays byte-identical.
    """
    vis_seqs = set(run.visible_seqs_by_turn)
    if display_mode == "by-response":
        vis_seqs.update(run.narration_seqs)
    vis_list = sorted(vis_seqs)
    segs = (
        run.segments_by_response
        if (display_mode == "by-response" and run.segments_by_response is not None)
        else run.segments_by_turn
    )
    node_ranges.update(fetch_ranges([run]))
    # Exact item order of ``_bound_condensed_page``: by seq, entry before a
    # same-seq segment, segments in summary order. Newest-first is reversed.
    items: list[tuple[int, int, int]] = [(s, 0, s) for s in vis_list]
    for seg_idx, seg in enumerate(segs):
        seg_first = seg.first_seq if seg.first_seq is not None else run.first_seq
        items.append((seg_first, 1, seg_idx))
    items.sort(key=lambda it: (it[0], it[1], it[2] if it[1] else 0))

    trim_enabled = budget is not None
    if trim_enabled and items:
        # ``_bound_condensed_page`` reserves ``max(64, longest item id)`` bytes
        # for ``next_before_id``. Trimming may only shorten that reserve when no
        # dropped (or kept) item id outgrows the 64-byte floor.
        max_id_wire = 0
        id_wire = strip_memo.id_wire_size
        for s in vis_list:
            if s in appended_entries:
                eid = str(appended_entries[s].id)
            else:
                rng = node_ranges.get(s)
                eid = str(rng[0]) if rng is not None else ""
            max_id_wire = max(max_id_wire, id_wire(eid))
            if max_id_wire > 64:
                trim_enabled = False
                break
        if trim_enabled:
            for seg in segs:
                max_id_wire = max(max_id_wire, id_wire(str(seg.span_start_id)))
                if max_id_wire > 64:
                    trim_enabled = False
                    break

    cost = 0
    hi = len(items) - 1
    while hi >= 0:
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        lo = max(0, hi - _TAIL_COST_BATCH_ITEMS + 1)
        chunk_indices = range(hi, lo - 1, -1)  # newest item first
        entry_seqs = [items[i][2] for i in chunk_indices if items[i][1] == 0]
        chunk_segs = [segs[items[i][2]] for i in chunk_indices if items[i][1] == 1]
        needed: set[int] = set(entry_seqs)
        for seg in chunk_segs:
            needed.update(seg.media_seqs)
        missing = [
            s
            for s in needed
            if s < covered_rows and s not in appended_entries and s not in node_ranges
        ]
        if missing:
            node_ranges.update(
                _fetch_seq_range_from_store(
                    root,
                    sid,
                    resident_index,
                    journal,
                    min(missing),
                    max(missing),
                    covered_end=covered_end,
                    live_inode=live_inode,
                    existing_ranges=node_ranges,
                )
            )
        ranges_to_pread: dict[int, tuple[str, int, int]] = {}
        raw_by_seq: dict[int, TranscriptEntry] = {}
        for s in needed:
            if s in appended_entries:
                raw_by_seq[s] = appended_entries[s]
                continue
            if raw_entry_cache is not None and s in raw_entry_cache:
                raw_by_seq[s] = raw_entry_cache[s]
                continue
            if s >= covered_rows:
                continue
            rng = node_ranges.get(s)
            if rng is None:
                raise _CompanionMismatch(f"missing byte range for seq {s}")
            ranges_to_pread[s] = rng
        if ranges_to_pread:
            pread_now = _pread_entries_by_seq(
                journal,
                ranges_to_pread,
                expected_inode=live_inode,
                file_size=live_size,
                cancel=cancel,
            )
            raw_by_seq.update(pread_now)
            if raw_entry_cache is not None:
                raw_entry_cache.update(pread_now)
        pairs: list[tuple[int | None, TranscriptEntry]] = [
            (s, raw_by_seq[s]) for s in sorted(entry_seqs) if s in raw_by_seq
        ]
        rows, _raw, row_seqs = _strip_and_clip_entries(
            pairs,
            session_id=session_id,
            journal_order=journal_order,
            clip_reason="open_frame_cap",
            memo=strip_memo,
            cancel=cancel,
        )
        row_by_seq = dict(zip(row_seqs, rows, strict=True))
        for i in chunk_indices:
            seq, kind, ref = items[i]
            if kind == 0:
                row = row_by_seq.get(seq)
                if row is not None:
                    cost += _entry_wire_size(row, strip_memo) + 1
            else:
                wire_seg = _segment_to_wire(
                    segs[ref], raw_by_seq, hide_cross_session=False, include_seqs=True
                )
                if wire_seg is not None:
                    cost += wire_size(wire_seg) + 1
            if trim_enabled and budget is not None and cost >= budget:
                kept = items[i:]
                kept_entry_seqs = {it[2] for it in kept if it[1] == 0}
                kept_seg_indices = {it[2] for it in kept if it[1] == 1}
                trimmed_segs = tuple(
                    seg for seg_idx, seg in enumerate(segs) if seg_idx in kept_seg_indices
                )
                fields: dict[str, Any] = {
                    "visible_seqs_by_turn": tuple(
                        s for s in run.visible_seqs_by_turn if s in kept_entry_seqs
                    ),
                    "narration_seqs": tuple(s for s in run.narration_seqs if s in kept_entry_seqs),
                    "cross_session_visible_seqs": tuple(
                        s for s in run.cross_session_visible_seqs if s in kept_entry_seqs
                    ),
                }
                if display_mode == "by-response" and run.segments_by_response is not None:
                    fields["segments_by_response"] = trimmed_segs
                else:
                    fields["segments_by_turn"] = trimmed_segs
                return cost, replace(run, **fields)
        hi = lo - 1
    return cost, None


def _materialize_deferred_tail_suffix(
    deferred: index_read_model.DeferredOlderRuns,
    *,
    remaining_bytes: int,
    journal: Path,
    root: Path | None,
    sid: str | None,
    resident_index: ti.TranscriptIndex | None,
    covered_end: int,
    covered_rows: int,
    live_inode: int,
    live_size: int,
    appended_entries: Mapping[int, TranscriptEntry],
    node_ranges: dict[int, tuple[str, int, int]],
    display_mode: str,
    session_id: str | None,
    supplements: bool,
    diff_bindings: bool,
    journal_order: bool,
    strip_memo: StripMemo,
    hide_cross_session: bool = False,
    has_more: bool = False,
    reproject_view_key: tuple[Any, ...] | None = None,
    raw_entry_cache: dict[int, TranscriptEntry] | None = None,
    costs_out: list[int] | None = None,
    reprojected_out: list[bool] | None = None,
    trimmed_out: list[bool] | None = None,
    cancel: threading.Event | None = None,
) -> tuple[list[CondensedRunSummary], bool] | None:
    """Keep only the newest deferred runs whose wire cost can reach the budget.

    Loads and decodes deferred runs newest-first one position at a time from the
    witnessed handle and stops as soon as the lower-bound item cost of the kept
    suffix reaches ``remaining_bytes`` (the page budget left after the newer
    runs): every older run is then guaranteed to be trimmed by
    :func:`_bound_condensed_page` and its BLOB is never even read from SQLite.
    The run whose items cross that budget is also trimmed to its newest items on
    the same walk, so a giant settled run behind a small tail is never pread,
    stripped or projected in full for a page that keeps only its newest suffix.
    Returns ``(selected_runs_ascending, skipped_older)`` where ``skipped_older``
    is true when older runs or older rows of the crossing run were skipped, or
    ``None`` when the deferred rows are not all settled and the caller must take
    the ordinary eager materialization.

    Under ``hide_cross_session=True`` a deferred run carrying cross-session
    content must be its hide-cross re-projection before its cost is meaningful.
    A memoized re-projection (same immutable publication + run span) is used
    directly; without one this returns ``None`` so the caller takes the eager
    materialization, which computes and memoizes it for the next open.
    """
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    decoded: list[CondensedRunSummary] = []
    decoded_costs: list[int] = []
    decoded_reprojected: list[bool] = []
    decoded_trimmed: list[bool] = []
    accumulated = 0
    trimmed_any = False
    total_deferred = deferred.count
    try:
        with index_read_model.deferred_run_range_reader(deferred) as reader:
            for rev_pos in range(total_deferred):
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                logical_idx = total_deferred - 1 - rev_pos
                run = reader.load_run(logical_idx)
                if not run.settled:
                    return None
                was_reprojected = False
                if hide_cross_session and _run_needs_hide_cross_reprojection(run, display_mode):
                    # Deferred runs are older than the runs already held in
                    # ``runs``, so they are never the tail run;
                    # ``older_rows_exist`` follows the eager Step-3 rule for
                    # their ascending position.
                    cache_key = _reproject_run_cache_key(
                        reproject_view_key,
                        first_seq=run.first_seq,
                        last_seq=run.last_seq,
                        settled=True,
                        is_tail_run=False,
                        older_rows_exist=has_more or logical_idx > 0,
                        supplements=supplements,
                        diff_bindings=diff_bindings,
                    )
                    hit, cached = _cached_hide_cross_reprojection(cache_key)
                    if not hit or cached is None:
                        return None
                    run = cached
                    was_reprojected = True
                cost, trimmed = _settled_run_tail_cost(
                    run,
                    fetch_ranges=reader,
                    journal=journal,
                    root=root,
                    sid=sid,
                    resident_index=resident_index,
                    covered_end=covered_end,
                    covered_rows=covered_rows,
                    live_inode=live_inode,
                    live_size=live_size,
                    appended_entries=appended_entries,
                    node_ranges=node_ranges,
                    display_mode=display_mode,
                    session_id=session_id,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                    journal_order=journal_order,
                    strip_memo=strip_memo,
                    budget=max(1, remaining_bytes - accumulated),
                    raw_entry_cache=raw_entry_cache,
                    cancel=cancel,
                )
                accumulated += cost
                was_trimmed = trimmed is not None
                if trimmed is not None:
                    run = trimmed
                    trimmed_any = True
                decoded.append(run)
                decoded_costs.append(cost)
                decoded_reprojected.append(was_reprojected)
                decoded_trimmed.append(was_trimmed)
                if accumulated >= remaining_bytes:
                    break
    except open_io.FlightCancelled:
        raise
    except index_read_model.DeferredWitnessLost as exc:
        raise _DeferredRedo(str(exc)) from exc
    except (_CompanionMismatch, _DeferredRedo, _DeferredSelectFailed):
        raise
    except Exception as exc:  # noqa: BLE001 — same route as an eager select error
        raise _DeferredSelectFailed(str(exc)) from exc
    selected = list(reversed(decoded))
    if costs_out is not None:
        costs_out.extend(reversed(decoded_costs))
    if reprojected_out is not None:
        reprojected_out.extend(reversed(decoded_reprojected))
    if trimmed_out is not None:
        trimmed_out.extend(reversed(decoded_trimmed))
    return selected, trimmed_any or len(selected) < total_deferred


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
    max_wire_bytes: int,
    max_items: int | None = None,
    inline_ui_provider_login: bool = False,
    inline_ui_image_grid: bool = False,
    append_base: CondensedAppendBase | None = None,
    append_base_out: list[CondensedAppendBase | None] | None = None,
    cancel: threading.Event | None = None,
) -> CondensedPageResult:
    """Materialize a witnessed condensed window (exact or append-prefix hybrid)."""
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    if (
        selection.live_source is not None
        and selection.live_source[0] == live_source[0]
        and selection.live_source[1] > live_source[1]
    ):
        live_source = selection.live_source
    live_inode, live_size, _live_mtime = live_source
    runs = list(selection.runs)
    node_ranges = dict(selection.node_ranges)
    pre_expand_ids = set(selection.pre_expand_span_ids)
    has_more = selection.has_more
    has_newer = selection.has_newer
    needs_refresh = selection.is_prefix
    appended_entries: dict[int, TranscriptEntry] = {}
    cursor_seq = selection.cursor_seq
    target_seq = selection.target_seq
    active_raw_ranges = selection.raw_ranges
    raw_ranges_run_idx: int | None = (
        (len(runs) - 1) if (active_raw_ranges is not None and runs) else None
    )
    # Deferred older runs (``condensed_window(defer_older_runs=True)``): ``runs``
    # holds only the newest run (settled or unsettled, exact or append-prefix)
    # and the ``deferred_runs`` older positions are fetched/decoded on demand
    # only if the newer runs alone do not saturate ``max_wire_bytes``. Until
    # then a run at physical index ``idx`` has LOGICAL index
    # ``idx + deferred_runs`` (what the eager path calls it), and every
    # index-sensitive decision below must use that.
    deferred = selection.deferred_older
    selection_window_valid = True
    if deferred is not None and (
        around_id is not None or len(runs) != 1 or (before_id is not None and runs[-1].settled)
    ):
        # ``around_id`` and ``before_id`` on a settled newest run materialize
        # upfront (the eager shape); plain tails (settled or unsettled, including
        # active ``is_prefix=True`` sessions) and unsettled ``before_id`` keep
        # older runs deferred.
        older_runs, older_ranges = _materialize_deferred(deferred, cancel=cancel)
        runs = older_runs + runs
        for k, v in older_ranges.items():
            node_ranges.setdefault(k, v)
        deferred = None
        if active_raw_ranges is not None and runs:
            raw_ranges_run_idx = len(runs) - 1
    deferred_runs = deferred.count if deferred is not None else 0

    def _trim_window_with_deferred(
        combined_runs: list[CondensedRunSummary],
    ) -> tuple[list[CondensedRunSummary], int]:
        """Cap ``deferred_runs + len(combined_runs)`` to ``limit_turns`` oldest-first."""
        nonlocal deferred, deferred_runs, has_more
        total_dropped = max(0, deferred_runs + len(combined_runs) - limit_turns)
        if total_dropped <= 0:
            return combined_runs, 0
        has_more = True
        drop_deferred = min(deferred_runs, total_dropped)
        if deferred is not None and drop_deferred > 0:
            deferred = deferred.trimmed_oldest(drop_deferred)
            deferred_runs = deferred.count if deferred is not None else 0
        drop_combined = total_dropped - drop_deferred
        if drop_combined > 0:
            combined_runs = combined_runs[drop_combined:]
        return combined_runs, drop_combined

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
            # BOUNDED RAW LIVE-TAIL BAILOUT: when the live journal has grown
            # past a SETTLED tail run that is already over the re-projection row
            # bound, a snapshot-budget tail read is guaranteed to take the
            # append-bound bailout to the streaming fallback (no cached append
            # base to reuse). Parse ONLY the appended suffix's newest rows that
            # fill the first-paint wire budget -- the same bounded page the
            # streaming fallback produces -- instead of decoding and classifying
            # a multi-megabyte suffix before bailing out anyway.
            if (
                live
                and before_id is None
                and around_id is None
                and max_wire_bytes <= CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
                and append_base is None
                and runs
                and runs[-1].settled
                and runs[-1].last_seq - runs[-1].first_seq + 1 > _APPEND_REPROJECT_MAX_ROWS
            ):
                fast_page: CondensedPageResult | None = None
                try:
                    with journal.open("rb") as fast_handle:
                        if os.fstat(fast_handle.fileno()).st_ino == live_inode:
                            fast_page = _bounded_raw_tail_snapshot(
                                fast_handle,
                                end_of_file=live_size,
                                max_bytes=CONDENSED_SNAPSHOT_BUDGET_BYTES,
                                wire_budget=max_wire_bytes,
                                session_id=session_id,
                                journal_order=journal_order,
                                supplements=supplements,
                                diff_bindings=diff_bindings,
                                inline_ui=inline_ui,
                                inline_ui_provider_login=inline_ui_provider_login,
                                inline_ui_image_grid=inline_ui_image_grid,
                                floor_offset=selection.covered_end,
                                require_structural=True,
                                hide_cross_session=hide_cross_session,
                                max_items=max_items,
                                cancel=cancel,
                            )
                except OSError:
                    fast_page = None
                if fast_page is not None:
                    try:
                        end_st = os.stat(journal)
                        now_sig: tuple[int, int, float] | None = (
                            end_st.st_ino,
                            end_st.st_size,
                            end_st.st_mtime,
                        )
                    except OSError:
                        now_sig = None
                    raise _AppendReprojectBoundFallback(
                        "bounded raw live-tail snapshot",
                        fast_page=replace(
                            fast_page,
                            source_signature=live_source if now_sig == live_source else None,
                            source_is_plain=True,
                        ),
                    )
            # BOUNDED UNSETTLED SUFFIX TAIL: on snapshot tail opens over a large
            # unindexed burst (``> _SUFFIX_TAIL_BOUND_THRESHOLD_BYTES`` up to
            # ``CONDENSED_PREFIX_MAX_BYTES``), read and JSON-parse only the tail
            # window needed to saturate ``max_wire_bytes`` while preserving exact
            # indexed ordinals, ``has_more``, and ``next_before_id``.
            suffix_delta = live_size - selection.covered_end
            if (
                before_id is None
                and around_id is None
                and max_wire_bytes <= CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
                and not order_ids
                and runs
                and not runs[-1].settled
                and _SUFFIX_TAIL_BOUND_THRESHOLD_BYTES < suffix_delta <= CONDENSED_PREFIX_MAX_BYTES
            ):
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                bounded_suffix_page = _read_bounded_appended_suffix_page(
                    journal,
                    selection=selection,
                    live_source=live_source,
                    max_wire_bytes=max_wire_bytes,
                    live=live,
                    hide_cross_session=hide_cross_session,
                    session_id=session_id,
                    journal_order=journal_order,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                    inline_ui=inline_ui,
                    inline_ui_provider_login=inline_ui_provider_login,
                    inline_ui_image_grid=inline_ui_image_grid,
                    max_items=max_items,
                    cancel=cancel,
                )
                if bounded_suffix_page is not None:
                    if append_base_out is not None:
                        append_base_out.append(None)
                    return bounded_suffix_page
            if cancel is not None and cancel.is_set():
                raise open_io.FlightCancelled()
            suffix_entries, suffix_rows = _read_appended_suffix(
                journal,
                covered_end=selection.covered_end,
                covered_rows=selection.covered_rows,
                covered_last_id=selection.covered_last_id,
                live_inode=live_inode,
                live_size=live_size,
                cancel=cancel,
            )
            for s, e, bstart, bend in suffix_entries:
                appended_entries[s] = e
                node_ranges[s] = (e.id, bstart, bend)
            if around_id is not None and target_seq is None:
                target_seq = next((s for s, e, _, _ in suffix_entries if e.id == around_id), None)
            # Determine if any appended row moves condensed structure.
            has_structural = any(
                r.kind != "other" or r.condense_record is not None for r in suffix_rows
            )
            reuse_base: CondensedAppendBase | None = None
            fresh_suffix: list[tuple[int, TranscriptEntry, int, int]] = []
            if (
                append_base is not None
                and before_id is None
                and around_id is None
                and runs
                and append_base.runs
                and live_size > append_base.anchor.size
                and append_base.anchor.source_signature[0] == live_inode
                and selection.source[0] == live_inode
                and selection.covered_end <= append_base.anchor.size
            ):
                reuse_base = append_base
                fresh_suffix = [se for se in suffix_entries if se[2] >= append_base.anchor.size]
            if has_structural:
                # Fast-path for an actively growing unsettled tail: when ``live=True``
                # on a plain tail read and no appended row opens a new user run, the
                # tail stays unsettled and raw — extend ``last_run`` directly across
                # ``suffix_entries`` without preading/re-partitioning ``last_run``'s
                # historical rows (which may be thousands of rows).
                can_extend_unsettled_tail = (
                    bool(runs)
                    and (not runs[-1].settled)
                    and before_id is None
                    and around_id is None
                    and bool(suffix_entries)
                    and not any(_is_run_boundary_entry(e)[0] for _, e, _, _ in suffix_entries)
                    and (
                        live
                        or _suffix_extends_unsettled_tail(
                            suffix_entries,
                            supplements=supplements,
                            diff_bindings=diff_bindings,
                        )
                    )
                )
                if can_extend_unsettled_tail:
                    last_run = runs[-1]
                    last_s, last_e, _, _ = suffix_entries[-1]
                    if last_s > last_run.last_seq:
                        runs[-1] = replace(
                            last_run,
                            last_seq=last_s,
                            last_id=last_e.id,
                            settled=False,
                        )
                elif (
                    reuse_base is not None
                    and fresh_suffix
                    and _suffix_appends_new_run(fresh_suffix, reuse_base.runs[-1], display_mode)
                ):
                    # APPEND-INCREMENTAL REUSE: the cached page's window runs are
                    # unchanged (the appended rows open a new run after a closed,
                    # settled tail), so only the newest appended run(s) are
                    # partitioned. The guards above keep this byte-identical to
                    # the full re-projection; any doubt falls to the rebuild
                    # below.
                    new_runs = _partition_entries_into_runs(
                        [(s_i, e_i) for s_i, e_i, _bstart, _bend in fresh_suffix],
                        supplements=supplements,
                        diff_bindings=diff_bindings,
                        older_rows_exist=True,
                        live_tail=live,
                        tail_at_eof=True,
                    )
                    combined = list(reuse_base.runs) + new_runs
                    if len(combined) > limit_turns:
                        has_more = True
                        combined = combined[-limit_turns:]
                    runs = combined
                    # ``reuse_base.runs`` already carries the full older window,
                    # so drop any companion-deferred placeholders.
                    deferred = None
                    deferred_runs = 0
                    active_raw_ranges = None
                    raw_ranges_run_idx = None
                elif (
                    before_id is None
                    and around_id is None
                    and runs
                    and runs[-1].settled
                    and suffix_entries
                    and all(
                        e.type == "custom"
                        and (
                            not isinstance(e.payload, Mapping)
                            or e.payload.get("custom_type") != "attention_started"
                        )
                        and durable_record_from_entry(
                            _wire_entry_dict(e),
                            supplements=supplements,
                            diff_bindings=diff_bindings,
                        )
                        is None
                        for _, e, _, _ in suffix_entries
                    )
                ):
                    # Pure non-structural custom/metadata suffix (e.g. unanchored
                    # completion_attention, disabled supplement/diff_binding) after
                    # a settled tail leaves ``runs[-1]`` completely unchanged.
                    pass
                else:
                    # Bounded re-projection: merging the appended suffix into the
                    # last companion run decodes and re-condenses every row of
                    # that run (O(rows); seconds on a multi-thousand-row active
                    # run) even though a compact first-paint page (wire budget <=
                    # ``CONDENSED_SNAPSHOT_MAX_WIRE_BYTES``) only serves the
                    # newest few hundred rows. When ``runs[-1]`` is already
                    # settled and ``suffix_entries`` appends clean new run(s),
                    # partition ONLY ``suffix_entries`` in O(suffix) instead of
                    # bailing out to Path 3. Otherwise above the row bound on a
                    # snapshot budget, bail out to the cold tail streaming
                    # fallback (Path 3) and let the flagged index refresh
                    # republish a fresh companion for the next open. Explicit
                    # history-budget reads (4 MiB wire) keep the inline
                    # re-projection so their richer collapsed page is unchanged.
                    if (
                        max_wire_bytes <= CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
                        and runs
                        and runs[-1].last_seq - runs[-1].first_seq + 1 > _APPEND_REPROJECT_MAX_ROWS
                    ):
                        if (
                            before_id is None
                            and around_id is None
                            and suffix_entries
                            and _suffix_appends_new_run(
                                suffix_entries,
                                runs[-1],
                                display_mode,
                                allow_unsettled=not live,
                            )
                        ):
                            new_runs = _partition_entries_into_runs(
                                [(s_i, e_i) for s_i, e_i, _bstart, _bend in suffix_entries],
                                supplements=supplements,
                                diff_bindings=diff_bindings,
                                older_rows_exist=True,
                                live_tail=live,
                                tail_at_eof=True,
                            )
                            combined = list(runs) + new_runs
                            combined, dropped = _trim_window_with_deferred(combined)
                            runs = combined
                            if raw_ranges_run_idx is not None:
                                shifted = raw_ranges_run_idx - dropped
                                if shifted >= 0:
                                    raw_ranges_run_idx = shifted
                                else:
                                    raw_ranges_run_idx = None
                                    active_raw_ranges = None
                        else:
                            raise _AppendReprojectBoundFallback(
                                "append re-projection run exceeds row bound"
                            )
                    else:
                        # Re-project the last companion run together with the appended suffix.
                        seed_entries: list[tuple[int, TranscriptEntry]] = []
                        prefix_runs = runs[:-1] if runs else []
                        older_exists = has_more or bool(prefix_runs) or deferred_runs > 0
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
                                journal,
                                last_ranges,
                                expected_inode=live_inode,
                                file_size=live_size,
                                cancel=cancel,
                            )
                            seed_entries.extend(sorted(last_loaded.items(), key=lambda kv: kv[0]))
                        seed_entries.extend((s, e) for s, e, _, _ in suffix_entries)
                        if cancel is not None and cancel.is_set():
                            raise open_io.FlightCancelled()
                        merged_tail_runs = _partition_entries_into_runs(
                            seed_entries,
                            supplements=supplements,
                            diff_bindings=diff_bindings,
                            older_rows_exist=older_exists,
                            live_tail=live,
                            tail_at_eof=True,
                        )
                        combined = prefix_runs + merged_tail_runs
                        active_raw_ranges = None
                        raw_ranges_run_idx = None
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
                            if not combined and deferred is not None:
                                # Re-projection produced zero runs, but older
                                # deferred runs exist: materialize them so we
                                # never return an empty page when eager kept
                                # ``prefix_runs``.
                                older_runs, older_ranges = _materialize_deferred(
                                    deferred, cancel=cancel
                                )
                                for k, v in older_ranges.items():
                                    node_ranges.setdefault(k, v)
                                deferred = None
                                deferred_runs = 0
                                combined = older_runs
                            combined, _dropped_tail = _trim_window_with_deferred(combined)
                            runs = combined

    # Empty journal / zero paintable runs before cursor.
    if not runs:
        empty_ordinals: dict[str, int] | None = None
        empty_missing: list[str] | None = None
        if journal_order:
            empty_ordinals = {}
            empty_missing = []
            if order_ids:
                _resolve_extra_ordinals(
                    root,
                    sid,
                    resident_index,
                    appended_entries,
                    list(order_ids),
                    empty_ordinals,
                    empty_missing,
                )
        return CondensedPageResult(
            entries=[],
            collapsed_segments=[],
            has_more=False,
            cursor_missing=bool(
                (before_id is not None and cursor_seq is None)
                or (around_id is not None and target_seq is None)
            ),
            has_newer=False if around_id is not None else None,
            next_before_id=None,
            condensed_state="indexed",
            journal_generation=selection.journal_generation if journal_order else None,
            journal_order_state="ready" if journal_order else None,
            journal_ordinals=empty_ordinals,
            journal_missing_ids=empty_missing,
            needs_index_refresh=needs_refresh,
            source_signature=live_source,
            source_is_plain=True,
        )

    # If the live session is actively streaming/waiting and this page reaches EOF,
    # force the newest run raw (unsettled) even if the companion marked it settled.
    tail_reaches_eof = not has_newer and before_id is None
    force_tail_raw = live and tail_reaches_eof and runs[-1].settled

    # Classify each run upfront so ``cursor_seq`` upper bounds apply uniformly to
    # both settled and unsettled runs (``before_id`` is strictly exclusive).
    def _run_mode(idx: int, run: CondensedRunSummary, n_runs: int) -> tuple[bool, bool, int]:
        is_mid_cut = cursor_seq is not None and run.first_seq < cursor_seq <= run.last_seq
        is_raw_run = (not run.settled) or (force_tail_raw and idx == n_runs - 1)
        hi_seq = (cursor_seq - 1) if (is_mid_cut and cursor_seq is not None) else run.last_seq
        return (is_raw_run, is_mid_cut, hi_seq)

    run_modes: list[tuple[bool, bool, int]] = [
        _run_mode(idx, run, len(runs)) for idx, run in enumerate(runs)
    ]

    binding_view = session_id if diff_bindings and session_id else None
    strip_memo = StripMemo(supplements=supplements, diff_bindings=binding_view)

    batched_capped_older = False
    batched_capped_newer = False
    lo_seq_cut: int | None = None
    hi_seq_cut: int | None = None
    preloaded_raw: dict[int, tuple[list[dict[str, Any]], list[TranscriptEntry], list[int]]] = {}
    preloaded_pre_expand: dict[
        tuple[int, str], tuple[list[dict[str, Any]], list[TranscriptEntry], list[int]]
    ] = {}
    start_run_idx = 0
    end_run_idx = len(runs) - 1
    # Number of older deferred runs dropped when a strict suffix splice
    # discards runs before ``runs[0]``. Added to ``idx + deferred_runs`` so
    # ``older_rows_exist`` and budget-saturation checks keep the eager window's
    # logical run index even after ``deferred`` is cleared.
    logical_run_offset = 0

    # Publication-scoped memo view for hide-cross run re-projections: the
    # companion publication is immutable and content-addressed (signature +
    # journal generation + covered row span), so identical keys describe the
    # very same journal rows across opens.
    reproject_view_key: tuple[Any, ...] | None = (
        "condensed-run",
        str(root) if root is not None else None,
        sid,
        selection.source,
        selection.journal_generation,
        selection.covered_end,
        selection.covered_rows,
        selection.covered_last_id,
        selection.total_runs,
    )
    trimmed_tail: dict[int, CondensedRunSummary] = {}
    tail_trim_cost: dict[int, int] = {}
    hide_cross_precomputed: dict[int, CondensedRunSummary | None] = {}
    # Request-scoped cache of journal entries already pread during tail-cost
    # checks so Step 3 reuses the same ``TranscriptEntry`` instances (and their
    # ``StripMemo`` payload wire-size entries) instead of preading + decoding
    # the same rows twice.
    raw_entry_cache: dict[int, TranscriptEntry] = {}

    def _ranges_for_tail_cost(
        cost_runs: Sequence[CondensedRunSummary],
    ) -> dict[int, tuple[str, int, int]]:
        """Fetch node ranges for the seqs a tail-cost walk is about to read."""
        needed: set[int] = set()
        for cost_run in cost_runs:
            needed.update(cost_run.visible_seqs_by_turn)
            needed.update(cost_run.narration_seqs)
            for seg in (*cost_run.segments_by_turn, *(cost_run.segments_by_response or ())):
                needed.update(seg.media_seqs)
        missing = [
            s
            for s in needed
            if s < selection.covered_rows and s not in appended_entries and s not in node_ranges
        ]
        if missing:
            fetched = _fetch_seq_range_from_store(
                root,
                sid,
                resident_index,
                journal,
                min(missing),
                max(missing),
                covered_end=selection.covered_end,
                live_inode=live_inode,
                existing_ranges=node_ranges,
            )
            node_ranges.update(fetched)
        return {s: node_ranges[s] for s in needed if s in node_ranges and s not in appended_entries}

    def _tail_trim_eligible(run_idx: int) -> bool:
        """Whether the last selected run may be trimmed to its newest page items.

        Same shape :func:`_settled_run_tail_cost` assumes (plain tail slot: no
        cursor, anchor or pre-expanded segment), so its lower-bound cut is byte
        identical to ``_bound_condensed_page`` trimming the whole run.
        """
        return (
            around_id is None
            and cursor_seq is None
            and target_seq is None
            and not pre_expand_ids
            and run_idx == len(runs) - 1
            and run_idx == end_run_idx
            and run_idx >= start_run_idx
        )

    def _trim_tail_run(run_obj: CondensedRunSummary, run_idx: int) -> CondensedRunSummary | None:
        if not _tail_trim_eligible(run_idx):
            return None
        cost, trimmed = _settled_run_tail_cost(
            run_obj,
            fetch_ranges=_ranges_for_tail_cost,
            journal=journal,
            root=root,
            sid=sid,
            resident_index=resident_index,
            covered_end=selection.covered_end,
            covered_rows=selection.covered_rows,
            live_inode=live_inode,
            live_size=live_size,
            appended_entries=appended_entries,
            node_ranges=node_ranges,
            display_mode=display_mode,
            session_id=session_id,
            supplements=supplements,
            diff_bindings=diff_bindings,
            journal_order=journal_order,
            strip_memo=strip_memo,
            budget=max_wire_bytes,
            raw_entry_cache=raw_entry_cache,
            cancel=cancel,
        )
        tail_trim_cost[run_idx] = cost
        return trimmed

    # Step 1: Load raw/unsettled runs in bounded batches so giant unsettled runs
    # never pread/strip rows beyond ``max_wire_bytes``, and skip older/newer runs
    # that cannot fit alongside them.
    if around_id is None:
        raw_acc_bytes = 0
        idx = len(runs) - 1
        while idx >= 0:
            if cancel is not None and cancel.is_set():
                raise open_io.FlightCancelled()
            is_raw_run, _is_mid_cut, hi_seq = run_modes[idx]
            if not is_raw_run:
                break
            run = runs[idx]
            w_e, r_e, e_sq, b_bytes, om_older, _ = _load_and_strip_span_bounded(
                journal,
                span_lo=run.first_seq,
                span_hi=hi_seq,
                direction="backward",
                anchor_seq=None,
                budget_bytes=max(1, max_wire_bytes - raw_acc_bytes),
                root=root,
                sid=sid,
                resident_index=resident_index,
                covered_end=selection.covered_end,
                covered_rows=selection.covered_rows,
                live_inode=live_inode,
                live_size=live_size,
                appended_entries=appended_entries,
                node_ranges=node_ranges,
                hide_cross_session=hide_cross_session,
                session_id=session_id,
                supplements=supplements,
                diff_bindings=diff_bindings,
                journal_order=journal_order,
                strip_memo=strip_memo,
                # Only the tail raw-run loader tolerates witnessed replay holes;
                # settled runs, around_id, pre-expanded segments keep failing closed.
                allow_adjacent_replay_holes=True,
                raw_ranges=active_raw_ranges if idx == raw_ranges_run_idx else None,
                cancel=cancel,
            )
            preloaded_raw[idx] = (w_e, r_e, e_sq)
            raw_acc_bytes += b_bytes
            # ``idx + deferred_runs + logical_run_offset`` is the LOGICAL index
            # (the eager path's): with deferred or skipped older runs the newest
            # sits at physical 0 but older runs DO exist, so an exact budget hit
            # must saturate here exactly as eager does.
            if om_older or (
                raw_acc_bytes >= max_wire_bytes and idx + deferred_runs + logical_run_offset > 0
            ):
                # Saturated: older runs are never read. Physical indices stay valid
                # from here on: everything below only touches ``start_run_idx..``
                # (this raw run), and ``next_before_id`` comes from the surviving
                # items because ``batched_capped_older`` is set.
                batched_capped_older = True
                start_run_idx = idx
                if e_sq:
                    lo_seq_cut = e_sq[0]
                break
            if deferred is not None and idx == 0:
                # Not saturated after exhausting all raw runs in ``runs``: the
                # eager path would now look at the older runs, so load/decode
                # them (same publication, witnessed) and splice them in front.
                # The newest run's Step-1 load is REUSED by shifting its
                # physical index to the logical one; it is never loaded twice.
                #
                # A bounded tail read (under the full 4 MiB history ceiling, no
                # cursor or anchor) walks the deferred runs newest-first one
                # position at a time and stops as soon as the kept suffix's wire
                # cost fills the remaining budget: older runs never have their
                # SQL BLOBs read or decoded. Full-ceiling reads keep the single
                # batch ``materialize_deferred_runs`` path.
                tail_suffix: tuple[list[CondensedRunSummary], bool] | None = None
                tail_suffix_costs: list[int] = []
                tail_suffix_reprojected: list[bool] = []
                tail_suffix_trimmed: list[bool] = []
                if (
                    max_wire_bytes < CONDENSED_HISTORY_MAX_WIRE_BYTES
                    and around_id is None
                    and cursor_seq is None
                    and not pre_expand_ids
                    and deferred.cursor_seq is None
                    and deferred.target_seq is None
                ):
                    tail_suffix = _materialize_deferred_tail_suffix(
                        deferred,
                        remaining_bytes=max(1, max_wire_bytes - raw_acc_bytes),
                        journal=journal,
                        root=root,
                        sid=sid,
                        resident_index=resident_index,
                        covered_end=selection.covered_end,
                        covered_rows=selection.covered_rows,
                        live_inode=live_inode,
                        live_size=live_size,
                        appended_entries=appended_entries,
                        node_ranges=node_ranges,
                        display_mode=display_mode,
                        session_id=session_id,
                        supplements=supplements,
                        diff_bindings=diff_bindings,
                        journal_order=journal_order,
                        strip_memo=strip_memo,
                        hide_cross_session=hide_cross_session,
                        has_more=has_more,
                        reproject_view_key=reproject_view_key,
                        raw_entry_cache=raw_entry_cache,
                        costs_out=tail_suffix_costs,
                        reprojected_out=tail_suffix_reprojected,
                        trimmed_out=tail_suffix_trimmed,
                        cancel=cancel,
                    )
                if tail_suffix is not None:
                    older_runs, skipped_older = tail_suffix
                    if skipped_older:
                        batched_capped_older = True
                        selection_window_valid = False
                    elif hide_cross_session:
                        # The spliced runs may be hide-cross re-projections (not
                        # the companion's raw summaries); never reuse them as an
                        # append-incremental base for a later page.
                        selection_window_valid = False
                else:
                    older_runs, older_ranges = _materialize_deferred(deferred, cancel=cancel)
                    if len(older_runs) != deferred_runs:
                        raise _DeferredSelectFailed("deferred run count mismatch")
                    for k, v in older_ranges.items():
                        node_ranges.setdefault(k, v)
                n_older = len(older_runs)
                if tail_suffix is not None and n_older < deferred_runs:
                    logical_run_offset += deferred_runs - n_older
                runs = older_runs + runs
                preloaded_raw = {k + n_older: v for k, v in preloaded_raw.items()}
                trimmed_tail = {k + n_older: v for k, v in trimmed_tail.items()}
                tail_trim_cost = {k + n_older: v for k, v in tail_trim_cost.items()}
                hide_cross_precomputed = {k + n_older: v for k, v in hide_cross_precomputed.items()}
                if tail_suffix is not None:
                    if len(tail_suffix_costs) == n_older:
                        for i_cost, c_val in enumerate(tail_suffix_costs):
                            tail_trim_cost[i_cost] = c_val
                    if len(tail_suffix_reprojected) == n_older:
                        for i_rep, is_rep in enumerate(tail_suffix_reprojected):
                            if is_rep:
                                hide_cross_precomputed[i_rep] = older_runs[i_rep]
                    if len(tail_suffix_trimmed) == n_older:
                        for i_trim, is_trim in enumerate(tail_suffix_trimmed):
                            if is_trim:
                                trimmed_tail[i_trim] = older_runs[i_trim]
                run_modes = [
                    _run_mode(i, run_o, len(runs)) for i, run_o in enumerate(older_runs)
                ] + run_modes
                idx += n_older
                if raw_ranges_run_idx is not None:
                    raw_ranges_run_idx += n_older
                end_run_idx = len(runs) - 1
                deferred = None
                deferred_runs = 0
            idx -= 1
    else:
        for idx, run in enumerate(runs):
            if cancel is not None and cancel.is_set():
                raise open_io.FlightCancelled()
            is_raw_run, _is_mid_cut, hi_seq = run_modes[idx]
            if not is_raw_run:
                continue
            if target_seq is not None and run.first_seq <= target_seq <= hi_seq:
                direction: Literal["backward", "forward", "outward"] = "outward"
                anchor: int | None = target_seq
            elif target_seq is not None and target_seq < run.first_seq:
                direction = "forward"
                anchor = None
            else:
                direction = "backward"
                anchor = None
            w_e, r_e, e_sq, _b_bytes, om_older, om_newer = _load_and_strip_span_bounded(
                journal,
                span_lo=run.first_seq,
                span_hi=hi_seq,
                direction=direction,
                anchor_seq=anchor,
                budget_bytes=max_wire_bytes,
                root=root,
                sid=sid,
                resident_index=resident_index,
                covered_end=selection.covered_end,
                covered_rows=selection.covered_rows,
                live_inode=live_inode,
                live_size=live_size,
                appended_entries=appended_entries,
                node_ranges=node_ranges,
                hide_cross_session=hide_cross_session,
                session_id=session_id,
                supplements=supplements,
                diff_bindings=diff_bindings,
                journal_order=journal_order,
                strip_memo=strip_memo,
                cancel=cancel,
            )
            preloaded_raw[idx] = (w_e, r_e, e_sq)
            if om_older:
                batched_capped_older = True
                if e_sq:
                    lo_seq_cut = e_sq[0] if lo_seq_cut is None else max(lo_seq_cut, e_sq[0])
                start_run_idx = max(start_run_idx, idx)
            if om_newer:
                batched_capped_newer = True
                if e_sq:
                    hi_seq_cut = e_sq[-1] if hi_seq_cut is None else min(hi_seq_cut, e_sq[-1])
                end_run_idx = min(end_run_idx, idx)

    # Deferred settlement check for settled newest runs (and multi-run
    # append-prefix tails whose raw newest run stopped before saturating).
    # Cost/trim ``runs`` newest-first BEFORE touching ``deferred``: if ``runs``
    # alone fills ``max_wire_bytes``, ``deferred`` stays unread (zero older SQL
    # BLOB reads, zero decodes). Otherwise materialize only the needed older
    # suffix (or full deferred runs) and splice in front of ``runs`` before
    # Step 2 so non-tail raw runs, hide-cross checks, and Step 3 run uniformly.
    if deferred is not None and not batched_capped_older:
        can_bound_runs = (
            around_id is None
            and cursor_seq is None
            and target_seq is None
            and not pre_expand_ids
            and lo_seq_cut is None
            and hi_seq_cut is None
        )
        acc_bytes = 0
        saturated_on_runs = False
        blocked_by_hide_cross = False
        if can_bound_runs:
            for idx_r in range(end_run_idx, start_run_idx - 1, -1):
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                is_raw_r, _mid_r, _hi_r = run_modes[idx_r]
                if is_raw_r:
                    preloaded = preloaded_raw.get(idx_r)
                    if preloaded is not None:
                        acc_bytes += sum(
                            _entry_wire_size(row, strip_memo) + 1 for row in preloaded[0]
                        )
                    continue
                run_r = runs[idx_r]
                eval_run: CondensedRunSummary | None = run_r
                if hide_cross_session and _run_needs_hide_cross_reprojection(run_r, display_mode):
                    cache_key = _reproject_run_cache_key(
                        reproject_view_key,
                        first_seq=run_r.first_seq,
                        last_seq=run_r.last_seq,
                        settled=True,
                        is_tail_run=(idx_r == len(runs) - 1 and tail_reaches_eof),
                        older_rows_exist=has_more
                        or (idx_r + deferred_runs + logical_run_offset) > 0,
                        supplements=supplements,
                        diff_bindings=diff_bindings,
                    )
                    cache_hit, cached_reproj = _cached_hide_cross_reprojection(cache_key)
                    if not cache_hit:
                        blocked_by_hide_cross = True
                        break
                    hide_cross_precomputed[idx_r] = cached_reproj
                    eval_run = cached_reproj
                if eval_run is None:
                    continue
                cost_r, trimmed_r = _settled_run_tail_cost(
                    eval_run,
                    fetch_ranges=_ranges_for_tail_cost,
                    journal=journal,
                    root=root,
                    sid=sid,
                    resident_index=resident_index,
                    covered_end=selection.covered_end,
                    covered_rows=selection.covered_rows,
                    live_inode=live_inode,
                    live_size=live_size,
                    appended_entries=appended_entries,
                    node_ranges=node_ranges,
                    display_mode=display_mode,
                    session_id=session_id,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                    journal_order=journal_order,
                    strip_memo=strip_memo,
                    budget=max(1, max_wire_bytes - acc_bytes),
                    raw_entry_cache=raw_entry_cache,
                    cancel=cancel,
                )
                tail_trim_cost[idx_r] = cost_r
                dropped_item_in_run = False
                if trimmed_r is not None:
                    orig_segs = (
                        eval_run.segments_by_response
                        if (
                            display_mode == "by-response"
                            and eval_run.segments_by_response is not None
                        )
                        else eval_run.segments_by_turn
                    )
                    trim_segs = (
                        trimmed_r.segments_by_response
                        if (
                            display_mode == "by-response"
                            and trimmed_r.segments_by_response is not None
                        )
                        else trimmed_r.segments_by_turn
                    )
                    dropped_item_in_run = (
                        len(trimmed_r.visible_seqs_by_turn) < len(eval_run.visible_seqs_by_turn)
                        or len(trimmed_r.narration_seqs) < len(eval_run.narration_seqs)
                        or len(trim_segs) < len(orig_segs)
                    )
                    if dropped_item_in_run:
                        trimmed_tail[idx_r] = trimmed_r
                        selection_window_valid = False
                acc_bytes += cost_r
                if acc_bytes >= max_wire_bytes and (not hide_cross_session or dropped_item_in_run):
                    if idx_r + deferred_runs + logical_run_offset > start_run_idx:
                        batched_capped_older = True
                        start_run_idx = idx_r
                    saturated_on_runs = True
                    break

        if not saturated_on_runs:
            tail_suffix_s: tuple[list[CondensedRunSummary], bool] | None = None
            tail_suffix_s_costs: list[int] = []
            tail_suffix_s_reprojected: list[bool] = []
            tail_suffix_s_trimmed: list[bool] = []
            if (
                can_bound_runs
                and not blocked_by_hide_cross
                and max_wire_bytes < CONDENSED_HISTORY_MAX_WIRE_BYTES
                and deferred.cursor_seq is None
                and deferred.target_seq is None
            ):
                tail_suffix_s = _materialize_deferred_tail_suffix(
                    deferred,
                    remaining_bytes=max(1, max_wire_bytes - acc_bytes),
                    journal=journal,
                    root=root,
                    sid=sid,
                    resident_index=resident_index,
                    covered_end=selection.covered_end,
                    covered_rows=selection.covered_rows,
                    live_inode=live_inode,
                    live_size=live_size,
                    appended_entries=appended_entries,
                    node_ranges=node_ranges,
                    display_mode=display_mode,
                    session_id=session_id,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                    journal_order=journal_order,
                    strip_memo=strip_memo,
                    hide_cross_session=hide_cross_session,
                    has_more=has_more,
                    reproject_view_key=reproject_view_key,
                    raw_entry_cache=raw_entry_cache,
                    costs_out=tail_suffix_s_costs,
                    reprojected_out=tail_suffix_s_reprojected,
                    trimmed_out=tail_suffix_s_trimmed,
                    cancel=cancel,
                )
            if tail_suffix_s is not None:
                older_runs_s, skipped_older_s = tail_suffix_s
                if skipped_older_s:
                    batched_capped_older = True
                    selection_window_valid = False
                elif hide_cross_session:
                    selection_window_valid = False
            else:
                older_runs_s, older_ranges_s = _materialize_deferred(deferred, cancel=cancel)
                if len(older_runs_s) != deferred_runs:
                    raise _DeferredSelectFailed("deferred run count mismatch")
                for k, v in older_ranges_s.items():
                    node_ranges.setdefault(k, v)
            n_older_s = len(older_runs_s)
            if tail_suffix_s is not None and n_older_s < deferred_runs:
                logical_run_offset += deferred_runs - n_older_s
            runs = older_runs_s + runs
            preloaded_raw = {k + n_older_s: v for k, v in preloaded_raw.items()}
            trimmed_tail = {k + n_older_s: v for k, v in trimmed_tail.items()}
            tail_trim_cost = {k + n_older_s: v for k, v in tail_trim_cost.items()}
            hide_cross_precomputed = {k + n_older_s: v for k, v in hide_cross_precomputed.items()}
            if tail_suffix_s is not None:
                if len(tail_suffix_s_costs) == n_older_s:
                    for i_cost, c_val in enumerate(tail_suffix_s_costs):
                        tail_trim_cost[i_cost] = c_val
                if len(tail_suffix_s_reprojected) == n_older_s:
                    for i_rep, is_rep in enumerate(tail_suffix_s_reprojected):
                        if is_rep:
                            hide_cross_precomputed[i_rep] = older_runs_s[i_rep]
                if len(tail_suffix_s_trimmed) == n_older_s:
                    for i_trim, is_trim in enumerate(tail_suffix_s_trimmed):
                        if is_trim:
                            trimmed_tail[i_trim] = older_runs_s[i_trim]
            run_modes = [
                _run_mode(i, run_o, len(runs)) for i, run_o in enumerate(older_runs_s)
            ] + run_modes
            if raw_ranges_run_idx is not None:
                raw_ranges_run_idx += n_older_s
            end_run_idx = len(runs) - 1
            deferred = None
            deferred_runs = 0

    # Handle any non-tail raw run not reached by the tail loop above.
    for idx in range(start_run_idx, end_run_idx + 1):
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        is_raw_run, _is_mid_cut, hi_seq = run_modes[idx]
        if is_raw_run and idx not in preloaded_raw:
            run = runs[idx]
            w_e, r_e, e_sq, _b_bytes, om_older, om_newer = _load_and_strip_span_bounded(
                journal,
                span_lo=run.first_seq,
                span_hi=hi_seq,
                direction="backward",
                anchor_seq=None,
                budget_bytes=max_wire_bytes,
                root=root,
                sid=sid,
                resident_index=resident_index,
                covered_end=selection.covered_end,
                covered_rows=selection.covered_rows,
                live_inode=live_inode,
                live_size=live_size,
                appended_entries=appended_entries,
                node_ranges=node_ranges,
                hide_cross_session=hide_cross_session,
                session_id=session_id,
                supplements=supplements,
                diff_bindings=diff_bindings,
                journal_order=journal_order,
                strip_memo=strip_memo,
                raw_ranges=active_raw_ranges if idx == raw_ranges_run_idx else None,
                cancel=cancel,
            )
            preloaded_raw[idx] = (w_e, r_e, e_sq)
            if om_older:
                batched_capped_older = True
                if e_sq:
                    lo_seq_cut = e_sq[0] if lo_seq_cut is None else max(lo_seq_cut, e_sq[0])
                start_run_idx = max(start_run_idx, idx)
            if om_newer:
                batched_capped_newer = True
                if e_sq:
                    hi_seq_cut = e_sq[-1] if hi_seq_cut is None else min(hi_seq_cut, e_sq[-1])

    # Step 2: Check settled runs in ``[start_run_idx..end_run_idx]`` for mid-run
    # cuts, cross-session re-projection, and large pre-expanded segments.
    extra_full_run_seqs: set[int] = set()
    hide_cross_reproj_indices: set[int] = set()
    mid_cut_run_idx: int | None = None
    for idx in range(start_run_idx, end_run_idx + 1):
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        is_raw_run, is_mid_cut, _hi_seq = run_modes[idx]
        if is_raw_run:
            continue
        run = runs[idx]
        if is_mid_cut and cursor_seq is not None:
            mid_cut_run_idx = idx
            for s in range(run.first_seq, cursor_seq):
                extra_full_run_seqs.add(s)
        elif idx in hide_cross_precomputed:
            # Already resolved from ``_HIDE_CROSS_REPROJECT_CACHE`` (including
            # any strict deferred tail-suffix splice): never re-lookup or
            # overwrite a trimmed summary with its untrimmed cached run.
            hide_cross_reproj_indices.add(idx)
            continue
        elif hide_cross_session and _run_needs_hide_cross_reprojection(run, display_mode):
            hide_cross_reproj_indices.add(idx)
            cache_key = _reproject_run_cache_key(
                reproject_view_key,
                first_seq=run.first_seq,
                last_seq=run.last_seq,
                settled=True,
                is_tail_run=(idx == len(runs) - 1 and tail_reaches_eof),
                older_rows_exist=has_more or (idx + deferred_runs + logical_run_offset) > 0,
                supplements=supplements,
                diff_bindings=diff_bindings,
            )
            cache_hit, cached_reproj = _cached_hide_cross_reprojection(cache_key)
            if cache_hit:
                # The memoized re-projection is exactly the summary Step 3 would
                # compute from every row of this run, so the whole run need not
                # be pread; the seqs of its projected items are collected below.
                hide_cross_precomputed[idx] = cached_reproj
                continue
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
        elif around_id is not None and target_seq is not None:
            segs = (
                run.segments_by_response
                if (display_mode == "by-response" and run.segments_by_response is not None)
                else run.segments_by_turn
            )
            for seg in segs:
                if (
                    seg.first_seq is not None
                    and seg.last_seq is not None
                    and (seg.id in pre_expand_ids or seg.first_seq <= target_seq <= seg.last_seq)
                    and (seg.last_seq - seg.first_seq + 1) > _RAW_RUN_BATCH_ROWS
                ):
                    w_e, r_e, e_sq, _b_bytes, om_older, om_newer = _load_and_strip_span_bounded(
                        journal,
                        span_lo=seg.first_seq,
                        span_hi=seg.last_seq,
                        direction="outward",
                        anchor_seq=target_seq,
                        budget_bytes=max_wire_bytes,
                        root=root,
                        sid=sid,
                        resident_index=resident_index,
                        covered_end=selection.covered_end,
                        covered_rows=selection.covered_rows,
                        live_inode=live_inode,
                        live_size=live_size,
                        appended_entries=appended_entries,
                        node_ranges=node_ranges,
                        hide_cross_session=hide_cross_session,
                        session_id=session_id,
                        supplements=supplements,
                        diff_bindings=diff_bindings,
                        journal_order=journal_order,
                        strip_memo=strip_memo,
                        cancel=cancel,
                    )
                    preloaded_pre_expand[(idx, seg.id)] = (w_e, r_e, e_sq)
                    if om_older:
                        batched_capped_older = True
                        if e_sq:
                            lo_seq_cut = e_sq[0] if lo_seq_cut is None else max(lo_seq_cut, e_sq[0])
                        start_run_idx = max(start_run_idx, idx)
                    if om_newer:
                        batched_capped_newer = True
                        if e_sq:
                            hi_seq_cut = (
                                e_sq[-1] if hi_seq_cut is None else min(hi_seq_cut, e_sq[-1])
                            )
                        end_run_idx = min(end_run_idx, idx)

    # Bounded settled-tail trim: when the last selected run is settled and the
    # page cannot hold it whole, cut it to its newest page items BEFORE preading,
    # stripping and segment-wiring its older rows. The lower-bound cut from
    # ``_settled_run_tail_cost`` is exactly the cut ``_bound_condensed_page``
    # makes over the full run, so the page stays byte-identical while the work
    # drops from O(run) to O(tail window).
    tail_idx = len(runs) - 1
    if _tail_trim_eligible(tail_idx) and tail_idx not in tail_trim_cost:
        _tail_is_raw, _tail_mid, _tail_hi = run_modes[tail_idx]
        if not _tail_is_raw:
            tail_base: CondensedRunSummary | None
            if tail_idx in hide_cross_reproj_indices:
                tail_base = (
                    hide_cross_precomputed.get(tail_idx)
                    if tail_idx in hide_cross_precomputed
                    else None
                )
            else:
                tail_base = runs[tail_idx]
            if tail_base is not None:
                trimmed = _trim_tail_run(tail_base, tail_idx)
                if trimmed is not None:
                    trimmed_tail[tail_idx] = trimmed
                    selection_window_valid = False

    # Collect discrete seqs needed for settled runs in one coalesced pread pass.
    #
    # BOUNDED OLDER-RUN WALK: every selected settled run used to be pread,
    # JSON-decoded and stripped before ``_bound_condensed_page`` kept only the
    # newest items that fit ``max_wire_bytes``. Walking the selected runs
    # NEWEST-FIRST and accumulating each run's lower-bound item cost
    # (``_settled_run_tail_cost``, same short-circuit
    # ``_materialize_deferred_tail_suffix`` and ``_load_and_strip_span_bounded``
    # use) stops as soon as the newest items alone reach ``max_wire_bytes``:
    # the bound admits items newest-first and every item adds strictly positive
    # bytes, so every OLDER run is guaranteed to be dropped by the bound and
    # its seqs never need loading. The run that crosses the budget is trimmed to
    # its newest items on that walk (exactly the cut the bound would make),
    # keeping the page byte-identical.
    seqs_to_load: set[int] = set(extra_full_run_seqs)

    def _add_settled_run_seqs(run_obj: CondensedRunSummary, run_idx: int) -> None:
        seqs_to_load.update(run_obj.visible_seqs_by_turn)
        if display_mode == "by-response":
            seqs_to_load.update(run_obj.narration_seqs)
        segs = (
            run_obj.segments_by_response
            if (display_mode == "by-response" and run_obj.segments_by_response is not None)
            else run_obj.segments_by_turn
        )
        for seg in segs:
            seqs_to_load.update(seg.media_seqs)
            if (
                (run_idx, seg.id) not in preloaded_pre_expand
                and seg.first_seq is not None
                and seg.last_seq is not None
                and (
                    seg.id in pre_expand_ids
                    or (target_seq is not None and seg.first_seq <= target_seq <= seg.last_seq)
                )
            ):
                for s in range(seg.first_seq, seg.last_seq + 1):
                    seqs_to_load.add(s)

    bound_active = (
        around_id is None
        and cursor_seq is None
        and target_seq is None
        and not pre_expand_ids
        and not extra_full_run_seqs
        and lo_seq_cut is None
        and hi_seq_cut is None
    )
    bound_acc = 0
    for idx in range(end_run_idx, start_run_idx - 1, -1):
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        is_raw_run, _is_mid_cut, _hi_seq = run_modes[idx]
        if is_raw_run:
            preloaded = preloaded_raw.get(idx)
            if bound_active and preloaded is not None:
                # Preloaded raw entries are merged into the page: their exact
                # wire cost counts toward the budget like any newer item.
                bound_acc += sum(_entry_wire_size(row, strip_memo) + 1 for row in preloaded[0])
            continue
        if idx in trimmed_tail:
            run_obj: CondensedRunSummary | None = trimmed_tail[idx]
        elif idx in hide_cross_precomputed:
            run_obj = hide_cross_precomputed[idx]
        else:
            run_obj = runs[idx]
        if run_obj is None:
            continue
        if bound_active:
            if idx in hide_cross_reproj_indices and idx not in hide_cross_precomputed:
                # The run's kept items are only known after its hide-cross
                # re-projection: load it and every older run eagerly.
                bound_active = False
            else:
                cost = tail_trim_cost.get(idx)
                if cost is None:
                    cost, trimmed = _settled_run_tail_cost(
                        run_obj,
                        fetch_ranges=_ranges_for_tail_cost,
                        journal=journal,
                        root=root,
                        sid=sid,
                        resident_index=resident_index,
                        covered_end=selection.covered_end,
                        covered_rows=selection.covered_rows,
                        live_inode=live_inode,
                        live_size=live_size,
                        appended_entries=appended_entries,
                        node_ranges=node_ranges,
                        display_mode=display_mode,
                        session_id=session_id,
                        supplements=supplements,
                        diff_bindings=diff_bindings,
                        journal_order=journal_order,
                        strip_memo=strip_memo,
                        budget=max(1, max_wire_bytes - bound_acc),
                        raw_entry_cache=raw_entry_cache,
                        cancel=cancel,
                    )
                    if trimmed is not None:
                        trimmed_tail[idx] = trimmed
                        run_obj = trimmed
                        selection_window_valid = False
                _add_settled_run_seqs(run_obj, idx)
                bound_acc += cost
                if bound_acc >= max_wire_bytes:
                    if idx + deferred_runs + logical_run_offset > start_run_idx:
                        # Older runs cannot reach the page: never load their
                        # seqs and never project them in Step 3.
                        batched_capped_older = True
                        start_run_idx = idx
                    break
                continue
        _add_settled_run_seqs(run_obj, idx)

    if lo_seq_cut is not None:
        seqs_to_load = {s for s in seqs_to_load if s >= lo_seq_cut}
    if hi_seq_cut is not None:
        seqs_to_load = {s for s in seqs_to_load if s <= hi_seq_cut}

    # Ensure byte ranges exist for every seq we plan to pread.
    missing_from_ranges = [
        s
        for s in seqs_to_load
        if s < selection.covered_rows and s not in appended_entries and s not in node_ranges
    ]
    if missing_from_ranges:
        lo_m, hi_m = min(missing_from_ranges), max(missing_from_ranges)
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
    raw_by_seq: dict[int, TranscriptEntry] = dict(appended_entries)
    for s in seqs_to_load:
        if s in raw_by_seq:
            continue
        cached_entry = raw_entry_cache.get(s)
        if cached_entry is not None:
            raw_by_seq[s] = cached_entry
            continue
        if s >= selection.covered_rows:
            continue
        rng = node_ranges.get(s)
        if rng is None:
            raise _CompanionMismatch(f"missing byte range for seq {s}")
        ranges_to_pread[s] = rng

    if ranges_to_pread:
        raw_by_seq.update(
            _pread_entries_by_seq(
                journal,
                ranges_to_pread,
                expected_inode=live_inode,
                file_size=live_size,
                cancel=cancel,
            )
        )

    # Step 3: Project settled runs into visible entries + collapsed segments.
    settled_raw_pairs: list[tuple[int | None, TranscriptEntry]] = []
    collapsed_with_seqs: list[tuple[int, int, dict[str, Any]]] = []
    seen_settled_seqs: set[int] = set()

    for idx in range(start_run_idx, end_run_idx + 1):
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        is_raw_run, _is_mid_cut, _hi_seq = run_modes[idx]
        if is_raw_run:
            continue
        run = runs[idx]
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
                    older_rows_exist=has_more or (idx + deferred_runs + logical_run_offset) > 0,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                    cache_view=reproject_view_key,
                    seq_span=(run.first_seq, cursor_seq - 1),
                    cancel=cancel,
                )
                reprojected_hide_cross = True
            else:
                reproj = project_run(
                    _raw_run_rows_from_entries(
                        cut_entries, supplements=supplements, diff_bindings=diff_bindings
                    ),
                    settled=True,
                    is_tail_run=False,
                    older_rows_exist=has_more or (idx + deferred_runs + logical_run_offset) > 0,
                )
            if reproj is None:
                continue
            active_run = reproj
        elif idx in hide_cross_reproj_indices:
            if idx in hide_cross_precomputed:
                reproj = hide_cross_precomputed[idx]
            else:
                full_entries = [
                    (s, raw_by_seq[s])
                    for s in range(run.first_seq, run.last_seq + 1)
                    if s in raw_by_seq
                ]
                reproj = _reproject_run_hide_cross(
                    full_entries,
                    settled=True,
                    is_tail_run=(idx == len(runs) - 1 and tail_reaches_eof),
                    older_rows_exist=has_more or (idx + deferred_runs + logical_run_offset) > 0,
                    supplements=supplements,
                    diff_bindings=diff_bindings,
                    cache_view=reproject_view_key,
                    seq_span=(run.first_seq, run.last_seq),
                    cancel=cancel,
                )
                if reproj is not None and idx not in trimmed_tail:
                    trimmed = _trim_tail_run(reproj, idx)
                    if trimmed is not None:
                        trimmed_tail[idx] = trimmed
                        selection_window_valid = False
            if reproj is None:
                continue
            active_run = reproj
            reprojected_hide_cross = True

        if idx in trimmed_tail:
            active_run = trimmed_tail[idx]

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
            if (idx, seg.id) in preloaded_pre_expand:
                continue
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
                seg_first = seg.first_seq if seg.first_seq is not None else run.first_seq
                seg_last = seg.last_seq if seg.last_seq is not None else seg_first
                collapsed_with_seqs.append((seg_first, seg_last, wire_seg))

        for s in sorted(vis_seqs):
            entry = raw_by_seq.get(s)
            if entry is None or s in seen_settled_seqs:
                continue
            seen_settled_seqs.add(s)
            settled_raw_pairs.append((s, entry))

    settled_raw_pairs.sort(key=lambda pair: pair[0] if pair[0] is not None else -1)
    settled_entries, settled_raw, settled_seqs = _strip_and_clip_entries(
        settled_raw_pairs,
        session_id=session_id,
        journal_order=journal_order,
        clip_reason="open_frame_cap",
        memo=strip_memo,
        cancel=cancel,
    )

    # Merge batched raw runs, batched pre-expanded segments, and settled entries
    # in strict chronological order, enforcing ``lo_seq_cut`` / ``hi_seq_cut`` so
    # an omitted batch never leaves a transcript hole across runs.
    by_seq: dict[int, tuple[dict[str, Any], TranscriptEntry]] = {}
    for w_e, r_e, e_sq in [
        *preloaded_raw.values(),
        *preloaded_pre_expand.values(),
        (settled_entries, settled_raw, settled_seqs),
    ]:
        for row, raw, seq in zip(w_e, r_e, e_sq, strict=True):
            if lo_seq_cut is not None and seq < lo_seq_cut:
                continue
            if hi_seq_cut is not None and seq > hi_seq_cut:
                continue
            if seq not in by_seq:
                by_seq[seq] = (row, raw)

    ordered_seqs = sorted(by_seq)
    merged_entries = [by_seq[s][0] for s in ordered_seqs]
    merged_raw = [by_seq[s][1] for s in ordered_seqs]

    filtered_collapsed: list[tuple[int, int, dict[str, Any]]] = []
    for seg_first, seg_last, wire_seg in collapsed_with_seqs:
        if lo_seq_cut is not None and seg_first < lo_seq_cut:
            continue
        if hi_seq_cut is not None and seg_last > hi_seq_cut:
            continue
        filtered_collapsed.append((seg_first, seg_last, wire_seg))

    # Resolve explicitly requested ``order_ids`` upfront so their wire cost is
    # accounted for inside :func:`_bound_condensed_page` and dropped page items
    # never leak into ``journal_ordinals``.
    requested_ordinals: dict[str, int] | None = None
    missing_ids: list[str] | None = None
    if journal_order:
        requested_ordinals = {}
        missing_ids = []
        if order_ids:
            known_seqs: dict[str, int] = {}
            for row in merged_entries:
                if isinstance(row.get("journal_seq"), int):
                    known_seqs[str(row["id"])] = row["journal_seq"]
            for _sf, _sl, seg in filtered_collapsed:
                if isinstance(seg.get("first_seq"), int):
                    known_seqs[str(seg["span_start_id"])] = seg["first_seq"]
            needed_order: list[str] = []
            for oid in order_ids:
                if oid in known_seqs:
                    requested_ordinals[oid] = known_seqs[oid]
                else:
                    needed_order.append(oid)
            if needed_order:
                _resolve_extra_ordinals(
                    root,
                    sid,
                    resident_index,
                    appended_entries,
                    needed_order,
                    requested_ordinals,
                    missing_ids,
                )

    # Step 4: Enforce total SSE wire-byte page budget across entries, collapsed
    # segments, journal ordinals, and inline_ui.
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    bounded = _bound_condensed_page(
        memo=strip_memo,
        entries=merged_entries,
        raw_entries=merged_raw,
        entry_seqs=ordered_seqs,
        collapsed_with_seqs=filtered_collapsed,
        max_wire_bytes=max_wire_bytes,
        around_id=around_id,
        target_seq=target_seq,
        condensed_state="indexed",
        journal_order=journal_order,
        include_ordinals=journal_order,
        journal_generation=selection.journal_generation if journal_order else None,
        requested_ordinals=requested_ordinals,
        missing_ids=missing_ids,
        inline_ui=inline_ui,
        inline_ui_provider_login=inline_ui_provider_login,
        inline_ui_image_grid=inline_ui_image_grid,
        max_items=max_items,
    )

    capped_older_any = batched_capped_older or bounded.capped_older
    capped_newer_any = batched_capped_newer or bounded.capped_newer
    has_more = has_more or capped_older_any
    has_newer = has_newer or capped_newer_any

    # Honest ``next_before_id``: when older rows were trimmed by the wire budget
    # or batched loading, anchor strictly on the earliest SURVIVING item so the
    # next backward page resumes right before it without skipping dropped rows.
    if capped_older_any:
        next_before_id = bounded.earliest_item_id
    else:
        next_before_id = _compute_next_before_id(runs, bounded.entries, bounded.collapsed_segments)

    if append_base_out is not None:
        append_out: CondensedAppendBase | None = None
        if before_id is None and around_id is None and selection_window_valid and deferred is None:
            append_out = _append_base_for_page(
                journal,
                runs=runs,
                live_source=live_source,
            )
        append_base_out.append(append_out)
    return CondensedPageResult(
        entries=bounded.entries,
        collapsed_segments=bounded.collapsed_segments,
        has_more=has_more,
        cursor_missing=False,
        has_newer=has_newer if around_id is not None else None,
        next_before_id=next_before_id,
        condensed_state="indexed",
        journal_generation=selection.journal_generation if journal_order else None,
        journal_order_state="ready" if journal_order else None,
        journal_ordinals=bounded.journal_ordinals,
        journal_missing_ids=missing_ids,
        inline_ui=bounded.inline_ui,
        needs_index_refresh=needs_refresh,
        source_signature=live_source,
        source_is_plain=True,
        wire_bytes=bounded.wire_bytes,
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


def _bounded_raw_tail_snapshot(
    handle: Any,
    *,
    end_of_file: int,
    max_bytes: int,
    wire_budget: int,
    session_id: str | None,
    journal_order: bool,
    supplements: bool,
    diff_bindings: bool,
    inline_ui: bool,
    inline_ui_provider_login: bool,
    inline_ui_image_grid: bool,
    floor_offset: int = 0,
    require_structural: bool = False,
    deadline: float | None = None,
    live: bool = True,
    hide_cross_session: bool = False,
    max_items: int | None = None,
    cancel: threading.Event | None = None,
) -> CondensedPageResult | None:
    """First-paint page for a live raw (unsettled) tail, bounded by the WIRE budget.

    WHY THIS EXISTS. The generic streaming walk below collects whole RUNS (up to
    ``limit_turns`` / ``max_bytes`` / the wall-clock budget), then projects every
    collected run through ``durable_record_from_entry`` + ``project_run`` and
    strips every visible row -- and only afterwards bounds the page to the
    snapshot wire budget. For a live, unsettled tail (``live=True`` at EOF) the
    newest run is served RAW, and a dense active run's own rows already fill the
    compact 256 KiB first-paint budget: everything the walk parsed, projected
    and stripped beyond the kept suffix was thrown away. Measured on the
    operator's desktop a first-frame open of a 700K-char active session spent
    280-1380 ms in that worker, dominated by partitioning/projecting a scanned
    prefix the bounded page never serves.

    THE CONTRACT THIS PRESERVES IS BYTE IDENTITY WITH THE GENERIC PATH WHENEVER
    IT ANSWERS:

    - It runs only for a plain-journal tail read (``before_id``/``around_id``
      None), ``live=True`` (which forces the newest run raw in
      :func:`_partition_entries_into_runs` irrespective of settlement markers),
      and a snapshot-sized wire budget. Under ``hide_cross_session=True`` the
      collected rows are filtered through the same ``durable_record_from_entry``
      + ``is_cross_session_record`` predicate the generic raw-run projection
      uses, so the bounded page stays byte-identical to the streaming one.
    - It walks backward from EOF with the SAME chunked line iterator and row
      filters, parsing entries only until the newest run's rows saturate the
      page budget -- proven by calling the exact same ``_strip_and_clip_entries``
      + ``_bound_condensed_page`` pair the generic path uses and requiring
      ``capped_older`` (the cut lies strictly inside the collected suffix). A
      cheap visible-row estimate gates each attempt so a dense tail pays ONE
      strip pass, not one per estimate step.
    - A user-row run boundary ends the scan at that run's oldest row (the user
      row itself); if the slice saturates the budget the answer is exact. If
      the slice fits, it is answered only when the run is the journal's entire
      content from BOF (so no older run can contribute items) and every leading
      row is served; otherwise the generic walker owns the page unchanged.
      Settled/anchored/before_id reads keep the generic path.
    - After saturation it keeps collecting a small lookback of older rows
      (``_RAW_TAIL_LOOKBACK_ROWS``) so an ``attention_started`` marker just
      older than the kept suffix is still inside the strip pass (which arms
      ``invocation_start`` on its following row).
    - ``floor_offset`` bounds the scan to the appended suffix past a companion's
      coverage (the append-prefix bailout fast path), and ``require_structural``
      demands at least one certainly-structural row (``message`` assistant/tool
      or ``compaction``) in the scanned suffix so the caller can prove the
      append-prefix merge would have bailed out.
    - ``deadline`` is the SAME wall-clock budget the generic walk enforces (the
      caller computes it once before any per-row check). It is tested inside
      this loop at the generic walker's own points (every 32nd row, after any
      >64 KiB row, and at chunk boundaries); a wall stop before the page
      saturates returns ``None`` so the generic walker builds the canonical
      wall-truncated page with ``wall_budget_hit=True``, and a wall stop after
      saturation stamps ``wall_budget_hit`` on the returned page so the witness
      cache never latches a host-speed-dependent result.
    """
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    scan_limit = min(max_bytes, end_of_file - floor_offset) if floor_offset > 0 else max_bytes
    if scan_limit <= 0:
        return None
    rows_rev: list[TranscriptEntry] = []
    hidden_cross: dict[int, bool] = {}
    visible_est = 0
    saw_structural = False
    saw_attention_started = False
    # First definitive attempt once the visible rows seen could plausibly fill
    # the wire budget; if that attempt still fits, the next needs another
    # quarter-budget of visible rows.
    next_check = max(1, int(wire_budget * 1.1))
    lookback = -1
    saturated = False
    reached_bof = False
    boundary_older = False
    wall_budget_hit = False

    def _attempt(require_capped: bool = True) -> _BoundedCondensedPage | None:
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        if not rows_rev:
            return None
        if hide_cross_session:
            pairs: list[tuple[int, TranscriptEntry]] = []
            for i, entry in enumerate(reversed(rows_rev)):
                if cancel is not None and (i & 31) == 0 and cancel.is_set():
                    raise open_io.FlightCancelled()
                rev_idx = len(rows_rev) - 1 - i
                hidden = hidden_cross.get(rev_idx)
                if hidden is None:
                    rec = durable_record_from_entry(
                        _wire_entry_dict(entry),
                        supplements=supplements,
                        diff_bindings=diff_bindings,
                    )
                    hidden = rec is not None and is_cross_session_record(rec)
                    hidden_cross[rev_idx] = hidden
                if hidden:
                    continue
                pairs.append((i, entry))
        else:
            pairs = list(enumerate(reversed(rows_rev)))
        binding_view = session_id if diff_bindings and session_id else None
        memo = StripMemo(supplements=supplements, diff_bindings=binding_view)
        entries, surviving_raw, entry_seqs = _strip_and_clip_entries(
            pairs,
            session_id=session_id,
            memo=memo,
            journal_order=False,
            clip_reason="open_frame_cap",
            cancel=cancel,
        )
        if not entries:
            return None
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        bounded = _bound_condensed_page(
            memo=memo,
            entries=entries,
            raw_entries=surviving_raw,
            entry_seqs=entry_seqs,
            collapsed_with_seqs=(),
            max_wire_bytes=wire_budget,
            around_id=None,
            target_seq=None,
            condensed_state="streaming",
            journal_order=journal_order,
            include_ordinals=False,
            journal_generation=None,
            requested_ordinals=None,
            missing_ids=None,
            inline_ui=inline_ui,
            inline_ui_provider_login=inline_ui_provider_login,
            inline_ui_image_grid=inline_ui_image_grid,
            max_items=max_items,
        )
        if require_capped and not bounded.capped_older:
            return None
        return bounded

    def _result(bounded: _BoundedCondensedPage, *, has_more: bool) -> CondensedPageResult:
        return CondensedPageResult(
            entries=bounded.entries,
            collapsed_segments=[],
            has_more=has_more,
            cursor_missing=False,
            has_newer=None,
            next_before_id=bounded.earliest_item_id,
            condensed_state="streaming",
            journal_order_state="building" if journal_order else None,
            inline_ui=bounded.inline_ui,
            needs_index_refresh=True,
            wall_budget_hit=wall_budget_hit,
            wire_bytes=bounded.wire_bytes,
        )

    for chunk_start, lines in _iter_complete_lines_backward(
        handle,
        end_of_file,
        chunk_bytes=CONDENSED_STREAM_CHUNK_BYTES,
        max_bytes=scan_limit,
    ):
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        done = False
        for line_idx, raw in enumerate(lines):
            # Same per-row wall-budget and cooperative-cancel checks as the generic walk below.
            if line_idx > 0 and (line_idx & 31) == 0:
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                if deadline is not None and time.monotonic() >= deadline:
                    wall_budget_hit = True
                    done = True
                    break
            raw_len = len(raw)
            if not raw.strip() or _can_head_skip_cold_line(raw):
                if deadline is not None and raw_len > 65536:
                    if time.monotonic() >= deadline:
                        wall_budget_hit = True
                        done = True
                        break
                continue
            entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
            if entry is None:
                if deadline is not None and raw_len > 65536:
                    if time.monotonic() >= deadline:
                        wall_budget_hit = True
                        done = True
                        break
                continue
            if entry.type == "custom" and isinstance(entry.payload, Mapping):
                ctype = entry.payload.get("custom_type")
                if ctype == "completion_attention":
                    if not live:
                        # A completion marker in the newest run may settle it when
                        # ``live=False``; decline immediately so the generic walker
                        # projects collapsed segments with exact settled parity.
                        return None
                elif ctype == "attention_started":
                    saw_attention_started = True
            if entry.type == "compaction" or (
                entry.type == "message"
                and isinstance(entry.payload, Mapping)
                and entry.payload.get("role") in ("assistant", "tool")
            ):
                # Guaranteed ``kind != "other"`` in transcript_index._classify,
                # so the suffix really is structural for the append-prefix merge.
                saw_structural = True
            starts_run = _is_run_boundary_entry(entry)[0]
            rows_rev.append(entry)
            if is_visible_transcript_row(_wire_entry_dict(entry)):
                visible_est += len(raw) + 32
            if starts_run:
                boundary_older = chunk_start > floor_offset or any(
                    ln.strip() for ln in lines[line_idx + 1 :]
                )
                if not boundary_older and chunk_start == 0 and floor_offset == 0:
                    reached_bof = True
                done = True
                break
            if deadline is not None and raw_len > 65536:
                if time.monotonic() >= deadline:
                    wall_budget_hit = True
                    done = True
                    break
            if not saturated and visible_est >= next_check:
                if _attempt() is not None:
                    saturated = True
                    lookback = _RAW_TAIL_LOOKBACK_ROWS
                else:
                    next_check = max(next_check + max(4096, wire_budget // 4), visible_est + 1024)
            if saturated and lookback > 0:
                lookback -= 1
                if lookback == 0:
                    done = True
                    break
        if done:
            break
        if chunk_start <= floor_offset:
            reached_bof = chunk_start == 0 and floor_offset == 0
            break
        if end_of_file - chunk_start >= scan_limit:
            break
        if deadline is not None and time.monotonic() >= deadline:
            wall_budget_hit = True
            break
    if wall_budget_hit and not saturated:
        # Let the generic walker shape the canonical wall-truncated page (it
        # sets ``wall_budget_hit`` and ``has_more`` the same way it always has).
        return None
    if not live and not saw_attention_started:
        # When ``live=False``, an ``attention_started`` with zero newer
        # ``completion_attention`` markers proves ``last_start_seq >= 0`` and
        # ``last_marker_seq < last_start_seq`` in ``_partition_entries_into_runs``
        # (guaranteed ``tail_settled=False`` regardless of older unscanned rows).
        # Without that witness, decline to the generic walker for exact parity.
        return None
    if require_structural and not saw_structural:
        return None
    if saturated:
        # Strip+bound the COMPLETE collected slice (saturation rows plus any
        # lookback context): the kept suffix and its invocation_start context
        # come from the same single strip pass the generic path would run over
        # its whole window after bounding, so the result is byte-identical.
        bounded = _attempt()
        if bounded is None:
            return None
        return _result(bounded, has_more=True)
    fit = _attempt(require_capped=False)
    if fit is None:
        return None
    if fit.capped_older:
        return _result(fit, has_more=True)
    # The whole scanned slice fits. It is the exact generic page only when the
    # scan covered the journal from BOF (so no older run exists), every leading
    # row was served (so ``next_before_id`` names the same first raw row), and
    # this was not a bounded suffix scan.
    if (
        reached_bof
        and floor_offset == 0
        and fit.entries
        and fit.entries[0].get("id") == rows_rev[-1].id
    ):
        return _result(fit, has_more=False)
    return None


def _project_streaming_runs(
    runs: Sequence[CondensedRunSummary],
    raw_by_seq: Mapping[int, TranscriptEntry],
    *,
    display_mode: str,
    hide_cross_session: bool,
    tail_at_eof: bool,
    has_more: bool,
    supplements: bool,
    diff_bindings: bool,
    local_target_seq: int | None,
    cancel: threading.Event | None = None,
) -> tuple[list[tuple[int | None, TranscriptEntry]], list[tuple[int, int, dict[str, Any]]]]:
    """Project streaming ``runs`` into chronological visible entries and collapsed segments."""
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    visible_raw_pairs: list[tuple[int | None, TranscriptEntry]] = []
    collapsed_with_seqs: list[tuple[int, int, dict[str, Any]]] = []
    seen_seqs: set[int] = set()

    for r_idx, run in enumerate(runs):
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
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
                cancel=cancel,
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
                visible_raw_pairs.append((s, entry))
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
                seg_first = seg.first_seq if seg.first_seq is not None else active_run.first_seq
                seg_last = seg.last_seq if seg.last_seq is not None else seg_first
                collapsed_with_seqs.append((seg_first, seg_last, wire_seg))

        for s in sorted(vis_seqs):
            entry = raw_by_seq.get(s)
            if entry is None or s in seen_seqs:
                continue
            seen_seqs.add(s)
            visible_raw_pairs.append((s, entry))

    visible_raw_pairs.sort(key=lambda pair: pair[0] if pair[0] is not None else -1)
    return visible_raw_pairs, collapsed_with_seqs


def _preceding_line_closes_older_run(
    lines: Sequence[bytes],
    after_idx: int,
    *,
    hide_cross_session: bool,
) -> bool:
    """Whether the next non-silent older line in ``lines`` proves the prior run closed."""
    if hide_cross_session:
        return False
    idx = after_idx + 1
    while idx < len(lines):
        raw = lines[idx]
        idx += 1
        if not raw.strip() or _can_head_skip_cold_line(raw):
            continue
        prev = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
        if prev is None:
            return False
        payload = prev.payload
        if prev.type == "custom" and isinstance(payload, Mapping):
            ctype = payload.get("custom_type")
            if ctype == "completion_attention":
                details = payload.get("details")
                return (
                    isinstance(details, Mapping)
                    and isinstance(details.get("anchor"), str)
                    and details.get("kind") in ("closed", "retired", "error", "interrupted")
                )
            return False
        if prev.type == "message" and isinstance(payload, Mapping):
            role = payload.get("role")
            if (
                role == "assistant"
                and not payload.get("tool_calls")
                and not payload.get("streaming")
            ):
                rec = durable_record_from_entry(_wire_entry_dict(prev))
                return (
                    rec is not None
                    and rec.kind == "assistant"
                    and paints_something(rec)
                    and not rec.streaming
                    and not rec.calls_tools
                    and not is_statement_row(rec)
                )
            if role == "tool" and payload.get("tool_name") == "no_reply":
                rec = durable_record_from_entry(_wire_entry_dict(prev))
                return rec is not None and is_quiet_turn_close(rec)
        return False
    return False


def _try_streaming_early_wire_stop(
    candidate_entries: Sequence[TranscriptEntry],
    *,
    older_run_closed_before_head: bool,
    tail_at_eof: bool,
    live: bool,
    display_mode: str,
    hide_cross_session: bool,
    session_id: str | None,
    journal_order: bool,
    supplements: bool,
    diff_bindings: bool,
    inline_ui: bool,
    inline_ui_provider_login: bool,
    inline_ui_image_grid: bool,
    wire_budget: int,
    limit_clamped: int,
    max_items: int | None = None,
    cancel: threading.Event | None = None,
) -> _BoundedCondensedPage | None:
    """Return a byte-identical bounded page if ``candidate_entries`` already fills ``wire_budget``.

    Prevents the generic backward walker from parsing up to 12 full runs (8 MiB)
    only for :func:`_bound_condensed_page` to discard older turns. Every guard
    below verifies exact byte-identity with walking all remaining older runs:
    - All ``tool_call_id``s and ``attention`` settlement tokens are self-contained
      within ``candidate_entries`` (no older prefix can flip ``tail_settled`` or
      tool metadata).
    - No leading ``attention_started(opener="job_result")`` reaches back into
      unscanned rows.
    - The cut leaves at least 128 B of headroom in ``wire_budget`` so a longer
      unscanned ``item_id`` (up to 128 chars) cannot shift ``next_before_id``'s
      base-wire reservation and drop an extra item.
    - Kept items + blocking dropped item cannot be perturbed even if
      ``candidate_entries``'s opening user row were a mid-run steer of an
      unclosed older run (proven via prior-run closure, unsettled tail-only cut,
      or cut strictly inside ``runs[1:]``).
    """
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    if not candidate_entries:
        return None
    for leading in candidate_entries:
        if leading.type != "custom":
            break
        if (
            isinstance(leading.payload, Mapping)
            and leading.payload.get("custom_type") == "attention_started"
        ):
            details = leading.payload.get("details")
            if isinstance(details, Mapping) and details.get("opener") == "job_result":
                return None

    declared_call_ids: set[str] = set()
    started_tokens: set[str] = set()
    completion_tokens: list[str] = []
    for entry in candidate_entries:
        payload = entry.payload
        if not isinstance(payload, Mapping):
            continue
        if entry.type == "message":
            role = str(payload.get("role") or "")
            if role == "assistant":
                tcs = payload.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if isinstance(tc, Mapping) and isinstance(tc.get("id"), str):
                            declared_call_ids.add(tc["id"])
            elif role == "tool":
                call_id = payload.get("tool_call_id")
                if not isinstance(call_id, str) or call_id not in declared_call_ids:
                    return None
        elif entry.type == "custom":
            ctype = payload.get("custom_type")
            if ctype in ("attention_started", "completion_attention"):
                details = payload.get("details")
                token = str(details.get("token", "")) if isinstance(details, Mapping) else ""
                if ctype == "attention_started":
                    started_tokens.add(token)
                else:
                    completion_tokens.append(token)
    if tail_at_eof and not live:
        if not started_tokens or not all(tok in started_tokens for tok in completion_tokens):
            return None

    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    entries_with_seq = [(idx, e) for idx, e in enumerate(candidate_entries)]
    raw_by_seq = {idx: e for idx, e in entries_with_seq}
    cand_runs = _partition_entries_into_runs(
        entries_with_seq,
        supplements=supplements,
        diff_bindings=diff_bindings,
        older_rows_exist=True,
        live_tail=live,
        tail_at_eof=tail_at_eof,
    )
    if not cand_runs or len(cand_runs) > limit_clamped:
        return None

    visible_raw_pairs, collapsed_with_seqs = _project_streaming_runs(
        cand_runs,
        raw_by_seq,
        display_mode=display_mode,
        hide_cross_session=hide_cross_session,
        tail_at_eof=tail_at_eof,
        has_more=True,
        supplements=supplements,
        diff_bindings=diff_bindings,
        local_target_seq=None,
        cancel=cancel,
    )
    binding_view = session_id if diff_bindings and session_id else None
    strip_memo = StripMemo(supplements=supplements, diff_bindings=binding_view)
    entries, surviving_raw, entry_seqs = _strip_and_clip_entries(
        visible_raw_pairs,
        session_id=session_id,
        memo=strip_memo,
        journal_order=False,
        clip_reason="open_frame_cap",
        cancel=cancel,
    )
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    bounded = _bound_condensed_page(
        memo=strip_memo,
        entries=entries,
        raw_entries=surviving_raw,
        entry_seqs=entry_seqs,
        collapsed_with_seqs=collapsed_with_seqs,
        max_wire_bytes=wire_budget,
        around_id=None,
        target_seq=None,
        condensed_state="streaming",
        journal_order=journal_order,
        include_ordinals=False,
        journal_generation=None,
        requested_ordinals=None,
        missing_ids=None,
        inline_ui=inline_ui,
        inline_ui_provider_login=inline_ui_provider_login,
        inline_ui_image_grid=inline_ui_image_grid,
        max_items=max_items,
    )
    if not bounded.capped_older or bounded.earliest_item_id is None:
        return None

    # Verify cut stability against a 128-byte longer ``max_id_wire_len`` in
    # unscanned older runs so ``base_bytes`` cannot drop an additional item.
    bounded_tight = _bound_condensed_page(
        memo=strip_memo,
        entries=entries,
        raw_entries=surviving_raw,
        entry_seqs=entry_seqs,
        collapsed_with_seqs=collapsed_with_seqs,
        max_wire_bytes=max(1, wire_budget - 128),
        around_id=None,
        target_seq=None,
        condensed_state="streaming",
        journal_order=journal_order,
        include_ordinals=False,
        journal_generation=None,
        requested_ordinals=None,
        missing_ids=None,
        inline_ui=inline_ui,
        inline_ui_provider_login=inline_ui_provider_login,
        inline_ui_image_grid=inline_ui_image_grid,
        max_items=max_items,
    )
    if not bounded_tight.capped_older or bounded_tight.earliest_item_id != bounded.earliest_item_id:
        return None

    item_seq_by_id: dict[str, int] = {}
    for s_vis, e_vis in visible_raw_pairs:
        if s_vis is not None:
            item_seq_by_id[e_vis.id] = s_vis
    for sf, _sl, wseg in collapsed_with_seqs:
        item_seq_by_id[str(wseg["span_start_id"])] = sf
    kept_min_seq = item_seq_by_id.get(bounded.earliest_item_id)
    if kept_min_seq is None:
        return None

    safe_boundary = (
        older_run_closed_before_head
        or ((not cand_runs[-1].settled) and kept_min_seq > cand_runs[-1].first_seq)
        or (len(cand_runs) >= 2 and kept_min_seq > cand_runs[1].first_seq)
    )
    if not safe_boundary:
        return None
    return bounded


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
    inline_ui_provider_login: bool = False,
    inline_ui_image_grid: bool = False,
    max_bytes: int = CONDENSED_SNAPSHOT_BUDGET_BYTES,
    max_seconds: float = CONDENSED_SNAPSHOT_BUDGET_S,
    max_wire_bytes: int | None = None,
    max_items: int | None = None,
    cancel_event: threading.Event | None = None,
) -> CondensedPageResult:
    """Bounded cold backward streaming fallback when no valid index exists.

    Walks backward in 256 KiB chunks, skipping non-paintable bookkeeping custom
    rows before ``json.loads``, until ``limit_turns`` complete runs are
    accumulated OR ``max_bytes`` / ``max_seconds`` is reached. Runs the exact
    same ``condensed_projection.project_run`` over the accumulated runs, bounds
    the serialized SSE wire payload to ``max_wire_bytes`` (defaulting to
    :data:`CONDENSED_SNAPSHOT_MAX_WIRE_BYTES`), and returns
    ``condensed_state="streaming"`` with ``needs_index_refresh=True``.
    """
    cancel = cancel_event if cancel_event is not None else open_io.current_cancel_event()
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    proof: list[compression.ArchiveReadProof] = []
    opened = compression.open_seekable_transcript(directory, archive_proof=proof)
    if opened is None:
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
            source_absent=True,
        )

    handle, logical_size, source_is_plain = opened
    with handle:
        limit_clamped = max(1, min(int(limit_turns), CONDENSED_MAX_LIMIT))
        wire_budget = (
            max(1, int(max_wire_bytes))
            if max_wire_bytes is not None
            else CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
        )
        source_sig: tuple[int, int, float] | None = None
        st = os.fstat(handle.fileno())
        end_of_file = logical_size
        source_sig = (st.st_ino, st.st_size, st.st_mtime)

        scan_end = end_of_file
        forward_entries: list[TranscriptEntry] = []
        has_newer: bool | None = None
        tail_at_eof = before_id is None and around_id is None

        # ONE wall budget for the whole read (anchored forward walk, bounded
        # raw-tail fast attempt, and generic backward walk). It is computed
        # BEFORE the first per-row check -- including the fast path's -- so
        # every path observes the same deadline sample and guarantee.
        started = time.monotonic()
        budget_s = max(0.01, max_seconds)
        deadline = started + (budget_s * 0.55 if budget_s <= 0.25 else budget_s)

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
                    source_is_plain=source_is_plain,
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
            fwd_lines = 0
            while handle.tell() < end_of_file:
                if cancel is not None and (fwd_lines & 31) == 0 and cancel.is_set():
                    raise open_io.FlightCancelled()
                fwd_lines += 1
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
                    source_is_plain=source_is_plain,
                )
            scan_end = located[0]
            tail_at_eof = False

        # BOUNDED RAW TAIL FAST PATH: a tail page whose newest run is proven
        # unsettled (``live=True`` OR ``live=False`` with an ``attention_started``
        # and zero newer ``completion_attention`` markers) and alone saturates
        # the compact snapshot budget is served in one backward pass bounded by
        # the WIRE budget instead of collecting and projecting whole runs the
        # final page throws away. ``None`` means the generic walker below owns
        # this read (settled tail, multi-run page, short tail, anchored/before_id
        # page, archive, or wider budget).
        if (
            before_id is None
            and around_id is None
            and tail_at_eof
            and source_is_plain
            and wire_budget <= CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
            and end_of_file > 0
        ):
            fast = _bounded_raw_tail_snapshot(
                handle,
                end_of_file=end_of_file,
                max_bytes=max_bytes,
                wire_budget=wire_budget,
                session_id=session_id,
                journal_order=journal_order,
                supplements=supplements,
                diff_bindings=diff_bindings,
                inline_ui=inline_ui,
                inline_ui_provider_login=inline_ui_provider_login,
                inline_ui_image_grid=inline_ui_image_grid,
                deadline=deadline,
                live=live,
                hide_cross_session=hide_cross_session,
                max_items=max_items,
                cancel=cancel,
            )
            if fast is not None:
                end_stat = os.fstat(handle.fileno())
                if compression.journal_file_stamp(st) != compression.journal_file_stamp(end_stat):
                    source_sig = None
                archive_generation = (
                    proof[0].for_descriptor(end_stat) if source_sig and proof else None
                )
                return replace(
                    fast,
                    source_signature=source_sig,
                    source_is_plain=source_is_plain,
                    archive_generation=archive_generation,
                )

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
        wall_budget_hit = False
        bytes_scanned = 0
        stop_walk = False
        early_stop_bounded: _BoundedCondensedPage | None = None
        settled_wire_est = 0
        raw_wire_est = 0
        next_settled_check = wire_budget
        next_raw_check = wire_budget

        if scan_end > 0:
            for chunk_start, lines in _iter_complete_lines_backward(
                handle,
                scan_end,
                chunk_bytes=CONDENSED_STREAM_CHUNK_BYTES,
                max_bytes=max_bytes,
            ):
                if cancel is not None and cancel.is_set():
                    raise open_io.FlightCancelled()
                bytes_scanned = scan_end - chunk_start
                stop_line_idx = -1
                for line_idx, raw in enumerate(lines):
                    if line_idx > 0 and (line_idx & 31) == 0:
                        if cancel is not None and cancel.is_set():
                            raise open_io.FlightCancelled()
                        if time.monotonic() >= deadline:
                            hit_budget = True
                            wall_budget_hit = True
                            break
                    raw_len = len(raw)
                    if not raw.strip() or _can_head_skip_cold_line(raw):
                        if raw_len > 65536 and time.monotonic() >= deadline:
                            hit_budget = True
                            wall_budget_hit = True
                            break
                        continue
                    entry = TranscriptEntry.from_json_bytes(raw)
                    if entry is None:
                        if raw_len > 65536 and time.monotonic() >= deadline:
                            hit_budget = True
                            wall_budget_hit = True
                            break
                        continue
                    backward_rev.append(entry)
                    if around_id is None:
                        est_row = min(raw_len, OPEN_FRAME_MAX_BYTES)
                        raw_wire_est += est_row
                        if entry.type == "message" and isinstance(entry.payload, Mapping):
                            role = entry.payload.get("role")
                            if (
                                role == "user"
                                or (role == "assistant" and not entry.payload.get("tool_calls"))
                                or (
                                    role == "assistant"
                                    and display_mode == "by-response"
                                    and entry.payload.get("content")
                                )
                            ):
                                settled_wire_est += est_row
                        elif entry.type not in ("custom", "prune"):
                            settled_wire_est += est_row
                    starts_run, _, _ = _is_run_boundary_entry(entry)
                    if starts_run:
                        run_heads_seen += 1
                        settled_wire_est += 1024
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
                        if around_id is None and (
                            settled_wire_est >= next_settled_check
                            or (run_heads_seen == 1 and raw_wire_est >= next_raw_check)
                        ):
                            # Peek an optional immediately preceding ``attention_started``
                            # without mutating ``backward_rev`` so declining keeps the
                            # walk state untouched.
                            cand_tail_idx = line_idx
                            peek_entry_opt: TranscriptEntry | None = None
                            peek_idx = line_idx + 1
                            while peek_idx < len(lines) and not lines[peek_idx].strip():
                                peek_idx += 1
                            if peek_idx < len(lines):
                                peek_raw = lines[peek_idx]
                                if b'"attention_started"' in peek_raw[: ti._ROW_HEAD_BYTES]:
                                    maybe_att = TranscriptEntry.from_json(
                                        peek_raw.decode("utf-8", errors="replace")
                                    )
                                    if (
                                        maybe_att is not None
                                        and maybe_att.type == "custom"
                                        and isinstance(maybe_att.payload, Mapping)
                                        and maybe_att.payload.get("custom_type")
                                        == "attention_started"
                                    ):
                                        peek_entry_opt = maybe_att
                                        cand_tail_idx = peek_idx
                            cand_entries = list(reversed(backward_rev))
                            if peek_entry_opt is not None:
                                cand_entries.insert(0, peek_entry_opt)
                            has_older_lines = chunk_start > 0 or any(
                                ln.strip() for ln in lines[cand_tail_idx + 1 :]
                            )
                            early_bounded = (
                                _try_streaming_early_wire_stop(
                                    cand_entries,
                                    older_run_closed_before_head=_preceding_line_closes_older_run(
                                        lines,
                                        cand_tail_idx,
                                        hide_cross_session=hide_cross_session,
                                    ),
                                    tail_at_eof=tail_at_eof,
                                    live=live,
                                    display_mode=display_mode,
                                    hide_cross_session=hide_cross_session,
                                    session_id=session_id,
                                    journal_order=journal_order,
                                    supplements=supplements,
                                    diff_bindings=diff_bindings,
                                    inline_ui=inline_ui,
                                    inline_ui_provider_login=inline_ui_provider_login,
                                    inline_ui_image_grid=inline_ui_image_grid,
                                    wire_budget=wire_budget,
                                    limit_clamped=limit_clamped,
                                    max_items=max_items,
                                    cancel=cancel,
                                )
                                if has_older_lines
                                else None
                            )
                            if early_bounded is not None:
                                early_stop_bounded = early_bounded
                                stop_walk = True
                                stop_line_idx = cand_tail_idx
                                break
                            if settled_wire_est >= next_settled_check:
                                next_settled_check = settled_wire_est + max(4096, wire_budget // 4)
                            if run_heads_seen == 1 and raw_wire_est >= next_raw_check:
                                next_raw_check = raw_wire_est + max(4096, wire_budget // 4)
                    if raw_len > 65536 and time.monotonic() >= deadline:
                        hit_budget = True
                        wall_budget_hit = True
                        break
                if hit_budget:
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
                wall_deadline = time.monotonic() >= deadline
                if bytes_scanned >= max_bytes or wall_deadline:
                    hit_budget = True
                    wall_budget_hit = wall_budget_hit or wall_deadline
                    break
            else:
                if bytes_scanned >= max_bytes and scan_end > max_bytes:
                    hit_budget = True

        # As with a raw page, an append/rewrite during this walk cannot certify
        # which cut the returned bodies represent. An archived page must also
        # match the file that the resolver actually validated or decoded.
        end_stat = os.fstat(handle.fileno())
        if compression.journal_file_stamp(st) != compression.journal_file_stamp(end_stat):
            source_sig = None
        archive_generation = proof[0].for_descriptor(end_stat) if source_sig and proof else None

    if early_stop_bounded is not None:
        return CondensedPageResult(
            entries=early_stop_bounded.entries,
            collapsed_segments=early_stop_bounded.collapsed_segments,
            has_more=True,
            cursor_missing=False,
            has_newer=None,
            next_before_id=early_stop_bounded.earliest_item_id,
            condensed_state="streaming",
            journal_generation=None,
            journal_order_state="building" if journal_order else None,
            inline_ui=early_stop_bounded.inline_ui,
            needs_index_refresh=True,
            source_signature=source_sig,
            source_is_plain=source_is_plain,
            archive_generation=archive_generation,
            wall_budget_hit=False,
            wire_bytes=early_stop_bounded.wire_bytes,
        )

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
            source_is_plain=source_is_plain,
            archive_generation=archive_generation,
            wall_budget_hit=wall_budget_hit,
        )

    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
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

    visible_raw_pairs, collapsed_with_seqs = _project_streaming_runs(
        runs,
        raw_by_seq,
        display_mode=display_mode,
        hide_cross_session=hide_cross_session,
        tail_at_eof=tail_at_eof,
        has_more=has_more,
        supplements=supplements,
        diff_bindings=diff_bindings,
        local_target_seq=local_target_seq,
        cancel=cancel,
    )
    full_visible_raw_pairs = visible_raw_pairs
    full_collapsed_with_seqs = collapsed_with_seqs
    active_visible = full_visible_raw_pairs
    active_collapsed = full_collapsed_with_seqs
    pre_capped_older = False
    if around_id is None and len(full_visible_raw_pairs) > 64:
        # When tail-slicing a huge unsettled active run (hundreds/thousands of
        # rows), _bound_condensed_page keeps ONLY the newest suffix that fits
        # inside ``wire_budget``. Walk backward with a fast conservative size
        # floor before running full strip + json.dumps so discarded older rows
        # never blow past the tight streaming wall budget.
        kept_rev: list[tuple[int | None, TranscriptEntry]] = []
        est_bytes = 0
        est_cap = max(wire_budget * 2, OPEN_FRAME_MAX_BYTES * 4)
        for pair in reversed(full_visible_raw_pairs):
            entry = pair[1]
            row_est = 128
            payload = entry.payload if isinstance(entry.payload, Mapping) else None
            if payload is not None:
                content = payload.get("content")
                if isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, Mapping):
                            txt = blk.get("text")
                            if isinstance(txt, str):
                                row_est += len(txt)
                elif isinstance(content, str):
                    row_est += len(content)
            kept_rev.append(pair)
            est_bytes += min(row_est, OPEN_FRAME_MAX_BYTES)
            if est_bytes >= est_cap and len(kept_rev) >= 64:
                if len(kept_rev) < len(full_visible_raw_pairs):
                    cut_seq = kept_rev[-1][0]
                    # Only apply the pre-cap when the cut sequence is concrete
                    # and does not bisect an existing collapsed segment; also
                    # trim older collapsed segments so none leak ahead of the
                    # dropped middle rows and corrupt ``next_before_id``.
                    if cut_seq is not None and not any(
                        seg[0] < cut_seq <= seg[1] for seg in full_collapsed_with_seqs
                    ):
                        kept_rev.reverse()
                        active_visible = kept_rev
                        active_collapsed = [
                            seg for seg in full_collapsed_with_seqs if seg[0] >= cut_seq
                        ]
                        pre_capped_older = True
                break
    binding_view = session_id if diff_bindings and session_id else None
    strip_memo = StripMemo(supplements=supplements, diff_bindings=binding_view)
    entries, surviving_raw, entry_seqs = _strip_and_clip_entries(
        active_visible,
        session_id=session_id,
        memo=strip_memo,
        journal_order=False,
        clip_reason="open_frame_cap",
        cancel=cancel,
    )
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()

    bounded = _bound_condensed_page(
        memo=strip_memo,
        entries=entries,
        raw_entries=surviving_raw,
        entry_seqs=entry_seqs,
        collapsed_with_seqs=active_collapsed,
        max_wire_bytes=wire_budget,
        around_id=around_id,
        target_seq=local_target_seq,
        condensed_state="streaming",
        journal_order=journal_order,
        include_ordinals=False,
        journal_generation=None,
        requested_ordinals=None,
        missing_ids=None,
        inline_ui=inline_ui,
        inline_ui_provider_login=inline_ui_provider_login,
        inline_ui_image_grid=inline_ui_image_grid,
        max_items=max_items,
    )
    if pre_capped_older and not bounded.capped_older:
        # Hidden/stripped rows (e.g. SESSION_BINDING_NOTICE_MESSAGE_TYPE)
        # shrank the pre-capped slice below ``wire_budget``. Fall back to the
        # untrimmed visible rows and full collapsed segments for exact parity.
        pre_capped_older = False
        strip_memo = StripMemo(supplements=supplements, diff_bindings=binding_view)
        entries, surviving_raw, entry_seqs = _strip_and_clip_entries(
            full_visible_raw_pairs,
            session_id=session_id,
            memo=strip_memo,
            journal_order=False,
            clip_reason="open_frame_cap",
            cancel=cancel,
        )
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        bounded = _bound_condensed_page(
            memo=strip_memo,
            entries=entries,
            raw_entries=surviving_raw,
            entry_seqs=entry_seqs,
            collapsed_with_seqs=full_collapsed_with_seqs,
            max_wire_bytes=wire_budget,
            around_id=around_id,
            target_seq=local_target_seq,
            condensed_state="streaming",
            journal_order=journal_order,
            include_ordinals=False,
            journal_generation=None,
            requested_ordinals=None,
            missing_ids=None,
            inline_ui=inline_ui,
            inline_ui_provider_login=inline_ui_provider_login,
            inline_ui_image_grid=inline_ui_image_grid,
            max_items=max_items,
        )

    has_more = has_more or bounded.capped_older or pre_capped_older
    if around_id is not None:
        has_newer = bool(has_newer) or bounded.capped_newer

    # Earliest raw entry id covered by the served page.
    next_before_id: str | None = None
    if bounded.capped_older or pre_capped_older:
        next_before_id = bounded.earliest_item_id
    elif runs:
        next_before_id = runs[0].first_id
    elif all_entries:
        next_before_id = all_entries[0].id

    return CondensedPageResult(
        entries=bounded.entries,
        collapsed_segments=bounded.collapsed_segments,
        has_more=has_more,
        cursor_missing=False,
        has_newer=has_newer,
        next_before_id=next_before_id,
        condensed_state="streaming",
        journal_generation=None,
        journal_order_state="building" if journal_order else None,
        inline_ui=bounded.inline_ui,
        needs_index_refresh=True,
        source_signature=source_sig,
        source_is_plain=source_is_plain,
        archive_generation=archive_generation,
        wall_budget_hit=wall_budget_hit,
        wire_bytes=bounded.wire_bytes,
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
    inline_ui_provider_login: bool = False,
    inline_ui_image_grid: bool = False,
    snapshot_budget: bool = False,
    max_wire_bytes: int | None = None,
    append_base: CondensedAppendBase | None = None,
    append_previous: CondensedPageResult | None = None,
    append_base_out: list[CondensedAppendBase | None] | None = None,
    phases_out: list[CondensedReadPhases] | None = None,
    cancel_event: threading.Event | None = None,
) -> CondensedPageResult:
    """Read one condensed transcript page via SQLite companion, resident index, or streaming.

    Safe to call from a worker thread (``asyncio.to_thread``). Never mutates the
    journal or writes index files on the request hot path. Enforces an SSE
    wire-byte cap (``max_wire_bytes``, defaulting to
    :data:`CONDENSED_SNAPSHOT_MAX_WIRE_BYTES` when ``snapshot_budget=True`` and
    :data:`CONDENSED_HISTORY_MAX_WIRE_BYTES` otherwise) across every resolution
    path.

    ``append_base`` is an append-incremental reuse base from a cached previous
    page: the journal's anchored suffix is re-verified (digest, same inode,
    append-only growth) before its older window runs can be reused, and the
    unchanged witness answers ``append_previous`` directly.

    ``phases_out`` (when given) receives one :class:`CondensedReadPhases` naming
    the state that answered and the read's select / assemble / stream split.
    """
    cancel = cancel_event if cancel_event is not None else open_io.current_cancel_event()
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    # Bind an explicit ``cancel_event`` onto ``open_io``'s task/thread ContextVar
    # so nested ``index_read_model`` and ``read_condensed_tail_streaming`` calls
    # observe it automatically without changing the kwargs passed across seams
    # that tests spy on or monkeypatch.
    cancel_scope = (
        open_io.use_cancel_event(cancel_event) if cancel_event is not None else nullcontext()
    )
    with cancel_scope:
        return _read_condensed_page_impl(
            directory,
            before_id=before_id,
            around_id=around_id,
            limit_turns=limit_turns,
            display_mode=display_mode,
            hide_cross_session=hide_cross_session,
            live=live,
            session_id=session_id,
            journal_order=journal_order,
            order_ids=order_ids,
            supplements=supplements,
            diff_bindings=diff_bindings,
            inline_ui=inline_ui,
            inline_ui_provider_login=inline_ui_provider_login,
            inline_ui_image_grid=inline_ui_image_grid,
            snapshot_budget=snapshot_budget,
            max_wire_bytes=max_wire_bytes,
            append_base=append_base,
            append_previous=append_previous,
            append_base_out=append_base_out,
            phases_out=phases_out,
            cancel=cancel,
        )


def _read_condensed_page_impl(
    directory: str | Path,
    *,
    before_id: str | None,
    around_id: str | None,
    limit_turns: int,
    display_mode: Literal["by-turn", "by-response"],
    hide_cross_session: bool,
    live: bool,
    session_id: str | None,
    journal_order: bool,
    order_ids: Sequence[str] | None,
    supplements: bool,
    diff_bindings: bool,
    inline_ui: bool,
    inline_ui_provider_login: bool,
    inline_ui_image_grid: bool,
    snapshot_budget: bool,
    max_wire_bytes: int | None,
    append_base: CondensedAppendBase | None,
    append_previous: CondensedPageResult | None,
    append_base_out: list[CondensedAppendBase | None] | None,
    phases_out: list[CondensedReadPhases] | None,
    cancel: threading.Event | None,
) -> CondensedPageResult:
    session_dir = Path(directory)
    phase_acc = {"select": 0.0, "assemble": 0.0, "select_cpu": 0.0, "assemble_cpu": 0.0, "retry": 0}

    def _emit_phases(state: str, stream_s: float = 0.0) -> None:
        if phases_out is not None:
            phases_out.append(
                CondensedReadPhases(
                    state=state,
                    select_s=phase_acc["select"],
                    assemble_s=phase_acc["assemble"],
                    stream_s=stream_s,
                    select_cpu_s=phase_acc["select_cpu"],
                    assemble_cpu_s=phase_acc["assemble_cpu"],
                    select_retry=phase_acc["retry"],
                )
            )

    verified_append: CondensedAppendBase | None = None
    if append_base is not None:
        # Witness contract identical to ``extend_cached_tail_page``: only a
        # verified append-only move on the same inode may reuse cached runs.
        status = _verify_append_anchor(session_dir, append_base.anchor)
        if status == "unchanged" and append_previous is not None:
            _emit_phases(append_previous.condensed_state)
            return append_previous
        if status is not None:
            verified_append = append_base
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    limit_clamped = max(1, min(int(limit_turns), CONDENSED_MAX_LIMIT))
    wire_budget = (
        max(1, int(max_wire_bytes))
        if max_wire_bytes is not None
        else (
            CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
            if snapshot_budget
            else CONDENSED_HISTORY_MAX_WIRE_BYTES
        )
    )
    # The snapshot mount window: its page is sized to what the first paint of a
    # conversation switch shows (~80 painted items), not only to the byte cap.
    # Explicit /history pages keep max_items=None (only budget/limit bound them).
    max_items = CONDENSED_SNAPSHOT_MAX_ITEMS if snapshot_budget else None
    coords = _store_coords(session_dir)

    def _indexed_attempt(defer_older_runs: bool) -> CondensedPageResult | None:
        """Paths 1-2 from a fresh source stat; ``None`` means fall to streaming."""
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        plain = _plain_journal_sig(session_dir)
        if plain is None or coords is None:
            return None
        journal, live_source = plain
        root, sid = coords
        resident_idx = ti.resident(root, sid)

        def _assemble(selection: index_read_model.CondensedWindowSelection) -> CondensedPageResult:
            if cancel is not None and cancel.is_set():
                raise open_io.FlightCancelled()
            assemble_started = time.monotonic() if phases_out is not None else 0.0
            assemble_cpu_started = time.thread_time() if phases_out is not None else 0.0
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
                    inline_ui_provider_login=inline_ui_provider_login,
                    inline_ui_image_grid=inline_ui_image_grid,
                    max_wire_bytes=wire_budget,
                    max_items=max_items,
                    append_base=verified_append,
                    append_base_out=append_base_out,
                    cancel=cancel,
                )
            finally:
                if phases_out is not None:
                    phase_acc["assemble"] += time.monotonic() - assemble_started
                    phase_acc["assemble_cpu"] += time.thread_time() - assemble_cpu_started

        # Path 1: SQLite companion (exact or append-prefix hybrid).
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        selection: index_read_model.CondensedWindowSelection | None = None
        select_started = time.monotonic() if phases_out is not None else 0.0
        select_cpu_started = time.thread_time() if phases_out is not None else 0.0
        select_retries: list[int] = []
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
                defer_older_runs=defer_older_runs,
                raw_batch_rows=_RAW_RUN_BATCH_ROWS if defer_older_runs else None,
                retries_out=select_retries if phases_out is not None else None,
            )
            if res.state == "ready" and isinstance(
                res.value, index_read_model.CondensedWindowSelection
            ):
                selection = res.value
        except open_io.FlightCancelled:
            # Never fall through from Path 1 to Path 2 or Path 3 streaming
            # when the coalesced flight has already been abandoned.
            raise
        except Exception:  # noqa: BLE001 — fall through to resident / streaming
            selection = None
        finally:
            if phases_out is not None:
                phase_acc["select"] += time.monotonic() - select_started
                phase_acc["select_cpu"] += time.thread_time() - select_cpu_started
                if select_retries:
                    phase_acc["retry"] += select_retries[-1]

        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        if selection is not None:
            try:
                return _assemble(selection)
            except _DeferredSelectFailed:
                # The eager selector would have failed on this same error, leaving
                # Path 1 without a selection: continue to Path 2 exactly as it would.
                selection = None
            except _AppendReprojectBoundFallback:
                # Append-prefix re-projection over the row bound: the outer read
                # serves this via the deterministic cold streaming route.
                raise
            except _CompanionMismatch:
                # Corrupt or racing companion -> fall back transparently to streaming.
                return None

        # Path 2: Resident in-memory TranscriptIndex.
        if cancel is not None and cancel.is_set():
            raise open_io.FlightCancelled()
        if resident_idx is not None:
            resident_select_started = time.monotonic() if phases_out is not None else 0.0
            resident_cpu_started = time.thread_time() if phases_out is not None else 0.0
            try:
                selection = _resident_condensed_window(
                    resident_idx,
                    live_source=live_source,
                    before_id=before_id,
                    around_id=around_id,
                    limit_turns=limit_clamped,
                    display_mode=display_mode,
                    cancel=cancel,
                )
            except open_io.FlightCancelled:
                raise
            except Exception:  # noqa: BLE001
                selection = None
            finally:
                if phases_out is not None:
                    phase_acc["select"] += time.monotonic() - resident_select_started
                    phase_acc["select_cpu"] += time.thread_time() - resident_cpu_started
            if cancel is not None and cancel.is_set():
                raise open_io.FlightCancelled()
            if selection is not None:
                try:
                    return _assemble(selection)
                except _AppendReprojectBoundFallback:
                    raise
                except _CompanionMismatch:
                    return None
        return None

    append_bound_fallback = False
    try:
        try:
            page = _indexed_attempt(defer_older_runs=True)
        except (_DeferredRedo, index_read_model.DeferredWitnessLost):
            # A witness moved (including at span close) or a hole needs resident
            # recovery. Redo the WHOLE indexed read once, eagerly: a fresh source stat and
            # selection, i.e. exactly the pre-deferral path at a later instant.
            page = _indexed_attempt(defer_older_runs=False)
    except _AppendReprojectBoundFallback as exc:
        # The append-prefix last run exceeds the inline re-projection row bound:
        # serve the cold tail streaming page below under the generous finite
        # wall cap (``_APPEND_BOUND_STREAM_MAX_SECONDS`` = 250 ms) so normal
        # opens stay byte-deterministic while contended hosts never stall. When
        # the bounded raw-tail fast page was already assembled from the suffix,
        # it IS that page for this witness.
        if exc.fast_page is not None:
            _emit_phases(exc.fast_page.condensed_state)
            return exc.fast_page
        page = None
        append_bound_fallback = True
    if page is not None:
        _emit_phases(page.condensed_state)
        return page

    # Path 3: Bounded cold backward streaming fallback.
    if cancel is not None and cancel.is_set():
        raise open_io.FlightCancelled()
    stream_started = time.monotonic() if phases_out is not None else 0.0
    streamed = read_condensed_tail_streaming(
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
        inline_ui_provider_login=inline_ui_provider_login,
        inline_ui_image_grid=inline_ui_image_grid,
        max_bytes=(
            CONDENSED_SNAPSHOT_BUDGET_BYTES
            if (snapshot_budget or append_bound_fallback)
            else CONDENSED_HISTORY_BUDGET_BYTES
        ),
        max_seconds=(
            _APPEND_BOUND_STREAM_MAX_SECONDS
            if append_bound_fallback
            else (CONDENSED_SNAPSHOT_BUDGET_S if snapshot_budget else CONDENSED_HISTORY_BUDGET_S)
        ),
        max_wire_bytes=wire_budget,
        max_items=max_items,
    )
    if phases_out is not None:
        _emit_phases(streamed.condensed_state, time.monotonic() - stream_started)
    return streamed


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


def _span_preview(
    row: dict[str, Any], entry: TranscriptEntry, session_id: str | None, budget: int = 0
) -> dict[str, Any]:
    # Keep structural identity even when no prose fits. The viewer requires
    # an exact widget basis twice (body and overlay), so an indivisible
    # oversized widget gets a ref, never a partial schema or stale placement.
    return dict(
        clip_row(
            row,
            full=_wire_entry_dict(entry),
            session_id=session_id,
            reason="history_cap",
            budget=max(0, budget),
            preserve_structure=True,
        )
    )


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
    inline_ui_provider_login: bool = False,
    inline_ui_image_grid: bool = False,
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
        # The span route omits unavailable optional metadata. Charge its
        # actual envelope, comma separators and continuation before advancing
        # the cursor. Only the terminal row knows no continuation is needed.
        order_ready = journal_order and journal_gen is not None and start_seq is not None
        metadata: dict[str, Any] = {
            "entries": [],
            "has_more_in_span": False,
            "next_after_id": None,
            "remaining_rows": 0,
        }
        if journal_order:
            metadata["journal_order_state"] = "ready" if order_ready else "building"
            if order_ready:
                metadata["journal_generation"] = journal_gen
        total_wire_bytes = wire_size(metadata)
        members = delta = 0
        prev_raw_id: str | None = after_id
        prev_raw_seq: int | None = start_seq if after_id is not None else None
        last_raw_id: str | None = after_id
        last_raw_seq: int | None = start_seq if after_id is not None else None
        reached_to_id = False
        has_more_in_span = False
        next_after_id: str | None = None
        last_emitted_seq: int | None = None
        buffered_remaining = 0
        pending_invocation_start = False
        pending_start_idx: int | None = None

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
            att = attention_started_info(wire)
            if att is not None:
                opener, input_count = att
                if opener == "job_result":
                    target = find_preceding_job_result_index(emitted_rows, max_back=input_count)
                    if target is not None:
                        emitted_rows[target]["invocation_start"] = True
                        pending_invocation_start = False
                        pending_start_idx = None
                    else:
                        pending_invocation_start = True
                        pending_start_idx = len(emitted_rows)
                else:
                    pending_invocation_start = True
                    pending_start_idx = len(emitted_rows)
                last_raw_id = entry.id
                last_raw_seq = this_seq
                # Only advance ``prev_raw_id`` when this marker was already
                # consumed on the current page (preceding ``job_result`` stamped).
                # Keeping ``prev_raw_id`` before an unconsumed ``attention_started``
                # ensures page 2 (``after_id = next_after_id``) re-reads the marker
                # and preserves ``invocation_start: True`` on its opening row.
                if not pending_invocation_start:
                    prev_raw_id = entry.id
                    prev_raw_seq = this_seq
                if is_end_row:
                    reached_to_id = True
                    break
                continue
            out_row: dict[str, Any] | None = None
            consumes_pending = False
            if visible_transcript_rows([wire]):
                s_row = strip_memo(wire)
                if s_row is not None:
                    out_row = dict(s_row)
                    if pending_invocation_start:
                        action = invocation_boundary_action(out_row)
                        if action == "stamp":
                            out_row["invocation_start"] = True
                            consumes_pending = True
                        elif action == "clear":
                            consumes_pending = True
                    if journal_order and this_seq is not None:
                        out_row["journal_seq"] = this_seq
            if out_row is not None:
                # Stamp first and always clip from the uncut projection. A
                # second pass must not count the old marker in shown_bytes.
                stripped = out_row
                row_size = wire_size(out_row)
                if row_size > row_clip_budget:
                    stripped = dict(
                        clip_row(
                            out_row,
                            full=wire,
                            session_id=eff_sid,
                            reason="history_cap",
                            budget=row_clip_budget,
                            preserve_structure=_is_tool_row(out_row),
                        )
                    )
                    row_size = wire_size(stripped)
                charge, change = _widget_cost(entry, stripped) if inline_ui else (0, 0)
                row_size += bool(emitted_rows)
                # A remaining row occupies at least one byte. This also covers
                # a streaming reader without indexed sequence numbers.
                overhead = 0 if is_end_row else wire_size(entry.id) - 4 + len(str(end_byte_cap)) - 1
                if (
                    not emitted_rows
                    and charge
                    and not _widgets_fit(
                        total_wire_bytes + row_size + overhead, charge, change, max_bytes_clamped
                    )
                ):
                    stripped = _span_preview(stripped, entry, eff_sid)
                    row_size = wire_size(stripped)
                    charge = change = 0
                would_exceed = bool(emitted_rows) and (
                    len(emitted_rows) >= limit_clamped
                    or not _widgets_fit(
                        total_wire_bytes + row_size + overhead,
                        members + charge,
                        delta + change,
                        max_bytes_clamped,
                    )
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
                            if members or emitted_rows[0].get("truncated", {}).get("omitted"):
                                # Keep the full widget whenever the companion's
                                # structural envelope and ref can still fit.
                                room = max_bytes_clamped - total_wire_bytes - overhead - 1
                                if members:
                                    room -= _SIDECAR_FIELD + _SIDECAR_HEADER + members + delta
                                stripped = _span_preview(out_row, entry, eff_sid, room)
                                if (
                                    members
                                    and wire_size(stripped) > room
                                    and len(emitted_rows) == 1
                                ):
                                    first = _span_preview(
                                        emitted_rows[0], emitted_raw_entries[0], eff_sid
                                    )
                                    total_wire_bytes += wire_size(first) - wire_size(
                                        emitted_rows[0]
                                    )
                                    emitted_rows[0] = first
                                    members = delta = 0
                                    room = max_bytes_clamped - total_wire_bytes - overhead - 1
                                    stripped = _span_preview(out_row, entry, eff_sid, room)
                                row_size = wire_size(stripped) + 1
                                admit_paired_tool = row_size - 1 <= room
                    if not admit_paired_tool:
                        if pending_start_idx is not None and 0 < pending_start_idx < cut_idx:
                            # Trailing ``"skip"`` row(s) emitted after an unconsumed
                            # ``attention_started`` (e.g. an empty assistant shell):
                            # roll back before the marker so page 2 re-reads it.
                            cut_idx = pending_start_idx
                        if cut_idx < len(emitted_rows):
                            # Roll back to ``cut_idx - 1``; the raw id right before
                            # the rolled-back row becomes ``next_after_id``.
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
                members += charge
                delta += change
                if consumes_pending:
                    pending_invocation_start = False
                    pending_start_idx = None

            last_raw_id = entry.id
            last_raw_seq = this_seq
            # Hold ``prev_raw_id`` before an unconsumed ``attention_started`` across
            # invisible/dropped rows (e.g. hidden ``wake_prompt``) so page 2 never
            # resumes past the marker; emitted rows always advance ``prev_raw_id``.
            if out_row is not None or not pending_invocation_start:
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
            # Prefer ``prev_raw_id`` when it made forward progress past ``after_id``
            # (preserving any pending ``attention_started``), falling back to
            # ``last_raw_id`` so pathological marker-only runs still advance.
            if prev_raw_id is not None and prev_raw_id != after_id:
                cursor_id: str | None = prev_raw_id
                cursor_seq: int | None = prev_raw_seq
            else:
                cursor_id = last_raw_id
                cursor_seq = last_raw_seq
            if cursor_id is not None:
                has_more_in_span = True
                next_after_id = cursor_id
                if end_seq is not None and cursor_seq is not None:
                    remaining_rows = max(1, end_seq - cursor_seq)
                else:
                    pos_now = handle.tell()
                    span_left = max(0, end_byte_cap - pos_now)
                    sample = handle.read(min(span_left, 4 * 1024 * 1024))
                    counted = sum(1 for ln in sample.splitlines() if ln.strip())
                    extra = 1 if span_left > len(sample) else 0
                    remaining_rows = max(1, counted + extra)

    inline_ui_sidecar: dict[str, Any] | None = None
    if inline_ui:
        marked_entries = [
            raw
            for raw, row in zip(emitted_raw_entries, emitted_rows, strict=True)
            if raw.inline_ui_source_blocks and not row.get("truncated")
        ]
        if marked_entries:
            metadata.update(
                entries=emitted_rows,
                has_more_in_span=has_more_in_span,
                next_after_id=next_after_id,
                remaining_rows=remaining_rows,
            )
            inline_ui_sidecar, _ = _marked_sidecar(
                marked_entries,
                inline_ui_provider_login,
                inline_ui_image_grid,
                wire_size(metadata),
                members,
                delta,
                max_bytes_clamped,
            )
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
    "CONDENSED_HISTORY_MAX_WIRE_BYTES",
    "CONDENSED_MAX_LIMIT",
    "CONDENSED_PREFIX_MAX_BYTES",
    "CONDENSED_SNAPSHOT_BUDGET_BYTES",
    "CONDENSED_SNAPSHOT_BUDGET_S",
    "CONDENSED_SNAPSHOT_MAX_ITEMS",
    "CONDENSED_SNAPSHOT_MAX_WIRE_BYTES",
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
