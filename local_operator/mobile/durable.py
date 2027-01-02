"""Incremental durable fold for the mobile daemon's read paths.

The daemon's durable routes — the SSE seed for a session with no live process
(:func:`.daemon._durable_projection`) and every history page the phone scrolls
up into (:func:`.daemon._history_page`) — used to construct a fresh
:class:`~local_operator.session.transcript.Transcript` per request: read the
WHOLE JSONL file, replay it, and fold it. On the operator's store that
measured 90-900 ms per session open and 50-150 ms per history page, O(full
transcript) every time, on transcripts up to 52 MB.

This module is the opt-in cache layer the daemon uses INSTEAD, built beside
the ``Transcript`` class rather than inside it: ``Transcript`` is the
LLM-facing store with append/compaction semantics of its own and must keep
its exact behaviour.

Design, in three facts:

- **The file is append-only per inode.** Appends write one whole JSON line,
  flush, and fsync; ``compact_file`` is the only rewrite and it replaces the
  file atomically (new inode). So a cached byte offset into a same-inode,
  non-shrunk file is a durable cursor: everything before it is unchanged, and
  the new content is exactly the bytes after it. A shrunk file or a new inode
  invalidates the cursor and forces a full rebuild.
- **Replay state stays small.** The cache retains the REPLAYED history
  (bounded by the compaction window) and the folded render rows — never the
  raw parsed entries of a 50 MB file, which would cost 3-5x the file size in
  Python objects. The rare tail events that need more are handled in place:
  a prune entry blanks its target message in the cached history; a compaction
  entry rebuilds the history from the cached window (its ``first_kept_entry_id``
  resolves there because the live session compacts exactly this window). Only
  when that resolution fails — the same edge ``build_llm_history`` logs an
  error for — does the cache fall back to a full re-read. Correctness over
  speed, and the slow path is the one the old code ran on EVERY request.
- **Fold cost is O(history), not O(file).** ``fold_messages_to_entries`` over
  the replayed history measures ~1 ms where the file parse measured hundreds,
  so rebuilding the render rows wholesale on every observed change is cheap;
  the incrementality that matters is the disk read (appended kilobytes, not
  the whole file).

Threading: the daemon calls from ``asyncio.to_thread`` workers, so the cache
is thread-safe — one lock guards the LRU dict, one lock per cached session
serializes its rebuilds (two concurrent opens of the same session pay one
fold, not two).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Container

from local_operator.harness.types import AgentMessage, Message
from local_operator.session.attachments import AttachmentStore
from local_operator.session.tail_anchor import (
    might_be_prune,
    read_prune_spans,
    source_stamp,
)
from local_operator.session.transcript import (
    CUSTOM_KIND_CUSTOM,
    ENTRY_COMPACTION,
    ENTRY_CUSTOM,
    ENTRY_MESSAGE,
    ENTRY_PRUNE,
    TranscriptEntry,
    _apply_prune,
    _compaction_marker,
    _entry_to_message,
    _journal_injection_ids,
    _merge_prune_value,
    _read_resolved_transcript_page,
    custom_type_proven_absent,
    find_row_for_custom_type,
    read_indexed_raw_rows,
    read_latest_custom_entry,
    read_replay_suffix,
    read_transcript_page,
)
from local_operator.supplements.contract import SUPPLEMENT_CUSTOM_TYPE

if TYPE_CHECKING:
    from local_operator.session.transcript_index import TranscriptIndex

logger = logging.getLogger(__name__)

#: The subagent roster's custom-entry type, restated from
#: ``session.session.SUBAGENT_ROSTER_CUSTOM_TYPE`` (the same restatement
#: discipline the tracked-type set documents below: importing the session
#: module here would drag its whole import graph into every daemon boot).
ROSTER_CUSTOM_TYPE = "subagent_roster"

#: Custom-entry types the durable projection reads newest-wins (the store's
#: ``latest_custom`` contract). Tracked in the fold cache so a cached session
#: never re-parses its transcript to answer them. Importing the roster
#: constant pulls in the session module, so the literals are restated here and
#: asserted against the source of truth in the unit tests.
_TRACKED_CUSTOM_TYPES = frozenset({ROSTER_CUSTOM_TYPE, "todo_snapshot"})

#: The roster's own store, restated for the same reason as the type above:
#: ``session.session.SUBAGENT_ROSTER_SIDECAR`` is the name writers use, and a
#: unit test pins the two spellings together. Read (never written) here so the
#: fold can seed a roster whose transcript row sits far above its replay window
#: — 0 of the 40 largest real journals carry that row inside the window, while
#: 30 of them have this file.
ROSTER_SIDECAR_FILENAME = "subagent-roster.v1.json"

#: The sidecar's own schema version, mirrored from
#: ``session.session._SUBAGENT_ROSTER_VERSION``. A sidecar written by another
#: version is not read: the fold would have to guess at a payload shape the
#: writer owns, and the transcript fallback below is a correct answer for it.
_ROSTER_SIDECAR_VERSION = 1

#: Ceiling above which the fold will NOT go back into the journal for the roster
#: when the window and the sidecar both came up empty.
#:
#: WHY A CEILING AT ALL, AND WHY IT IS NO LONGER 32 MiB. QA round 1 (Q1) measured
#: the previous 32 MiB line LOSING data: a 35.5 MB journal with no sidecar and its
#: only ``subagent_roster`` row above the replay window served 0 subagent rows on
#: this branch and 4 on main. The line existed because the lookup was
#: ``read_latest_custom_entry``, whose cost is the ANSWER'S DISTANCE FROM EOF — a
#: parse of every row it steps over, measured at 457 ms on a 118 MB journal with
#: neither a sidecar nor a roster row.
#:
#: That lookup now finds its row by BYTES (``transcript.find_row_for_custom_type``,
#: the same needle the anchor lane uses): it scans chunks backward for the string
#: every row of the type carries and JSON-decodes only the candidate, measured at
#: 66 ms for the whole 118 MB journal — 7x cheaper, and no longer proportional to
#: how many rows it steps over. So the ceiling is now only a sanity bound against
#: a pathological file, set far above every journal that exists here (the largest
#: real one is 129 MB) rather than below a population that needs its roster.
_TRANSCRIPT_LOOKUP_MAX_BYTES = 256 * 1024 * 1024

#: Bound on cached durable folds, in sessions. One entry holds the replayed
#: history plus the UNCAPPED render rows (the history endpoint serves the full
#: conversation, not a tail).
#:
#: MEASURED, not estimated: ``tracemalloc`` against the operator's largest real
#: transcript (55.8 MB file, 441 replayed messages, 358 render rows) retains
#: **6.9 MB per entry** and takes ~1.2 s to fold. An earlier revision of this
#: comment called 16 entries "a bounded ~tens-of-MB", which was ~4x optimistic:
#: 16 x 6.9 MB is ~110 MB resident for a daemon that runs all day, and that is
#: a different decision from the one the number implied.
#:
#: 8 is the corrected bound, ~55 MB worst case. The phone opens a handful of
#: sessions in a sitting, so the hit rate barely moves; eviction costs only a
#: re-fold on the next open of an evicted session, and the incremental tail
#: read means a re-fold is paid once, not per request. Worst-case entries are
#: also the rare ones — a typical session folds to well under a megabyte.
MAX_DURABLE_FOLD_CACHE = 8

#: Idle eviction TTL for cached durable folds, in seconds.
#: Multi-MB folded transcripts stay hot during an active phone session, then
#: drop out of Gen-2 when the phone app goes idle instead of sitting in the
#: mobile daemon's heap all day.
DURABLE_FOLD_IDLE_TTL_S = 1800.0


@dataclass
class _FileFingerprint:
    """Identity of one transcript file at one read position.

    The inode distinguishes ``compact_file``'s atomic replacement from an
    append (a rewrite that happens to keep or grow the size is still a
    different file); the size says how much has been consumed. mtime rides
    along for diagnostics but is not load-bearing — APFS timestamps are
    nanosecond-precise, yet a same-inode same-size file cannot have changed
    regardless of what its mtime claims.
    """

    inode: int
    size: int
    mtime: float


_JournalPrune = str | dict[str, Any]


def _prune_value(entry: TranscriptEntry) -> _JournalPrune:
    # Prefer structured replacement dicts (tool replacements or assistant
    # tool_calls_arguments compactions) over legacy text notices so Mobile
    # Relay never passes "" to _apply_prune and blanks assistant prose.
    replacement = entry.payload.get("replacement")
    if isinstance(replacement, dict):
        return replacement
    return str(entry.payload.get("notice", ""))


def _collect_durable_prunes(entries: Sequence[TranscriptEntry]) -> dict[str, _JournalPrune]:
    # Accumulate prunes in append order, merging disjoint tool_calls_arguments
    # maps targeting the same assistant message instead of overwriting earlier ones.
    prunes: dict[str, _JournalPrune] = {}
    for entry in entries:
        if entry.type != ENTRY_PRUNE:
            continue
        target = entry.payload.get("target")
        if not target:
            continue
        key = str(target)
        prunes[key] = _merge_prune_value(prunes.get(key), _prune_value(entry))
    return prunes


@dataclass
class DurableFoldState:
    """One session's cached durable fold.

    ``history`` is the replay (``Transcript.build_llm_history`` semantics),
    ``render`` the folded phone rows (``fold_messages_to_entries`` over that
    history, UNCAPPED). ``prunes`` mirrors ``Transcript.pending_prunes``:
    later entries win, applied at replay and re-applied after a compaction
    rebuild so a cached window stays byte-identical to a fresh replay.
    """

    directory: Path
    history: list[AgentMessage] = field(default_factory=list)
    render: list[Any] = field(default_factory=list)
    #: The newest replayed compaction's ``first_kept_entry_id``: the journal entry
    #: ``history`` begins at, and therefore the boundary the scroll-back archive
    #: (:func:`journal_rows_older_than`) pages below. ``None`` when the replay
    #: reaches the journal's first row — there is then nothing behind it to page.
    #: Kept here rather than re-derived by scanning the file: the fold has already
    #: located this row, and a second scan would be a second answer to one question.
    keep_start_id: str | None = None
    #: Whether the entries this fold read were the journal FROM ITS FIRST ROW.
    #: Two answers ride on this one fact, and both are wrong in the same way when
    #: it is assumed rather than known:
    #:
    #: - :func:`_replay` decides ``keep_start_id`` from it. The boundary's index
    #:   being 0 means "the journal starts here" only if the read started at the
    #:   journal's start; on a SUFFIX fold (lane T3's bounded read) an index of 0
    #:   just means the retained window happens to open the chunk, and answering
    #:   ``None`` there disables the archive for a conversation that still has
    #:   everything below it on disk.
    #: - :func:`journal_rows_older_than` reads the prune map from it. A
    #:   whole-file fold's map covers every row; a suffix fold's covers only the
    #:   window, and a page served with the wrong map shows tool output the live
    #:   fold had blanked.
    #:
    #: Set by :meth:`DurableFoldCache._rebuild`, from the fact the READ reports:
    #: :attr:`ReplaySuffix.reached_bof`, true only when the backward walk consumed
    #: the chunk holding the journal's first row. It used to be the caller's to
    #: declare — when the only reader read the whole file, the answer was always
    #: True and a caller could honestly say so. A bounded window is where the
    #: question first has a real answer, so it is derived where the read happens
    #: instead of being asked for (review round 9's fix, round 10's MINOR-10-1).
    #: Every reader of this field degrades to the honest answer.
    scan_from_bof: bool = True
    prunes: dict[str, _JournalPrune] = field(default_factory=dict)
    #: Transcript entries consumed so far. Not read by the fold itself — it is
    #: the cheap invariant that says the incremental cursor and the file agree,
    #: which the cache tests assert against a full re-parse. After the windowed
    #: cold fold it counts the rows the fold CONSUMED (the replayed window, then
    #: whatever the tail read appended), never the journal's total.
    entry_count: int = 0
    #: Bytes of journal the cold fold last READ, for the caller's own evidence
    #: and for the tests that have to prove the read was bounded (the walk's
    #: granularity is a chunk, so a row count cannot show it). Not a contract:
    #: nothing in the fold consults it. Mirrors ``ReplaySuffix.bytes_read``.
    window_bytes: int = 0
    #: Ids of message entries journalled from a harness aside, accumulated as
    #: entries stream in. The INCREMENTAL fold has no journal in hand, so
    #: without this it could not resolve preserved-turn provenance and would
    #: disagree with the full rebuild on a legacy marker. An earlier revision
    #: asserted in a comment that a legacy marker "reaches this path only
    #: through the full rebuild" — true in practice, enforced by nothing, and
    #: forced onto the incremental path the fold leaked an injection. Carrying
    #: the ids makes the two paths agree by construction instead.
    injection_ids: set[str] = field(default_factory=set)
    #: Ids of the history messages the newest compaction INJECTED at the head of
    #: ``history`` (its marker, the preserved user turns re-served under their
    #: original ids, the carried tier) rather than replayed from the kept window.
    #: The forward history cursor (``daemon._forward_page``) reads it: those rows
    #: sit at the render's head but are journal rows from BELOW the cut, so a
    #: forward read anchored on one would splice older rows after it as if they
    #: were newer. Empty when no compaction was replayed.
    prefix_ids: frozenset[str] = frozenset()
    #: Newest-wins custom-entry details by type, mirroring the store's
    #: ``latest_custom``. The durable projection reads the subagent roster and
    #: a child's todo snapshot from here instead of re-parsing transcripts.
    latest_customs: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Newest turn-supplement row per ANCHOR (memo §3.1 row 18): the durable half
    #: of the projection's sibling ``supplements`` map (``mobile/projection.py``),
    #: collected from the fold window and every later append. Keep-newest by
    #: ``version`` -- a replay cannot roll a reader back. Window-scoped by
    #: construction: a row above the fold's window is above the phone's
    #: transcript tail too, and the runtime read op (``supplements_for``) serves
    #: the mounted-anchor case on demand.
    supplements: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Entry ids of message rows opening a new execution invocation (derived
    #: from journal ``attention_started`` markers, including the
    #: ``opener == "job_result"`` preceding-entry rule) so ``_fold`` stamps
    #: sparse ``invocation_start=True`` identically on rebuild and tail append.
    invocation_start_ids: set[str] = field(default_factory=set)
    #: True when the tail scan ended on an ``attention_started`` marker whose
    #: opening paintable message has not yet been appended.
    pending_invocation_start: bool = False
    offset: int = 0
    fingerprint: _FileFingerprint | None = None
    #: True when ``render`` matches a plain ``fold_messages_to_entries(history)``
    #: (no peer-cycle display records and no >8 KiB tool-output truncation), so
    #: ``_durable_projection`` can cap ``render`` directly instead of folding twice.
    render_matches_plain_fold: bool = False
    #: Value of ``cross_session_hidden()`` active when ``render`` was built (or
    #: ``None`` if a toggle raced the fold); ``_durable_projection`` reuses
    #: ``render`` only when this matches the current visibility setting.
    render_hide_cross: bool | None = None
    #: Cached capped fold output for ``_durable_projection``, keyed by
    #: ``(fingerprint, hide_cross_session)`` so warm opens/reconnects avoid
    #: re-running ``ProjectionFold.fold_history`` and roster construction.
    capped_key: tuple[_FileFingerprint | None, bool] | None = None
    capped_transcript: list[Any] | None = None
    capped_has_older: bool = False
    capped_head_pinned: bool = False
    capped_opener_absent: bool = False
    roster_fingerprint: _FileFingerprint | None = None
    roster_rows: list[Any] | None = None
    #: Monotonic timestamp of the most recent cache access, for idle TTL eviction.
    last_accessed: float = field(default_factory=time.monotonic)
    #: Serializes rebuilds of THIS session; concurrent opens of one session pay
    #: one fold, not one per caller.
    lock: threading.Lock = field(default_factory=threading.Lock)


class DurableFoldCache:
    """Bounded LRU of :class:`DurableFoldState`, keyed by session directory."""

    def __init__(
        self,
        max_entries: int = MAX_DURABLE_FOLD_CACHE,
        *,
        idle_ttl_s: float = DURABLE_FOLD_IDLE_TTL_S,
    ) -> None:
        self._max_entries = max_entries
        self._idle_ttl_s = max(0.0, float(idle_ttl_s))
        self._states: OrderedDict[str, DurableFoldState] = OrderedDict()
        self._lock = threading.Lock()

    def _evict_idle_locked(self, now: float) -> int:
        ttl = self._idle_ttl_s
        if ttl <= 0.0 or not self._states:
            return 0
        # Never evict an entry whose rebuild lock is held by another thread, or
        # a concurrent ``load()`` would allocate a duplicate state and bypass
        # single-flight folding.
        expired = [
            key
            for key, state in self._states.items()
            if (now - state.last_accessed) >= ttl and not state.lock.locked()
        ]
        for key in expired:
            self._states.pop(key, None)
        return len(expired)

    def sweep_idle(self, *, now: float | None = None) -> int:
        """Evict cached folds idle for at least ``idle_ttl_s`` seconds."""
        stamp = time.monotonic() if now is None else now
        with self._lock:
            return self._evict_idle_locked(stamp)

    def get(self, directory: Path) -> DurableFoldState:
        """The fold state for ``directory``, LRU-touched and created if new."""
        key = str(directory)
        now = time.monotonic()
        with self._lock:
            self._evict_idle_locked(now)
            state = self._states.get(key)
            if state is not None:
                state.last_accessed = now
                self._states.move_to_end(key)
                return state
            state = DurableFoldState(directory=directory, last_accessed=now)
            self._states[key] = state
            while len(self._states) > self._max_entries:
                self._states.popitem(last=False)
            return state

    def invalidate(self, directory: Path) -> None:
        with self._lock:
            self._states.pop(str(directory), None)

    def invalidate_all(self) -> None:
        """Drop every cached fold — the invalidation a flag change needs.

        ``load`` re-derives ``render`` only when the transcript GROWS (or the
        file's inode moves); the display flags are not part of that
        fingerprint, so a cross-process ``display.*`` write must drop the
        states outright or the phone's scroll-back pages keep serving the
        pre-flip rows until an unrelated append (design review round 1 on
        #1746, D2). The next open of each session pays one full fold — the
        accepted cost of a config change, which is rare.
        """
        with self._lock:
            self._states.clear()

    def load(self, directory: Path) -> DurableFoldState:
        """Fold state brought current with the file on disk.

        The common path reads only the bytes appended since the last load;
        rotation (``compact_file``) or a failed incremental repair falls back
        to a rebuild, which reads the REPLAYED WINDOW rather than the whole file
        (:meth:`_rebuild`) — and reports whether that window reached the
        journal's first row, which the archive reads as
        :attr:`DurableFoldState.scan_from_bof`."""
        state = self.get(directory)
        with state.lock:
            try:
                # A compressed transcript folds from its materialised copy: the
                # bytes are the same journal, so the offsets and the inode-keyed
                # incremental path keep their meaning, and a cache copy that is
                # re-made simply reads as a new inode (a rebuild, never a wrong
                # fold).
                from local_operator.session import compression

                path = compression.transcript_for_read(directory)
                if path is None:
                    self.invalidate(directory)
                    raise FileNotFoundError(compression.plain_path(directory))
                try:
                    stat = os.stat(path)
                except OSError:
                    # The file vanished (retention sweep, manual cleanup): the
                    # session has no history to serve. Reset so a re-created file
                    # is not read against a stale cursor.
                    self.invalidate(directory)
                    raise FileNotFoundError(path)
                fingerprint = _FileFingerprint(
                    inode=stat.st_ino, size=stat.st_size, mtime=stat.st_mtime
                )
                previous = state.fingerprint
                if previous is not None and fingerprint.inode == previous.inode:
                    if fingerprint.size == previous.size:
                        return state  # nothing appended; the cache IS the file
                    if fingerprint.size > previous.size:
                        try:
                            if self._apply_tail(state, path, fingerprint):
                                return state
                        except Exception:  # noqa: BLE001 — a bad tail must not 500 the route
                            logger.exception(
                                "durable fold: incremental read failed for %s; rebuilding",
                                directory,
                            )
                # New file, shrunk file, or failed increment: full rebuild.
                self._rebuild(state, path, fingerprint)
                return state
            finally:
                state.last_accessed = time.monotonic()

    # -- internals -----------------------------------------------------------

    def _apply_tail(
        self, state: DurableFoldState, path: Path, fingerprint: _FileFingerprint
    ) -> bool:
        """Consume the bytes appended since the last load. False = rebuild.

        Returns False (rather than raising) whenever the tail cannot be folded
        in place — the caller's full rebuild is always correct, so an
        incremental shortcut never gets to trade correctness for speed.
        """
        with path.open("rb") as handle:
            handle.seek(state.offset)
            data = handle.read(fingerprint.size - state.offset)
        if not data.endswith(b"\n"):
            # A writer may be mid-line when we read (appends are whole lines +
            # fsync, but the read can race the write). Consume only complete
            # lines; the fragment is picked up on the next load.
            cut = data.rfind(b"\n")
            if cut < 0:
                return True  # nothing complete yet; keep the cursor
            data = data[: cut + 1]
        consumed = len(data)
        new_entries: list[TranscriptEntry] = []
        for line in data.decode("utf-8", "replace").splitlines():
            if not line.strip():
                continue
            entry = TranscriptEntry.from_json(line)
            if entry is not None:
                new_entries.append(entry)
        if not new_entries:
            state.offset += consumed
            state.fingerprint = fingerprint
            return True

        # Replay-affecting tail events are folded in place below; anything the
        # in-place rules cannot express defers to the caller's full rebuild.
        rebuild_render = False
        for entry in new_entries:
            if entry.type == ENTRY_MESSAGE:
                if entry.payload.get("kind") == CUSTOM_KIND_CUSTOM and entry.payload.get(
                    "custom_type"
                ):
                    # Same predicate as ``_journal_injection_ids``, applied
                    # incrementally so a later marker on this path sheds exactly
                    # what the full rebuild would.
                    state.injection_ids.add(entry.id)
                if state.pending_invocation_start:
                    action = _durable_invocation_entry_action(entry)
                    if action == "stamp":
                        state.invocation_start_ids.add(entry.id)
                        state.pending_invocation_start = False
                    elif action == "clear":
                        state.pending_invocation_start = False
                message = _entry_to_message(entry, _attachments(state.directory))
                if message is None:
                    continue
                notice = state.prunes.get(entry.id)
                if notice is not None and isinstance(message, Message):
                    _apply_prune_to(message, notice)
                state.history.append(message)
                rebuild_render = True
            elif entry.type == ENTRY_PRUNE:
                target = entry.payload.get("target")
                if not target:
                    continue
                key = str(target)
                notice = _merge_prune_value(state.prunes.get(key), _prune_value(entry))
                state.prunes[key] = notice
                # Blank the cached message the live session already blanked, so
                # the render rebuilt below matches a fresh replay byte for byte.
                for message in state.history:
                    if message.id == key and isinstance(message, Message):
                        _apply_prune_to(message, notice)
                        break
                rebuild_render = True
            elif entry.type == ENTRY_COMPACTION:
                if not _rebuild_history_after_compaction(state, entry):
                    return False
                kept_ids = {m.id for m in state.history}
                state.invocation_start_ids.intersection_update(kept_ids)
                rebuild_render = True
            elif entry.type == ENTRY_CUSTOM:
                # Replay ignores custom entries; the durable projection reads a
                # few newest-wins snapshots (roster, todo) that the store
                # exposes via ``latest_custom``. Track them here so a cached
                # session never re-parses for them.
                custom_type = entry.payload.get("custom_type")
                if custom_type == "attention_started":
                    opener, input_count = _attention_started_opener(entry)
                    if opener == "job_result":
                        target_id = _preceding_job_result_message_id(
                            state.history,
                            already_stamped=state.invocation_start_ids,
                            max_back=input_count,
                        )
                        if target_id is not None:
                            state.invocation_start_ids.add(target_id)
                            state.pending_invocation_start = False
                            rebuild_render = True
                        else:
                            state.pending_invocation_start = True
                    else:
                        state.pending_invocation_start = True
                # Bookkeeping paints no row, but its independently validated
                # display proof can change an already-loaded idle disclosure.
                if custom_type == "frontend_peer_cycle_display_v1":
                    rebuild_render = True
                if custom_type in _TRACKED_CUSTOM_TYPES:
                    state.latest_customs[str(custom_type)] = dict(entry.payload.get("details", {}))
                if custom_type == SUPPLEMENT_CUSTOM_TYPE:
                    details = entry.payload.get("details")
                    if isinstance(details, dict):
                        _track_supplement(state.supplements, details)
        if rebuild_render:
            from local_operator.cross_session import cross_session_hidden

            hide_before = cross_session_hidden()
            state.render = _fold(
                state.history,
                state.directory,
                invocation_start_message_ids=state.invocation_start_ids,
            )
            hide_after = cross_session_hidden()
            state.render_matches_plain_fold = _render_matches_plain_fold(state.render)
            state.render_hide_cross = hide_before if hide_before == hide_after else None
            state.capped_key = None
            state.capped_transcript = None
        state.roster_fingerprint = None
        state.roster_rows = None
        state.entry_count += len(new_entries)
        state.offset += consumed
        state.fingerprint = fingerprint
        return True

    def _rebuild(self, state: DurableFoldState, path: Path, fingerprint: _FileFingerprint) -> None:
        """Fold from the journal's REPLAYED WINDOW, not from the whole file.

        This used to be the pre-cache behaviour run verbatim: read every row of
        the journal, parse it, and replay it. On the operator's store that is
        1229 ms for a 121 MB conversation and grows with the file, for a replay
        that only ever reads the rows after the latest compaction — the same
        argument (and the same reader) the desktop's cold attach already uses
        (:func:`read_replay_suffix`, 11-130 ms on those files).

        WHY THE SHARED READER RATHER THAN A SECOND SUFFIX WALK: the stop rule
        here has to be the desktop's, byte for byte — the newest compaction's
        ``first_kept_entry_id`` must be in hand before the replay may cut, and a
        journal with no compaction has no boundary to stop at, so the honest
        answer there is the whole file (which is what this reader returns). Two
        implementations of that rule is exactly how the phone's notion of "what
        the model still sees" drifts from the desktop's.

        THE ROWS THE WINDOW DOES NOT CONTAIN are the other half of the change,
        and they are why this is not merely "parse less": it is the derived
        state (the subagent roster, the todo snapshot) whose rows are written
        once and then live far above the cut — the roster's legacy row is inside
        the window on 0 of the 40 largest real journals, its newest occurrence
        sat 32-670 ms of backward scan away. The rule for seeding it is the one
        the cold facet already applies in
        ``AttachedSession._restore_cold_subagents``: the SIDECAR is the roster's
        own store and the fresher of the two, so it wins when it is there; only
        a session that has none pays a backward lookup for the transcript row.
        Anything the window already carried costs nothing at all.

        TWO FACTS THE WINDOW HAS TO REPORT, both of them lane T2's, and they are
        the two answers ``at_bof`` below stands for: where the archive's cut is
        (``_replay``'s ``keep_start_id``) and whether the prune map can be
        trusted as the file's own (``scan_from_bof``). This reader used to be
        handed the fact by its caller, which read the whole file and therefore
        always said ``True``; a bounded window is where the question first has a
        real answer, so it is derived from the read itself rather than asked for.
        """
        # Sorted, so the tuple a reader sees is deterministic rather than
        # whatever order a frozenset happened to iterate in.
        suffix = read_replay_suffix(
            state.directory, opportunistic_types=tuple(sorted(_TRACKED_CUSTOM_TYPES))
        )
        entries = list(suffix.entries)
        state.window_bytes = suffix.bytes_read
        # THE READER'S OWN FACT, CARRIED RATHER THAN INFERRED. Two answers turn on
        # it: this fold's boundary (``_replay``'s ``keep_start_id``, the archive's
        # cut) and whether the prune map is the FILE's own (``scan_from_bof``,
        # which ``_journal_page`` reads to decide whether the archive must rebuild
        # it from the journal before serving a page — a prune marker sits ABOVE
        # the row it blanks, so a windowed fold that served its own map would hand
        # the phone output the live fold had hidden).
        #
        # ``reached_bof`` is true only when the backward walk consumed the chunk
        # at offset 0, i.e. the file's own first row was in hand; a journal with no
        # compaction to stop at walks all the way, a bounded window does not.
        #
        # NOT A BYTE-SPAN COMPARISON, and this comment used to make the argument
        # for exactly the wrong one. ``suffix.bytes_read >= fingerprint.size``
        # compares a span the READER measured at its own EOF against a size
        # ``load`` stat'ed earlier, so a file that GREW in between inflates the
        # left side: for growth G the test becomes ``chunk_start <= G``, which a
        # window that stopped short satisfies as soon as it stopped within G bytes
        # of the start. That answers True while the walk never reached the file's
        # beginning — the non-conservative direction, and the one that matters
        # here, because True tells the archive to trust a map that is incomplete
        # by construction (review round 9, MAJOR-9-1).
        at_bof = suffix.reached_bof
        # ``opportunistic_types`` never gates the scan (a type that may
        # legitimately be absent must not, see ``read_replay_suffix``), so this
        # is the free half: snapshots the window already passed.
        latest_customs: dict[str, dict[str, Any]] = {
            name: dict(details)
            for name, details in suffix.checkpoints.items()
            if name in _TRACKED_CUSTOM_TYPES
        }
        roster = _read_roster_sidecar(state.directory)
        if roster is not None:
            latest_customs[ROSTER_CUSTOM_TYPE] = roster
        elif fingerprint.size <= _TRANSCRIPT_LOOKUP_MAX_BYTES:
            # Only the ROSTER goes back into the journal. It is the one tracked
            # type with a consumer (``daemon._durable_projection`` reads it to
            # rebuild the child rows), and a session with no sidecar is a legacy
            # one whose roster row sits near the head of the journal — written
            # once, before the sidecar existed — so nothing nearer than a
            # backward scan can answer it. That scan is now a BYTE scan (see
            # ``_TRANSCRIPT_LOOKUP_MAX_BYTES``), which is why the ceiling is a
            # sanity bound rather than a population filter: QA round 1 (Q1) caught
            # the 32 MiB line losing a legacy roster on a 35.5 MB journal, and a
            # served roster is worth 66 ms of one-off scanning on the two journals
            # out of this store's forty that have no sidecar at all.
            #
            # THE TODO SNAPSHOT DELIBERATELY DOES NOT, and that is a trade rather
            # than an oversight. It IS harvested from the window whenever the
            # window passes it (17 of the 40 largest real journals); beyond that
            # nothing reads the entry: the daemon's durable projection reads the
            # roster only, and a child's todos come from ``CustomSnapshotCache``.
            # The scan costs O(distance) in the common case — measured 340 ms on
            # a 5.9 MB fixture where the row does not exist at all, i.e. work paid
            # on every cold open to fill a field no caller reads. A future
            # consumer of it needs a bounded reader of its own; this comment is
            # the hand-off.
            entry = read_latest_custom_entry(state.directory, ROSTER_CUSTOM_TYPE)
            if entry is not None:
                # Newest-wins, exactly as ``Transcript.latest_custom`` answers it
                # (same predicate, same projection) — one backward scan, not a
                # second full parse.
                latest_customs[ROSTER_CUSTOM_TYPE] = dict(entry.payload.get("details", {}))
        else:
            logger.debug(
                "durable fold: %s is too large to scan for a roster row",
                state.directory,
            )

        state.injection_ids = _journal_injection_ids(entries)
        state.history, state.keep_start_id, state.prefix_ids = _replay_with_prefix(
            entries, at_bof=at_bof, directory=state.directory
        )
        state.scan_from_bof = at_bof
        inv_ids, pending_inv = _scan_invocation_start_entry_ids(entries)
        kept_ids = {m.id for m in state.history}
        state.invocation_start_ids = inv_ids & kept_ids
        state.pending_invocation_start = pending_inv
        from local_operator.cross_session import cross_session_hidden

        hide_before = cross_session_hidden()
        state.render = _fold(
            state.history,
            state.directory,
            invocation_start_message_ids=state.invocation_start_ids,
        )
        hide_after = cross_session_hidden()
        state.render_matches_plain_fold = _render_matches_plain_fold(state.render)
        state.render_hide_cross = hide_before if hide_before == hide_after else None
        state.capped_key = None
        state.capped_transcript = None
        state.roster_fingerprint = None
        state.roster_rows = None
        state.prunes = _collect_durable_prunes(entries)
        state.latest_customs = latest_customs
        supplements: dict[str, dict[str, Any]] = {}
        for entry in entries:
            if entry.type != ENTRY_CUSTOM:
                continue
            if entry.payload.get("custom_type") != SUPPLEMENT_CUSTOM_TYPE:
                continue
            details = entry.payload.get("details")
            if isinstance(details, dict):
                _track_supplement(supplements, details)
        state.supplements = supplements
        # The rows this fold actually consumed. It is still the cursor/file
        # agreement invariant (the incremental path adds to it), but it now
        # counts the WINDOW rather than the file — asserting equality with the
        # file's line count would be asserting the whole-file read back.
        state.entry_count = len(entries)
        state.offset = fingerprint.size
        state.fingerprint = fingerprint


def _track_supplement(held: dict[str, dict[str, Any]], details: dict[str, Any]) -> None:
    """Keep-newest one supplement row per anchor, by ``version``.

    The same reader rule every surface applies (``contract.newest_per_anchor``,
    ties to the later row): a row whose anchor/version is malformed is skipped,
    never coerced, so one odd line cannot cost the map its other anchors. Shared
    by the fold's two paths (fresh window and incremental append) so they cannot
    disagree about what "newest" means.
    """
    anchor = details.get("anchor")
    version = details.get("version")
    if not isinstance(anchor, str) or not isinstance(version, int) or isinstance(version, bool):
        return
    current = held.get(anchor)
    if current is None or version >= int(current.get("version") or 0):
        held[anchor] = dict(details)


def _replay(
    entries: list[TranscriptEntry], *, at_bof: bool = True
) -> tuple[list[AgentMessage], str | None]:
    """:func:`_replay_with_prefix` without the prefix ids (the shape existing
    callers and tests read)."""
    history, keep_start_id, _prefix_ids = _replay_with_prefix(entries, at_bof=at_bof)
    return history, keep_start_id


def _replay_with_prefix(
    entries: list[TranscriptEntry], *, at_bof: bool = True, directory: Path | None = None
) -> tuple[list[AgentMessage], str | None, frozenset[str]]:
    """``Transcript.build_llm_history`` semantics over parsed entries.

    The third value is the ids of the injected compaction prefix
    (:attr:`DurableFoldState.prefix_ids`), taken here because this is the one
    place the prefix exists as its own list.

    Kept beside the cache rather than reused THROUGH a ``Transcript`` instance
    because constructing one mkdirs, takes an asyncio lock, and retains the raw
    entries — everything this module exists to avoid. The semantics are the
    contract: latest compaction wins, preserved user turns re-injected
    verbatim, prunes applied last.

    Returns the replayed history and the id of the journal entry it begins at
    (``None`` when that is the journal's own first row). The second value is the
    scroll-back archive's boundary and has to come from HERE: ``start`` is where
    the newest compaction's window opens, and any second derivation of it in the
    archive reader would be a second answer to one question.
    """
    compaction_index: int | None = None
    for i in range(len(entries) - 1, -1, -1):
        if entries[i].type == ENTRY_COMPACTION:
            compaction_index = i
            break

    start = 0
    keep_start_id: str | None = None
    prefix: list[AgentMessage] = []
    if compaction_index is not None:
        compaction = entries[compaction_index]
        prefix = _compaction_prefix(compaction, _journal_injection_ids(entries))
        first_kept_id = compaction.payload.get("first_kept_entry_id")
        if first_kept_id is None:
            start = compaction_index + 1
        else:
            for i in range(len(entries)):
                if entries[i].id == first_kept_id:
                    start = i
                    break
            else:
                # Mirror ``build_llm_history``: replaying too much is
                # recoverable at the next compaction; silent amnesia is not.
                logger.error(
                    "durable fold: first_kept_entry_id %s not found; replaying full history",
                    first_kept_id,
                )
                start = 0
        # The boundary is the row the kept window OPENS at. A compaction with no
        # rows left below it opens at the compaction row itself, so the archive
        # still knows which line everything older than the window sits behind.
        boundary = start if start < len(entries) else compaction_index
        if boundary > 0 or not at_bof:
            keep_start_id = entries[boundary].id

    prunes = _collect_durable_prunes(entries)
    out: list[AgentMessage] = list(prefix)
    for entry in entries[start:]:
        if entry.type != ENTRY_MESSAGE:
            continue
        message = _entry_to_message(entry, _attachments(directory))
        if message is None:
            continue
        notice = prunes.get(entry.id)
        if notice is not None and isinstance(message, Message):
            _apply_prune_to(message, notice)
        out.append(message)
    return out, keep_start_id, frozenset(message.id for message in prefix)


def _compaction_prefix(
    compaction: TranscriptEntry,
    injection_ids: Container[str] | None = None,
) -> list[AgentMessage]:
    """The marker summary, preserved user turns and the carried tier, exactly
    as ``build_llm_history`` injects them (see its docstring for why the turns
    ride the payload verbatim).

    ``injection_ids`` carries the same journal-resolved provenance the
    transcript read path uses. It is a parameter rather than something derived
    here because the fold's incremental rebuild has only the new entry in hand,
    not the journal — see the note at its call site for why passing ``None``
    there is correct rather than a gap.

    The marker itself comes from the transcript module's own
    ``_compaction_marker`` rather than being built here: that helper stamps
    ``id=entry.id``, and a locally built copy that let pydantic mint a uuid made
    the phone disagree with every other surface about which row it was holding.
    It was not cosmetic — the web client pages history with the id of its OLDEST
    row, so a marker id that changed on every fold made the cursor unresolvable
    and stopped scroll-back dead at the compaction for any session whose render
    was short enough to start with the marker.
    """
    prefix: list[AgentMessage] = [_compaction_marker(compaction)]
    preserved_turns = compaction.payload.get("preserved_user_turns") or ()
    if preserved_turns:
        from local_operator.compaction.cutpoint import (
            preserved_turn_payload,
            replay_preserved_turns,
        )

        # THE shared helper, not a copy of it: the mobile fold and a resumed
        # session must agree message for message, and three hand-kept copies of
        # this logic is where a later fix lands in two places out of three.
        preserved_turns = replay_preserved_turns(compaction.payload, injection_ids)

        for turn in preserved_turns:
            message = Message.user(str(turn.get("text", "")))
            turn_id = turn.get("id")
            if isinstance(turn_id, str) and turn_id:
                message.id = turn_id
            message.provider_payload = preserved_turn_payload(turn)
            prefix.append(message)
    # The carried tier comes from the SAME renderer the live commit and the
    # transcript replay use; a third hand-kept copy is where a later fix lands
    # in two places out of three. It sits after the verbatim turns and before
    # the kept window, on every path.
    from local_operator.compaction.carry import (
        CARRIED_ASKS_KEY,
        CARRIED_DECISIONS_KEY,
        render_carried_tier,
    )

    if compaction.payload.get(CARRIED_ASKS_KEY) or compaction.payload.get(CARRIED_DECISIONS_KEY):
        carried = render_carried_tier(
            compaction.payload.get(CARRIED_ASKS_KEY),
            compaction.payload.get(CARRIED_DECISIONS_KEY),
        )
        if carried is not None:
            prefix.append(carried)
    return prefix


def _rebuild_history_after_compaction(state: DurableFoldState, entry: TranscriptEntry) -> bool:
    """Fold a tail compaction into the cached history without re-reading.

    The live session compacts exactly the window this cache replays, so the
    new marker's ``first_kept_entry_id`` resolves inside ``state.history``;
    when it does not (a dropped malformed line, a converter-minted id) the
    caller falls back to a full rebuild — the same direction
    ``build_llm_history`` chooses when it logs this edge.
    """
    # Provenance comes from ``state.injection_ids``, accumulated as entries
    # streamed in, because this path has no journal to scan. The previous
    # revision passed nothing and justified it by asserting that a legacy
    # marker could only arrive via the full rebuild. That was an unverified
    # structural claim of exactly the kind this PR exists to remove: nothing
    # enforced it, and driven onto this path directly the fold leaked an
    # injection and disagreed with the full rebuild. Now both paths resolve
    # from the same predicate, so they agree by construction.
    prefix = _compaction_prefix(entry, state.injection_ids)
    first_kept_id = entry.payload.get("first_kept_entry_id")
    kept: list[AgentMessage] = []
    if first_kept_id is not None:
        index = next((i for i, m in enumerate(state.history) if m.id == first_kept_id), None)
        if index is None:
            return False
        kept = state.history[index:]
        # The scroll-back archive boundary moves with the newest window, and it
        # moves HERE too: a compaction that arrives on the tail path (a live
        # session compacting while the phone is attached) leaves the cached
        # history beginning at the new marker, so anything that still read the
        # old boundary would page rows the render already holds. ``index > 0``
        # is the same condition ``_replay`` uses — a window that opens at the
        # history's own first row dropped nothing, so the boundary it had is
        # still the right one — and it needs the same qualification that reading
        # carries: "the history's own first row" means the JOURNAL's first row
        # only while the fold began there (``state.scan_from_bof``), which a
        # bounded suffix read does not.
        if index > 0 or not state.scan_from_bof:
            state.keep_start_id = str(first_kept_id)
    # Prunes journalled before this marker already shaped the kept window;
    # re-apply the map so a kept message blanked by an older prune stays
    # blanked (idempotent — same notice, same result).
    for message in kept:
        notice = state.prunes.get(message.id)
        if notice is not None and isinstance(message, Message):
            _apply_prune_to(message, notice)
    state.history = [*prefix, *kept]
    state.prefix_ids = frozenset(message.id for message in prefix)
    return True


def _apply_prune_to(message: Message, notice: _JournalPrune) -> None:
    """Apply either a text prune notice or a structured replacement dict."""
    _apply_prune(message, notice)


def _attention_started_opener(entry: TranscriptEntry) -> tuple[str, int]:
    details = entry.payload.get("details") if isinstance(entry.payload, Mapping) else None
    if not isinstance(details, Mapping):
        return ("", 1)
    opener = str(details.get("opener") or "")
    raw_count = details.get("input_count")
    count = (
        raw_count
        if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count >= 1
        else 1
    )
    return (opener, count)


def _durable_invocation_entry_action(entry: TranscriptEntry) -> str:
    """Classify one ``ENTRY_MESSAGE`` for mobile ``invocation_start`` tracking.

    Unlike desktop (where tool rows project from ``role="tool"`` entries),
    ``fold_messages_to_entries`` emits tool rows from the ``role="assistant"``
    message's ``tool_calls`` list — so an assistant message carrying non-quiet
    tool calls IS a stamp target here (and ``fold_messages_to_entries`` stamps
    the first emitted prose or tool row for that message id).
    """
    from local_operator.harness.hub_receipts import hub_receipt_marker
    from local_operator.harness.rows import (
        is_harness_chrome,
        is_harness_injection,
        is_quiet_turn_name,
    )

    payload = entry.payload if isinstance(entry.payload, Mapping) else {}
    if payload.get("kind") == CUSTOM_KIND_CUSTOM:
        ctype = str(payload.get("custom_type") or "")
        details = payload.get("details")
        details_map = details if isinstance(details, Mapping) else {}
        if ctype == "wake_prompt":
            if details_map.get("hidden") is True or details_map.get("wake_catchup"):
                return "skip"
            return "stamp" if str(details_map.get("text") or "").strip() else "skip"
        if ctype == "hub_message":
            if str(details_map.get("actor") or "").strip() == "operator":
                return "clear"
            body = str(details_map.get("body") or details_map.get("text") or "").strip()
            return "stamp" if body else "skip"
        if ctype == "peer_message":
            return "stamp" if str(details_map.get("body") or "").strip() else "skip"
        if ctype in ("job_result", "monitor_prompt", "team_bridge_message"):
            return "stamp"
        return "skip"

    role = str(payload.get("role") or "")
    if role == "user":
        hub = hub_receipt_marker(payload)
        if hub is not None:
            return "clear" if str(hub.get("actor") or "").strip() == "operator" else "stamp"
        if is_harness_injection(payload):
            return "skip"
        content = payload.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                    if is_harness_chrome(block["text"]):
                        return "skip"
        return "clear"
    if role == "assistant":
        content = payload.get("content")
        has_text = False
        if isinstance(content, str):
            has_text = bool(content.strip())
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping) and block.get("type") in (None, "text"):
                    txt = block.get("text")
                    if isinstance(txt, str) and txt.strip():
                        has_text = True
                        break
        if has_text:
            return "stamp"
        tool_calls = payload.get("tool_calls")
        if isinstance(tool_calls, list) and any(
            isinstance(tc, Mapping) and not is_quiet_turn_name(str(tc.get("name") or ""))
            for tc in tool_calls
        ):
            return "stamp"
        return "skip"
    return "skip"


def _preceding_job_result_message_id(
    history: Sequence[AgentMessage],
    *,
    already_stamped: AbstractSet[str],
    max_back: int = 1,
) -> str | None:
    """Earliest contiguous preceding ``job_result`` id in ``history`` (bounded by ``max_back``)."""
    limit = max(1, max_back)
    idx = len(history) - 1
    found: str | None = None
    steps = 0
    while idx >= 0 and steps < limit:
        msg = history[idx]
        if getattr(msg, "custom_type", None) != "job_result" or msg.id in already_stamped:
            break
        found = msg.id
        idx -= 1
        steps += 1
    return found


def _scan_invocation_start_entry_ids(
    entries: Sequence[TranscriptEntry],
) -> tuple[set[str], bool]:
    """Derive message entry ids that open a new invocation from raw journal entries."""
    start_ids: set[str] = set()
    pending = False
    seen_messages: list[TranscriptEntry] = []
    for entry in entries:
        if entry.type == ENTRY_CUSTOM and entry.payload.get("custom_type") == "attention_started":
            opener, input_count = _attention_started_opener(entry)
            if opener == "job_result":
                limit = max(1, input_count)
                idx = len(seen_messages) - 1
                target_id: str | None = None
                steps = 0
                while idx >= 0 and steps < limit:
                    prev = seen_messages[idx]
                    if (
                        prev.payload.get("kind") != CUSTOM_KIND_CUSTOM
                        or prev.payload.get("custom_type") != "job_result"
                        or prev.id in start_ids
                    ):
                        break
                    target_id = prev.id
                    idx -= 1
                    steps += 1
                if target_id is not None:
                    start_ids.add(target_id)
                    pending = False
                    continue
            pending = True
            continue
        if entry.type != ENTRY_MESSAGE:
            continue
        if pending:
            action = _durable_invocation_entry_action(entry)
            if action == "stamp":
                start_ids.add(entry.id)
                pending = False
            elif action == "clear":
                pending = False
        seen_messages.append(entry)
    return start_ids, pending


def invocation_start_ids_for_session(session: Any) -> frozenset[str]:
    """Derive ``invocation_start_message_ids`` for a live session attach.

    ``session.history()`` carries ``ENTRY_MESSAGE`` rows only (no ``ENTRY_CUSTOM``
    ``attention_started`` markers). Reading the session's replay suffix (fast-pathed
    via ``custom_type_proven_absent``) aligns live mobile attaches
    (``serving.py``, ``tui_handle.py``) with cold durable opens (``daemon.py``) on
    non-``no_reply`` wakes, hidden wakes, and ``job_result`` invocations.
    """
    transcript = getattr(session, "transcript", None)
    if transcript is None:
        return frozenset()
    directory = getattr(transcript, "directory", None)
    if isinstance(directory, Path):
        if custom_type_proven_absent(directory, "attention_started"):
            return frozenset()
        try:
            suffix = read_replay_suffix(directory)
            if suffix.entries:
                start_ids, _pending = _scan_invocation_start_entry_ids(suffix.entries)
                return frozenset(start_ids)
        except OSError:
            pass
    entries_fn = getattr(transcript, "entries", None)
    if callable(entries_fn):
        try:
            raw_entries = entries_fn()
            if isinstance(raw_entries, Sequence):
                start_ids, _pending = _scan_invocation_start_entry_ids(raw_entries)
                return frozenset(start_ids)
        except Exception:  # noqa: BLE001 — best-effort attach parity
            return frozenset()
    return frozenset()


def _render_matches_plain_fold(rows: Sequence[Any]) -> bool:
    """Whether ``state.render`` (folded with ``session_id``) is byte-identical
    to a plain ``fold_messages_to_entries(history)`` (``session_id=None``).

    ``fold_messages_to_entries`` diverges under ``session_id`` in exactly two
    places: marking tool rows with >8 KiB output as ``text_complete=False``,
    and attaching ``peer_cycle`` records in ``row.details``. When neither
    occurred, ``_durable_projection`` can cap ``state.render`` directly without
    paying a second full fold pass.
    """
    return not any(
        "peer_cycle" in getattr(row, "details", ())
        or (getattr(row, "kind", None) == "tool" and not getattr(row, "text_complete", True))
        for row in rows
    )


def _fold(
    history: list[AgentMessage],
    directory: Path | None = None,
    *,
    invocation_start_message_ids: AbstractSet[str] = frozenset(),
) -> list[Any]:
    from local_operator.mobile.projection import fold_messages_to_entries

    if directory is None:
        return fold_messages_to_entries(
            history,
            invocation_start_message_ids=invocation_start_message_ids,
        )
    from local_operator.harness.peer_cycle_display import discover_records

    # Both indexed readers accept a directory: constructing Transcript here
    # would eagerly replay the whole journal just to obtain its path. Keep the
    # non-None proof source so projection still uses indexed record validation.
    # This also preserves read-only compressed-journal access (no restoration);
    # existing cold index builds and prune-map reads remain unchanged.
    records = discover_records(directory, history[-4096:], directory.name)
    return fold_messages_to_entries(
        history,
        session_id=directory.name,
        peer_cycle_display_records=records,
        proof_transcript=directory,
        invocation_start_message_ids=invocation_start_message_ids,
    )


#: Journal entries read per backward step of the archive walk. The reader's own
#: ceiling (``api_session_history`` clamps ``limit`` to 200) so the archive never
#: asks the file for more than the route could have served.
_ARCHIVE_READ_LIMIT = 200

#: Rows read NEWER than each page's anchor, used only to pair the page's newest
#: calls with the results that answer them (:func:`_pairing_messages`). A tool
#: result is written immediately after its call, so one message's fan-out covers
#: every realistic split; the cost is a bounded forward walk the reader already
#: performs for an anchored page.
_ARCHIVE_PAIRING_MARGIN = 64


def _row_group(row_id: str, known: Container[str]) -> str:
    """The message a rendered row belongs to, resolved against the page at hand.

    A message paints its own row first and then one row per tool call, so the
    rows of one message are ``<message id>`` plus ``<message id>:<call id>`` —
    which makes the group a PREFIX relationship, not a stripped key: two sibling
    calls (``m:call-2`` and ``m:call-3``) share a base but neither is a prefix of
    the other, and an entry id may itself contain a colon
    (``subagent-launch:<job>``), so neither "strip everything after the first
    colon" nor "strip the last segment" is right on its own.

    ``known`` IS THE ROWS BEING CUT *AND* THE JOURNAL ENTRY IDS READ ON THE WAY
    (on a multi-read page, every entry id seen so far — a superset of the page's
    own, which can only move a cut further back), and the entry ids are
    load-bearing rather than belt-and-braces: an assistant message with
    tool calls and NO TEXT paints no row of its own, only ``m:call-0``,
    ``m:call-1``, …, so ``m`` never appears among the row ids and every sibling
    would answer with its own id as its group. The cut could then land between
    siblings, and the cursor it handed over (``m:call-2``) resolves — one prefix
    down — to ``m``, which serves only rows OLDER than the message: the first
    siblings were never asked for again. Measured on a real journal, 25-572 such
    messages in each of the 12 largest, and 2-3 rows lost per walk on both a
    synthetic case and a real clone (review round 2, R2-1). A row whose message
    is in neither set keeps its OWN id as its group, and that stays the safe
    direction: the cut can only fall a row lower.
    """
    head = row_id
    while ":" in head:
        head = head.rsplit(":", 1)[0]
        if head in known:
            return head
    return row_id


def _cursor_candidates(row_id: str, *, message_prefix_first: bool = False) -> Iterator[str]:
    """The ids to try for a rendered row id used as a cursor or lookup key.

    A tool row's id is ``<message id>:<call id>``, and EITHER half can carry a
    colon of its own: ``harness/subagent.py`` mints ``subagent-launch:<job>``
    entries (13 of the 60 largest journals here name one as their newest
    ``first_kept_entry_id``), and real providers mint call ids shaped
    ``call_00_x7:06c08d4847``. So the id AS SERVED is tried first, then each
    prefix cut at a colon from the right, and the first one the reader can
    locate wins.

    Narrowing exactly ONCE was tried and is what this replaces: by the first
    colon it broke ``subagent-launch:<job>``, and by the last it broke
    ``m:call_00_X:hex`` (the cursor missed as given, the single narrowing named
    nothing, and the route answered ``([], False)`` — every older row gone,
    review round 2, R2-2). Each attempt costs the reader's own cursor lookup and
    nothing else, and the shapes that need a second attempt are rare (7 rows in
    one of the 150 largest journals).

    ``message_prefix_first`` is for a lookup whose target is a rendered TOOL row
    (``GET /entries/{id}/details``): ``<msg>:<call>`` is never a journal entry
    id unless the message id itself carries a colon, so the row id as served is a
    guaranteed byte-locator miss (one whole-journal byte scan) before the message
    prefix answers. Prefixes longest-first find the message id in one shot for
    the common shape and still find a colon-bearing message id
    (``subagent-launch:job:call`` -> ``subagent-launch:job``); the returned
    folded rows must contain the exact target row id anyway, so a prefix that
    names an ancestor message cannot answer for it. The id as served stays last
    as the fallback for callers that pass a real journal entry id.
    """
    prefixes: list[str] = []
    head = row_id
    while ":" in head:
        head = head.rsplit(":", 1)[0]
        prefixes.append(head)
    reasoning_message = row_id[3:] if row_id.startswith("rz-") else None
    if message_prefix_first:
        yield from prefixes
        if reasoning_message is not None:
            yield reasoning_message
        yield row_id
        return
    yield row_id
    yield from prefixes
    # A REASONING ROW'S ID CARRIES THE MESSAGE IT BELONGS TO. The live fold
    # mints ``rz-<message id>`` (``projection.py:_reasoning_row``) and reasoning
    # is never written to the journal at all, so a client holding one has a
    # cursor no journal row can ever match — it was answered as end-of-history,
    # which made the conversation's middle unreachable. That message IS a
    # journal row, and the fold renders it directly BELOW the reasoning row, so
    # the cursor resolves one journal position newer than the row the caller
    # holds: the page is exactly the rows older than the message, which is what
    # the caller lacks, and the caller's own rows de-dup.
    if reasoning_message is not None:
        yield reasoning_message


_PRUNE_LINE_NEEDLE = b'"type":"prune"'
#: Incremental prune-map cache keyed by ``(path, verify)``.
#: Each entry records the file's ``source_stamp`` ``(dev, ino, size, mtime_ns,
#: ctime_ns)``, the verified complete-line byte offset already scanned, and the
#: accumulated prune map up to that offset. Same-inode appends scan only the new
#: byte span ``[prev_offset, new_size)`` after verifying ``byte[prev_offset - 1]
#: == b"\n"``; inode replacement, truncation, same-size rewrite, or boundary
#: mismatch cleanly reset to a full BOF scan.
_PRUNE_CACHE_MAX = 8
#: Number of trailing prefix bytes verified ending at ``prev.offset`` before
#: resuming an incremental scan on the same inode. Always ends with ``b"\n"``
#: when ``offset > 0`` so same-inode prefix rewrites are rejected cleanly.
_PRUNE_PREFIX_WITNESS_BYTES = 64


@dataclass(frozen=True)
class _PruneCacheEntry:
    source: tuple[int, int, int, int, int]
    offset: int
    tail_witness: bytes
    prunes: dict[str, _JournalPrune]


_PRUNE_CACHE: OrderedDict[tuple[Path, bool], _PruneCacheEntry] = OrderedDict()
_PRUNE_CACHE_LOCK = threading.Lock()


def _journal_prunes(
    directory: Path, *, fallback: Mapping[str, _JournalPrune]
) -> Mapping[str, _JournalPrune]:
    """Every prune the journal carries, for a reader that folded only a window.

    A prune marker is written ABOVE the row it blanks, so a reader that folds a
    suffix — or pages backward — cannot see the prunes that apply to the rows it
    serves. Serving them unblended is a redaction failure: the phone paints the
    tool output the live fold had already hidden (measured on the merged tree, a
    pruned result over 1 MiB above the replay window came back verbatim). The
    TUI's audit window sidesteps this by reading the resident entries
    (``collect_prunes``); this reader is disk-based and stateless, so it makes
    one byte pass looking for the prune needle and parses only the lines that
    carry it, cached against the file's identity — so the
    pass happens once per file STATE, and an appending session gets a new state
    per append: on a live session this is per page, not once per session as an
    earlier version of this sentence implied.

    THE INCREMENTAL SHAPE, named here as the follow-up rather than done here:
    prune rows are append-only, so a cache keyed on ``(inode, size_scanned)``
    could scan only the new span and merge it into the map it already holds,
    which would make the pass once per session again without changing what the
    map means. Until then the full pass is what guarantees the redaction, and it
    is cheaper than the parse it replaced (a C-level needle scan, not a decode
    per row).

    ``fallback`` is the map the caller already holds — the fold's own, which is
    complete whenever the fold read the whole journal. It is what an unreadable
    file answers with: the walk's own read is about to fail on the same file, so
    refusing to page would trade a real answer for no answer.
    """
    from local_operator.session import compression

    path = compression.transcript_for_read(directory)
    try:
        if path is not None:
            return _read_journal_prunes(path, source_stamp(path.stat()), verify=False)
    except OSError:
        pass  # preserve the legacy cursor read's best-effort fallback
    return dict(fallback)


def _remember_journal_prune(
    prunes: dict[str, _JournalPrune], entry: TranscriptEntry, *, verify: bool
) -> None:
    target = entry.payload.get("target")
    if target:
        key = str(target)
        replacement = entry.payload.get("replacement")
        # Always preserve structured tool_calls_arguments replacements even on
        # verify=False scans so legacy cursor paging never blanks assistant prose.
        if isinstance(replacement, dict) and (
            verify or replacement.get("kind") == "tool_calls_arguments"
        ):
            value: _JournalPrune = replacement
        else:
            value = str(entry.payload.get("notice", ""))
        prunes[key] = _merge_prune_value(prunes.get(key), value)


def _store_prune_cache_entry(
    cache_key: tuple[Path, bool],
    entry: _PruneCacheEntry,
    *,
    only_if_advances: bool = False,
) -> None:
    """Persist ``entry`` in ``_PRUNE_CACHE``, maintaining bounded LRU eviction."""
    with _PRUNE_CACHE_LOCK:
        existing = _PRUNE_CACHE.get(cache_key)
        if (
            only_if_advances
            and existing is not None
            and existing.source[:2] == entry.source[:2]
            and existing.offset >= entry.offset
        ):
            _PRUNE_CACHE.move_to_end(cache_key)
            return
        _PRUNE_CACHE[cache_key] = entry
        _PRUNE_CACHE.move_to_end(cache_key)
        while len(_PRUNE_CACHE) > _PRUNE_CACHE_MAX:
            _PRUNE_CACHE.popitem(last=False)


def _read_journal_prunes(
    path: Path, source: tuple[int, int, int, int, int], *, verify: bool = True
) -> Mapping[str, _JournalPrune]:
    # The verified scan also accepts older whitespace layouts and reads full
    # replacements. Never bless the legacy scan's text-only map as that proof.
    cache_key = (path, verify)
    with _PRUNE_CACHE_LOCK:
        prev = _PRUNE_CACHE.get(cache_key)
        if prev is not None and prev.source == source and prev.offset == source[2]:
            _PRUNE_CACHE.move_to_end(cache_key)
            return prev.prunes

    prunes: dict[str, _JournalPrune] = {}
    complete_prunes: dict[str, _JournalPrune] = prunes
    start_offset = 0
    complete_offset = 0
    tail_witness = b""
    with path.open("rb") as handle:
        observed = source_stamp(os.fstat(handle.fileno()))
        target_size = observed[2]
        # Incremental scan ONLY on strict same-(st_dev, st_ino) growth past the
        # previous observed file size (``target_size > prev.source[2]``) AND an
        # exact prefix-tail byte witness match ending at ``prev.offset``.
        # Post-partial-tail truncations (``prev.offset < target_size < prev.source[2]``),
        # same-size rewrites, same-inode prefix rewrites, and inode rotations
        # all reset cleanly to a full BOF scan.
        if (
            prev is not None
            and prev.source[:2] == observed[:2]
            and 0 < prev.offset <= prev.source[2] < target_size
            and prev.tail_witness
            and prev.tail_witness.endswith(b"\n")
            and prev.offset >= len(prev.tail_witness)
        ):
            wlen = len(prev.tail_witness)
            handle.seek(prev.offset - wlen)
            if handle.read(wlen) == prev.tail_witness:
                start_offset = prev.offset
                complete_offset = prev.offset
                prunes = dict(prev.prunes)
                complete_prunes = prunes
                tail_witness = prev.tail_witness
            else:
                handle.seek(0)
        pos = start_offset
        while pos < target_size:
            raw = handle.readline()
            if not raw:
                break
            next_pos = pos + len(raw)
            if next_pos > target_size:
                # File grew past ``observed`` mid-read; stop at the verified
                # complete-line prefix rather than consuming an observed tail.
                break
            pos = next_pos
            is_complete = raw.endswith(b"\n")
            if not is_complete and complete_prunes is prunes:
                # Snapshot the map before applying any non-newline-terminated
                # trailing line so ``complete_offset`` stays paired with exact
                # complete-line redactions.
                complete_prunes = dict(prunes)
            if might_be_prune(raw) if verify else _PRUNE_LINE_NEEDLE in raw:
                entry = TranscriptEntry.from_json(
                    raw.decode("utf-8", errors="replace"), warn_malformed=not verify
                )
                if entry is not None and entry.type == ENTRY_PRUNE:
                    _remember_journal_prune(prunes, entry, verify=verify)
            if is_complete:
                complete_offset = pos
                complete_prunes = prunes
        if complete_offset > 0:
            wlen = min(complete_offset, _PRUNE_PREFIX_WITNESS_BYTES)
            handle.seek(complete_offset - wlen)
            tail_witness = handle.read(wlen)
        after = source_stamp(os.fstat(handle.fileno()))
        stable = observed == source == after

    if not stable:
        # Verified scans never publish unverified bytes into ``_PRUNE_CACHE``:
        # fail closed immediately on any concurrent modification.
        if verify:
            raise OSError("journal changed while reading prunes")
        # For best-effort legacy cursor scans (``verify=False``), retain the
        # verified complete-line prefix only on strict same-inode append growth
        # so the next scan resumes from ``complete_offset`` instead of byte 0.
        if (
            after[:2] == observed[:2]
            and after[2] >= target_size
            and complete_offset > 0
            and tail_witness.endswith(b"\n")
        ):
            _store_prune_cache_entry(
                cache_key,
                _PruneCacheEntry(
                    source=observed,
                    offset=complete_offset,
                    tail_witness=tail_witness,
                    prunes=complete_prunes,
                ),
                only_if_advances=True,
            )
        return prunes  # Don't cache the raced tail beyond complete_offset.

    _store_prune_cache_entry(
        cache_key,
        _PruneCacheEntry(
            source=source,
            offset=complete_offset,
            tail_witness=tail_witness,
            prunes=complete_prunes,
        ),
    )
    return prunes


def _page_messages(
    entries: Sequence[TranscriptEntry],
    prunes: Mapping[str, _JournalPrune],
    directory: Path | None = None,
    *,
    verify: bool = False,
) -> list[AgentMessage]:
    """Rehydrate one journal range into the messages the fold walks.

    The archive's own reader, shared by the page and by the pairing rows
    (:func:`_pairing_messages`): one conversion, so a page and its pairing
    cannot disagree about what a journal row is.
    """
    messages: list[AgentMessage] = []
    for entry in entries:
        if entry.type == ENTRY_COMPACTION:
            # A compaction row a reader scrolls past: the desktop paints it
            # where it sits in the journal, and dropping it here would make the
            # archived stretch look like a conversation that simply continued
            # across a summary that never happened. Same helper the live prefix
            # uses, so both markers are one object shape.
            messages.append(_compaction_marker(entry))
            continue
        if entry.type != ENTRY_MESSAGE:
            continue
        message = _entry_to_message(entry, _attachments(directory))
        if message is None:
            # A decoded message can be intentionally invisible in the fold;
            # an unreadable message tells us nothing about what it would paint.
            if verify:
                raise OSError("journal message could not be rehydrated")
            continue
        notice = prunes.get(entry.id)
        if notice is not None and isinstance(message, Message):
            _apply_prune(message, notice)
        messages.append(message)
    return messages


def _pairing_messages(
    newer: Sequence[TranscriptEntry],
    page: Sequence[AgentMessage],
    prunes: Mapping[str, _JournalPrune],
    directory: Path | None = None,
) -> list[AgentMessage]:
    """The newer rows that answer the page's calls, for folding but not serving.

    WHY THIS EXISTS. ``fold_messages_to_entries`` pairs a call with its result by
    looking the call up in what it has ALREADY walked, so a range folded on its
    own leaves the calls at its newest edge unpaired — and an unpaired call
    paints ``interrupted``, which is a lie about a call that returned. Measured
    by diffing paged rows against a whole-journal fold on the fixtures: 2 tool
    rows per walk came out ``done -> interrupted``.

    The answers are appended to the page's fold INPUT and are never rows of their
    own: a result's row is the call's row, so settling one adds nothing to the
    page's row set, and the rule (tool results only, matching a call in the page)
    is what keeps a newer assistant row from importing its own calls as new rows.
    """
    answered = {
        str(message.tool_call_id or "")
        for message in page
        if isinstance(message, Message) and message.role == "tool"
    }
    wanted: set[str] = set()
    for message in page:
        if not isinstance(message, Message):
            continue
        for call in message.tool_calls or []:
            call_id = str(call.id or "")
            if call_id and call_id not in answered:
                wanted.add(call_id)
    if not wanted:
        return []
    return [
        message
        for message in _page_messages(newer, prunes, directory)
        if isinstance(message, Message)
        and message.role == "tool"
        and str(message.tool_call_id or "") in wanted
    ]


def journal_rows_older_than(
    directory: Path,
    prunes: Mapping[str, _JournalPrune],
    *,
    before_id: str,
    limit: int,
    prunes_complete: bool = True,
) -> tuple[list[Any], bool] | None:
    """Phone rows for the journal entries OLDER than ``before_id``.

    WHY THIS EXISTS, and it is a reach bug rather than a speed one. The durable
    fold starts its replay at the newest compaction's ``first_kept_entry_id``, so
    everything a compaction dropped is absent from ``state.render`` — and
    ``_history_page`` pages the RENDER. On the S6 fixture that made 640 of the
    journal's 3,348 rows reachable from the phone: ``/history`` anchored at the
    oldest unfolded row answered the one row above it and then
    ``has_more: false``, so a phone reader could not scroll back past the last
    compaction at all. The desktop has always reached those rows — its history
    route pages the JOURNAL through :func:`read_transcript_page`, which is
    exactly what this function calls — so the two surfaces disagreed about what
    the same conversation contains.

    BOUNDED BY THE PAGE, NOT THE FILE, and that is the point of reusing the
    journal reader rather than re-folding a segment of the file: the reader
    byte-locates the cursor and walks one chunk plus the page (see its
    docstring), so a scroll-back costs the page it returns. Folding is still
    :func:`fold_messages_to_entries`, the ONE phone fold — the rows behind a
    compaction have the same shapes as the rows in front of it, and a parallel
    renderer here is how the two would drift.

    ``prunes`` is the fold state's own map (the ``[pruned]`` blanks the replay
    applies), and ``prunes_complete`` says whether that map covered the WHOLE
    journal. When it did not — a suffix fold (lane T3's bounded read) sees only
    its window — the map is rebuilt from the journal itself before anything is
    served, because a prune marker sits ABOVE the row it blanks: a page served
    without it hands the phone output the live fold had hidden, which is a
    redaction failure rather than a cosmetic one.

    EACH PAGE IS FOLDED WITH THE NEWER ROWS THAT ANSWER ITS CALLS
    (:func:`_pairing_messages`), because the fold pairs a call with its result by
    looking the call up in what it has already walked: folded alone, the calls at
    a page's newest edge render ``interrupted`` however long ago they returned.

    ``before_id`` is a rendered ROW id, not necessarily a bare journal entry id:
    the web client pages with the id it was served, and a tool row's id carries
    its call. :func:`_cursor_candidates` yields the id as given first and then
    each prefix cut at a colon from the right, so an id that carries a colon in
    EITHER half — a ``subagent-launch:<job>`` entry, a
    ``call_00_x7:06c08d4847`` call id — is located by whichever attempt names a
    real row, and a miss is a miss only once every attempt has failed. A
    reasoning row's ``rz-`` prefix is stripped for one last attempt: that id
    exists only in the projection (reasoning is never journaled), while the
    message it names does.

    Returns ``None`` when ``before_id`` names no journal row — the cursor a
    client holds can outlive the file it came from (a compaction that landed
    mid-scroll, a replaced transcript) — so the caller keeps its own
    end-of-history answer instead of serving a duplicate tail. A ``before_id``
    the reader cannot locate is reported as the tail with ``reconciled=True``,
    which is what makes that distinguishable from a genuine miss.
    """
    notices = prunes if prunes_complete else _journal_prunes(directory, fallback=prunes)
    try:
        return _journal_rows_page(directory, notices, before_id=before_id, limit=limit)
    except FileNotFoundError:
        return None


class _JournalPageRows(list[Any]):
    """Verified rows with private group boundaries for the owner byte fitting."""

    def __init__(self, rows: list[Any], cuts: list[int]) -> None:
        super().__init__(rows)
        self.cuts = tuple(cuts)


def _match_journal_row(rows: Sequence[Any], target_id: str) -> Any | None:
    """The folded row ``target_id`` names: exact row id, else its call id."""
    for row in rows:
        if getattr(row, "id", None) == target_id:
            return row
    call_id = ""
    if target_id.startswith("tc-"):
        call_id = target_id[3:]
    elif ":" in target_id:
        call_id = target_id.rsplit(":", 1)[-1]
    if call_id:
        for row in rows:
            if getattr(row, "tool_call_id", "") == call_id:
                return row
    return None


def _journal_layout_locatable(directory: Path) -> bool:
    """Whether the byte locator can name this journal's own rows.

    Read the tail row and ask the same locate-only anchored read; a journal
    whose rows the needle cannot name (a legacy reserialized layout, where keys
    are not written in the compact opening order) is the only case that still
    earns the decoding walk. Modern compact journals answer this in a windowed
    search near EOF, so an absent id costs no walk.
    """
    try:
        tail = read_transcript_page(directory, limit=1, read_only=True)
        if not tail.entries:
            return False
        probe_id = str(tail.entries[-1].id)
        probe = read_transcript_page(
            directory,
            around_id=probe_id,
            before=0,
            after=0,
            limit=1,
            read_only=True,
            require_located_anchor=True,
        )
    except Exception:  # noqa: BLE001 — unreadable journal stays on the 404 path
        return False
    return not probe.reconciled


def journal_entry_details(directory: Path, entry_id: str) -> dict[str, Any] | None:
    """The full ``details`` of one rendered row the JOURNAL paints.

    ``GET /api/sessions/{id}/entries/{entry_id}/details`` resolves rows the
    live tail and the durable fold's replay window hold directly. A ``/history``
    page below a compaction's ``first_kept_entry_id`` is served from the journal
    (:func:`journal_rows_older_than`) and names rows neither holds, so a lazy
    row there would expand to a 404. This anchors the same journal reader on the
    row's message — with the same cursor narrowing, prune map and result
    pairing the page fold uses — so the expanded payload is the one the
    non-lazy page carried (never the pre-prune text).

    The lookup is BOUNDED for the tool-row ids a lazy page carries: the message
    prefix is tried first, each candidate is a locate-only anchored read (a
    candidate the byte locator cannot name is one byte scan, never the decoding
    walk over the whole journal), and the folded rows must contain the exact
    target row id. Only a journal whose own rows the locator cannot name at all
    (a legacy reserialized layout) falls back to the decoding walk, once.

    Returns ``None`` when the id names no journal row; the caller's 404 stays
    the honest answer. Unreadable journals raise, as the page reader does.
    """
    prunes = _journal_prunes(directory, fallback={})
    candidates = list(_cursor_candidates(entry_id, message_prefix_first=True))

    def _details_at(
        candidate: str, *, require_located_anchor: bool
    ) -> tuple[bool, dict[str, Any] | None]:
        page = read_transcript_page(
            directory,
            around_id=candidate,
            before=_ARCHIVE_READ_LIMIT,
            after=_ARCHIVE_PAIRING_MARGIN,
            limit=_ARCHIVE_READ_LIMIT + _ARCHIVE_PAIRING_MARGIN + 1,
            require_located_anchor=require_located_anchor,
        )
        anchor = next((i for i, entry in enumerate(page.entries) if entry.id == candidate), None)
        if page.reconciled or anchor is None:
            return False, None
        anchor_entry = page.entries[anchor]
        anchor_messages = _page_messages([anchor_entry], prunes, directory)
        anchor_messages += _pairing_messages(
            page.entries[anchor:], anchor_messages, prunes, directory
        )
        matched = _match_journal_row(_fold(anchor_messages, directory), entry_id)
        if matched is None:
            return True, None
        return True, dict(getattr(matched, "details", None) or {})

    for candidate in candidates:
        _located, details = _details_at(candidate, require_located_anchor=True)
        if details is not None:
            return details
    if not _journal_layout_locatable(directory):
        for candidate in candidates:
            _located, details = _details_at(candidate, require_located_anchor=False)
            if details is not None:
                return details
    return None


def journal_rows_page(
    directory: Path, *, before_id: str | None, limit: int
) -> tuple[list[Any], bool] | None:
    """Verified tail (no cursor) or older page, in journal order rather than replay order.

    Prunes may be newer than the page. All chunks and their prune map must
    describe the same file state; a replacement or append during the read
    cannot certify a cut or serve text against a different set of redactions.
    """
    from local_operator.session import compression

    physical, codec = compression.transcript_source(directory)
    archive_stamp = source_stamp(physical.stat()) if codec is not None else None
    path = compression.transcript_for_read(directory, read_only=True, verify_source=True)
    if path is None:
        raise FileNotFoundError(directory)
    source = _VerifiedJournal(directory, path, physical, archive_stamp)
    return source.page(before_id, limit)


_SourceIndexKey = tuple[Path, tuple[int, int, int, int, int]]
_SourceIndex = tuple["TranscriptIndex", dict[str, list[str]]]
_SOURCE_INDEXES: OrderedDict[_SourceIndexKey, _SourceIndex] = OrderedDict()
_SOURCE_INDEX_SIZES: dict[_SourceIndexKey, int] = {}
_SOURCE_INDEX_USED: dict[_SourceIndexKey, float] = {}
_SOURCE_INDEX_LOCK = threading.Lock()
#: Tighter bounds than ``_PRUNE_CACHE_MAX``: each source index holds a full
#: ``TranscriptIndex`` plus display map, so cap to 2 entries / 32 MiB and
#: idle-evict after 60 s.
_SOURCE_INDEX_MAX = 2
_SOURCE_INDEX_MAX_BYTES = 32 * 1024 * 1024
_SOURCE_INDEX_IDLE_S = 60.0
_SOURCE_INDEX_TIMER_MIN_BYTES = 256 * 1024
_SOURCE_INDEX_TIMER: threading.Timer | None = None


def _drop_source_index_locked(key: _SourceIndexKey) -> None:
    _SOURCE_INDEXES.pop(key, None)
    _SOURCE_INDEX_SIZES.pop(key, None)
    _SOURCE_INDEX_USED.pop(key, None)


def _trim_source_indexes_locked(now: float) -> int:
    dropped = 0
    for key in list(_SOURCE_INDEXES):
        if now - _SOURCE_INDEX_USED.get(key, 0.0) >= _SOURCE_INDEX_IDLE_S:
            _drop_source_index_locked(key)
            dropped += 1
    while len(_SOURCE_INDEXES) > _SOURCE_INDEX_MAX:
        _drop_source_index_locked(next(iter(_SOURCE_INDEXES)))
        dropped += 1
    total_bytes = sum(_SOURCE_INDEX_SIZES.values())
    while _SOURCE_INDEXES and total_bytes > _SOURCE_INDEX_MAX_BYTES:
        oldest = next(iter(_SOURCE_INDEXES))
        total_bytes -= _SOURCE_INDEX_SIZES.get(oldest, 0)
        _drop_source_index_locked(oldest)
        dropped += 1
    return dropped


def _schedule_source_index_trim_locked(delay: float | None = None) -> None:
    global _SOURCE_INDEX_TIMER
    if _SOURCE_INDEX_TIMER is not None:
        return
    wait = _SOURCE_INDEX_IDLE_S if delay is None else max(0.05, delay)
    timer = threading.Timer(wait, _trim_source_index_timer)
    timer.daemon = True
    timer.name = "lop-durable-source-index-trim"
    _SOURCE_INDEX_TIMER = timer
    timer.start()


def _trim_source_index_timer() -> None:
    global _SOURCE_INDEX_TIMER
    with _SOURCE_INDEX_LOCK:
        _SOURCE_INDEX_TIMER = None
        if not _SOURCE_INDEXES:
            return
        now = time.monotonic()
        _trim_source_indexes_locked(now)
        if not _SOURCE_INDEXES:
            return
        oldest_used = min(_SOURCE_INDEX_USED.get(k, now) for k in _SOURCE_INDEXES)
        remaining = _SOURCE_INDEX_IDLE_S - (now - oldest_used)
        _schedule_source_index_trim_locked(max(0.05, remaining))


def clear_source_indexes_if_idle(*, now: float | None = None) -> int:
    """Evict idle or over-budget entries from ``_SOURCE_INDEXES``; returns count dropped."""
    with _SOURCE_INDEX_LOCK:
        return _trim_source_indexes_locked(time.monotonic() if now is None else now)


class _VerifiedJournal:
    """One resolved generation for rendered rows, prunes and disclosure evidence."""

    def __init__(
        self,
        directory: Path,
        path: Path,
        physical: Path,
        archive_stamp: tuple[int, int, int, int, int] | None,
    ) -> None:
        self.directory = directory
        self.path = path
        self.physical = physical
        self.archive_stamp = archive_stamp
        if (path != physical) != (archive_stamp is not None):
            raise OSError("journal source changed while opening history")
        self.stat = path.stat()
        self.stamp = source_stamp(self.stat)
        self.index: TranscriptIndex | None = None
        self.display: dict[str, list[str]] = {}
        self.paired: dict[str, TranscriptEntry] = {}
        self.prunes: dict[str, _JournalPrune] = {}
        self.proofs: dict[str, tuple[dict[str, Any], int, int] | None] = {}
        self.proof_bytes = 512 * 1024
        self.pair_bytes = 512 * 1024
        with path.open("rb", buffering=0) as handle:
            self._check_fd(handle.fileno())
            if self.stat.st_size:
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    raise OSError("journal has a torn tail")
            self._check_fd(handle.fileno())

    def _check_fd(self, fd: int) -> None:
        if source_stamp(os.fstat(fd)) != self.stamp:
            raise OSError("journal changed while reading history")

    def _check_path(self) -> None:
        if source_stamp(self.path.stat()) != self.stamp:
            raise OSError("journal changed while reading history")

    def _read_prunes(self) -> dict[str, _JournalPrune]:
        # The only cheap no-prune answer is a complete writer witness for this
        # EXACT generation. Archives and older/externally written files without
        # a matching witness use a strict scan rather than exposing stale text.
        spans = (
            read_prune_spans(self.directory, self.stat)
            if self.path == self.directory / "transcript.jsonl"
            else None
        )
        if spans is None:
            return dict(_read_journal_prunes(self.path, self.stamp))
        found: dict[str, _JournalPrune] = {}
        if spans:
            with self.path.open("rb", buffering=0) as handle:
                self._check_fd(handle.fileno())
                for start, end in spans:
                    handle.seek(start)
                    raw = handle.read(end - start)
                    if len(raw) != end - start or not raw.endswith(b"\n"):
                        raise OSError("journal prune position unavailable")
                    entry = TranscriptEntry.from_json(raw.decode("utf-8"), warn_malformed=False)
                    if entry is None or entry.type != ENTRY_PRUNE:
                        raise OSError("journal prune position changed")
                    _remember_journal_prune(found, entry, verify=True)
                self._check_fd(handle.fileno())
        return found

    def _source_index(self) -> TranscriptIndex:
        from local_operator.session.transcript_index import (
            _estimate_index_bytes,
            read_source_index,
        )

        if self.index is not None:
            return self.index
        key = (self.path, self.stamp)
        now = time.monotonic()
        with _SOURCE_INDEX_LOCK:
            _trim_source_indexes_locked(now)
            found = _SOURCE_INDEXES.get(key)
            if found is not None:
                _SOURCE_INDEXES.move_to_end(key)
                _SOURCE_INDEX_USED[key] = now
        if found is None:
            found = read_source_index(self.path, self.stat)
            index, display = found
            if not index.source_views.origins_complete or index.source_views.duplicates:
                raise OSError("journal has ambiguous retained identities")
            est_bytes = _estimate_index_bytes(index) + len(display) * 96
            now = time.monotonic()
            with _SOURCE_INDEX_LOCK:
                # As with the prune cache, a replacement starts a new proof;
                # never keep prior generations of this same path alive here.
                for old in tuple(_SOURCE_INDEXES):
                    if old[0] == self.path and old != key:
                        _drop_source_index_locked(old)
                _SOURCE_INDEXES[key] = found
                _SOURCE_INDEX_SIZES[key] = est_bytes
                _SOURCE_INDEX_USED[key] = now
                _trim_source_indexes_locked(now)
                if sum(_SOURCE_INDEX_SIZES.values()) >= _SOURCE_INDEX_TIMER_MIN_BYTES:
                    _schedule_source_index_trim_locked()
        self.index, self.display = found
        return self.index

    def _indexed_rows(self, ids: list[str], budget: int) -> tuple[list[TranscriptEntry], int]:
        if not ids:
            return [], 0
        rows, used = [], 0
        for offset in range(0, len(ids), 512):
            if used >= budget:
                raise OSError("journal dependency budget exhausted")
            result = read_indexed_raw_rows(
                self.directory,
                self._source_index(),
                ids[offset : offset + 512],
                max_bytes=budget - used,
                resolved_path=self.path,
            )
            if result is None or any(
                result[key] for key in ("missing", "remaining", "unavailable")
            ):
                raise OSError("journal dependencies unavailable")
            used += result["bytes"]
            rows.extend(result["rows"])
        return rows, used

    def _settlement(self, entries: Sequence[TranscriptEntry]) -> list[TranscriptEntry]:
        from local_operator.harness.peer_cycle_display import MAX_SOURCE_IDS

        parents = [
            (entry.id, entry.payload.get("tool_calls"))
            for entry in entries
            if entry.type == ENTRY_MESSAGE
            and entry.payload.get("role") == "assistant"
            and entry.payload.get("tool_calls")
        ]
        if not parents:
            return []
        index = self._source_index()
        views = index.source_views
        # Another opaque row could carry a result that cannot be attributed.
        if views.global_unknown_seqs or views.opaque_causal_seqs:
            raise OSError("journal settlement source is incomplete")
        present = {entry.id for entry in entries}
        outside: set[str] = set()
        for parent, raw_calls in parents:
            fact = views.by_id[parent]
            calls = fact.get("call_ids", ())
            if (
                not isinstance(raw_calls, list)
                or len(calls) != len(set(calls))
                or len(calls) != len(raw_calls)
            ):
                raise OSError("journal has ambiguous call identities")
            for call in calls:
                owners = views.owners[call]
                results = views.results.get(call, ())
                if len(owners) != 1:
                    # The shared fold indexes diverts and notices by call ID,
                    # not by parent. Reuse has no exact meaning in this projector.
                    raise OSError("journal has reused call identities")
                if len(results) > MAX_SOURCE_IDS:
                    raise OSError("journal settlement exceeds its reference bound")
                matching = [key for key in results if fact["seq"] < index.journal_rows[key]]
                if len(matching) > 1:
                    raise OSError("journal has ambiguous result identities")
                outside.update(key for key in matching if key not in present)
            if len(outside) > MAX_SOURCE_IDS:
                raise OSError("journal settlement exceeds its reference bound")
        unread = sorted(outside.difference(self.paired), key=index.journal_rows.__getitem__)
        rows, used = self._indexed_rows(unread, self.pair_bytes)
        self.pair_bytes -= used
        self.paired.update((row.id, row) for row in rows)
        return [self.paired[key] for key in sorted(outside, key=index.journal_rows.__getitem__)]

    def _record_candidates(self, messages: Sequence[AgentMessage]) -> dict[str, int]:
        from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE
        from local_operator.harness.peer_cycle_display import candidate_record_ids

        direct = {
            message.id: keys
            for message in messages
            if (keys := candidate_record_ids(self.directory.name, (message,)))
        }
        if not direct and not any(
            getattr(message, "custom_type", None) == PEER_MESSAGE_MESSAGE_TYPE
            or message.id in self.display
            for message in messages
        ):
            return {}
        index = self._source_index()
        if index.source_views.global_unknown_seqs or index.source_views.opaque_causal_seqs:
            raise OSError("journal disclosure source is incomplete")
        # A carrier can sit outside this window. The newest in-range seat tells
        # us when that record is needed; the inverse is a hint, not evidence.
        existing: dict[str, int] = {}
        for message in messages:
            for key in (*direct.get(message.id, ()), *self.display.get(message.id, ())):
                if key in index.journal_rows:
                    existing[key] = index.journal_rows[message.id]
        return existing

    def _prove_record(self, key: str) -> tuple[dict[str, Any], int, int] | None:
        from local_operator.harness.peer_cycle_display import (
            CUSTOM_TYPE,
            MAX_SOURCE_IDS,
            validate_indexed_record,
        )

        if key not in self.proofs:
            if len(self.proofs) >= MAX_SOURCE_IDS:
                raise OSError("journal disclosure exceeds its reference bound")
            (entry,), used = self._indexed_rows([key], self.proof_bytes)
            self.proof_bytes -= used
            data = entry.payload.get("details")
            if (
                entry.type != ENTRY_CUSTOM
                or entry.payload.get("custom_type") != CUSTOM_TYPE
                or not isinstance(data, dict)
                or data.get("id") != key
            ):
                raise OSError("journal disclosure identity collision")
            if self.proof_bytes <= 0:
                raise OSError("journal disclosure budget exhausted")
            interval: list[tuple[int, int]] = []
            record, used = validate_indexed_record(
                self.directory,
                data,
                self.directory.name,
                index=self._source_index(),
                max_bytes=self.proof_bytes,
                resolved_path=self.path,
                strict=True,
                interval=interval,
            )
            self.proof_bytes -= used
            # Invalid/pruned source never licenses the original disclosure.
            self.proofs[key] = (record, *interval[0]) if record is not None else None
        return self.proofs[key]

    def _window(
        self, anchor: str | None
    ) -> tuple[Sequence[TranscriptEntry], TranscriptEntry | None, bool] | None:
        if anchor is None:
            raw = _read_resolved_transcript_page(
                self.path, limit=_ARCHIVE_READ_LIMIT, expected_source=self.stamp
            )
            self._check_path()
            return raw.entries, None, raw.has_more
        anchor_end = None
        if self.index is not None:
            # A range from this exact source can skip the ID search. Otherwise
            # use the canonical backward reader without acquiring an index.
            span = self.index.journal_ranges.get(anchor)
            if span is None:
                return None
            anchor_end = span[1]
        raw = _read_resolved_transcript_page(
            self.path,
            around_id=anchor,
            before=_ARCHIVE_READ_LIMIT,
            after=0,
            limit=_ARCHIVE_READ_LIMIT + 1,
            anchor_end=anchor_end,
            expected_source=self.stamp,
        )
        self._check_path()
        if raw.reconciled or not raw.entries:
            return None
        if raw.entries[-1].id != anchor:
            raise OSError("journal cursor changed")
        return raw.entries[:-1], raw.entries[-1], raw.has_more

    def _fold_window(
        self,
        entries: list[TranscriptEntry],
        ceiling: TranscriptEntry | None,
        more: bool,
        *,
        verify_cursor: bool = False,
        limit: int | None = None,
        siblings: Sequence[Any] = (),
    ) -> tuple[list[Any], bool]:
        from local_operator.mobile.projection import fold_messages_to_entries

        messages = _page_messages(entries, self.prunes, self.directory, verify=True)
        settlements = self._settlement(entries)
        candidates = self._record_candidates(messages)
        if settlements:
            index = self._source_index()
            messages.extend(_page_messages(settlements, self.prunes, self.directory, verify=True))
            messages.sort(key=lambda message: index.journal_rows[message.id])

        selected: dict[str, dict[str, Any]] = {}
        inv_start_ids, _ = _scan_invocation_start_entry_ids(entries)

        def fold() -> list[Any]:
            return fold_messages_to_entries(
                messages,
                session_id=self.directory.name,
                validated_peer_cycle_records=[
                    selected[key] for key in candidates if key in selected
                ],
                invocation_start_message_ids=inv_start_ids,
            )

        rows = fold()
        if not candidates:
            return rows, False
        index = self._source_index()
        low = index.journal_rows[entries[0].id]
        high = index.journal_rows[ceiling.id] if ceiling is not None else index.scan.rows
        backed = {entry.id for entry in entries}
        if ceiling is not None:
            backed.add(ceiling.id)

        def proof_floor() -> int:
            if limit is None:
                return low
            # Keep one real, backed group below the cut to witness has_more.
            # Proof can change cuts (e.g. by adding synthetic children), so
            # recalculate after each overlay, never charge every raw candidate.
            with_siblings = rows + list(siblings)
            cuts, position = _backed_page_cut(with_siblings, backed, limit)
            if not position:
                return low
            older = str(with_siblings[cuts[position - 1]].id)
            group = older if older in backed else _row_group(older, backed)
            return index.journal_rows[group]

        floor = proof_floor()
        for key in sorted(candidates, key=candidates.__getitem__, reverse=True):
            if candidates[key] < floor:
                break
            proof = self._prove_record(key)
            if proof is None:
                continue
            record, start, _ = proof
            # Pull a required group's older seats before allowing any cut, but
            # never import newer display rows across the exclusive cursor.
            if start < low:
                if verify_cursor:
                    raise OSError("cursor splits a retained disclosure")
                if more:
                    return [], True
                raise OSError("journal disclosure has no backed start")
            if start < high and any(
                index.journal_rows[root["parent_id"]] >= high for root in record["roots"]
            ):
                raise OSError("cursor splits a retained disclosure")
            if not verify_cursor:
                selected[key] = record
                rows = fold()
                floor = proof_floor()
        return rows, False

    def page(self, before_id: str | None, limit: int) -> tuple[list[Any], bool] | None:
        from local_operator.session import compression

        self.prunes = self._read_prunes()
        try:
            return self._page(before_id, limit)
        finally:
            physical, _ = compression.transcript_source(self.directory)
            if physical != self.physical or (
                self.archive_stamp is not None
                and (
                    source_stamp(physical.stat()) != self.archive_stamp
                    or not compression.verify_archive_cache_source(
                        self.directory, physical, self.archive_stamp, self.stat
                    )
                )
            ):
                raise OSError("journal source changed while reading history")
            self._check_path()

    def _page(self, before_id: str | None, limit: int) -> tuple[list[Any], bool] | None:
        anchor = None
        siblings: list[Any] = []
        if before_id is None:
            window = self._window(None)
        else:
            window = None
            for candidate in _cursor_candidates(before_id):
                trial = self._window(candidate)
                if trial is None:
                    continue
                _, anchor, _ = trial
                assert anchor is not None
                # Verify the cursor using the same exact settlement as the page.
                # An interior tool sibling may be a cursor from the legacy seed.
                cursor_rows, _ = self._fold_window([anchor], None, False, verify_cursor=True)
                stop = next((i for i, row in enumerate(cursor_rows) if row.id == before_id), None)
                if stop is not None:
                    siblings = cursor_rows[:stop]
                    window = trial
                    break
        if window is None:
            return None
        chunk, _, more = window
        entries = list(chunk)
        while True:
            rows, needs_older = self._fold_window(
                entries, anchor, more, limit=limit, siblings=siblings
            )
            if not needs_older:
                rows += siblings
                backed = {entry.id for entry in entries}
                if anchor is not None:
                    backed.add(anchor.id)
                cuts, position = _backed_page_cut(rows, backed, limit)
                cut = cuts[position] if cuts else 0
                if cut or not more:
                    kept_cuts = [i - cut for i in cuts if i >= cut]
                    return _JournalPageRows(rows[cut:], kept_cuts), bool(cut)
            if not entries:
                raise OSError("journal page did not advance")
            window = self._window(entries[0].id)
            if window is None:
                raise OSError("journal page lost its continuation")
            chunk, _, more = window
            entries[:0] = chunk


def _journal_rows_page(
    directory: Path,
    prunes: Mapping[str, _JournalPrune],
    *,
    before_id: str | None,
    limit: int,
) -> tuple[list[Any], bool] | None:
    rows: list[Any] = []
    # A textless tool call's group id exists only in the raw journal, not in rows.
    entry_ids: set[str] = set()
    candidate_list = list(_cursor_candidates(before_id)) if before_id is not None else []
    candidate_index = 0
    candidate: str | None = candidate_list[0] if candidate_list else None
    located_probe = before_id is not None
    at_start = True
    recovered = False
    while True:
        anchor_entry = None
        if candidate is None:
            # A real end-of-file read, not `before` an id guessed from the render.
            page = read_transcript_page(directory, limit=_ARCHIVE_READ_LIMIT, read_only=True)
            older, newer = page.entries, ()
        else:
            # An anchored read includes the newer results that settle the
            # page's newest tool calls without importing any newer call rows.
            # The speculative first-page candidates are locate-only: a wrong
            # candidate (a rendered `<msg>:<call>` row id is never a journal
            # entry id) costs one byte scan, not a decoding walk of the journal.
            page = read_transcript_page(
                directory,
                around_id=candidate,
                before=_ARCHIVE_READ_LIMIT,
                after=_ARCHIVE_PAIRING_MARGIN,
                limit=_ARCHIVE_READ_LIMIT + _ARCHIVE_PAIRING_MARGIN + 1,
                require_located_anchor=located_probe and at_start,
            )
            anchor = next(
                (i for i, entry in enumerate(page.entries) if entry.id == candidate), None
            )
            if page.reconciled or anchor is None:
                if not at_start:
                    return None
                candidate_index += 1
                if candidate_index < len(candidate_list):
                    candidate = candidate_list[candidate_index]
                    continue
                if located_probe:
                    # No candidate was locatable by bytes: a legacy row layout
                    # the needle cannot name. Re-probe with the decoding walk,
                    # the pre-existing fallback, exactly once.
                    located_probe = False
                    candidate_index = 0
                    candidate = candidate_list[0]
                    continue
                return None
            older, newer = page.entries[:anchor], page.entries[anchor:]
            anchor_entry = page.entries[anchor]
        siblings: list[Any] = []
        if anchor_entry is not None and not recovered and candidate != before_id:
            # THE CALLER'S ID WAS ONE OF A MESSAGE'S CALL ROWS, so the page it is
            # asking for is not simply "everything older than that message".
            #
            # WHY THIS IS NEEDED AT ALL. The mobile projection caps its
            # transcript and makes room for the pinned opener by dropping the
            # OLDEST row of the tail (``projection.py:_cap_tail``), so a message
            # with tool calls can be split across the cap: the client keeps
            # ``m:call_0…`` and loses ``m`` itself. Its oldest row is then a call
            # row, that call row is its first cursor, and the entry that cursor
            # resolves to is the message — whose rows strictly older than the
            # ENTRY are the rows before ``m``. The rows ABOVE the cursor row
            # inside ``m``'s own group (``m`` itself, and any call row before it)
            # are in no other page: the walk has already started below them.
            # Measured by review round 3 on a real journal: one row stranded at
            # page 20 and at page 120, and 5 of the 14 largest journals here have
            # the shape (1-2 rows).
            #
            anchor_messages = _page_messages([anchor_entry], prunes, directory)
            anchor_messages += _pairing_messages(newer, anchor_messages, prunes, directory)
            above = _fold(anchor_messages, directory)
            stop = next((i for i, row in enumerate(above) if str(row.id) == before_id), None)
            # ONLY when the caller's id really is one of that message's rows. If
            # it names nothing in the group — a cursor from a transcript that was
            # replaced under the client, an id minted by an older build — there is
            # no row above it to recover, and the honest answer stays the one
            # below: the rows strictly older than the message, and end-of-history
            # when there are none (which is what keeps a stale cursor from
            # re-serving the client's own window).
            if stop is not None:
                siblings = above[:stop]
                recovered = True
        entry_ids.update(entry.id for entry in page.entries)
        older_inv_ids, _ = _scan_invocation_start_entry_ids(older)
        messages = _page_messages(older, prunes, directory)
        folded = _fold(
            messages + _pairing_messages(newer, messages, prunes, directory),
            directory,
            invocation_start_message_ids=older_inv_ids,
        )
        rows = folded + rows + siblings
        if len(rows) >= limit:
            cut = _legacy_page_cut(rows, entry_ids, limit)
            return rows[cut:], page.has_more or len(rows) > limit
        if not older or not page.has_more:
            return rows, False
        at_start = False
        candidate = older[0].id


def _legacy_page_cut(rows: list[Any], entry_ids: set[str], limit: int) -> int:
    cut = len(rows) - limit
    if cut <= 0:
        return 0
    # Cut at the group's first row, even if a large fan-out fills this whole
    # page. Otherwise `<message>:<call>` would split siblings across pages.
    known = {str(row.id) for row in rows} | entry_ids
    key = _row_group(str(rows[cut].id), known)
    while cut > 0 and _row_group(str(rows[cut - 1].id), known) == key:
        cut -= 1
    return cut


def _backed_page_cut(rows: list[Any], entry_ids: set[str], limit: int) -> tuple[list[int], int]:
    cuts = _backed_page_cuts(rows, entry_ids)
    position = next((i for i in reversed(range(len(cuts))) if cuts[i] <= len(rows) - limit), 0)
    return cuts, position


def _backed_page_cuts(rows: list[Any], entry_ids: set[str]) -> list[int]:
    """Cuts that don't break a message or a certified disclosure interval."""
    cuts: list[int] = []
    previous = None
    group_end = 0
    for i, row in enumerate(rows):
        # A synthetic disclosure child has no backing entry. In particular it
        # must not interrupt the raw message group of its neighboring siblings.
        row_id = str(row.id)
        group = row_id if row_id in entry_ids else _row_group(row_id, entry_ids)
        if group in entry_ids:
            if i >= group_end and group != previous:
                cuts.append(i)
            previous = group
        certificate = row.details.get("peer_cycle")
        if isinstance(certificate, dict):
            group_end = i + len(certificate["member_ids"])
    if rows and (not cuts or cuts[0] != 0):
        raise OSError("journal page starts without a backed cursor")
    return cuts


@dataclass
class _CustomSnapshotEntry:
    """One directory's tracked newest-wins custom snapshots, validated by the
    file's inode and size: a same-inode same-size transcript cannot have
    changed (append-only per inode; ``compact_file`` replaces the file)."""

    inode: int
    size: int
    customs: dict[str, dict[str, Any]]
    #: Which types this entry has actually looked for. A miss is only a miss for
    #: a type that was SEARCHED: the reads are per-type now (see ``_scan``), so an
    #: entry built for ``todo_snapshot`` says nothing about ``subagent_roster``
    #: until that type is asked for too.
    scanned: set[str] = field(default_factory=set)


class CustomSnapshotCache:
    """Newest-wins custom snapshots for directories the fold cache does not keep.

    Exists for the deep-roster durable path: ``_durable_projection`` asks every
    child transcript for its todo snapshot, and routing those reads through the
    full fold cache would let an 80-child roster evict the ROOT's fold (the
    cache is bounded) — re-folding a 50 MB transcript on the next open. These
    snapshots are tiny (one details dict per type), so a large separate LRU
    costs almost nothing and keeps the fold cache for actual folds.
    """

    def __init__(self, max_entries: int = 256) -> None:
        self._max_entries = max_entries
        self._entries: OrderedDict[str, _CustomSnapshotEntry] = OrderedDict()
        self._lock = threading.Lock()

    def load(self, directory: Path, custom_type: str) -> dict[str, Any] | None:
        """Details of the newest ``custom_type`` entry, or ``None``.

        Re-stats on every call (one syscall) and re-scans only when the file
        grew or was replaced — a dead child's transcript never changes, so the
        scan runs once per daemon lifetime per child.
        """
        from local_operator.session import compression

        path = compression.transcript_for_read(directory)
        if path is None:
            with self._lock:
                self._entries.pop(str(directory), None)
            return None
        try:
            stat = os.stat(path)
        except OSError:
            with self._lock:
                self._entries.pop(str(directory), None)
            return None
        key = str(directory)
        with self._lock:
            entry = self._entries.get(key)
            if (
                entry is not None
                and entry.inode == stat.st_ino
                and entry.size == stat.st_size
                and custom_type in entry.scanned
            ):
                self._entries.move_to_end(key)
                return entry.customs.get(custom_type)
        details = self._scan(directory, custom_type)
        with self._lock:
            held = self._entries.get(key)
            if held is not None and held.inode == stat.st_ino and held.size == stat.st_size:
                # Another thread asked for a different type of the same version
                # while this one scanned: keep its answer.
                held.customs.update(details)
                held.scanned.add(custom_type)
                self._entries.move_to_end(key)
                return held.customs.get(custom_type)
            self._entries[key] = _CustomSnapshotEntry(
                inode=stat.st_ino,
                size=stat.st_size,
                customs=details,
                scanned={custom_type},
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return details.get(custom_type)

    @staticmethod
    def _scan(directory: Path, custom_type: str) -> dict[str, dict[str, Any]]:
        """The newest details for ONE tracked type, found by BYTES.

        WHY NOT A FORWARD PARSE (review round 1, F2). This used to stream the
        whole transcript, JSON-decoding every row to keep the newest snapshot of
        each tracked type in one pass. That was cheap enough while the roster it
        served had one record; once the roster came from its sidecar (all 255 of
        them), ``_durable_projection`` called this per child and ``_scan`` measured
        **2.15 s** of the phone's 3.31 s cold projection — a 2-3x regression on the
        first open of a real session, against a 300 ms target.

        The question is still "what does the newest row of this type say", so it
        is answered by the same needle reader the fold's roster fallback uses:
        chunked backward over the file, decoding only the candidate rows. Measured
        against the parse on the same children: ~7x cheaper, and proportional to
        BYTES rather than to rows.

        A missing row is still a real absence: the needle is exact for this
        format's spelling (``transcript.find_row_for_custom_type`` documents that
        assumption and keeps the parse walk as the authority for a type it cannot
        spell), and this reader's callers ask for types whose absence is normal.
        """
        located = find_row_for_custom_type(directory, custom_type)
        if located is None:
            return {}
        return {custom_type: dict(located[1].payload.get("details", {}))}


def _read_roster_sidecar(directory: Path) -> dict[str, Any] | None:
    """The roster sidecar's payload for ``directory``, or ``None``.

    The fold's seeding path for the one tracked type whose rows are written once
    and then sit above the replay window forever (see ``_rebuild``). Frozen
    only as an answer for THIS fold: the file is rewritten on every roster move,
    so a later ``load`` of a cached session does not re-read it — the same
    staleness the transcript-row source has (its legacy row is written once
    too), and the live path, not this cache, is what keeps a running
    conversation's roster current.

    Best-effort by construction: the durable projection must degrade to "no
    roster" rather than fail because a sidecar is half-written, absent, or from
    a version this build does not know. A payload that is not the shape the
    writer promises is refused rather than passed on, because the daemon reads
    ``jobs``/``records`` off it directly.
    """
    from local_operator.session.roster_sidecar import (
        SUBAGENT_ROSTER_VERSION,
        read_roster_sidecar,
    )

    if _ROSTER_SIDECAR_VERSION == SUBAGENT_ROSTER_VERSION:
        return read_roster_sidecar(directory / ROSTER_SIDECAR_FILENAME, require_generation=False)
    try:
        with (directory / ROSTER_SIDECAR_FILENAME).open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("version") != _ROSTER_SIDECAR_VERSION:
        return None
    if not isinstance(payload.get("jobs"), list) or not isinstance(payload.get("records"), list):
        return None
    return dict(payload)


#: One shared store: it is content-addressed under config_dir() and read-only
#: here, so every cached session resolves its image references against the
#: same bytes the Transcript would.
_ATTACHMENT_STORES: dict[str, AttachmentStore] = {}
_ATTACHMENT_LOCK = threading.Lock()


def _attachments(directory: Path | None = None) -> AttachmentStore:
    from local_operator.paths import config_dir
    from local_operator.session.attachments import store_for_transcript_dir

    # A relay may read an explicitly rooted owner. Derive its store from the
    # journal, never from process-global config (nor a phone-supplied path).
    root = directory.parent.parent if directory is not None else config_dir()
    key = str(root)
    with _ATTACHMENT_LOCK:
        store = _ATTACHMENT_STORES.get(key)
        if store is None:
            store = (
                store_for_transcript_dir(directory) if directory is not None else AttachmentStore()
            )
            _ATTACHMENT_STORES[key] = store
        return store
