"""Bounded transcript peek: the pure readers behind ``sessions op='peek'``.

WHY THIS MODULE EXISTS. The readers (tail/head/cursor walks, the bounded
needle search, the digest fold) used to live inside ``tools/builtin.py``, which
meant only the sessions TOOL on the device holding a journal could run them. A
coordinator peeking a session on a mesh peer therefore got a degraded tail of
the synced display window and was refused ``head``/``query``/``regex``/
``digest`` outright — it could not see a remote session's original request or
search its history. The owner device now answers ``net_session_peek``
(``network/peek.py``) with THESE functions. Plain windows share readers;
counted search and turn digest are peer-specific views under the same budgets.

CONSTRAINTS. Everything here is synchronous file I/O meant to run in a worker
thread (the tool's ``asyncio.to_thread``; the relay's slow lane). Nothing here
imports the tool layer: the relay imports this module, and ``builtin`` is far
too heavy (and too circular) for a relay to pay for. Every read is bounded by
``PEEK_MAX_STEPS`` (``harness.comms``), ``_PEEK_MAX_PAGES`` page reads, and the
``_PEEK_SCAN_BYTES`` search depth; :func:`peek_validation_error` is the one
validator both the local tool and the owner-side handler apply, so an
over-budget request refuses with the same sentence on either path.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, AbstractSet, Any, NamedTuple, Protocol

if TYPE_CHECKING:
    from local_operator.harness.comms import PeekStep
    from local_operator.session.transcript import TranscriptEntry


class RowMatcher(Protocol):
    """What the needle search calls per row: ``re.Pattern`` locally, and
    :class:`BoundedPeerPattern` for a peer's regex (the owner-side bound)."""

    def search(self, string: str, /) -> object | None: ...


class PeekRequest(Protocol):
    """The fields a peek reads — ``SessionsParams`` satisfies it, and so does
    :class:`WirePeekRequest`, which is what the owner rebuilds from a frame."""

    # Read-only properties, so a frozen dataclass and a pydantic model both
    # satisfy it (a plain attribute in a Protocol demands writability).
    @property
    def steps(self) -> int | None: ...
    @property
    def head(self) -> int | None: ...
    @property
    def before_id(self) -> str | None: ...
    @property
    def around_id(self) -> str | None: ...
    @property
    def query(self) -> str | None: ...
    @property
    def regex(self) -> bool | None: ...
    @property
    def digest(self) -> bool | None: ...
    @property
    def scan_before(self) -> str | None: ...


#: The window selectors, mutually exclusive (see :func:`peek_validation_error`).
PEEK_WINDOW_FIELDS = ("steps", "head", "before_id", "around_id")


def peek_validation_error(params: PeekRequest, given: AbstractSet[str]) -> str | None:
    """``peek``'s window rules (design §3.2): one window, and windows that fit.

    The window selectors are mutually exclusive because each names a DIFFERENT
    place to read from; two at once describe no window this tool could honour,
    and honouring one silently is the substitution the transcript reader's own
    ``validate_page_request`` exists to refuse one level down. ``digest`` is a
    different READ (a fold of the newest rows), so a window beside it would be
    dropped on the floor, and a search beside it would fight over what the
    window means — both refused for the reason the op table refuses stray
    fields at all: a misspelled intent must not be silently ignored.
    """
    from local_operator.harness.comms import PEEK_MAX_STEPS

    windows = [field for field in PEEK_WINDOW_FIELDS if field in given]
    if len(windows) > 1:
        spelled = ", ".join(f"`{field}`" for field in windows)
        return (
            "peek reads one window at a time: pass at most one of `steps`, `head`, "
            f"`before_id`, `around_id` (got {spelled})."
        )
    for field in ("steps", "head"):
        value = getattr(params, field)
        if field in given and (value is None or value < 1):
            return f"`{field}` needs a count of at least 1."
        if value is not None and value > PEEK_MAX_STEPS:
            return (
                f"`{field}={value}` is too many for one peek (max {PEEK_MAX_STEPS}); "
                "page through with `before_id` instead."
            )
    for field in ("before_id", "around_id"):
        if field in given and not str(getattr(params, field) or "").strip():
            return f"`{field}` needs the entry id an earlier peek returned."

    query = str(params.query or "").strip()
    # Hoisted ABOVE the digest branch (round-1 review, R-1): `digest=true
    # regex=true` was the one regex-without-query shape that validated clean
    # and then dropped the flag on the floor. `regex` selects how `query`
    # matches, so it needs one wherever it appears.
    if params.regex and not query:
        return "`regex` needs `query`: it selects how the query matches."
    # Checked ABOVE the digest branch for the same reason as `regex`: a cursor
    # beside a digest or a window would otherwise be dropped on the floor.
    scan_before = getattr(params, "scan_before", None)
    if "scan_before" in given or scan_before is not None:
        if not query:
            return (
                "`scan_before` continues a search further back: it needs `query` "
                "(the same one that returned the cursor)."
            )
        if not isinstance(scan_before, str) or not _SCAN_CURSOR.fullmatch(scan_before):
            return (
                "`scan_before` takes the cursor a previous search returned "
                "(its `next_scan_before`, e.g. `16777216:0a1b2c3d4e5f`), verbatim."
            )
    if params.digest:
        if windows:
            spelled = ", ".join(f"`{field}`" for field in windows)
            return f"`digest` folds the newest rows on its own; drop {spelled}."
        if query:
            return (
                "`digest` and `query` are different reads — digest folds the tail, "
                "`query` locates one step. Pass one."
            )
        return None
    # Derived from the shared tuple, so a fifth window field lands in this
    # refusal by construction; `steps` is the one that SURVIVES beside a query
    # (it sizes the match window).
    non_steps = [field for field in PEEK_WINDOW_FIELDS if field in given and field != "steps"]
    if query and non_steps:
        return (
            "`query` locates one step, so the window is `steps=N` around the match "
            "(default 12): drop `head`/`before_id`/`around_id` or drop `query`."
        )
    return None


#: Steps a peek shows when the caller names no count (design §8.2). The hard
#: ceiling is ``comms.PEEK_MAX_STEPS`` (50, imported where it is used) — the
#: same number ``hub``'s peek refuses with, so both peeks turn an absurd count
#: into the same legible refusal instead of two private ideas of "too many".
_PEEK_DEFAULT_STEPS = 12


#: How many ROWS one page read asks for while hunting ``need`` steps. A step is
#: one message row; a page also carries the bookkeeping rows (checkpoints, todo
#: snapshots, spend records) that render as nothing, so the ask is a multiple
#: of the step count and the walk reads another page only when density is worse
#: than that. Both terms are deliberate: too small and a dense tail pays a
#: second page read; too large and the first read stops being "the chunk that
#: carries the window" that ``read_transcript_page`` prices at.
#: ``_PEEK_MAX_PAGES`` bounds the walk itself: the ordinary cost is ONE read,
#: and a journal whose tail is a wall of bookkeeping rows still terminates —
#: the footer's cursor is then the honest continuation point.
_PEEK_MAX_PAGES = 4


#: Byte depth for the local backward needle search and the owner's counted
#: search, which scans this many bytes ending at EOF (the newest rows are what
#: a peer asks about: a head-anchored window missed text written minutes
#: earlier in a larger journal, 2026-12-10). It is the SAME 16 MiB window the
#: reader gives its cursor locator (``transcript._PAGE_LOCATE_WINDOW_BYTES``),
#: so "deep" means one thing in the reader and in the search that rides it; a
#: test pins the two numbers equal so they cannot drift apart silently. Ending
#: at EOF also keeps a miss's ``before_id`` cursor inside the locator's reach.
_PEEK_SCAN_BYTES = 16 << 20


#: A search continuation cursor, ``<offset>:<tag>`` (#5064 review F3). The
#: offset is where the previous window began — always the START of a whole
#: row — and the next call scans the budget that ENDS there. An offset alone
#: is not safe: ``transcript.compact_file`` can replace the journal, after
#: which the same number names other bytes. So the tag is 12 hex chars of
#: SHA-256 over the head of the row at that offset (up to
#: ``_SCAN_ANCHOR_BYTES``, cut at its newline). Rows serialize ``{"id":…``
#: first (``TranscriptEntry.to_json``), so the head carries the entry id: a
#: rewritten, shrunk or replaced file no longer has that row at that offset
#: and the cursor is REFUSED, never silently re-sliced. Appends leave it
#: valid (they only add bytes after it). The offset counts bytes of the
#: plain transcript, which ``compression.transcript_for_read`` also yields
#: for an archived session, so archiving between calls keeps the cursor.
#: 18 digits bound the offset far above any journal and keep ``int()`` cheap.
_SCAN_CURSOR = re.compile(r"([1-9][0-9]{0,17}):([0-9a-f]{12})")
_SCAN_ANCHOR_BYTES = 64

#: Chunk for the byte-boundary probes below: they look for ONE newline, so
#: memory stays one chunk whatever the row size (a row can be tens of MB).
_SCAN_PROBE_CHUNK = 1 << 20


def _scan_anchor_tag(handle: Any, offset: int, end: int) -> str:
    """The cursor tag: a short hash of the head of the row at ``offset``."""
    handle.seek(offset)
    head = handle.read(max(0, min(_SCAN_ANCHOR_BYTES, end - offset))).split(b"\n", 1)[0]
    return hashlib.sha256(head).hexdigest()[:12]


def _scan_cursor(handle: Any, offset: int, end: int) -> str:
    """The ``next_scan_before`` a window starting at ``offset`` hands back."""
    return f"{offset}:{_scan_anchor_tag(handle, offset, end)}"


def _resolve_scan_cursor(handle: Any, cursor: str, file_size: int) -> int | str:
    """The cursor's offset when it still names the same row; else a refusal.

    Refused (never restarted silently): an offset at or past EOF, one that is
    not a row start, or one whose row head no longer hashes to the tag — the
    journal shrank, was compacted or replaced since the cursor was issued.
    """
    match = _SCAN_CURSOR.fullmatch(cursor)
    if match is None:  # validation refuses first; kept so this never mis-slices
        return "`scan_before` is not a cursor a search returned."
    offset = int(match.group(1))
    restart = "search again without `scan_before` to start from the newest rows."
    if offset >= file_size:
        return (
            f"`scan_before={cursor}` points past the end of this transcript "
            f"({file_size:,} bytes): it changed since that cursor was issued, or the "
            f"cursor did not come from this session's search; {restart}"
        )
    handle.seek(offset - 1)
    if handle.read(1) != b"\n" or _scan_anchor_tag(handle, offset, file_size) != match.group(2):
        return (
            f"`scan_before={cursor}` no longer names the row it was issued for: this "
            f"transcript changed since (compacted, rewritten or replaced); {restart}"
        )
    return offset


def _next_row_start(handle: Any, floor: int, end: int) -> int:
    """The first offset ``>= floor`` that begins a row, or ``end`` if none does
    before it. A row begins at 0 or right after a newline, so this looks for
    the first newline at or after ``floor - 1``, one chunk at a time."""
    if floor <= 0:
        return 0
    position = floor - 1
    while position < end:
        handle.seek(position)
        chunk = handle.read(min(_SCAN_PROBE_CHUNK, end - position))
        if not chunk:
            break
        index = chunk.find(b"\n")
        if index >= 0:
            return min(end, position + index + 1)
        position += len(chunk)
    return end


def _row_start_before(handle: Any, end: int) -> int:
    """Where the row that ENDS at ``end`` begins (its newline, when it has one,
    is byte ``end - 1``): just past the previous newline, or 0."""
    position = max(0, end - 1)
    while position > 0:
        start = max(0, position - _SCAN_PROBE_CHUNK)
        handle.seek(start)
        index = handle.read(position - start).rfind(b"\n")
        if index >= 0:
            return start + index + 1
        position = start
    return 0


def _scan_window(handle: Any, end: int) -> tuple[int, int]:
    """``(start, oversized)`` for one counted-search window ending at ``end``.

    ``start`` is the first WHOLE row inside ``[end - _PEEK_SCAN_BYTES, end)``:
    a row the budget's edge bisects is left to the next (older) call, which
    ends exactly where this one starts — no row is skipped or seen twice.
    #5064 review F2: when not even one whole row fits, the window was empty
    ("newest 0 of N bytes") and the walk could never move. Then the one row
    ending at ``end`` is taken whole (``oversized`` = its length, said so in
    the note), so every call makes progress. Only that one row may exceed
    the budget, and it is read once.
    """
    floor = max(0, end - _PEEK_SCAN_BYTES)
    start = _next_row_start(handle, floor, end)
    if start < end or end == 0:
        return start, 0
    start = _row_start_before(handle, end)
    return start, end - start


#: Rows a digest reads from the tail (design §8.3's "~40 entries").
_PEEK_DIGEST_ROWS = 40


def _peek_page_rows(need: int) -> int:
    """Entries per page read for a ``need``-step walk — see the constants."""
    return min(400, max(48, need * 4))


def _peek_short_id(entry_id: str) -> str:
    """First 8 chars of an entry id, for HEADERS only.

    Never for the footer's cursors: those must be pasted back verbatim, and a
    truncated cursor is the one suggestion this surface must not make.
    """
    return entry_id[:8] + "…" if len(entry_id) > 8 else entry_id


class _PeekWindow(NamedTuple):
    """One rendered step window — or the honest miss that answered a search.

    ``steps`` is oldest→newest and numbered 1..N WITHIN THE WINDOW: operator
    journals are not small (262 MB measured), so there is no counted total to
    number against — cursor ids and booleans, not absolute indices (design
    §8.2/§14.3). ``miss`` is the search's sentence when the needle was not
    found inside the scan budget; a window with steps and a miss never occurs.
    The cursor fields carry ENTRY ids (not step ids): stable across compaction,
    which byte offsets are not, and exclusive/inclusive exactly as
    ``read_transcript_page`` documents them.
    """

    steps: list[Any]
    has_older: bool = False
    has_newer: bool | None = None
    before_cursor: str | None = None
    after_cursor: str | None = None
    scanned_bytes: int | None = None
    match_id: str | None = None
    match_step: int | None = None
    miss: str = ""
    note: str = ""
    match_count: int | None = None
    match_count_complete: bool | None = None
    # The owner's counted search: the byte span ``[scan_start, scan_end)`` it
    # read, ``scan_end`` being the file size and ``scan_start`` the count of
    # older bytes it did NOT read. Defaults keep an older owner's window (which
    # sends neither) decodable as "span not reported".
    scan_start: int | None = None
    scan_end: int | None = None
    # The cursor that continues the same query in the bytes before this
    # window (``<offset>:<tag>``, see ``_SCAN_CURSOR``); ``None`` once the
    # search reached the start, and from an older owner.
    next_scan_before: str | None = None


class _PeekDigest(NamedTuple):
    """The fold ``peek digest=true`` returns, already rendered."""

    text: str
    steps_seen: int
    tool_calls: int
    has_older: bool


def _peek_message_entries(entries: Sequence[TranscriptEntry]) -> list[TranscriptEntry]:
    """The entries that RENDER as steps — the renderer's own filter.

    ``_render_transcript_steps`` numbers only the rows it renders, so any step
    arithmetic must count with the SAME predicate; keeping it in one place is
    what stops the walk's window from disagreeing with the renderer's count.
    Since round 1 of #3098 that predicate also refuses the account-change
    notice (``harness/comms.py`` ``is_peek_step_entry``: its sentence names the
    account, and peek lands in model context), so this function must drop it
    too — otherwise the window would reserve a slot for a step that is never
    rendered and every cursor computed from these rows would sit one step off.
    """

    from local_operator.harness.comms import is_peek_step_entry

    return [entry for entry in entries if is_peek_step_entry(entry)]


def _peek_window(
    entries: list[TranscriptEntry],
    *,
    need: int,
    has_older: bool,
    has_newer: bool | None,
    match_id: str | None = None,
    scanned_bytes: int | None = None,
    note: str = "",
) -> _PeekWindow:
    """Assemble the SHOWN window from chronological entries — the last ``need``
    steps, which is the newest end for every walk this tool runs (tail reads,
    ``before_id`` pages, and search windows all page backward from a newer
    edge; the head read passes its own prefix where the same final slice lands
    on the same rows because it IS the prefix).

    ``has_older`` is true when the reader's stop page says rows follow below
    the page OR when anything was read below the oldest SHOWN step — a
    bookkeeping row under the window is still a row the reader has not seen
    (design §8.2: a ``False`` must be a fact, never just "the window ran out").
    """

    from local_operator.harness.comms import PeekStep, _render_transcript_steps

    message_entries = _peek_message_entries(entries)
    shown_messages = message_entries[-need:]
    oldest_shown: TranscriptEntry | None = shown_messages[0] if shown_messages else None
    older_row_below = False
    if oldest_shown is not None:
        for entry in entries:
            if entry is oldest_shown:
                break
            older_row_below = True
    steps = _render_transcript_steps(entries)
    shown = steps[-need:] if len(steps) > need else steps
    # Renumber 1..N within the window: the renderer numbers every row it was
    # given, so a window that dropped older steps would otherwise start at 5.
    # The same slice re-bases ``match_step`` (computed against the SHOWN
    # messages below), keeping the marker pointed at the step it names.
    if shown and shown[0].index != 1:
        offset = shown[0].index - 1
        shown = [
            PeekStep(step.index - offset, step.kind, step.heading, step.body) for step in shown
        ]
    match_step = None
    if match_id is not None:
        for position, entry in enumerate(shown_messages, start=1):
            if entry.id == match_id:
                match_step = position
                break
    # The cursors page from the SHOWN steps, never from rows the walk read past
    # while hunting for them: a `before_id` cursor into a row the caller never
    # saw makes the next page SKIP everything between the two (a dense 48-row
    # page would skip 36 message rows). The reader's cursor is exclusive, so
    # "oldest shown entry" continues exactly where the window stopped — no
    # gap, no repeat. Only an empty window falls back to the read rows, and
    # then only for the has_older case, where there is nothing to continue from.
    if shown_messages:
        before_cursor: str | None = shown_messages[0].id
        after_cursor: str | None = shown_messages[-1].id
    else:
        before_cursor = entries[0].id if entries else None
        after_cursor = entries[-1].id if entries else None
    return _PeekWindow(
        steps=shown,
        has_older=has_older or older_row_below,
        has_newer=has_newer,
        before_cursor=before_cursor,
        after_cursor=after_cursor,
        scanned_bytes=scanned_bytes,
        match_id=match_id,
        match_step=match_step,
        note=note,
    )


def _walk_steps(directory: Path, *, cursor: str | None, need: int) -> _PeekWindow | str:
    """Collect up to ``need`` steps walking backward from ``cursor`` (or EOF).

    Reads with ``read_transcript_page`` — the page reader the desktop uses and
    the one whose cost contract ("the tail page costs the chunk that carries
    it") this walk keeps — one page at a time until ``need`` message rows are
    collected, the journal's start is reached, or ``_PEEK_MAX_PAGES`` reads are
    spent. ``before_id`` is the reader's exclusive cursor, so consecutive pages
    can neither repeat nor skip a row.

    Returns the rendered window, or the sentence for a caller-named cursor that
    names nothing: the reader answers that case by reconciling to the current
    TAIL, and this tool refuses instead — a tail under a caller's cursor is the
    silent substitution the reader's own ``validate_page_request`` refuses one
    level down, and the caller may then re-ask with an id a real read returned.
    """

    from local_operator.session.transcript import read_transcript_page

    collected: list[TranscriptEntry] = []
    read_cursor = cursor
    stop_page = None
    pages = 0
    while True:
        page = read_transcript_page(directory, before_id=read_cursor, limit=_peek_page_rows(need))
        if read_cursor is not None and page.reconciled:
            return (
                f"no transcript entry with id {read_cursor!r} — entry ids are stable "
                "across compaction, but a replaced journal drops old ones; use an id "
                "an earlier peek returned, or read the tail."
            )
        collected = list(page.entries) + collected
        stop_page = page
        pages += 1
        if len(_peek_message_entries(collected)) >= need or not page.has_more:
            break
        if pages >= _PEEK_MAX_PAGES or not page.entries:
            break
        read_cursor = page.entries[0].id
    assert stop_page is not None  # the loop body always runs at least once
    return _peek_window(
        collected,
        need=need,
        # The stop page's ``has_more`` is the reader's own answer to "older rows
        # exist"; ``_peek_window`` adds the bookkeeping rows read below the
        # window. ``has_newer``: the tail read starts at the file's end, so
        # nothing is newer (False is a fact here, not a bound); a ``before_id``
        # window has every row above it newer BY CONSTRUCTION — the cursor row
        # itself (the reader's own docstring makes the same two claims).
        has_older=bool(stop_page.has_more),
        has_newer=False if cursor is None else True,
        note=(
            "the bounded walk stopped before it collected every requested step; "
            "continue with `before_id` below"
            if (
                pages >= _PEEK_MAX_PAGES
                and stop_page.has_more
                and len(_peek_message_entries(collected)) < need
            )
            else ""
        ),
    )


def _peek_head(directory: Path, *, need: int) -> _PeekWindow:
    """First ``need`` steps, read forward from byte zero and STOPPING.

    The transcript module's forward walker is a generator exactly so the
    caller's stop is the bound: this consumes rows until it holds ``need``
    message rows (or the journal ends, or ``_PEEK_SCAN_BYTES`` of rows have
    been read — the search's own honest cap, said out loud in the footer).
    A head read must not parse a whole journal to answer "how did this start"
    (design §8.2/§11.8); one lookahead row beyond the window answers
    ``has_newer`` the way the anchored page's lookahead answers it.
    """

    from local_operator.session import compression
    from local_operator.session.transcript import (
        TranscriptEntry,
        _iter_complete_lines_forward,
    )

    # A seekable, whole transcript whichever form it is on disk in: the plain
    # journal, or the archive decompressed into compression's bounded cache. A
    # peek is a READ, so it must never be answered from the plain name alone.
    path = compression.transcript_for_read(directory)
    if path is None:
        raise FileNotFoundError(f"{directory} holds no transcript")
    entries: list[TranscriptEntry] = []
    scanned = 0
    shown = 0
    has_newer = False
    from local_operator.harness.comms import is_peek_step_entry

    with path.open("rb") as handle:
        file_size = handle.seek(0, os.SEEK_END)
        end_of_file = min(file_size, _PEEK_SCAN_BYTES)
        bounded = end_of_file < file_size
        for raw in _iter_complete_lines_forward(handle, 0, end_of_file=end_of_file):
            # A lookahead must not pull a huge newest row across the scan bound.
            if bounded and scanned + len(raw) + 1 > end_of_file:
                scanned = end_of_file
                break
            scanned = min(end_of_file, scanned + len(raw) + 1)
            if shown >= need:
                if raw.strip():
                    has_newer = True
                    break
                continue
            entry = TranscriptEntry.from_json(raw.decode("utf-8", errors="replace"))
            if entry is not None:
                entries.append(entry)
                shown += int(is_peek_step_entry(entry))
        capped = bounded and shown < need
    return _peek_window(
        entries,
        need=need,
        has_older=False,  # the walk began at byte zero; nothing precedes it
        has_newer=True if has_newer else None if bounded else False,
        scanned_bytes=scanned,
        note=(
            f"the read stopped at the {_PEEK_SCAN_BYTES >> 20} MiB scan bound before "
            "collecting every requested step"
            if capped
            else ""
        ),
    )


def _peek_around(
    directory: Path, *, anchor: str, need: int, mark: str | None = None
) -> _PeekWindow | str:
    """The anchored window around one entry id — the shape a cursor call and a
    search hit share (design §8.1: a match renders through the anchored page).

    One page read: ``before`` older rows, the anchor, ``after`` newer rows, with
    the reader's own one-row-lookahead booleans for both edges — so "older"/
    "newer" are facts, not window lengths. ``mark`` is the entry a search hit on
    (the anchor itself, in that call): it picks the ``← match`` marker and, when
    the matched row is not a message row, deliberately marks NO step — the
    match is then named by id in the footer only.
    """

    from local_operator.session.transcript import read_transcript_page

    before = need // 2
    after = max(0, need - before - 1)
    page = read_transcript_page(directory, around_id=anchor, before=before, after=after, limit=need)
    if page.reconciled and not page.entries:
        return (
            f"no transcript entry with id {anchor!r} — entry ids are stable across "
            "compaction, but a replaced journal drops old ones; use an id an earlier "
            "peek returned."
        )
    entries = list(page.entries)
    return _peek_window(
        entries,
        need=need,
        has_older=bool(page.has_more),
        has_newer=page.has_newer,
        match_id=mark,
    )


def _peek_search(
    directory: Path,
    *,
    needle: str,
    pattern: RowMatcher | None,
    need: int,
    scan_before: str | None = None,
) -> _PeekWindow | str:
    """Locate a needle walking backward from EOF, then window around the hit.

    The walk decodes rows newest-first and tests each row's text (a literal
    substring when ``pattern`` is ``None``, else the pre-compiled
    ``pattern.search`` — the design's own two modes); it stops at the first
    hit or once the row walk has crossed `_PEEK_SCAN_BYTES` (row-granular —
    see the counter's comment for the one-row caveat). The budget is the
    point: the reader's docstring measured what a deep walk costs on a 262 MB
    journal, so this never scans one silently — a miss is reported honestly,
    with the pointer the caller needs to widen from a known position. The
    window itself is the same anchored read ``around_id`` runs, so a hit and a
    cursor call render one shape.

    ``scan_before`` (a cursor an earlier budget miss returned) starts the walk
    at that row instead of EOF, so the same budget reaches further back; a
    budget miss hands back the next one (``next_scan_before``) and sets
    ``has_older`` — #5064 review: it used to say nothing older existed.

    ``str`` return: an anchor that vanished between the walk and the window
    read (a compaction between the two reads, reported as the miss it is), or
    a refused cursor.
    """

    from local_operator.harness.comms import is_peek_step_entry
    from local_operator.session import compression
    from local_operator.session.transcript import (
        TranscriptEntry,
        _iter_complete_lines_backward,
    )

    # Same resolution as ``_peek_head``: the seekable source, archive included.
    path = compression.transcript_for_read(directory)
    if path is None:
        raise FileNotFoundError(f"{directory} holds no transcript")
    scanned = 0
    hit_id = ""
    budget_stop = False
    next_cursor = None
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        file_size = end_of_file = handle.tell()
        if scan_before is not None:
            resolved = _resolve_scan_cursor(handle, scan_before, file_size)
            if isinstance(resolved, str):
                return resolved
            end_of_file = resolved
        # Bytes walked back from ``end_of_file``, blank rows included, so the
        # oldest walked row's offset is exact: the lines are the split of
        # ``[0, end)`` on newlines, so after walking them the oldest one
        # starts at ``end - walked + 1``.
        walked = 0
        oldest_start = end_of_file
        for _chunk_start, lines in _iter_complete_lines_backward(handle, end_of_file):
            for raw in lines:
                if not raw.strip():
                    walked += len(raw) + 1
                    continue
                # Depth is counted ROW by ROW — the bytes walked past, newline
                # included — not per chunk read, because a chunk-granular
                # count breaks on any journal smaller than one chunk. Caveat,
                # deliberate: the budget is checked BEFORE the next row is
                # added, so the row that crosses it is still walked and
                # counted — `scanned_bytes` can overshoot `_PEEK_SCAN_BYTES`
                # by up to ONE row's length (transcript.py measures rows of
                # tens of MB; the miss test tolerates +2,000 for its ~950-byte
                # rows). Under that, a hit reports its true depth and a miss
                # reports the budget.
                if scanned >= _PEEK_SCAN_BYTES:
                    budget_stop = True
                    break
                scanned += len(raw) + 1
                walked += len(raw) + 1
                oldest_start = end_of_file - walked + 1
                text = raw.decode("utf-8", errors="replace")
                # A REFUSED ROW CANNOT MATCH (QA round 1, Q1). The step filter is
                # what keeps the account label out of a peek — and testing the raw
                # JSON first made the FILTER itself an oracle: a query for a
                # substring of a label this surface will never print answered
                # yes/no, and 513 of those rebuilt an email. So the row is parsed
                # and gated BEFORE the needle is tested, and a refused row can
                # neither match nor become an anchor. The cost is one parse per
                # row already inside the byte budget, which is the same decode
                # this loop was doing anyway.
                entry = TranscriptEntry.from_json(text)
                if entry is None or not is_peek_step_entry(entry):
                    continue
                if pattern is None:
                    found = needle in text
                else:
                    found = pattern.search(text) is not None
                if found:
                    hit_id = entry.id
                    break
            if hit_id or budget_stop:
                break
        if budget_stop and oldest_start > 0:
            next_cursor = _scan_cursor(handle, oldest_start, end_of_file)
    if not hit_id:
        if file_size == 0:
            return _PeekWindow(
                steps=[],
                scanned_bytes=0,
                miss=f"no match for {needle!r}: this transcript is empty.",
            )
        continued = end_of_file < file_size
        if not budget_stop:
            where = (
                f"the oldest {end_of_file:,} bytes of this transcript (back to its start)"
                if continued
                else "this transcript"
            )
        elif continued:
            where = f"{scanned:,} more bytes of this transcript, before byte {end_of_file:,}"
        else:
            where = f"the last {scanned:,} bytes of this transcript"
        route = (
            f" Continue the search older with `scan_before={next_cursor}`." if next_cursor else ""
        )
        return _PeekWindow(
            steps=[],
            # A budget stop is no evidence about the rows before it.
            has_older=next_cursor is not None,
            scanned_bytes=scanned,
            miss=(
                f"no match for {needle!r} in {where} — the search is bounded on "
                "purpose and never scans an operator-size journal silently; widen "
                "it by starting from a known entry id with `peek around_id=<id>`." + route
            ),
            next_scan_before=next_cursor,
        )
    window = _peek_around(directory, anchor=hit_id, need=need, mark=hit_id)
    if isinstance(window, str):
        return window  # the anchor vanished between the walk and the window read
    return window._replace(scanned_bytes=scanned)


def _peer_search_has_raw_text(payload: Mapping[str, Any]) -> bool:
    """Reject coercion of message text, not missing or malformed decoration.

    Inspect only the slots the renderer uses as prose. In particular, an
    array/object in a text slot fails on its outer type; we never walk it.
    """
    from local_operator.harness.message_types import (
        HUB_MESSAGE_TYPE,
        PEER_MESSAGE_MESSAGE_TYPE,
    )

    if payload.get("kind") == "custom":
        custom_type = payload.get("custom_type")
        details = payload.get("details")
        if details is None:
            return True
        if not isinstance(details, dict):
            return False
        if custom_type == "compaction_summary":
            return isinstance(details.get("summary", ""), str)
        if custom_type in (HUB_MESSAGE_TYPE, PEER_MESSAGE_MESSAGE_TYPE):
            if "body" in details and not isinstance(details["body"], str):
                return False
            if details.get("body"):
                return True
        return isinstance(details.get("text", ""), str)

    content = payload.get("content")
    return content is None or (
        isinstance(content, list)
        and all(
            not isinstance(block, dict) or isinstance(block.get("text", ""), str)
            for block in content
        )
    )


def _peer_search_display_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], int | None]:
    """Give the shared formatter safe decoration without losing real text.

    Valid string labels still match as before. Keep an integer peer PID
    separately for display: neither it nor the renderer's fallback is stored
    searchable text. Never stringify a container: its contents are not a label,
    and stringifying it could recurse or expand unseen metadata.
    """
    from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE

    def label(value: object, default: str) -> str:
        if isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                pass
            else:
                return value
        return default

    if payload.get("kind") == "custom":
        custom_type = label(payload.get("custom_type"), "custom")
        if custom_type != PEER_MESSAGE_MESSAGE_TYPE:
            return {**payload, "custom_type": custom_type}, None
        details = payload.get("details") or {}
        sender = details.get("sender")
        if not isinstance(sender, dict):
            sender = {}
        name = label(sender.get("conversation_name"), "")
        raw_pid = sender.get("pid")
        pid = raw_pid if not name and type(raw_pid) is int and raw_pid else None
        safe_sender = {"conversation_name": name, "pid": label(raw_pid, "")}
        return {**payload, "details": {**details, "sender": safe_sender}}, pid

    role = payload.get("role")
    if role == "tool":
        return {**payload, "tool_name": label(payload.get("tool_name"), "tool")}, None
    if role == "assistant":
        calls = payload.get("tool_calls")
        safe_calls = []
        if isinstance(calls, list):
            for call in calls:
                if not isinstance(call, dict):
                    continue
                args = call.get("arguments")
                # The formatter only uses string intent and arguments; dropping
                # other values here cannot hide any real searchable tool text.
                safe_args = (
                    {k: label(v, "") for k, v in args.items() if isinstance(v, str)}
                    if isinstance(args, dict)
                    else {}
                )
                safe_calls.append({"name": label(call.get("name"), "?"), "arguments": safe_args})
        return {**payload, "tool_calls": safe_calls}, None
    return {**payload, "role": "user"}, None


def _peer_peek_search(
    directory: Path,
    *,
    needle: str,
    pattern: RowMatcher | None,
    need: int,
    scan_before: str | None = None,
) -> _PeekWindow | str:
    """Count eligible steps on the owner and retain only the first hit's window.

    The local search still walks newest-first and stops at one hit. A peer asks
    for the first chronological hit and a count, so retain its neighbours as
    we walk forward; re-locating by id would price a second read from the tail.

    The walk covers the NEWEST ``_PEEK_SCAN_BYTES`` of the file, read forward
    to EOF: "first match" and the count are within that span, which the note
    names together with the older bytes left unscanned. It streams (one chunk
    plus one row in memory), never loading the journal.

    CONTINUATION (#5064 review F3). While older bytes remain, the window
    carries ``next_scan_before``; the same query with it scans the budget that
    ENDS where this window began, so a coordinator can walk a journal of any
    size one bounded call at a time, with the same authority and the same
    regex budget per call. ``str`` return: a refused cursor (past EOF, or the
    journal changed under it — see ``_resolve_scan_cursor``).
    """
    from local_operator.harness.comms import (
        _clip,
        _render_message_step,
        is_peek_step_entry,
    )
    from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE
    from local_operator.session import compression
    from local_operator.session.transcript import (
        ENTRY_COMPACTION,
        ENTRY_CUSTOM,
        ENTRY_MESSAGE,
        ENTRY_PRUNE,
        TranscriptEntry,
        _iter_complete_lines_forward,
    )

    path = compression.transcript_for_read(directory)
    if path is None:
        raise FileNotFoundError(f"{directory} holds no transcript")
    before = need // 2
    after = need - before - 1
    preceding: deque[tuple[str, PeekStep]] = deque(maxlen=before)
    selected: list[tuple[str, PeekStep]] = []
    hit_id = ""
    match_step = None
    count = skipped = depth_skips = 0
    older = newer = False
    eligible = 0
    oldest_id = ""
    next_cursor = None
    with path.open("rb") as handle:
        file_size = handle.seek(0, os.SEEK_END)
        # Anchor the budget at EOF: a head-anchored window answered "0 matches"
        # for text written minutes earlier into a journal over 16 MiB. A
        # continued call anchors it at the cursor instead.
        end = file_size
        if scan_before is not None:
            resolved = _resolve_scan_cursor(handle, scan_before, file_size)
            if isinstance(resolved, str):
                return resolved
            end = resolved
        # The budget's edge may bisect a row: that row is never matched or
        # counted here, and belongs whole to the next older call.
        start, oversized = _scan_window(handle, end)
        if start:
            next_cursor = _scan_cursor(handle, start, end)
        lines = _iter_complete_lines_forward(handle, start, end_of_file=end)
        scanned = end - start
        # "Whole transcript" only when this ONE call saw every byte.
        complete = start == 0 and end == file_size
        for raw in lines:
            try:
                # Identity and searchable text come from raw stored JSON types,
                # never from the replay decoder's or renderer's coerced values.
                # Reject before a malformed row can consume a cursor or make the
                # count look complete. Replay and non-query display stay lenient.
                try:
                    stored = json.loads(raw.decode("utf-8"))
                except RecursionError:
                    skipped += 1
                    depth_skips += 1
                    continue
                row_type = stored.get("type")
                # An exact count may omit only known non-steps, never a row
                # whose eligibility, text or preview could not be established.
                # Such omissions must increment skipped, even before matching.
                if row_type != ENTRY_MESSAGE:
                    if row_type not in (ENTRY_COMPACTION, ENTRY_CUSTOM, ENTRY_PRUNE):
                        skipped += 1
                    continue
                # A timestamp never participates in a counted query.
                row_id = stored["id"]
                payload = stored.get("payload", {})
                if not isinstance(row_id, str) or not row_id or not isinstance(payload, dict):
                    skipped += 1
                    continue
                entry = TranscriptEntry(id=row_id, ts=0.0, type=row_type, payload=payload)
                if not is_peek_step_entry(entry):
                    continue
                # A miss pages back from here: the oldest step in the span.
                oldest_id = oldest_id or row_id
                if not _peer_search_has_raw_text(entry.payload):
                    skipped += 1
                    continue
                display_payload, display_pid = _peer_search_display_payload(entry.payload)
                step = None
                peer_details = (
                    display_payload["details"]
                    if display_payload.get("kind") == "custom"
                    and display_payload.get("custom_type") == PEER_MESSAGE_MESSAGE_TYPE
                    else None
                )
                if peer_details is not None and not any(peer_details["sender"].values()):
                    # With no stored string label, the entire sender heading
                    # is presentation. A fallback must not steal the cursor.
                    text = peer_details.get("body") or peer_details.get("text") or ""
                else:
                    step = _render_message_step(0, display_payload, body_limit=None)
                    text = f"{step.heading}\n{step.body}"
                # JSON escapes can introduce unpaired surrogates; identity
                # and full text must survive the wire, even beyond the clip.
                entry.id.encode("utf-8")
                text.encode("utf-8")
            except Exception:
                # This guard is deliberately per row, not a list of known parser
                # and renderer exceptions. File I/O and query-wide errors (e.g.
                # a regex budget refusal) stay outside it and still surface.
                skipped += 1
                continue
            found = pattern.search(text) is not None if pattern is not None else needle in text
            try:
                # Build the preview only after matching, but don't commit a hit
                # until the row can actually occupy a slot in the result window.
                if step is None:
                    if display_pid is not None:
                        details = {**display_payload["details"], "sender": {"pid": display_pid}}
                        display_payload = {**display_payload, "details": details}
                    step = _render_message_step(0, display_payload)
                else:
                    step = replace(step, body=_clip(step.body))
                row = (entry.id, step)
            except Exception:
                skipped += 1
                continue
            if hit_id:
                if after:
                    selected.append(row)
                    after -= 1
                else:
                    newer = True
            if found:
                count += 1
                if not hit_id:
                    hit_id = row[0]
                    older = eligible > len(preceding)
                    selected = [*preceding, row]
                    match_step = len(selected)
            if not hit_id:
                preceding.append(row)
            eligible += 1

    # This is model-facing tool-result metadata. Rows beyond the byte bound
    # or skipped for invalid shape could contain matches; neither is a miss.
    count_complete = complete and skipped == 0
    older_left = f"{start:,} older bytes not scanned" if start else "reached the start"
    if complete:
        span = "whole transcript"
    elif end == file_size:
        span = f"newest {scanned:,} of {file_size:,} bytes; {older_left}"
    else:
        span = f"bytes {start:,}-{end:,} of {file_size:,} (continued); {older_left}"
    scope = [span]
    if oversized:
        # F2: say that the budget was exceeded, and by what, rather than
        # reporting an empty window.
        scope.append(
            f"one {oversized:,}-byte row exceeds the {_PEEK_SCAN_BYTES:,}-byte "
            "window and was read whole"
        )
    if skipped:
        scope.append(f"{skipped} unrenderable {'row' if skipped == 1 else 'rows'} skipped")
    if not count_complete:
        scope.append("count is a lower bound")
    if depth_skips:
        scope.append(f"JSON decoding depth bound reached ({depth_skips} skipped)")
    note = f"match count: {count} ({'; '.join(scope)})"
    continue_older = f"continue the search older with `scan_before={next_cursor}`"
    if not hit_id:
        older_route = ""
        if next_cursor:
            # Name the routes to the unscanned rows: a miss here says nothing
            # about them. The search cursor first (the same query, the next
            # budget back); the window cursors read rows without searching.
            older_route = (
                f" The same query with `scan_before={next_cursor}` continues the search "
                "older. Older steps: `head=N` reads from the start"
                + (
                    f"; `before_id={oldest_id}` pages back from the scanned span."
                    if oldest_id
                    else "."
                )
            )
        return _PeekWindow(
            steps=[],
            # Review round 1, F1: the field, not only the sentence, must say
            # older rows exist. A miss inside the newest span is no evidence
            # about the ``start`` bytes before it (``scan_start`` counts them);
            # only a whole-transcript miss may report nothing older.
            has_older=start > 0,
            scanned_bytes=scanned,
            match_count=count,
            match_count_complete=count_complete,
            miss=f"no match for {needle!r}: {note}.{older_route}",
            scan_start=start,
            scan_end=end,
            next_scan_before=next_cursor,
        )
    # Assemble only already-validated previews. Passing raw entries to the
    # shared window renderer would reopen the unguarded row path after counting.
    return _PeekWindow(
        steps=[replace(step, index=index) for index, (_, step) in enumerate(selected, 1)],
        # Unscanned older bytes are older rows; the walk always reaches EOF,
        # so whether rows follow the window is now known, not guessed.
        has_older=older or start > 0,
        # Rows after a continued window's end exist by construction.
        has_newer=newer or end < file_size,
        before_cursor=selected[0][0],
        after_cursor=selected[-1][0],
        scanned_bytes=scanned,
        match_id=hit_id,
        match_step=match_step,
        match_count=count,
        match_count_complete=count_complete,
        note=(
            f"{note}; first match, up to {before} before and {need - before - 1} after"
            + (f"; {continue_older}" if next_cursor else "")
        ),
        scan_start=start,
        scan_end=end,
        next_scan_before=next_cursor,
    )


def _peek_live_state(record: Any) -> str:
    """``stored``, or ``live`` plus the record's own busy/pending words.

    Reads the SAME fields the listings paint (``SessionRecord.busy``,
    ``.pending``), so the digest's state line cannot drift from the sidebar's.
    """

    if record is None:
        return "stored"
    bits: list[str] = []
    if getattr(record, "busy", False):
        bits.append("busy")
    pending = getattr(record, "pending", None)
    if pending:
        bits.append(f"pending {pending}")
    return "live" + (f", {', '.join(bits)}" if bits else "")


def _fold_line(text: str, limit: int) -> str:
    """One digest line: the first non-empty line, collapsed, clipped to ``limit``.

    "The newest assistant line" is taken literally — a multi-line message
    contributes its opening line, not a paragraph folded into a run-on where
    the assistant's prose and its tool-call list run together. Head-only with
    an ellipsis: the full step is one `peek steps=` away, and a fold that kept
    head AND tail per line would print more of the transcript than the digest
    exists to avoid.
    """

    flat = ""
    for raw in text.splitlines():
        flat = " ".join(raw.split())
        if flat:
            break
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _peek_digest_fold(steps: list[Any], *, has_older: bool, live_state: str) -> _PeekDigest:
    """Fold a tail window of steps to ≤10 lines (design §8.3).

    The LINE COUNT is an invariant, not a hope: the header, the newest ask and
    the newest assistant line each take one line, and the tool tail keeps the
    last calls that fit the remaining budget (never more than eight). Counts
    are per kind as §8.3 pins them; other kinds (hub traffic, system notes)
    are counted in the total and folded into one "+N more" only when present.
    """

    counts = {"user": 0, "assistant": 0, "tool": 0}
    others = 0
    for step in steps:
        if step.kind in counts:
            counts[step.kind] += 1
        else:
            others += 1
    parts = [f"user {counts['user']}", f"assistant {counts['assistant']}", f"tool {counts['tool']}"]
    if others:
        parts.append(f"+{others} more")
    older = "more above" if has_older else "whole transcript"
    lines = [f"digest: {len(steps)} steps seen ({', '.join(parts)}) — {live_state}; {older}"]

    ask = next((step for step in reversed(steps) if step.kind == "user"), None)
    if ask is not None:
        lines.append(f"ask: {_fold_line(ask.body, 80) or ask.heading}")
    reply = next((step for step in reversed(steps) if step.kind == "assistant"), None)
    if reply is not None:
        lines.append(f"assistant: {_fold_line(reply.body, 120) or reply.heading}")

    calls = [step for step in steps if step.kind == "tool"][-8:]
    room = max(0, 10 - len(lines))
    for step in calls[-min(8, room) :] if room else []:
        base, _, rest = step.heading.partition(" result")
        label = base + (" (error)" if "error" in rest else "")
        summary = _fold_line(step.body, 60)
        lines.append(f"tool: {label} · {summary}" if summary else f"tool: {label}")
    return _PeekDigest(
        text="\n".join(lines),
        steps_seen=len(steps),
        tool_calls=counts["tool"],
        has_older=has_older,
    )


def _peek_digest(directory: Path, *, live_state: str) -> _PeekDigest:
    """Read the tail window and fold it — the same bounded reader as `steps`."""

    from local_operator.harness.comms import _render_transcript_steps
    from local_operator.session.transcript import read_transcript_page

    page = read_transcript_page(directory, limit=_PEEK_DIGEST_ROWS)
    return _peek_digest_fold(
        _render_transcript_steps(list(page.entries)),
        has_older=bool(page.has_more),
        live_state=live_state,
    )


# A fold is a receipt of references, not a filesystem or Git audit. Recognize
# only explicit commit/PR markers in already-rendered step text; arbitrary hex
# in a log isn't evidence of a commit.
_DIGEST_REFERENCE = re.compile(
    r"https://[^\s)\]>]+/(?:pull|merge_requests)/\d+|"
    r"\b(?:PR|MR)\s*#\d+|\b(?:commit|git show)\s+[0-9a-f]{7,40}\b|"
    r"^\[[^\]\n]+ [0-9a-f]{7,40}\]",
    re.IGNORECASE | re.MULTILINE,
)


#: Widths in a peer digest turn line. A gist is one folded line of text (the
#: turn's last assistant text, its last tool result's first line); its field
#: also carries the tool name, hence the wider field. Reference lists keep the
#: 120 they always had. The turn line holds two gist fields and four reference
#: lists with labels (2*160 + 4*120 + ~80 = ~880 chars), so it gets its own
#: ceiling rather than one step's ``PEEK_STEP_CHARS``, which would clip the
#: error list that closes it. Ten lines at that width keep the fold under 10 KB.
_DIGEST_GIST_CHARS = 120
_DIGEST_GIST_FIELD_CHARS = 160
_DIGEST_FIELD_CHARS = 120
_DIGEST_TURN_CHARS = 900


def _field_chars(label: str) -> int:
    """A digest field's width: gist fields are wider (see the constants)."""
    return (
        _DIGEST_GIST_FIELD_CHARS if label in ("assistant", "last result") else _DIGEST_FIELD_CHARS
    )


_MARKDOWN_HEADING = re.compile(r"^ {0,3}#{1,6}(?:\s|$)")


def _last_prose_line(text: str) -> str:
    """A message's closing line: its last non-empty line that is not a heading.

    WHY THE LAST (review round 1, F3): a report opens with a heading or
    narration ("## Summary") and closes with its verdict ("Verdict: shipped");
    the first line told a coordinator nothing. A heading is skipped because it
    labels what follows rather than concluding it; a message made only of
    headings falls back to its last non-empty line, so a non-empty message
    never folds to nothing.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    prose = [line for line in lines if not _MARKDOWN_HEADING.match(line)]
    return (prose or lines or [""])[-1]


def _peer_peek_digest(directory: Path, *, live_state: str) -> _PeekDigest:
    """Fold eligible tail entries into recent turns: gist lines plus references.

    Derive names and paths from recorded calls, and references from the same
    clipped text a step can show. Don't turn arbitrary tool arguments or
    hidden journal rows into a second transcript surface.

    THE GIST LINES (operator, 2026-12-07): a fold of tool NAMES alone told a
    coordinator that work happened, not what it concluded. Each turn now also
    carries its last assistant TEXT line (the message's own prose, never its
    call list, so tool arguments stay out) and the first line of its last tool
    result, each folded to one clipped line. Both come from rows a
    ``steps`` peek of the same session would show under the same ``view``
    capability, after the journal's write-time credential masking, so this
    adds no reach — only less reading. ``fold_version`` stays 1: the failure
    markers keep their tool-result-only rule, and the new fields are labelled,
    so an older viewer prints them correctly without a version note.
    """
    from local_operator.harness.comms import (
        PEEK_STEP_CHARS,
        _blocks_text,
        _render_transcript_steps,
    )
    from local_operator.session.transcript import read_transcript_page

    page = read_transcript_page(directory, limit=_PEEK_DIGEST_ROWS)
    entries = _peek_message_entries(page.entries)
    steps = _render_transcript_steps(entries)
    turns: list[dict[str, list[str]]] = []
    starts_mid_turn = False
    for entry, step in zip(entries, steps, strict=True):
        payload = entry.payload or {}
        if step.kind == "user" or not turns:
            if not turns and step.kind != "user" and page.has_more:
                starts_mid_turn = True
            turns.append(
                {
                    # Gist first: what the turn concluded leads, references follow.
                    "assistant": [],
                    "last result": [],
                    "tools": [],
                    "file paths": [],
                    "commits/PRs": [],
                    "refusals/errors": [],
                }
            )
        turn = turns[-1]
        if step.kind == "assistant":
            said = _fold_line(
                _last_prose_line(_blocks_text(payload.get("content"))), _DIGEST_GIST_CHARS
            )
            if said:
                # The LAST text line of the turn wins — of its last message,
                # and within it (``_last_prose_line``): a turn's closing words
                # are its conclusion; earlier ones were narration.
                turn["assistant"] = [said]
            for call in payload.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                name = call.get("name")
                if isinstance(name, str):
                    turn["tools"].append(name[:PEEK_STEP_CHARS])
                args = call.get("arguments")
                if isinstance(args, dict) and isinstance(args.get("path"), str):
                    turn["file paths"].append(args["path"][:PEEK_STEP_CHARS])
        elif step.kind == "tool":
            name = str(payload.get("tool_name") or "tool")[:PEEK_STEP_CHARS]
            turn["tools"].append(name)
            result = _fold_line(step.body, _DIGEST_GIST_CHARS)
            turn["last result"] = [f"{name} · {result}" if result else name]
            # Success output and assistant prose can discuss failures without
            # being failures. Only the recorded tool result can make that claim.
            if payload.get("is_error") is True:
                turn["refusals/errors"].append(f"{name}: {_fold_line(step.body, 60)}")
        turn["commits/PRs"].extend(match[0] for match in _DIGEST_REFERENCE.finditer(step.body))

    # Reuse the existing digest's ten-line and tail-row budgets. Even the
    # longest identifiers fit a step-sized line; an ellipsis marks omitted
    # references, and older turns are named but never transferred.
    first = max(0, len(turns) - 9)
    # has_older describes the source read, not the independent turn cap.
    scope = "older rows omitted" if page.has_more else "no older rows"
    if first:
        scope += f"; {first} earlier turns folded out"
    lines = [
        f"digest fold (not the full transcript): {len(steps)} steps in the newest "
        f"{_PEEK_DIGEST_ROWS} rows; showing {len(turns) - first} turn(s) — {live_state}; {scope}"
    ]
    for i, turn in enumerate(turns[first:], first):
        fields = [
            f"{label}: {_fold_line(', '.join(dict.fromkeys(values)), _field_chars(label))}"
            for label, values in turn.items()
            if values
        ]
        label = "partial turn" if i == 0 and starts_mid_turn else f"turn {i + 1}"
        lines.append(
            _fold_line(
                f"{label}: {'; '.join(fields) or 'no recorded references'}", _DIGEST_TURN_CHARS
            )
        )
    return _PeekDigest(
        text="\n".join(lines),
        steps_seen=len(steps),
        tool_calls=sum(step.kind == "tool" for step in steps),
        has_older=bool(page.has_more),
    )


def _peek_body(
    name: str,
    session_id: str,
    mode: str,
    window: _PeekWindow,
    *,
    anchor: str = "",
    query: str = "",
) -> str:
    """One window's text: header, steps, and the footer's continuation hints.

    The shape mirrors ``hub``'s peek (``_hub_peek``: header, numbered steps with
    indented bodies, one parenthesized footer) with the two deviations §8.2
    names: no counted total — step numbers are window-relative — and hints that
    are cursor ids. Footer cursors are printed in FULL: they are meant to be
    pasted back, and a truncated id names nothing.
    """

    phrase = {
        "tail": "from the tail",
        "head": "from the start",
        "before": f"immediately before {_peek_short_id(anchor)}",
        "around": f"centred on {_peek_short_id(anchor)}",
        "search": f"around the match for {_fold_line(query, 40)!r}",
    }.get(mode, mode)
    if not window.steps:
        if mode == "tail":
            return f'"{name}" ({session_id}) — no steps yet: the transcript has no ' "message rows."
        empty = f'"{name}" ({session_id}) — no steps {phrase}.'
        return f"{empty}\n({window.note})" if window.note else empty
    lines = [f'"{name}" ({session_id}) — {len(window.steps)} step(s) {phrase}:']
    for step in window.steps:
        marker = "  ← match" if step.index == window.match_step else ""
        lines.append(f"{step.index:>4}  {step.heading}{marker}")
        if step.body:
            for body_line in step.body.splitlines():
                lines.append(f"      {body_line}")
    hints: list[str] = []
    if window.match_id:
        hints.append(f"match {window.match_id}")
    if window.scanned_bytes is not None:
        hints.append(f"scanned {window.scanned_bytes:,} bytes")
    if window.has_older and window.before_cursor:
        hints.append(f"before_id={window.before_cursor} for earlier")
    if window.has_newer and window.after_cursor and mode in ("head", "around", "search"):
        hints.append(f"around_id={window.after_cursor} for later")
    if window.note:
        hints.append(window.note)
    if hints:
        lines.append("(" + "; ".join(hints) + ")")
    return "\n".join(lines)


def _peek_read(
    directory: Path,
    params: PeekRequest,
    *,
    need: int,
    pattern: RowMatcher | None,
) -> tuple[_PeekWindow | str, str]:
    """Run the one read the request describes; return ``(window|refusal, mode)``.

    The order is the design's two-level location: a ``query`` locates a step
    (the store-level search stays `list`'s job — this addresses ONE session),
    and the window selectors are the rest. Validation has already refused
    combinations; this only picks the single remaining one. ``pattern`` is the
    request's compiled regex (``None`` = literal mode), compiled by the caller
    so a malformed one was classified as a fault before the thread started.
    """

    query = str(params.query or "").strip()
    if query:
        return (
            _peek_search(
                directory,
                needle=query,
                pattern=pattern,
                need=need,
                scan_before=getattr(params, "scan_before", None),
            ),
            "search",
        )
    if params.head is not None:
        return _peek_head(directory, need=need), "head"
    if params.before_id is not None:
        return _walk_steps(directory, cursor=params.before_id, need=need), "before"
    if params.around_id is not None:
        return _peek_around(directory, anchor=params.around_id, need=need), "around"
    return _walk_steps(directory, cursor=None, need=need), "tail"


# ---------------------------------------------------------------------------
# The owner-side half of a REMOTE peek (``net_session_peek``)
# ---------------------------------------------------------------------------

#: Longest ``query`` a PEER may hand this device as a regex. A peer-supplied
#: pattern runs on THIS machine's CPU against THIS machine's journal, so the
#: remote path caps its length on top of the walk's ``_PEEK_SCAN_BYTES``. 256
#: characters is far longer than any needle a coordinator types ("original
#: request", a ticket id, a SHA). The cap is NOT what bounds the CPU — a
#: 9-character pattern can backtrack for hours — :class:`BoundedPeerPattern`'s
#: per-call timeout is. The LOCAL tool applies neither: there the caller
#: already owns the CPU.
PEER_REGEX_MAX_CHARS = 256

#: ``(…+)+``-shaped patterns — a quantified group whose body is itself
#: quantified — are the classic catastrophic-backtracking shape. This is a FAST
#: PRE-CHECK only (PR #3831 review M1 / QA Q1): it names the commonest shape in
#: words before any work starts, but it is a heuristic and is bypassed by
#: redundant grouping (``((a+))+``), overlapping alternation (``(a|a)+``) and
#: polynomial runs (``\w*\w*\w*!``). The bound that actually holds is the
#: match timeout in :class:`BoundedPeerPattern`.
_NESTED_QUANTIFIER = re.compile(r"\((?:[^()\\]|\\.)*[+*}](?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d)")


class PeerRegexTimeout(Exception):
    """A peer's regex used up its time on this device before the search ended.

    Raised out of :func:`serve_peek` (like ``FileNotFoundError``) so the relay
    handler, which knows this device's name, words the refusal.
    """

    def __init__(self, budget_s: float) -> None:
        super().__init__(f"peer regex exceeded {budget_s:g} s")
        self.budget_s = budget_s


class BoundedPeerPattern:
    """A peer-supplied regex whose every ``search`` stops at one deadline.

    WHY (PR #3831 review M1 / QA Q1). The owner runs a peer's pattern in a
    shared slow-lane worker (``relay.SLOW_OP_WORKERS``). Python's ``re`` cannot
    be interrupted, and the slow lane's deadline only ANSWERS the requester — it
    does not stop the worker — so one catastrophic pattern held its slot until
    the match returned, i.e. effectively forever, and four of them took the
    pool from every peer (broker borrows, moves, restarts). A shape check alone
    cannot close that: catastrophic backtracking has too many spellings.

    So the match itself is bounded. The third-party ``regex`` module (declared
    as a direct dependency for exactly this) accepts ``timeout=`` per call and
    checks it inside its backtracking loop; each row's search gets whatever is
    left of ONE absolute monotonic deadline, so the whole walk — not each row —
    is bounded, and a timeout raises :class:`PeerRegexTimeout`, which the
    handler turns into a named refusal while the worker returns its slot.
    ``regex`` counts that timeout in the PROCESS's CPU seconds — not the
    thread's, not wall time (measured; see ``network.peek.
    PEER_REGEX_REPLY_RESERVE_S``): concurrent searches and any other relay
    work share the clock, which only ever stops a search sooner, and on a
    contended machine one row's wall time can run past the budget. The relay
    caps the budget small (``network.peek.PEER_REGEX_BUDGET_S``) and admits
    one regex peek per requesting device for exactly those reasons.
    ``concurrent=True`` releases the GIL during the match so the relay's link
    reader and timers keep running beside it.

    Syntax: ``regex``'s default (VERSION0) mode is the ``re``-compatible one,
    so a pattern that compiles locally means the same thing here.
    """

    def __init__(self, compiled: Any, *, deadline: float, budget_s: float) -> None:
        self._compiled = compiled
        self._deadline = deadline
        self._budget_s = budget_s

    def search(self, string: str, /) -> object | None:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise PeerRegexTimeout(self._budget_s)
        try:
            return self._compiled.search(string, timeout=remaining, concurrent=True)
        except TimeoutError:
            raise PeerRegexTimeout(self._budget_s) from None


#: Time a peer's regex gets on this device when the caller names no deadline
#: (the viewer-side pre-check never searches; tests call ``serve_peek``
#: directly). The relay handler passes the slow lane's REMAINING deadline
#: instead, see ``network.peek.serve``.
PEER_REGEX_DEFAULT_BUDGET_S = 15.0


@dataclass(frozen=True)
class WirePeekRequest:
    """A peek request rebuilt from a ``net_session_peek`` frame.

    ``given`` mirrors the tool's ``model_fields_set``: validation refuses on
    what the CALLER named, not on values, so the owner must know which keys the
    frame actually carried.
    """

    steps: int | None = None
    head: int | None = None
    before_id: str | None = None
    around_id: str | None = None
    query: str | None = None
    regex: bool = False
    digest: bool = False
    scan_before: str | None = None
    given: frozenset[str] = frozenset()


#: The request keys a ``net_session_peek`` frame may carry (beside
#: ``session_id``/``req``/``op``). Anything else is ignored rather than refused
#: so a newer viewer's optional field never breaks an older owner.
WIRE_PEEK_FIELDS = (
    "steps",
    "head",
    "before_id",
    "around_id",
    "query",
    "regex",
    "digest",
    # A search continuation cursor: an OLDER owner ignores it (and would answer
    # the newest window again), so the viewer's relay only forwards it to an
    # owner advertising ``wire.SESSION_PEEK_SCAN_BEFORE_V1``.
    "scan_before",
)


def wire_request(params: PeekRequest, given: AbstractSet[str]) -> dict[str, Any]:
    """The frame fields for one peek — only the keys the caller named."""

    out: dict[str, Any] = {}
    for name in WIRE_PEEK_FIELDS:
        if name in given:
            out[name] = getattr(params, name)
    return out


def request_from_wire(frame: Mapping[str, Any]) -> WirePeekRequest | str:
    """Rebuild and TYPE-CHECK a frame's request; a refusal sentence on bad types.

    A granted peer is still untrusted input: a string where a count belongs must
    be a refusal, never a ``TypeError`` on the owner's link thread.
    """

    given = frozenset(name for name in WIRE_PEEK_FIELDS if name in frame)
    values: dict[str, Any] = {}
    for name in ("steps", "head"):
        if name in given:
            raw = frame.get(name)
            if raw is not None and (isinstance(raw, bool) or not isinstance(raw, int)):
                return f"`{name}` must be a whole number."
            values[name] = raw
    for name in ("before_id", "around_id", "query", "scan_before"):
        if name in given:
            raw = frame.get(name)
            if raw is not None and not isinstance(raw, str):
                return f"`{name}` must be text."
            values[name] = raw
    for name in ("regex", "digest"):
        if name in given:
            values[name] = bool(frame.get(name))
    return WirePeekRequest(**values, given=given)


def compile_peek_pattern(
    params: PeekRequest, *, remote: bool, budget_s: float | None = None
) -> RowMatcher | None | str:
    """The request's regex, ``None`` for literal mode, or a refusal sentence.

    The STRIPPED query is compiled, the same spelling every other consumer
    strips to (round-2 review of the local tool, R-6). ``remote=True`` adds the
    peer-path bounds: the length cap (:data:`PEER_REGEX_MAX_CHARS`), the
    nested-quantifier pre-check, and — the real bound — a
    :class:`BoundedPeerPattern` whose searches together stop ``budget_s``
    seconds from now (default :data:`PEER_REGEX_DEFAULT_BUDGET_S`). The local
    path keeps plain ``re``, unbounded by design.
    """

    if not params.regex:
        return None
    query = str(params.query or "").strip()
    if remote:
        if len(query) > PEER_REGEX_MAX_CHARS:
            return (
                f"a `regex` query from another device is capped at "
                f"{PEER_REGEX_MAX_CHARS} characters (got {len(query)}); shorten it, or "
                "search literally without `regex`."
            )
        if _NESTED_QUANTIFIER.search(query):
            return (
                "a `regex` query from another device may not nest quantifiers "
                "(`(a+)+`-shaped patterns can run without bound); simplify it, or "
                "search literally without `regex`."
            )
    if remote:
        import regex as bounded_re

        budget = PEER_REGEX_DEFAULT_BUDGET_S if budget_s is None else max(0.0, budget_s)
        try:
            compiled = bounded_re.compile(query)
        except bounded_re.error as exc:
            return f"invalid regex '{query}': {exc}"
        return BoundedPeerPattern(compiled, deadline=time.monotonic() + budget, budget_s=budget)
    try:
        return re.compile(query)
    except re.error as exc:
        return f"invalid regex '{query}': {exc}"


def peek_need(params: PeekRequest) -> int:
    """Steps the window holds: ``steps``, else ``head``, else the default."""

    if params.steps is not None:
        return params.steps
    if params.head is not None:
        return params.head
    return _PEEK_DEFAULT_STEPS


def window_to_wire(window: _PeekWindow) -> dict[str, Any]:
    """Project bounded fields on the owner, never on the receiving device."""
    from local_operator.harness.comms import PEEK_STEP_CHARS

    def heading_for_wire(heading: str) -> str:
        # Body elision is already marked by the renderer; unusual tool lists
        # and custom headings must not defeat the character budget either.
        if len(heading) <= PEEK_STEP_CHARS:
            return heading
        return heading[:PEEK_STEP_CHARS] + f" [… {len(heading) - PEEK_STEP_CHARS} chars elided …]"

    out = window._asdict()
    out["steps"] = [
        {
            "index": step.index,
            "kind": step.kind,
            "heading": heading_for_wire(step.heading),
            "body": step.body,
        }
        for step in window.steps
    ]
    return out


# Version 1 is the per-turn fold with failure markers from tool results only.
# A pre-versioned owner can still supply useful text, but must not be credited
# with these semantics just because it sent a digest.
_PEER_DIGEST_FOLD_VERSION = 1


def digest_receipt(raw: object) -> tuple[dict[str, Any], str]:
    """Normalize owner provenance for JSON and both coordinator renderers."""
    digest: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
    version = digest.get("fold_version")
    known = type(version) is int and version == _PEER_DIGEST_FOLD_VERSION
    note = "" if known else "digest format unverified: the owner may be running an older build"
    digest.update(fold_version=version if known else None, note=note)
    text = str(digest.get("text") or "")
    return digest, "\n".join(part for part in (note, text) if part)


def window_from_wire(raw: Mapping[str, Any], *, mode: str = "") -> _PeekWindow:
    """Decode a peer window without upgrading an old search to a counted one."""

    from local_operator.harness.comms import PeekStep

    steps = [
        PeekStep(
            index=int(step.get("index") or 0),
            kind=str(step.get("kind") or ""),
            heading=str(step.get("heading") or ""),
            body=str(step.get("body") or ""),
        )
        for step in raw.get("steps") or []
        if isinstance(step, Mapping)
    ]
    fields: dict[str, Any] = {name: raw.get(name) for name in _PeekWindow._fields if name in raw}
    fields["steps"] = steps
    fields["miss"] = str(fields.get("miss") or "")
    fields["note"] = str(fields.get("note") or "")
    if mode == "search" and type(fields.get("match_count")) is not int:
        # V1 could return a useful newest-match window or a miss, but has no
        # count and makes no first-chronological-match guarantee.
        diagnostic = (
            "match count unavailable: the owner may be running an older build; "
            "first chronological match not guaranteed"
        )
        fields["match_count"] = None
        fields["match_count_complete"] = False
        # The CLI emits a qualified JSON receipt that the sessions tool may
        # decode again. Re-reading the receipt must not repeat the diagnostic.
        if fields["miss"] and not fields["miss"].endswith(f"({diagnostic})"):
            fields["miss"] += f" ({diagnostic})"
        elif not fields["miss"] and not fields["note"].endswith(diagnostic):
            fields["note"] = "; ".join(filter(None, (fields["note"], diagnostic)))
    return _PeekWindow(**fields)


def serve_peek(
    directory: Path,
    params: PeekRequest,
    given: AbstractSet[str],
    *,
    live_state: str,
    regex_budget_s: float | None = None,
    need_cap: int | None = None,
) -> dict[str, Any]:
    """Answer one REMOTE peek from this device's own journal (owner side).

    Returns ``{"mode": ..., "window": {...}}``, ``{"mode": "digest", "digest":
    {...}}``, or ``{"refusal": "<sentence>"}`` — the SAME sentences the local
    tool refuses with, because validation and the readers are the same
    functions. ``FileNotFoundError`` propagates: the caller owns the wording for
    a session with no transcript yet, exactly like the local tool does.
    :class:`PeerRegexTimeout` propagates the same way: a peer's regex that ran
    out of ``regex_budget_s`` is refused in the handler's words, which name
    this device.

    ``need_cap`` is the OWNER's own bound, never a peer field: the handler sets
    it when the requested window did not fit the reply budget and re-reads a
    smaller one. It applies after validation, so the caller's request is judged
    as sent, and it re-runs the SAME reader — the cursors then name the rows
    actually shown, which trimming a rendered window could not (steps carry
    no entry ids).
    """

    refusal = peek_validation_error(params, given)
    if refusal is not None:
        return {"refusal": refusal}
    pattern = compile_peek_pattern(params, remote=True, budget_s=regex_budget_s)
    if isinstance(pattern, str):
        return {"refusal": pattern}
    if params.digest:
        digest = _peer_peek_digest(directory, live_state=live_state)
        return {
            "mode": "digest",
            "digest": dict(digest._asdict(), fold_version=_PEER_DIGEST_FOLD_VERSION),
        }
    need = peek_need(params)
    if need_cap is not None:
        need = max(1, min(need, need_cap))
    query = str(params.query or "").strip()
    if query:
        window, mode = (
            _peer_peek_search(
                directory,
                needle=query,
                pattern=pattern,
                need=need,
                scan_before=params.scan_before,
            ),
            "search",
        )
    else:
        window, mode = _peek_read(directory, params, need=need, pattern=pattern)
    if isinstance(window, str):
        return {"refusal": window, "mode": mode}
    return {"mode": mode, "window": window_to_wire(window)}
