"""A process-wide cache of decoded transcript pages, with single-flight.

WHY THIS MODULE EXISTS, AND WHY IT IS NOT IN ``transcript.py``. The desktop open
path reads the same journal page more than once per open — the authoritative
``snapshot()`` page and then the SSE open frame's, which is the same read again
whenever the frontend cursor has not moved between the two requests (the normal
case for an open) — and two more surfaces re-read the same page on a timer or a
re-converge: the child panel at 1 Hz per open child, and the renderer's
``reconcileTail`` walk, which re-requests pages it already has and merges them by
id. After the backward page reader landed (#1109) each of those reads is cheap on
its own — 1.7 ms on the operator's 261 MB conversation, 8.1 ms for a suffix read
— so this is a SECOND-ORDER optimisation, not the fix for a slow open: it removes
the REPEAT, and it makes switching back to an already-visited conversation touch
no disk at all. It sits at the page read rather than on ``Transcript`` because the
TUI's page reads hold no ``Transcript`` at all (``tui/widgets/subagent_view.py``)
and the desktop bridge's history read is deliberately independent of the runtime.

The module is separate because ``transcript.py`` is a leaf the stdlib-only paths
and the TUI both import, and it holds no process-wide state today. A cache with a
single-flight map is state, and it belongs in a module whose name says so. The
dependency direction is one-way — ``page_cache`` imports ``transcript``, never the
reverse — and ``history_window`` imports the byte instrument below, so nothing can
cycle.

WHAT THE KEY IS. File IDENTITY, not a generation counter. Three writers can touch
one journal from three processes (the desktop server, the TUI, the mobile daemon),
so a counter that only this process observes would serve a stale page across a
compaction — and a WRONG page of the right conversation is exactly the failure
mode this design has to avoid. ``(st_ino, st_size, st_mtime)`` is read from the
filesystem, which makes invalidation follow the journal's existing source witness
rather than notifications anyone must remember to send:

- an append moves ``st_size``; including size as well as mtime is essential for
  ``preserve_mtime`` batches that deliberately rewind the clock;
- an equal-size in-place rewrite moves ``mtime``, so an old body cannot be joined
  to new transcript-index facts with the same inode/size;
- ``compact_file`` writes a temp file and ``os.replace``s it, which is a NEW
  inode;
- a rollback may retain its old bytes but gets a fresh read witness, which is
  what consumers require when pairing pages to immutable index publications.

TAIL PAGES REUSE ACROSS AN APPEND. A plain-journal tail read (no cursor) also
stores a :class:`TailAnchor`: the blake2b digest of the journal suffix its
returned rows were decoded from. After an append the size in the key makes the
old entry a miss, but before paying a full page decode ``_read_and_publish``
offers the newest anchored tail page of the same journal (directory, inode,
limit, visible_only) to :func:`transcript.extend_cached_tail_page`, which
verifies the digest, decodes only the bytes past the cached size, fills the
remaining slots from the cached rows with the exact ``has_more`` the reader
would compute, and returns the new suffix's anchor. Every mismatch — a
rewritten suffix, a replaced inode, a cursor request, an oversized append —
answers ``None`` and the ordinary read runs, so the extension can only make a
miss cheaper, never different.

NO WRITER CALLBACK, NO GENERATION SUBSCRIPTION, and no lock besides the one the
pool already has (see ``DesktopSessions.session``): the fingerprint IS the
invalidation. Anything that notified this cache would be a mechanism beside the
one that already decides (``desktop_sessions.py``'s ``warm`` docblock is the
in-tree statement of that rule).

THE RESIDUAL, named here because ``TranscriptPageCache``'s docstring points at
it. A rewrite that restores all three fields still preserves the old key. In
particular an inode can be recycled onto identical byte length and mtime after
an unlink/replace; strengthening that requires a new end-to-end content witness,
not a guessed ctime after the page read.

``mtime`` IS ALSO COARSER THAN THE WRITES IT MUST SEPARATE. ``st_mtime`` is a
float stopwatch with filesystem-dependent resolution, so two rewrites that land
inside one tick and keep the size are indistinguishable here — the index's own
witness has exactly the same resolution, which is why this cache is never weaker
than the facts it is joined to. Raising it means a shared, stronger source
witness carried from the page read through the index key, not a second opinion
computed here.

``compact_file``'s new inode is caught; ordinary equal-size rewrites are caught
by mtime. The remaining deliberately restored witness is documented rather than
silently upgraded: consumers and the index share the same protocol.

CROSS-THREAD DISCIPLINE, and this is the one thing a caller must not get wrong.
The cache and the flight map are mutated ONLY from the event loop: ``get`` in the
façade's own frame, ``put`` in the leader's publish step after its
``asyncio.to_thread`` returns. A closure handed to ``asyncio.to_thread`` must
never call ``get``/``put`` — that would silently introduce cross-thread mutation,
which is the shape of the freeze #401 was.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, is_dataclass
from pathlib import Path
from typing import cast

from pydantic import BaseModel

from local_operator.session import compression, open_io, open_trace
from local_operator.session.transcript import (
    TailAnchor,
    TranscriptPage,
    extend_cached_tail_page,
    read_transcript_page,
    tail_anchor_for_page,
    validate_page_request,
)

#: LRU bounds. BOTH exist, and that is measured rather than tidy: a 100-row page
#: was 167 KiB on one real conversation and 2.1 MiB on another, a 500-row page
#: 1.4-7.1 MiB, and one single row 937 KiB — so "16 entries" alone is an
#: unbounded cache in bytes on a long-lived server, and a byte budget alone would
#: evict to a single entry on the big conversations.
#:
#: THE BUDGET IS IN ACCOUNTED BYTES, WHICH ARE NOT WIRE BYTES, and that is why it
#: is larger than the sibling display cache's 2 MiB: ``retained_bytes`` charges
#: ``sys.getsizeof`` per object, which measured **1.7-2.7x** a page's serialized
#: size across six real conversations (a 100-row page on the operator's store:
#: 202 KiB/504 KiB, 306 KiB/703 KiB, 691 KiB/1502 KiB, 2.0 MiB/5.4 MiB, and
#: 48 MiB/84 MiB on the session whose rows are enormous). At 4 MiB accounted the
#: cache admitted NOTHING for any of the ordinary ones — measured, by the
#: benchmark's own oversize tally, on a 9 MB conversation whose 100-row page
#: accounts 4.6 MiB — so the bound would be a bound on an empty cache. 24 MiB
#: holds roughly five ordinary pages and still REFUSES the 84 MiB one, which is
#: the right answer for it: holding that page costs more than re-reading it.
PAGE_CACHE_ENTRIES = 16
PAGE_CACHE_BYTES = 24 * 1024 * 1024
#: The same fixed allowance the display cache uses, for the LRU nodes and the
#: key's own objects. Accounted bytes are an OVER-estimate (``sys.getsizeof``
#: charges CPython per-object overhead), so the effective ceiling is under the
#: nominal one — the safe direction, and the reason a re-tune must be sized
#: against ACCOUNTED bytes rather than wire-sized ones.
_PAGE_CACHE_ALLOWANCE = 4096


#: Exact types that hold no references the walk follows: none of them is a
#: ``BaseModel``, a dataclass or a container, so the old chain sized them and
#: stopped, and the fast path does the same without asking.
_SCALARS = frozenset({str, int, float, bool, type(None), bytes})


def retained_bytes(value: object, limit: int) -> int | None:
    """Bound ``value``'s reachable data, including keys, tool metadata and media.

    Moved here from ``history_window`` (its only other call site was
    ``_DisplayWindowCache.put``) because this cache needs the same instrument and
    a second copy of a walk this fiddly would drift. ``None`` means "over
    ``limit``", which the callers read as "do not admit this" — the same
    conservative answer a page too large to cache gets.

    THE ``dataclass`` BRANCH IS LOAD-BEARING, not a nicety. The walk descends
    into ``BaseModel`` (via ``__dict__``), ``dict`` and the container types, but
    ``TranscriptPage`` and ``TranscriptEntry`` are plain ``@dataclass``es, so
    without the branch below the walk stops AT the page and never sees its rows:
    a 2 MiB page would be accounted as a few dozen bytes and the byte bound
    would be inert. The test that pins this asserts the figure EXCEEDS the
    page's serialized size, because a dead instrument returns a reading rather
    than an error (AGENTS.md §Timing) and this one is one missing branch away
    from reporting megabytes as 48 bytes.

    Deliberately an OVER-estimate, exactly as ``sys.getsizeof`` would have it:
    measured 1.7-2.7x a page's serialized size over six real conversations, so a
    byte budget must be sized against ACCOUNTED bytes rather than wire ones — the
    page cache's own constant says what happens when it is not. Shared immutable
    values count once within a page and conservatively again across entries.
    Framework class/schema objects are process-global, not retained here.
    """
    # Identity-keyed, and safe only because nothing here is freed mid-walk: the
    # page and its key are held by `level`/the caller for the whole traversal,
    # so no id() can be recycled into a false "already counted".
    seen: set[int] = set()
    total = 0
    # LEVEL BY LEVEL, AND THE COMMON TYPES BY EXACT ``type`` FIRST
    # (conversation-first-paint R5, 2026-10-27). This ran on the event loop in
    # every page-cache ``put`` (since PR #4012 the serving read sizes in its
    # worker; see ``_read_and_publish``), before the open's snapshot: 9-16 ms for a 100-200
    # row page of the 51.7 MB fixture, 12 ms median under load. A page is almost
    # entirely ``dict``/``list``/``str`` from ``json.loads``, so an exact-type
    # test settles nearly every object before the generic ``isinstance`` chain
    # (``BaseModel`` first, which is an ABC-style check per object), and summing a
    # whole level through ``map(sys.getsizeof, ...)`` keeps the per-object work
    # in C. ~40% less CPU, measured on that page.
    #
    # THE FIGURE IS UNCHANGED, TO THE BYTE: each object is still charged once
    # by identity, and the subclass branches below are the old chain in its old
    # order, so a ``dict`` subclass or a namedtuple descends exactly as before
    # (``test_retained_bytes_matches_the_reference_walk_on_every_shape`` holds
    # the old walk as its oracle). One behavioural difference, in the safe
    # direction: the over-limit check now fires per level rather than per
    # object, so an oversize page is refused after a few more objects are sized.
    level: list[object] = [value]
    while level:
        fresh: list[object] = []
        for item in level:
            identity = id(item)
            if identity not in seen:
                seen.add(identity)
                fresh.append(item)
        total += sum(map(sys.getsizeof, fresh))
        if total > limit:
            return None
        level = []
        descend = level.extend
        for item in fresh:
            kind = type(item)
            # ``cast``: pyright does not narrow on an exact ``type(...) is``.
            if kind is dict:
                mapping = cast("dict[object, object]", item)
                descend(mapping)
                descend(mapping.values())
            elif kind is list or kind is tuple:
                descend(cast("list[object]", item))
            elif kind in _SCALARS:
                continue
            elif isinstance(item, BaseModel):
                descend(
                    (
                        item.__dict__,
                        item.__pydantic_fields_set__,
                        item.__pydantic_extra__,
                        item.__pydantic_private__,
                    )
                )
            elif is_dataclass(item) and not isinstance(item, type):
                descend(vars(item).values())
            elif isinstance(item, dict):
                descend(item)
                descend(item.values())
            elif isinstance(item, (list, tuple, set, frozenset)):
                descend(item)
    return total


@dataclass(frozen=True)
class PageKey:
    """The identity of one page read: which file, and which window of it.

    ``directory`` is the session directory as a string (not a ``Path``, so the
    key is hashable and comparable across the two processes' spellings of the
    same directory). ``inode``, ``size`` and ``mtime`` are the invalidation;
    equal-size overwrites must not retain old bodies/source witnesses while the
    index projection already names the new journal. This matches the existing
    source protocol, not a stronger ctime/mtime-restoration guarantee. The cursor
    fields make the key a page's identity rather than
    merely its file's.

    The anchored mode's fields are the REQUESTED values rather than the defaults
    the reader resolves: two spellings of one window (``before=None`` and the
    number it resolves to) key apart and cost one duplicate read in a case that
    is rare by construction, while resolving the defaults in two places is how
    the cache and the reader would come to disagree about what the key names.
    """

    directory: str
    inode: int
    size: int
    before_id: str | None
    through_id: str | None
    around_id: str | None
    before: int | None
    after: int | None
    limit: int
    mtime: float = 0.0
    archive_generation: compression.ArchiveGeneration | None = None
    visible_only: bool = False


def page_key(
    directory: str | Path,
    *,
    before_id: str | None = None,
    through_id: str | None = None,
    around_id: str | None = None,
    before: int | None = None,
    after: int | None = None,
    limit: int = 100,
    visible_only: bool = False,
) -> PageKey | None:
    """``directory``'s current page key, or ``None`` when its journal is absent.

    A missing journal is not an error here: the façade turns it into an ordinary
    uncached read, so the caller still gets the reader's own ``FileNotFoundError``
    rather than a second, differently-worded one from this module.
    """
    # The PHYSICAL source, archive included: a cache keyed on a stat of the
    # plain name answers ``None`` for every compressed session, which turns
    # every page read into an uncached one rather than a wrong one — but the
    # archive carries the same inode/size/mtime identity the key needs.
    path, codec = compression.transcript_source(Path(directory))
    try:
        stat = path.stat()
    except OSError:
        return None
    return PageKey(
        directory=str(Path(directory)),
        inode=stat.st_ino,
        size=stat.st_size,
        mtime=stat.st_mtime,
        before_id=before_id,
        through_id=through_id,
        around_id=around_id,
        before=before,
        after=after,
        limit=limit,
        archive_generation=(path.name, compression.journal_file_stamp(stat)) if codec else None,
        visible_only=visible_only,
    )


class TranscriptPageCache:
    """A bounded LRU of decoded pages, keyed by :class:`PageKey`.

    Every failure mode here is ordinary: a page too large to admit is a MISS, an
    evicted key is a MISS, a cold cache is a MISS. Nothing on the read path
    raises because of this class, and nothing about a stale entry can be
    observed without a file whose identity is unchanged (THE RESIDUAL, in the
    module docstring, states which shapes reach that and why neither is
    reachable from this codebase's writers).
    """

    def __init__(
        self, *, entries: int = PAGE_CACHE_ENTRIES, byte_budget: int = PAGE_CACHE_BYTES
    ) -> None:
        self._entries: OrderedDict[PageKey, tuple[TranscriptPage, int]] = OrderedDict()
        #: Tail anchors by the key they were measured under (only tail reads of
        #: plain journals carry one). Dropped with their entry, so the anchor
        #: set is bounded by the entry set.
        self._anchors: dict[PageKey, TailAnchor] = {}
        self._accounted = 0
        self._entries_cap = entries
        self._byte_cap = byte_budget
        # Evidence counters, for the benchmark's tally and for a test that has to
        # prove a hit did no second read. They are read by the bench only and
        # never asserted on a clock.
        self.hits = 0
        self.misses = 0
        self.oversize = 0

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    @property
    def accounted_bytes(self) -> int:
        return self._accounted

    def get(self, key: PageKey) -> TranscriptPage | None:
        cached = self._entries.get(key)
        if cached is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        # SHARED, not copied, and what makes that safe is the CONSUMERS rather
        # than any immutability: every consumer only reads — the desktop
        # envelope re-serializes each row with ``to_json()``, the TUI folds rows
        # into its own list of ``SubagentEntry``. Do not read more into it than
        # that. ``TranscriptPage`` is ``frozen=True`` so its ``entries`` tuple
        # cannot be reassigned, but ``TranscriptEntry`` is NOT frozen and its
        # ``payload`` is a plain dict, so this is a contract on callers, not a
        # type guarantee — and freezing the entry type would not buy it either,
        # because freezing forbids attribute assignment, not dict mutation. A
        # future caller that mutates a row must copy first; ``_DisplayWindowCache``
        # copies for exactly that reason, over pydantic models rendering does
        # annotate. A page is therefore hundreds of kilobytes of JSON parsed once
        # per switch rather than once per request, which is the whole point.
        return cached[0]

    @property
    def admit_limit(self) -> int:
        """The accounted-byte ceiling one entry is sized against (``retained_bytes``'s limit)."""
        return self._byte_cap - _PAGE_CACHE_ALLOWANCE

    def put(self, key: PageKey, page: TranscriptPage) -> None:
        """Size ``page`` on the CALLING thread, then admit it.

        The serving path does not use this: ``_read_and_publish`` sizes the page
        in its read worker and calls :meth:`put_sized`, because the walk is the
        biggest CPU step a cold page read put on the loop (see there).
        """
        self.put_sized(key, page, retained_bytes((key, page), self.admit_limit))

    def put_sized(
        self,
        key: PageKey,
        page: TranscriptPage,
        size: int | None,
        anchor: TailAnchor | None = None,
    ) -> None:
        """Admit ``page`` at an already-measured ``size`` (``None`` = over :attr:`admit_limit`).

        ``size`` must be ``retained_bytes((key, page), self.admit_limit)`` for
        THIS cache, measured on the same unmutated page; the byte bound is only
        as honest as that figure. ``anchor``, when given, is the verified tail
        suffix the page was decoded from (see :func:`tail_anchor_for_page`).
        """
        if size is None:
            self.oversize += 1
            return
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._accounted -= previous[1]
        self._anchors.pop(key, None)
        while self._entries and (
            len(self._entries) >= self._entries_cap
            or self._accounted + size > self._byte_cap - _PAGE_CACHE_ALLOWANCE
        ):
            evicted_key, (_, removed) = self._entries.popitem(last=False)
            self._anchors.pop(evicted_key, None)
            self._accounted -= removed
        self._entries[key] = (page, size)
        if anchor is not None:
            self._anchors[key] = anchor
        self._accounted += size

    def reusable_tail_anchor(self, key: PageKey) -> tuple[TranscriptPage, TailAnchor] | None:
        """Newest cached tail page that ``key`` can be extended from, if any.

        Only a tail request (no cursor, no anchor window) of a plain journal can
        extend: the matching cached entry is the newest page of the SAME journal
        (same directory and inode) with the same ``limit`` and ``visible_only``
        whose size is smaller than ``key``'s (the journal grew) and whose
        verified anchor covers its whole returned suffix. Keyed by
        ``(directory, inode)`` so a replaced file (new inode) never extends.
        """
        if (
            key.before_id is not None
            or key.through_id is not None
            or key.around_id is not None
            or key.before is not None
            or key.after is not None
            or key.archive_generation is not None
        ):
            return None
        best: tuple[int, TranscriptPage, TailAnchor] | None = None
        for old_key, anchor in self._anchors.items():
            if (
                old_key.directory != key.directory
                or old_key.inode != key.inode
                or old_key.limit != key.limit
                or old_key.visible_only != key.visible_only
                or old_key.size >= key.size
                or anchor.size != old_key.size
                or anchor.size <= anchor.suffix_start
            ):
                continue
            cached = self._entries.get(old_key)
            if cached is None:
                continue
            page = cached[0]
            if (
                page.source_signature is None
                or page.source_is_plain is not True
                or page.archive_generation is not None
                or not page.entries
            ):
                continue
            if best is None or anchor.size > best[0]:
                best = (anchor.size, page, anchor)
        if best is None:
            return None
        return best[1], best[2]

    def invalidate(self, directory: str | Path) -> None:
        """Drop every page of one session directory, whatever its identity.

        Not needed by the read path — a compaction or an append already moves the
        key — but a caller that knows a session is gone (a delete, a fork that
        emptied one) should not leave its pages resident until the LRU turns over.
        """
        prefix = str(Path(directory))
        for key in [k for k in self._entries if k.directory == prefix]:
            _, removed = self._entries.pop(key)
            self._anchors.pop(key, None)
            self._accounted -= removed

    def reset(self) -> None:
        """Drop everything, counters included. For tests and for a benchmark cell."""
        self._entries.clear()
        self._anchors.clear()
        self._accounted = 0
        self.hits = 0
        self.misses = 0
        self.oversize = 0


#: The process-wide cache. One per process is the coherent unit: the desktop server
#: is a single uvicorn process holding one ``DesktopSessions`` (cached on
#: ``app.state``), and the TUI is a DIFFERENT process with its own copy — which is
#: correct, because they hold different journals' worth of state and neither can
#: see the other's. A per-``DesktopSessions`` cache would miss the TUI entirely and
#: would be no more correct.
_PAGE_CACHE = TranscriptPageCache()

#: The single-flight map: ``PageKey -> (loop, task)``. Two ``snapshot()`` calls in
#: one switch do the identical read, and they do it on one event loop, in
#: ``asyncio.to_thread`` workers whose parses serialise against the loop through
#: the GIL — so the duplicate is not merely wasted work, it is loop contention on
#: the conversations that are already slow. The loop is carried per entry because
#: an entry left behind by a torn-down test loop must read as ABSENT: awaiting a
#: future bound to a dead loop raises ``RuntimeError``, and ``tests/unit/tui/*``
#: create and tear down loops inside one process.
_FLIGHTS: dict[PageKey, tuple[asyncio.AbstractEventLoop, asyncio.Task[TranscriptPage]]] = {}


def page_cache() -> TranscriptPageCache:
    """The process-wide cache — for a caller that must observe or clear it."""
    return _PAGE_CACHE


def reset_page_cache() -> None:
    """Empty the process-wide cache and forget every in-flight read."""
    _PAGE_CACHE.reset()
    _FLIGHTS.clear()
    from local_operator.session.condensed_page_cache import reset_condensed_page_cache

    reset_condensed_page_cache()


def _forget(key: PageKey, settled: asyncio.Task[TranscriptPage]) -> None:
    # Identity-checked, so a later read that replaced this entry on a fresh loop
    # does not lose its own flight to this one's completion.
    current = _FLIGHTS.get(key)
    if current is not None and current[1] is settled:
        del _FLIGHTS[key]


def _resolve_cursor_offset_hint(
    directory: str, cursor_id: str | None, key: PageKey | None
) -> int | None:
    """Resolve an optional verified byte-offset hint for ``cursor_id`` in O(1).

    Checks the resident :class:`TranscriptIndex` first (zero I/O), then the
    witnessed SQLite companion (:func:`index_read_model.byte_range`). Any miss,
    mismatch, or error returns ``None`` so ``read_transcript_page`` falls back
    silently to its backward needle scan — this hint accelerates every surface
    (Desktop, Mobile, Mesh, Subagent Viewer, TUI) without ever changing results.
    """
    if not cursor_id:
        return None
    session_dir = Path(directory)
    if session_dir.parent.name != "sessions":
        return None
    root = session_dir.parent.parent
    sid = session_dir.name
    try:
        from local_operator.session import index_read_model, transcript_index

        resident = transcript_index.resident(root, sid)
        if resident is not None:
            sig = resident.sig
            sig_inode = sig.get("inode")
            sig_size = sig.get("size")
            if key is None or (
                isinstance(sig_inode, int)
                and sig_inode == key.inode
                and isinstance(sig_size, int)
                and sig_size <= key.size
            ):
                span = resident.journal_ranges.get(cursor_id)
                if span is not None:
                    return span[0]
        source = (key.inode, key.size, key.mtime) if key is not None else None
        res = index_read_model.byte_range(root, sid, cursor_id, source=source, prefix_ok=True)
        if res.state == "ready" and isinstance(res.value, tuple):
            return int(res.value[0])
    except Exception:  # noqa: BLE001 — advisory O(1) hint; never fail a page read
        return None
    return None


async def _read_and_publish(
    key: PageKey | None,
    directory: str,
    before_id: str | None,
    through_id: str | None,
    around_id: str | None,
    before: int | None,
    after: int | None,
    limit: int,
    visible_only: bool,
) -> TranscriptPage:
    """The one read behind a key, published only if the file did not move.

    THE RE-STAT IS THE PUBLICATION GUARD. A read that spans a compaction or an
    append must not become the cached answer: the page it decoded is a real
    answer to the request (today's behaviour, and not this change's to fix), but
    it is not necessarily the answer for the identity it was keyed under. So the
    façade takes the stat before the read and this takes it again after, and only
    an unchanged ``(st_ino, st_size)`` is cached. This runs in the task's own
    frame, on the loop, after ``to_thread`` returns — never inside the closure.

    THE ADMISSION SIZE IS MEASURED IN THE WORKER, not on the loop (PR #4012
    gate, full-suite run 43701985694). ``retained_bytes`` walks every object of
    the page in Python; on the cold-open guard's 2,000-job fixture it was the
    WHOLE worst loop tick -- 41-57 ms of loop-thread CPU, 98-100 ms under
    ``--cov`` line tracing, 323 ms on a CI coverage shard -- while every other
    loop callback of the open stayed under 16 ms. The page is freshly decoded
    and referenced only by this worker until it returns, and the key is frozen,
    so the identity-keyed walk is as safe here as on the loop. Sizing BEFORE
    the re-stat wastes one walk when the file moved, which is the rare case;
    the walk is bounded by ``admit_limit`` either way.
    """
    cache = _PAGE_CACHE
    # The extension candidate is resolved HERE, on the loop: cache state is
    # loop-owned (see the module docstring) while the read below runs in a
    # worker thread, which only reads the frozen page and anchor it was handed.
    candidate = cache.reusable_tail_anchor(key) if key is not None else None

    def read_and_size() -> tuple[TranscriptPage, int | None, TailAnchor | None]:
        if candidate is not None:
            previous, anchor = candidate
            extended = extend_cached_tail_page(
                directory,
                previous=previous,
                anchor=anchor,
                inode=key.inode if key is not None else 0,
                limit=limit,
                visible_only=visible_only,
            )
            if extended is not None:
                page_out, anchor_out = extended
                size_out = retained_bytes((key, page_out), cache.admit_limit) if key else None
                return page_out, size_out, anchor_out
        cursor_id = through_id or before_id or around_id
        offset_hint = _resolve_cursor_offset_hint(directory, cursor_id, key)
        page = read_transcript_page(
            directory,
            before_id=before_id,
            through_id=through_id,
            around_id=around_id,
            before=before,
            after=after,
            limit=limit,
            cursor_offset_hint=offset_hint,
            visible_only=visible_only,
        )
        if key is None:
            return page, None, None
        size = retained_bytes((key, page), cache.admit_limit)
        # Only a tail read of a plain journal is extendable after an append;
        # ``tail_anchor_for_page`` itself answers None for archived/raced pages.
        anchor_out = (
            tail_anchor_for_page(directory, page)
            if through_id is None and before_id is None and around_id is None
            else None
        )
        return page, size, anchor_out

    page, size, anchor = await open_io.offload(read_and_size)
    if (
        key is not None
        # A re-stat of an archive binds the key, not the decoded rows. A
        # racing resolver must not publish a page under a different archive.
        and key.archive_generation == page.archive_generation
        and (key.archive_generation is not None or page.source_is_plain is not False)
        and page_key(
            directory,
            before_id=before_id,
            through_id=through_id,
            around_id=around_id,
            before=before,
            after=after,
            limit=limit,
            visible_only=visible_only,
        )
        == key
    ):
        cache.put_sized(key, page, size, anchor)
    return page


async def load_transcript_page(
    directory: str | Path,
    *,
    before_id: str | None = None,
    through_id: str | None = None,
    around_id: str | None = None,
    before: int | None = None,
    after: int | None = None,
    limit: int = 100,
    visible_only: bool = False,
) -> TranscriptPage:
    """A cached, single-flighted :func:`read_transcript_page`.

    Same contract, same special returns, same precondition errors — the
    preconditions are validated by the reader's own validator so a caller cannot
    tell which entry point answered it. What changes is only who pays for the
    read: the first caller for a key pays it, every other caller for the same
    key shares that one read, and a caller for a key this process has already
    read pays nothing at all.

    The anchored mode is part of the key through its REQUESTED fields (see
    :class:`PageKey`), so an around read is single-flighted and invalidated
    exactly like every other page — no second caching story to keep in step.

    The returned page is SHARED with the cache and with any other caller for the
    same key: read the rows, do not mutate them (see :meth:`TranscriptPageCache.get`).
    """
    validate_page_request(before_id, through_id, around_id, before, after, limit)
    directory = str(directory)
    key = page_key(
        directory,
        before_id=before_id,
        through_id=through_id,
        around_id=around_id,
        before=before,
        after=after,
        limit=limit,
        visible_only=visible_only,
    )
    if key is not None:
        cached = _PAGE_CACHE.get(key)
        if cached is not None:
            if open_trace.enabled():
                # A HIT IS THE CHEAPEST PAGE ANSWER and it is invisible from the
                # outside: ``page.hit`` says the re-open did not re-decode the
                # journal, which is the structural fact the timing budget cares
                # about (a ``page.read`` row beside it is the miss that paid).
                open_trace.mark(
                    "page.hit",
                    session=Path(directory).name,
                    before_id=before_id or "",
                    limit=limit,
                )
            return cached
    loop = asyncio.get_running_loop()
    flight = _FLIGHTS.get(key) if key is not None else None
    if flight is not None and flight[0] is loop:
        # A FOLLOWER. ``shield`` because a follower's cancellation must not cancel
        # the read the other waiter — or the leader's own request — depends on;
        # the task is not the follower's to end.
        return await asyncio.shield(flight[1])
    read_at = time.monotonic()
    task = asyncio.create_task(
        _read_and_publish(
            key,
            directory,
            before_id,
            through_id,
            around_id,
            before,
            after,
            limit,
            visible_only,
        )
    )
    if key is not None:
        _FLIGHTS[key] = (loop, task)
        # A done-callback rather than a ``finally`` around every awaiter: it fires
        # for cancellation and for failure alike, so a cancelled leader cannot
        # orphan the entry, and a leader whose own await is cancelled still
        # publishes for whoever is left.
        task.add_done_callback(lambda settled: _forget(key, settled))
    value = await asyncio.shield(task)
    if open_trace.enabled():
        # THE MISS THAT PAID: decode + journal read, in milliseconds, under the
        # same key fields as ``page.hit`` so a trace can be read as a sequence
        # of hits and misses per open.
        open_trace.mark(
            "page.read",
            (time.monotonic() - read_at) * 1000,
            session=Path(directory).name,
            before_id=before_id or "",
            limit=limit,
        )
    return value
