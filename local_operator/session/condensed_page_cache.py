"""Bounded process-wide LRU of assembled condensed pages, keyed by source witness.

WHY THIS EXISTS. Opening a conversation builds the same condensed first-paint
page twice in one switch (the authoritative snapshot and the SSE open frame's
read), and every quiet re-open paid the whole decode/strip/bound again -- 0.5 s+
on a large journal even when nothing had changed since the last open. This cache
makes that repeat a dict lookup while keeping the page's semantics exact.

THE KEY IS FILE IDENTITY, NOT A GENERATION COUNTER, the same discipline as
:mod:`page_cache`: the desktop server, TUI, mobile daemon and a background index
publisher are separate writers, so invalidation follows the witness the reader
already proved rather than notifications someone must remember to send:

- the journal's ``(st_ino, st_size, st_mtime)``: an append moves size, an
  equal-size rewrite moves mtime, a compaction replaces the inode;
- the publication's content-addressed token and index head identity, plus the
  companion file identity: publishing a new companion for the same journal (for
  example warming the index after a cold open) changes the key, so a streaming
  answer can never mask the indexed one;
- every request argument that changes the assembled page (cursor/anchor, limit,
  display mode, hide-cross-session, live tail, journal order + order_ids,
  negotiated capabilities, wire budget).

The value is a :class:`CondensedPageResult` shared READ-ONLY, like a
:class:`page_cache` page: every consumer only reads it (the bridge copies the
fields into its answer and the desktop frame filters are copy-on-write). A
caller that mutates a row must copy it first.

SIZING runs in the read worker that produced the page (``put_sized``), never on
the event loop, and is a BOUND rather than a walk: the reader already knows an
upper bound of the page's serialized wire bytes (``CondensedPageResult.wire_bytes``
from its bounding step), and ``page_cache.retained_bytes`` measures 1.7-2.7x a
page's serialized size, so the accounted figure is ``3 x wire + 4 KiB``. The old
full object-graph walk (``retained_bytes``) cost 10-800 ms of foreground Python
per assembled page (live ``history_size_ms`` p90 89.6 / max 798.7) to refine an
LRU estimate that only has to stay conservative.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

#: Fixed per-page overhead (the result dataclass, its lists and the rows'
#: container objects) and the measured over-estimate factor of the accounted
#: reach over serialized size (``page_cache.retained_bytes``: 1.7-2.7x over six
#: real conversations, so 3x plus the fixed base bounds it without a walk).
_RETAINED_BASE_BYTES = 4096
_RETAINED_PER_WIRE_BYTE = 3

#: LRU bounds: an assembled page is wire-bounded by the request budget (256 KiB
#: first-paint, 4 MiB history), and accounted bytes run ~2-3x wire bytes, so
#: 24 MiB holds several ordinary pages and refuses an outsized one rather than
#: evicting everything else for it.
CONDENSED_PAGE_CACHE_ENTRIES = 16
CONDENSED_PAGE_CACHE_BYTES = 24 * 1024 * 1024
_CACHE_ALLOWANCE = 4096


@dataclass(frozen=True, slots=True)
class CondensedPageMeta:
    """Provenance of one cached assembled page.

    ``request_key`` is every request argument except the source witness, so a
    later read of the same request can find a previous page whose witness moved
    only by an append. ``append_base`` is the reader-owned
    :class:`~local_operator.session.condensed_reader.CondensedAppendBase` (its
    window runs plus the verified append anchor); opaque here so this module
    stays independent of the reader's types.
    """

    request_key: Any
    append_base: Any = None


class CondensedPageCache:
    """Thread-safe LRU of :class:`CondensedPageResult` values keyed by witness."""

    __slots__ = (
        "_entries",
        "_meta",
        "_accounted",
        "_lock",
        "_entries_cap",
        "_byte_cap",
        "hits",
        "misses",
        "oversize",
    )

    def __init__(
        self,
        *,
        entries_cap: int = CONDENSED_PAGE_CACHE_ENTRIES,
        byte_cap: int = CONDENSED_PAGE_CACHE_BYTES,
    ) -> None:
        self._entries: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._meta: dict[Any, CondensedPageMeta] = {}
        self._accounted = 0
        self._lock = threading.Lock()
        self._entries_cap = max(1, int(entries_cap))
        self._byte_cap = max(1, int(byte_cap))
        self.hits = 0
        self.misses = 0
        self.oversize = 0

    @property
    def admit_limit(self) -> int:
        """Accounted-byte ceiling one entry is sized against."""
        return self._byte_cap - _CACHE_ALLOWANCE

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def accounted_bytes(self) -> int:
        with self._lock:
            return self._accounted

    def get(self, key: Any) -> Any | None:
        with self._lock:
            cached = self._entries.get(key)
            if cached is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return cached[0]

    def append_candidate(self, request_key: Any) -> tuple[Any, CondensedPageMeta] | None:
        """Newest cached page of ``request_key`` carrying an append base.

        The candidate is the one whose anchor covers the longest source witness
        (the most recent append generation), so a chain of appends keeps
        extending from the latest assembled page.
        """
        with self._lock:
            best: tuple[Any, CondensedPageMeta] | None = None
            best_size = -1
            for key, cached in self._entries.items():
                meta = self._meta.get(key)
                if meta is None or meta.request_key != request_key or meta.append_base is None:
                    continue
                anchor = getattr(meta.append_base, "anchor", None)
                size = int(getattr(anchor, "size", -1))
                if size > best_size:
                    best_size = size
                    best = (cached[0], meta)
            return best

    def put_sized(
        self,
        key: Any,
        value: Any,
        size: int | None,
        *,
        meta: CondensedPageMeta | None = None,
    ) -> None:
        """Admit ``value`` at a size measured off the loop (``None`` = too big)."""
        if size is None:
            with self._lock:
                self.oversize += 1
            return
        with self._lock:
            previous = self._entries.pop(key, None)
            self._meta.pop(key, None)
            if previous is not None:
                self._accounted -= previous[1]
            while self._entries and (
                len(self._entries) >= self._entries_cap or self._accounted + size > self.admit_limit
            ):
                evicted_key, (_, removed) = self._entries.popitem(last=False)
                self._meta.pop(evicted_key, None)
                self._accounted -= removed
            self._entries[key] = (value, size)
            if meta is not None:
                self._meta[key] = meta
            self._accounted += size

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()
            self._meta.clear()
            self._accounted = 0
            self.hits = self.misses = self.oversize = 0


_CACHE = CondensedPageCache()


def condensed_page_cache() -> CondensedPageCache:
    """The process-wide condensed page cache."""
    return _CACHE


def reset_condensed_page_cache() -> None:
    """Empty the process-wide condensed page cache."""
    _CACHE.reset()


def size_condensed_page(result: Any) -> int | None:
    """Accounted reach of ``result``, bounded from the page's known wire size.

    ``None`` means "over the cache's per-entry ceiling" (the same answer the
    walk gave), not an error. A page with no measured bound (the empty /
    cursor-missing early returns: ``wire_bytes`` is ``None``) is accounted at
    the fixed base alone. No object-graph walk runs here, so a large page costs
    the caller one attribute read instead of tens to hundreds of milliseconds
    of foreground Python.
    """
    wire = getattr(result, "wire_bytes", None) or 0
    size = _RETAINED_BASE_BYTES + _RETAINED_PER_WIRE_BYTE * int(wire)
    return size if size <= _CACHE.admit_limit else None


__all__ = [
    "CONDENSED_PAGE_CACHE_BYTES",
    "CONDENSED_PAGE_CACHE_ENTRIES",
    "CondensedPageCache",
    "CondensedPageMeta",
    "condensed_page_cache",
    "reset_condensed_page_cache",
    "size_condensed_page",
]
