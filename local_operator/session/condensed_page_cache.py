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
the event loop, matching ``page_cache._read_and_publish``'s reason: measuring the
accounted reach of a page is milliseconds of Python on the loop otherwise.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

from local_operator.session.page_cache import retained_bytes

#: LRU bounds: an assembled page is wire-bounded by the request budget (256 KiB
#: first-paint, 4 MiB history), and accounted bytes run ~2-3x wire bytes, so
#: 24 MiB holds several ordinary pages and refuses an outsized one rather than
#: evicting everything else for it.
CONDENSED_PAGE_CACHE_ENTRIES = 16
CONDENSED_PAGE_CACHE_BYTES = 24 * 1024 * 1024
_CACHE_ALLOWANCE = 4096


class CondensedPageCache:
    """Thread-safe LRU of :class:`CondensedPageResult` values keyed by witness."""

    __slots__ = (
        "_entries",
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

    def put_sized(self, key: Any, value: Any, size: int | None) -> None:
        """Admit ``value`` at a size measured off the loop (``None`` = too big)."""
        if size is None:
            with self._lock:
                self.oversize += 1
            return
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._accounted -= previous[1]
            while self._entries and (
                len(self._entries) >= self._entries_cap or self._accounted + size > self.admit_limit
            ):
                _evicted_key, (_, removed) = self._entries.popitem(last=False)
                self._accounted -= removed
            self._entries[key] = (value, size)
            self._accounted += size

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()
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
    """Accounted reach of ``result`` under this cache's per-entry ceiling."""
    return retained_bytes(result, _CACHE.admit_limit)


__all__ = [
    "CONDENSED_PAGE_CACHE_BYTES",
    "CONDENSED_PAGE_CACHE_ENTRIES",
    "CondensedPageCache",
    "condensed_page_cache",
    "reset_condensed_page_cache",
    "size_condensed_page",
]
