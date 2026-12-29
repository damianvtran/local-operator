"""Stdlib-only stat-validated file and directory caches.

Why this module exists:
    ``local-operator`` is multi-process (CLI, TUI, daemon runtimes, wake
    supervisor, and ``lop serve`` all share ``<config_dir>``). Disk remains
    authoritative; in-process caches are strictly stat-validated projections.

    Every lookup validates ``(st_dev, st_ino, st_size, st_mtime_ns)`` using
    **stat-before-read**: ``os.stat()`` runs first, and on a miss the loaded
    value is stored under the pre-read stat signature so a concurrent writer
    replacing the file mid-read resolves toward a re-read on the next call
    rather than serving stale bytes.

Import contract:
    Strictly stdlib-only so import-light leaves (``wakes/store.py``,
    ``monitors/store.py``, ``asks/store.py``, ``session/*``, ``aida/state.py``)
    can use it without widening their third-party closure.
"""

from __future__ import annotations

import copy
import heapq
import itertools
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Generic, TypeVar

T = TypeVar("T")

#: Stat signature capturing filesystem identity and content version:
#: ``(st_dev, st_ino, st_size, st_mtime_ns)``.
StatSig = tuple[int, int, int, int]

_UNSET: Any = object()


def stat_sig(info: os.stat_result) -> StatSig:
    """Extract the 4-tuple stat signature from an ``os.stat_result``."""
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


_PRIMITIVE_TYPES = (str, int, float, bool, type(None))


def clone_json(value: Any) -> Any:
    """Fast defensive copy for JSON-shaped trees (dicts, lists, primitives).

    Skips recursive calls for immutable JSON scalars inside dicts and lists,
    and falls back to :func:`copy.deepcopy` for any non-primitive / custom
    object so caller mutations can never corrupt cached values.
    """
    value_type = type(value)
    if value_type is dict:
        return {k: v if type(v) in _PRIMITIVE_TYPES else clone_json(v) for k, v in value.items()}
    if value_type is list:
        return [item if type(item) in _PRIMITIVE_TYPES else clone_json(item) for item in value]
    if value_type in _PRIMITIVE_TYPES:
        return value
    return copy.deepcopy(value)


class _CacheEntry(Generic[T]):
    """One cached value plus the stat signature it was loaded under.

    ``stamp`` is the last-use tick LRU eviction orders by. It is the ONE field
    a hit writes, and it writes it without any lock: the read path never takes
    a shared lock (see :class:`StatFileCache`). ``heap_stamp`` records the tick
    currently indexed in the eviction min-heap and is only read or mutated
    under ``_lock``.
    """

    __slots__ = ("heap_stamp", "sig", "stamp", "value")

    def __init__(self, sig: StatSig, value: T | None, stamp: int) -> None:
        self.sig = sig
        self.value = value
        self.stamp = stamp
        self.heap_stamp = stamp


class StatFileCache(Generic[T]):
    """Thread-safe bounded LRU cache validated by ``os.stat`` before every read.

    HITS ARE LOCK-FREE. The live map is held in ``self._entries``; a hit looks
    up its key directly, refreshes the entry's own LRU tick and returns, taking
    no lock at all. Only mutations (a miss store, batch publish, ``invalidate``,
    ``clear``) acquire ``self._lock``.

    Eviction uses a lazy-promotion min-heap (``self._heap``) guarded solely by
    ``self._lock``. Each entry carries a unique monotonic tick from
    ``itertools.count(1)``: hits bump ``entry.stamp`` lock-free, and eviction
    pops the smallest indexed tick, re-pushing entries whose ``stamp`` moved
    forward since indexing. That gives exact LRU ordering in amortized O(log N)
    time without O(N) full-dict copies or O(N) ``min()`` scans on every miss.

    Missing or unreadable files (``os.stat`` raising ``OSError``) are never
    cached: any stale entry is evicted and ``None`` is returned so file
    creation is observed immediately. By default (``cache_none=False``), a
    loader returning ``None`` (for example, corrupt or unparseable content) is
    likewise not cached so external repairs take effect immediately.
    """

    def __init__(self, maxsize: int = 1024) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, Any], _CacheEntry[T]] = {}
        # Min-heap of ``(heap_stamp, key)`` guarded solely by ``_lock``.
        # Stamps are strictly unique ints from ``_ticks``, so keys are never
        # compared even when ``extra_key`` holds mixed types.
        self._heap: list[tuple[int, tuple[str, Any]]] = []
        self._ticks = itertools.count(1)

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def _grow_maxsize(self, new_maxsize: int) -> None:
        """Expand capacity monotonically (used by :class:`StatDirCache` auto-sizing)."""
        with self._lock:
            if new_maxsize > self._maxsize:
                self._maxsize = new_maxsize

    def _evict_locked(self) -> None:
        """Evict least-recently-used entries until ``len(self._entries) <= self._maxsize``."""
        entries = self._entries
        heap = self._heap
        maxsize = self._maxsize
        while len(entries) > maxsize:
            while heap:
                stamp, candidate = heapq.heappop(heap)
                cur = entries.get(candidate)
                if cur is None or cur.heap_stamp != stamp:
                    continue
                cur_stamp = cur.stamp
                if cur_stamp != stamp:
                    cur.heap_stamp = cur_stamp
                    heapq.heappush(heap, (cur_stamp, candidate))
                    continue
                del entries[candidate]
                break
            else:
                oldest = min(entries, key=lambda candidate: entries[candidate].stamp)
                del entries[oldest]

        # Periodically compact stale heap nodes left by invalidations/overwrites.
        if len(heap) > max(len(entries) * 2, 64):
            compacted: list[tuple[int, tuple[str, Any]]] = []
            for key, entry in entries.items():
                snap_stamp = entry.stamp
                entry.heap_stamp = snap_stamp
                compacted.append((snap_stamp, key))
            heapq.heapify(compacted)
            self._heap = compacted

    def _apply_batch(
        self,
        puts: list[tuple[tuple[str, Any], StatSig, T | None]],
        discards: list[tuple[str, Any]],
    ) -> None:
        """Apply a directory scan's misses and invalidations under a single lock acquire."""
        with self._lock:
            entries = self._entries
            heap = self._heap
            ticks = self._ticks
            for key in discards:
                entries.pop(key, None)
            for key, sig, stored in puts:
                tick = next(ticks)
                entries[key] = _CacheEntry(sig, stored, tick)
                heapq.heappush(heap, (tick, key))
            self._evict_locked()

    def get_or_load(
        self,
        path: Path | str,
        loader: Callable[[Path], T | None],
        *,
        extra_key: Any = None,
        cache_none: bool = False,
        copy_fn: Callable[[T], T] | None = None,
        stat_result: os.stat_result | None = None,
    ) -> T | None:
        """Return cached value when ``path``'s stat signature matches, else load.

        ``stat_result`` allows directory scanners that already called
        ``DirEntry.stat()`` to avoid a redundant ``os.stat()`` syscall.
        When ``copy_fn`` is provided, both cold (miss) and warm (hit) callers
        receive isolated copies so mutating a returned value never poisons the
        cache. Without it the caller receives the SHARED stored value and must
        not mutate it: other threads may be copying or reading it at that moment.
        """
        path_str = os.fspath(path)
        key = (path_str, extra_key)

        if stat_result is None:
            try:
                info = os.stat(path_str)
            except OSError:
                self._discard(key)
                return None
        else:
            info = stat_result

        sig = stat_sig(info)
        # A HIT TAKES NO LOCK: one dict lookup, one tick store on the entry itself.
        entry = self._entries.get(key)
        if entry is not None and entry.sig == sig:
            entry.stamp = next(self._ticks)
            # THE COPY RUNS LOCK-FREE TOO. ``copy_fn`` is usually a pure-Python
            # walk (``clone_json``), so keeping it out of the lock means every
            # warm hit in every thread runs its own copy without waiting for any
            # other thread's, with no GIL handoff per waiter. The reference alone
            # is enough, because a stored value is immutable by contract: it is
            # only ever REPLACED under the lock, ``copy_fn`` callers get their own
            # copy, and a caller that passes no ``copy_fn`` promises to treat the
            # shared value as read-only.
            if entry.value is None or copy_fn is None:
                return entry.value
            return copy_fn(entry.value)

        # Load outside the lock so disk I/O / parsing never stalls warm hits
        # on unrelated keys in other threads. ``Path`` is built only here: a hit
        # never constructs one.
        value = loader(Path(path_str))
        if value is None and not cache_none:
            self._discard(key)
            return None

        # Store under the pre-read stat signature: if the file changed while
        # ``loader`` ran, the next call's stat sees the new signature and re-reads.
        stored: T | None = value
        result: T | None = value
        if value is not None and copy_fn is not None:
            result = copy_fn(value)

        with self._lock:
            tick = next(self._ticks)
            self._entries[key] = _CacheEntry(sig, stored, tick)
            heapq.heappush(self._heap, (tick, key))
            self._evict_locked()

        return result

    def _discard(self, key: tuple[str, Any]) -> None:
        """Drop one key in O(1) under ``_lock``."""
        with self._lock:
            self._entries.pop(key, None)

    def invalidate(self, path: Path | str, *, extra_key: Any = _UNSET) -> None:
        """Remove cached entries for ``path`` (all ``extra_key`` variants if omitted)."""
        path_str = os.fspath(path)
        with self._lock:
            entries = self._entries
            if extra_key is not _UNSET:
                entries.pop((path_str, extra_key), None)
                return
            matching = [key for key in entries if key[0] == path_str]
            for key in matching:
                del entries[key]

    def clear(self) -> None:
        """Drop every cached entry."""
        with self._lock:
            self._entries = {}
            self._heap = []

    def __len__(self) -> int:
        return len(self._entries)


class StatDirCache(Generic[T]):
    """Stat-validated cache for flat JSON directories (``wakes/``, ``monitors/``, ``asks/``).

    Walks ``os.scandir(root)`` without creating anything when ``root`` is absent,
    checks every matching entry's ``(st_dev, st_ino, st_size, st_mtime_ns)``
    against an internal :class:`StatFileCache`, and invokes ``loader`` only for
    new or modified files. Checking each file's stat (rather than trusting only
    the directory mtime) ensures in-place edits invalidate immediately.

    All misses discovered during one :meth:`scan_entries` pass are published in
    a single batched lock acquisition, and capacity auto-expands (up to
    ``16384``) whenever a directory holds more matching entries than the current
    ``maxsize`` so a single scan cannot self-evict (Belady thrashing).
    """

    _AUTO_EXPAND_CAP = 16384

    def __init__(self, maxsize: int = 8192) -> None:
        self._files: StatFileCache[T] = StatFileCache(maxsize=maxsize)
        self._max_auto_expand = max(maxsize, self._AUTO_EXPAND_CAP)

    def get_entry(
        self,
        path: Path | str,
        loader: Callable[[Path], T | None],
        *,
        copy_fn: Callable[[T], T] | None = clone_json,
    ) -> T | None:
        """Read one entry through the shared per-file stat cache."""
        return self._files.get_or_load(path, loader, copy_fn=copy_fn)

    def scan_entries(
        self,
        root: Path | str,
        loader: Callable[[Path], T | None],
        *,
        suffix: str = ".json",
        skip_dotfiles: bool = True,
        copy_fn: Callable[[T], T] | None = clone_json,
        raise_on_error: bool = False,
        skipped: set[str] | None = None,
    ) -> list[tuple[str, T]]:
        """Return ``[(filename, value), ...]`` sorted by filename for matching entries.

        Returns ``[]`` without creating directories when ``root`` does not exist.
        When ``raise_on_error=True``, non-``FileNotFoundError`` ``OSError``s on
        ``os.scandir`` propagate so callers can surface directory read errors.
        ``skipped`` collects matching filenames that could not be statted or
        decoded, for readers that must distinguish a partial scan from absence.
        """
        root_path = Path(root)
        try:
            with os.scandir(root_path) as it:
                raw_entries = list(it)
        except FileNotFoundError:
            return []
        except OSError:
            if raise_on_error:
                raise
            return []

        raw_entries.sort(key=lambda entry: entry.name)
        matching: list[os.DirEntry[str]] = []
        for entry in raw_entries:
            name = entry.name
            if skip_dotfiles and name.startswith("."):
                continue
            if suffix and not name.endswith(suffix):
                continue
            matching.append(entry)

        # Auto-expand capacity when a single directory exceeds current maxsize
        # so repeated scans never Belady-thrash at 0% hit rate.
        needed = len(matching)
        if needed > self._files.maxsize and self._files.maxsize < self._max_auto_expand:
            self._files._grow_maxsize(min(self._max_auto_expand, needed + 256))

        results: list[tuple[str, T]] = []
        pending_puts: list[tuple[tuple[str, Any], StatSig, T | None]] = []
        pending_discards: list[tuple[str, Any]] = []
        ticks = self._files._ticks

        try:
            for entry in matching:
                name = entry.name
                path_str = entry.path
                key = (path_str, None)
                try:
                    info = entry.stat(follow_symlinks=True)
                except OSError as exc:
                    if skipped is not None and not isinstance(exc, FileNotFoundError):
                        skipped.add(name)
                    pending_discards.append(key)
                    continue

                sig = stat_sig(info)
                cached = self._files._entries.get(key)
                if cached is not None and cached.sig == sig:
                    cached.stamp = next(ticks)
                    val = cached.value
                    if val is None:
                        if skipped is not None:
                            skipped.add(name)
                        continue
                    results.append((name, val if copy_fn is None else copy_fn(val)))
                    continue

                loaded = loader(Path(path_str))
                if loaded is None:
                    pending_discards.append(key)
                    if skipped is not None:
                        skipped.add(name)
                    continue
                pending_puts.append((key, sig, loaded))
                results.append((name, loaded if copy_fn is None else copy_fn(loaded)))
        finally:
            if pending_puts or pending_discards:
                self._files._apply_batch(pending_puts, pending_discards)

        return results

    def invalidate(self, path: Path | str) -> None:
        """Invalidate a single file entry (for example after an unlink)."""
        self._files.invalidate(path)

    def clear(self) -> None:
        """Drop every cached entry."""
        self._files.clear()

    def __len__(self) -> int:
        return len(self._files)
