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


def clone_json(value: Any) -> Any:
    """Fast defensive copy for JSON-shaped trees (dicts, lists, primitives).

    Falls back to :func:`copy.deepcopy` for any non-primitive / custom object
    so caller mutations can never corrupt cached values.
    """
    value_type = type(value)
    if value_type is dict:
        return {k: clone_json(v) for k, v in value.items()}
    if value_type is list:
        return [clone_json(v) for v in value]
    if value_type in (str, int, float, bool, type(None)):
        return value
    return copy.deepcopy(value)


class _CacheEntry(Generic[T]):
    """One cached value plus the stat signature it was loaded under.

    ``stamp`` is the last-use tick LRU eviction orders by. It is the ONE field
    a hit writes, and it writes it without any lock: the read path never takes
    a shared lock (see :class:`StatFileCache`).
    """

    __slots__ = ("sig", "stamp", "value")

    def __init__(self, sig: StatSig, value: T | None, stamp: int) -> None:
        self.sig = sig
        self.value = value
        self.stamp = stamp


class StatFileCache(Generic[T]):
    """Thread-safe bounded LRU cache validated by ``os.stat`` before every read.

    HITS ARE LOCK-FREE. The live map is an immutable ``dict`` snapshot held in
    ``self._entries``; a hit reads that reference, looks up its key, refreshes
    the entry's own LRU tick and returns, taking no lock at all. Only a
    mutation (a miss store, ``invalidate``, ``clear``) takes ``self._lock`` and
    publishes a NEW dict, so a reader always sees one consistent snapshot and
    many threads walking the same directory never queue on a shared lock. LRU
    order is a monotonic tick per entry (``next`` on an ``itertools.count`` is
    atomic under the GIL); eviction -- already under the lock -- drops the
    entry with the smallest tick.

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
        # Replaced wholesale under ``_lock``; never mutated once published.
        self._entries: dict[tuple[str, Any], _CacheEntry[T]] = {}
        self._ticks = itertools.count(1)

    @property
    def maxsize(self) -> int:
        return self._maxsize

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
        # A HIT TAKES NO LOCK: one attribute read for the current snapshot, one
        # dict lookup, one tick store on the entry itself. A concurrent writer
        # publishes a new dict and never mutates the one this reader holds.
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
            entries = dict(self._entries)
            entries[key] = _CacheEntry(sig, stored, next(self._ticks))
            while len(entries) > self._maxsize:
                oldest = min(entries, key=lambda candidate: entries[candidate].stamp)
                del entries[oldest]
            self._entries = entries

        return result

    def _discard(self, key: tuple[str, Any]) -> None:
        """Drop one key, republishing the snapshot so readers stay lock-free."""
        with self._lock:
            entries = self._entries
            if key not in entries:
                return
            updated = dict(entries)
            del updated[key]
            self._entries = updated

    def invalidate(self, path: Path | str, *, extra_key: Any = _UNSET) -> None:
        """Remove cached entries for ``path`` (all ``extra_key`` variants if omitted)."""
        path_str = os.fspath(path)
        with self._lock:
            entries = self._entries
            if extra_key is not _UNSET:
                key = (path_str, extra_key)
                if key in entries:
                    updated = dict(entries)
                    del updated[key]
                    self._entries = updated
                return
            if any(key[0] == path_str for key in entries):
                self._entries = {k: v for k, v in entries.items() if k[0] != path_str}

    def clear(self) -> None:
        """Drop every cached entry."""
        with self._lock:
            self._entries = {}

    def __len__(self) -> int:
        return len(self._entries)


class StatDirCache(Generic[T]):
    """Stat-validated cache for flat JSON directories (``wakes/``, ``monitors/``, ``asks/``).

    Walks ``os.scandir(root)`` without creating anything when ``root`` is absent,
    checks every matching entry's ``(st_dev, st_ino, st_size, st_mtime_ns)``
    against an internal :class:`StatFileCache`, and invokes ``loader`` only for
    new or modified files. Checking each file's stat (rather than trusting only
    the directory mtime) ensures in-place edits invalidate immediately.
    """

    def __init__(self, maxsize: int = 1024) -> None:
        self._files: StatFileCache[T] = StatFileCache(maxsize=maxsize)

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
        results: list[tuple[str, T]] = []
        for entry in raw_entries:
            name = entry.name
            if skip_dotfiles and name.startswith("."):
                continue
            if suffix and not name.endswith(suffix):
                continue
            try:
                info = entry.stat(follow_symlinks=True)
            except OSError as exc:
                if skipped is not None and not isinstance(exc, FileNotFoundError):
                    skipped.add(name)
                self._files.invalidate(entry.path)
                continue
            value = self._files.get_or_load(
                entry.path,
                loader,
                copy_fn=copy_fn,
                stat_result=info,
            )
            if value is None:
                if skipped is not None:
                    skipped.add(name)
                continue
            results.append((name, value))
        return results

    def invalidate(self, path: Path | str) -> None:
        """Invalidate a single file entry (for example after an unlink)."""
        self._files.invalidate(path)

    def clear(self) -> None:
        """Drop every cached entry."""
        self._files.clear()

    def __len__(self) -> int:
        return len(self._files)
