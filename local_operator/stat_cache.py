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
import os
import threading
from collections import OrderedDict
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


class StatFileCache(Generic[T]):
    """Thread-safe bounded LRU cache validated by ``os.stat`` before every read.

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
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[str, Any], tuple[StatSig, T | None]] = OrderedDict()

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
        target = Path(path)
        path_str = os.fspath(target)
        key = (path_str, extra_key)

        if stat_result is None:
            try:
                info = os.stat(path_str)
            except OSError:
                with self._lock:
                    self._entries.pop(key, None)
                return None
        else:
            info = stat_result

        sig = stat_sig(info)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None and cached[0] == sig:
                self._entries.move_to_end(key)
                hit = True
                cached_val = cached[1]
            else:
                hit = False
                cached_val = None
        if hit:
            # COPY OUTSIDE THE LOCK. ``copy_fn`` is usually a pure-Python walk
            # (``clone_json``), so holding the one cache lock across it made every
            # warm hit in every thread wait for every other thread's copy, with a
            # GIL handoff per waiter: a lock convoy the event loop joined whenever
            # it read through here. The reference alone is enough, because a stored
            # value is immutable by contract: it is only ever REPLACED under the
            # lock, ``copy_fn`` callers get their own copy, and a caller that
            # passes no ``copy_fn`` promises to treat the shared value as read-only.
            if cached_val is None or copy_fn is None:
                return cached_val
            return copy_fn(cached_val)

        # Load outside the lock so disk I/O / parsing never stalls warm hits
        # on unrelated keys in other threads.
        value = loader(target)
        if value is None and not cache_none:
            with self._lock:
                self._entries.pop(key, None)
            return None

        # Store under the pre-read stat signature: if the file changed while
        # ``loader`` ran, the next call's stat sees the new signature and re-reads.
        stored: T | None = value
        result: T | None = value
        if value is not None and copy_fn is not None:
            result = copy_fn(value)

        with self._lock:
            self._entries[key] = (sig, stored)
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)

        return result

    def invalidate(self, path: Path | str, *, extra_key: Any = _UNSET) -> None:
        """Remove cached entries for ``path`` (all ``extra_key`` variants if omitted)."""
        path_str = os.fspath(Path(path))
        with self._lock:
            if extra_key is not _UNSET:
                self._entries.pop((path_str, extra_key), None)
                return
            stale = [key for key in self._entries if key[0] == path_str]
            for key in stale:
                self._entries.pop(key, None)

    def clear(self) -> None:
        """Drop every cached entry."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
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
