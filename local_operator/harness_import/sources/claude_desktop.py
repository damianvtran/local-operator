"""Optional Claude Desktop names for already-discovered Claude Code sessions."""

from __future__ import annotations

import io
import json
import os
import re
import stat
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Any

from local_operator.harness_import import store
from local_operator.harness_import.titles import TITLE_MAX, usable_title
from local_operator.harness_import.types import SourceSession

_ROOT = ("Library", "Application Support", "Claude", "claude-code-sessions")
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_LOCAL = re.compile(rf"local_{_UUID.pattern}\.json")
_CLI = re.compile(rb'"cliSessionId"\s*:\s*"(' + _UUID.pattern.encode() + rb')"')

_Title = tuple[str, bool] | None
_Claim = tuple[str, _Title]
_Stamp = tuple[int, int, int, int, int]


@dataclass(frozen=True, slots=True)
class _File:
    account: str
    project: str
    name: str
    stamp: _Stamp


@dataclass(slots=True)
class DesktopTitleCache:
    """One adapter's last browse, guarded by its browse lock; no raw JSON."""

    home: Path | None = None
    # A bare ID is a routing hint, never evidence of a title or a duplicate.
    entries: dict[_File, _Claim | str] = field(default_factory=dict)


def _directories(parent: int) -> Iterator[tuple[str, int]]:
    for name in os.listdir(parent):
        if _UUID.fullmatch(name):
            try:
                with store.open_source_directory(parent, name) as directory:
                    yield name, directory
            except OSError:
                continue


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError  # Duplicate CLI or local IDs must never select a name.
    return result


def _stamp(info: os.stat_result) -> _Stamp | None:
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > store.MAX_LINE_BYTES:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _pinned(home: Path, files: Iterable[_File]) -> Iterator[tuple[int, _File]]:
    # Pin each project's parent chain once per pass rather than once per file.
    # A deferred read later in this listing must pin the entire path anew.
    for (account, project), siblings in groupby(files, lambda f: (f.account, f.project)):
        with store.open_source_directory(home, *_ROOT, account, project) as directory:
            for file in siblings:
                yield directory, file


def _read(directory: int, file: _File, *, defer_except: str | None = None) -> _Claim | str | None:
    with store.open_source_file(directory, name=file.name) as handle:
        if _stamp(os.fstat(handle.fileno())) != file.stamp:
            raise OSError("desktop metadata changed")
        size = file.stamp[2]
        head = handle.read(min(size, io.DEFAULT_BUFFER_SIZE)) if defer_except else b""
        hint = _hint(head) if head else None
        defer = hint is not None and hint != defer_except
        raw = head if defer else head + handle.read(size + 1 - len(head))
        after = os.stat(file.name, dir_fd=directory, follow_symlinks=False)
        if _stamp(after) != file.stamp or (not defer and len(raw) != size):
            raise OSError("desktop metadata changed")
    return hint if defer else _claim(file.name, raw)


def _metadata_files(home: Path) -> Iterator[_File]:
    with store.open_source_directory(home, *_ROOT) as root:
        for account, account_fd in _directories(root):
            for project, project_fd in _directories(account_fd):
                for name in os.listdir(project_fd):
                    if not _LOCAL.fullmatch(name):
                        continue
                    try:
                        info = os.stat(name, dir_fd=project_fd, follow_symlinks=False)
                    except OSError:
                        continue
                    if stamp := _stamp(info):
                        yield _File(account, project, name, stamp)


def _hint(head: bytes) -> str | None:
    # Desktop often puts the CLI ID before thousands of nested events. Closing
    # the object immediately after that value must yield a top-level ID: a
    # nested/string match cannot route us away from the real claim. A second ID
    # in the unread tail would invalidate the entire record under _unique.
    match = _CLI.search(head)
    if match:
        try:
            prefix = json.loads(head[: match.end()].decode("utf-8") + "}")
        except (ValueError, RecursionError):
            return None
        if isinstance(prefix, dict) and prefix.get("cliSessionId") == match[1].decode("ascii"):
            return prefix["cliSessionId"]
    return None


def _claim(name: str, raw: bytes) -> _Claim | None:
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or data.get("sessionId") != name.removesuffix(".json"):
        return None
    sid = data.get("cliSessionId")
    if not isinstance(sid, str) or not _UUID.fullmatch(sid):
        return None
    title = data.get("title")
    source = data.get("titleSource")
    if isinstance(title, str) and source in (None, "user", "auto", "tool"):
        clean = usable_title(title, sid)
        if clean and clean != data["sessionId"]:
            return sid, (clean, source == "user")
    return sid, None  # Even a nameless session counts toward ambiguity.


class DesktopTitles:
    """One lazy join per listing; never bake mutable names into transcript caches."""

    def __init__(self, root: Path, cache: DesktopTitleCache | None = None):
        self._home = Path.home()
        self._cache = cache
        self._enabled = root == self._home / ".claude" and os.listdir in os.supports_fd
        self._titles: dict[str, _Title] = {}
        self._pending: dict[str, list[_File]] = {}
        self._indexed = False
        self._previous: dict[_File, _Claim | str] = {}
        if cache is not None:
            if self._enabled and cache.home == self._home:
                self._previous = cache.entries
            cache.home, cache.entries = self._home, {}

    def _add(self, claim: _Claim) -> None:
        sid, title = claim
        # Never pick a winner by directory order, mtime or title quality.
        self._titles[sid] = None if sid in self._titles else title

    def _index(self, first: str) -> None:
        # Charge *all* eligible files, even hits. Only defer decoding if there
        # is also room for a second read: never retain raw records or truncate
        # the search for duplicate IDs to stay within the read budget.
        remaining = store.MAX_SOURCE_BYTES
        files: list[_File] = []
        try:
            for file in _metadata_files(self._home):
                remaining -= file.stamp[2]
                if remaining < 0:
                    return
                # A valid document must at least contain its local stem. In
                # particular, never build an unbounded list of empty files.
                if file.stamp[2] >= len(file.name.removesuffix(".json")):
                    files.append(file)
            # Charge the importer's metadata budget for fixed UUIDs, stamp and
            # object overhead (~1 KiB), plus a worst-case four-byte Unicode title.
            capacity = store.MAX_LINE_BYTES // (1024 + 4 * TITLE_MAX)
            for directory, file in _pinned(self._home, files):
                entry = self._previous.get(file)
                if entry is None:
                    head_size = min(file.stamp[2], io.DEFAULT_BUFFER_SIZE)
                    entry = _read(
                        directory, file, defer_except=first if remaining >= head_size else None
                    )
                    if entry is None:
                        continue
                    if isinstance(entry, str):
                        remaining -= head_size
                if self._cache is not None and len(self._cache.entries) < capacity:
                    self._cache.entries[file] = entry
                if isinstance(entry, str):
                    self._pending.setdefault(entry, []).append(file)
                else:
                    self._add(entry)
        except OSError:
            # A truncated scan cannot establish that any match is unique.
            self._titles.clear()
            self._pending.clear()
            if self._cache is not None:
                self._cache.entries.clear()

    def _resolve(self, sid: str) -> None:
        pending = self._pending.pop(sid, ())
        try:
            for directory, file in _pinned(self._home, pending):
                claim = _read(directory, file)
                if isinstance(claim, tuple):
                    self._add(claim)
                    if self._cache is not None and file in self._cache.entries:
                        self._cache.entries[file] = claim
        except OSError:
            # A vanished or replaced candidate could have been a duplicate.
            self._titles[sid] = None
            if self._cache is not None:
                for file in pending:
                    self._cache.entries.pop(file, None)

    def enrich(self, row: SourceSession, custom: str | None = None) -> None:
        sid = row.source_id
        if not self._enabled or not _UUID.fullmatch(sid) or usable_title(custom, sid):
            return
        if not self._indexed:
            self._indexed = True
            self._index(sid)
            self._previous.clear()
        self._resolve(sid)
        if match := self._titles.get(sid):
            row.sidebar_title, row.sidebar_title_user_set = match
