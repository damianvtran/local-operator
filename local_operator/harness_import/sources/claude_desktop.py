"""Optional Claude Desktop names for already-discovered Claude Code sessions."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from local_operator.harness_import import store
from local_operator.harness_import.titles import usable_title
from local_operator.harness_import.types import SourceSession

_ROOT = ("Library", "Application Support", "Claude", "claude-code-sessions")
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_LOCAL = re.compile(rf"local_{_UUID.pattern}\.json")


def _directories(parent: int) -> Iterator[int]:
    for name in os.listdir(parent):
        if _UUID.fullmatch(name):
            try:
                with store.open_source_directory(parent, name) as directory:
                    yield directory
            except OSError:
                continue


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError  # Duplicate CLI or local IDs must never select a name.
    return result


def _read(directory: int, name: str, budget: int) -> bytes:
    with store.open_source_file(directory, name=name) as handle:
        before = os.fstat(handle.fileno())
        if before.st_nlink != 1 or before.st_size > store.MAX_LINE_BYTES:
            raise ValueError
        if before.st_size > budget:
            raise OverflowError
        raw = handle.read(before.st_size + 1)
        after = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if (
            len(raw) != before.st_size
            or not os.path.samestat(before, after)
            or before.st_ctime_ns != after.st_ctime_ns
            or before.st_mtime_ns != after.st_mtime_ns
        ):
            raise ValueError
        return raw


def _metadata_files(home: Path) -> Iterator[tuple[int, str]]:
    with store.open_source_directory(home, *_ROOT) as root:
        for account in _directories(root):
            for project in _directories(account):
                for name in os.listdir(project):
                    if _LOCAL.fullmatch(name):
                        yield project, name


def _index(home: Path) -> dict[str, tuple[str, bool] | None]:
    found: dict[str, tuple[str, bool] | None] = {}
    remaining = store.MAX_SOURCE_BYTES
    try:
        for directory, name in _metadata_files(home):
            try:
                raw = _read(directory, name, remaining)
                remaining -= len(raw)
                data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
            except (OSError, ValueError, RecursionError):
                continue
            if not isinstance(data, dict) or data.get("sessionId") != name.removesuffix(".json"):
                continue
            sid = data.get("cliSessionId")
            if not isinstance(sid, str) or not _UUID.fullmatch(sid):
                continue
            # A second local session claiming this CLI ID is ambiguous,
            # even when only one has a usable title. Never choose by mtime.
            if sid in found:
                found[sid] = None
                continue
            found[sid] = None
            title = data.get("title")
            source = data.get("titleSource")
            if not isinstance(title, str) or source not in (None, "user", "auto", "tool"):
                continue
            if clean := usable_title(title, sid):
                if clean != data["sessionId"]:
                    found[sid] = clean, source == "user"
    except (OSError, OverflowError):
        # A truncated scan cannot establish that a match is unique.
        return {}
    return found


class DesktopTitles:
    """One lazy join per listing; never bake mutable names into transcript caches."""

    def __init__(self, root: Path):
        self._home = Path.home()
        self._enabled = root == self._home / ".claude" and os.listdir in os.supports_fd
        self._titles: dict[str, tuple[str, bool] | None] | None = None

    def enrich(self, row: SourceSession, custom: str | None = None) -> None:
        sid = row.source_id
        if not self._enabled or not _UUID.fullmatch(sid) or usable_title(custom, sid):
            return
        if self._titles is None:
            self._titles = _index(self._home)
        if match := self._titles.get(sid):
            row.sidebar_title, row.sidebar_title_user_set = match
