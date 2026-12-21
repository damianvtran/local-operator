"""Optional sidebar names and ancestry, never a source of sessions or events.

Schema: https://seanthegeek.net/doubleagent/research/antigravity.html#summaries-database
"""

from __future__ import annotations

import os
import re
import sqlite3
import stat
import tempfile
import threading
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from local_operator.harness_import import store
from local_operator.harness_import.titles import usable_title

CONVERSATION_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_DATABASE = "conversation_summaries.db"
_Stamp = tuple[int, ...]
_State = dict[str, _Stamp]


def _stamp(info: os.stat_result) -> _Stamp:
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise OSError("unsafe summary file")
    return info.st_size, info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns


def _state(root: int) -> _State:
    files: _State = {}
    for name in (_DATABASE, _DATABASE + "-wal"):
        try:
            files[name] = _stamp(os.stat(name, dir_fd=root, follow_symlinks=False))
        except FileNotFoundError:
            if name == _DATABASE:
                raise
    if sum(stamp[0] for stamp in files.values()) > store.MAX_SOURCE_BYTES:
        raise store.AgentFileTooLarge
    return files


def _snapshot(root: int, files: _State, directory: Path) -> None:
    # Even a read-only SQLite connection can write -shm. Copy only the pinned
    # database and committed-WAL input; SQLite rebuilds its own private -shm.
    for name, stamp in files.items():
        with (
            store.open_source_file(root, name=name) as source,
            (directory / name).open("xb") as out,
        ):
            if _stamp(os.fstat(source.fileno())) != stamp:
                raise OSError("summary file replaced")
            remaining = stamp[0]
            while remaining:
                # Databases include large fields we never query. Avoid thousands
                # of small copies while keeping each read within the import bound.
                chunk = source.read(min(remaining, store.MAX_LINE_BYTES))
                if not chunk:
                    raise OSError("short summary file")
                out.write(chunk)
                remaining -= len(chunk)
    if _state(root) != files:
        raise OSError("summary database changed during copy")


@dataclass(frozen=True, slots=True)
class ConversationIndex:
    titles: dict[str, str] = field(default_factory=dict)
    search_titles: dict[str, str] = field(default_factory=dict)
    # None is a root or contradictory claim, not permission to infer a parent
    # from another source. Older tables have no ancestry information at all.
    parents: dict[str, str | None] = field(default_factory=dict)


def _read_index(path: Path, variant: str) -> ConversationIndex:
    # mode=ro, not immutable: the latest rename may exist only in the WAL.
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, store.MAX_LINE_BYTES)
        # Don't evaluate a view or generated column masquerading as a title.
        table = db.execute("PRAGMA main.table_list('conversation_summaries')").fetchone()
        if not table or table[2] != "table":
            return ConversationIndex()
        # table_info omits generated columns. Require the real single-column
        # primary key rather than choosing an arbitrary duplicate title.
        columns = list(db.execute("PRAGMA main.table_info('conversation_summaries')"))
        names = {r[1] for r in columns}
        if [r[1] for r in columns if r[5]] != ["conversation_id"] or "title" not in names:
            return ConversationIndex()
        ancestry = {"parent_conversation_id", "nesting_depth"} <= names
        query = (
            "SELECT conversation_id, title, parent_conversation_id, nesting_depth "
            "FROM main.conversation_summaries"
            if ancestry
            else "SELECT conversation_id, title, NULL, NULL FROM main.conversation_summaries"
        )
        index = ConversationIndex()
        depths: dict[str, int] = {}
        budget = store.MAX_LINE_BYTES
        for sid, raw, parent, depth in db.execute(query):
            if not isinstance(sid, str) or not CONVERSATION_ID.fullmatch(sid):
                continue
            budget -= len(sid) * 2 + 128  # Include per-entry cache overhead.
            if isinstance(raw, str):
                budget -= len(raw.encode())
            if budget < 0 or sid in index.titles or sid in index.parents:
                return ConversationIndex()
            if isinstance(raw, str) and raw and (title := usable_title(raw, sid)):
                # Match SourceSession.display_title, including any redaction
                # after clipping/line folding, once per DB/WAL revision.
                visible = usable_title(title, f"{variant}:{sid}") if title != raw else title
                if visible:
                    index.titles[sid] = title
                    index.search_titles[sid] = visible.lower()
                    budget -= len(index.search_titles[sid].encode())
                    if budget < 0:
                        return ConversationIndex()
            if not ancestry or (depth is None and parent in (None, "")):
                continue
            index.parents[sid] = None
            if type(depth) is int and depth >= 0:
                depths[sid] = depth
                if depth and isinstance(parent, str) and CONVERSATION_ID.fullmatch(parent):
                    index.parents[sid] = parent
        for sid, parent in index.parents.items():
            if (
                parent is not None
                and parent in index.parents
                and depths.get(parent) != depths[sid] - 1
            ):
                index.parents[sid] = None
        return index


class ConversationTitles:
    """Cache sanitized names separately from the journal cache, once per product."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[_State, ConversationIndex]] = {}

    def for_root(self, variant: str, root: int) -> Mapping[str, str]:
        return self.index_for_root(variant, root).titles

    def index_for_root(self, variant: str, root: int) -> ConversationIndex:
        with self._lock:
            try:
                files = _state(root)
                cached = self._cache.get(variant)
                if cached is not None and cached[0] == files:
                    return cached[1]
                with tempfile.TemporaryDirectory() as tmp:
                    directory = Path(tmp)
                    _snapshot(root, files, directory)
                    index = _read_index(directory / _DATABASE, variant)
                self._cache[variant] = files, index
                return index
            except (OSError, sqlite3.Error, store.AgentFileTooLarge):
                # A missing, corrupt or actively changing companion never changes
                # journal availability or makes an otherwise complete scan partial.
                self._cache.pop(variant, None)
                return ConversationIndex()
