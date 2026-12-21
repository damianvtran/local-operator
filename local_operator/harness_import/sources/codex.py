"""Codex adapter (state_5.sqlite index + rollout JSONL bodies).

Most Codex conversations on this machine are INDEX-ONLY: ``threads`` has 1,203
rows but nearly every ``rollout_path`` is missing. They are listed with an
explicit ``metadata_only`` availability — never silently omitted and never
imported by inventing a conversation from the title.

SQLite is read through a private snapshot (see ``store.sqlite_snapshot``) so
opening a WAL database cannot create a ``-shm`` in the foreign root. Rollout
``.jsonl.zst`` is supported when the runtime can decode zstd: stdlib
``compression.zstd`` on 3.14, ``backports.zstd`` on 3.12/3.13 (resolved once in
``session.compression.zstd_decoder``); with neither, those rows are listed
``unsupported`` rather than shelling out to ``zstd``.

Codex compaction semantics differ from lop's: a ``compacted`` record may have
pruned its pre-cut messages and retained only ``replacement_history``. We import
the replacement messages AFTER the marker, and the anchor is the first message
row in that array — a leading compaction/encrypted item is not a message.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
import threading
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from local_operator.harness_import import store
from local_operator.harness_import.sources.base import (
    SourceAdapter,
    UnsupportedBody,
    cursor_tie_breaker,
    decode_cursor,
    encode_cursor,
    json_list,
    json_object,
    matches_query,
    parse_ts,
    session_rank_key_ns,
)
from local_operator.harness_import.titles import (
    SOURCE_LABELS,
    topic_title,
    usable_title,
)
from local_operator.harness_import.types import (
    Availability,
    CompactionInfo,
    MemoryRecord,
    SessionPage,
    SourceEvent,
    SourceInfo,
    SourceSession,
)
from local_operator.redaction_shapes import REDACTION_MARKER

MAX_RECORDS = 200_000
_UUID_RE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_META_SCAN_LINES = 64
_SQLITE_IN_CHUNK = 500
#: Explicit thread columns only: never ``SELECT *`` from a foreign schema.
THREAD_COLUMNS = (
    "id",
    "rollout_path",
    "created_at",
    "updated_at",
    "cwd",
    "title",
    "archived",
    "cli_version",
    "first_user_message",
    "model",
    "model_provider",
)


def resolve_root() -> Path:
    explicit = os.environ.get("CODEX_HOME", "").strip()
    return Path(explicit).expanduser() if explicit else Path("~/.codex").expanduser()


def _database(root: Path) -> Path:
    return root / "state_5.sqlite"


@contextmanager
def _open_rollout(root: Path, path: Path) -> Iterator[BinaryIO]:
    """A SQLite path is a hint, not authority to read arbitrary local files."""
    parts = path.relative_to(root).parts
    if (
        len(parts) < 2
        or parts[0] not in {"sessions", "archived_sessions"}
        or not path.name.endswith((".jsonl", ".zst"))
    ):
        raise ValueError("codex_invalid_rollout_path")
    with store.open_source_file(root, *parts[:-1], name=parts[-1]) as handle:
        yield handle


def _rollout_file(root: Path, path: Path) -> bool:
    try:
        with _open_rollout(root, path):
            return True
    except (OSError, ValueError):
        return False


def _archived_index(root: Path) -> tuple[dict[str, Path], list[Path]]:
    """Walk ``archived_sessions`` once so thread lookups stay O(1) instead of O(N*M)."""
    archived = root / "archived_sessions"
    if not archived.is_dir():
        return {}, []
    files: list[Path] = []
    for directory, _dirs, names in os.walk(archived):
        parent = Path(directory)
        for name in names:
            if name.endswith((".jsonl", ".zst")):
                candidate = parent / name
                if _rollout_file(root, candidate):
                    files.append(candidate)
    files.sort()
    by_key: dict[str, Path] = {}
    for path in files:
        name = path.name
        for match in _UUID_RE.findall(name):
            by_key.setdefault(match.lower(), path)
        stem = path.stem
        by_key.setdefault(stem.lower(), path)
        if stem.endswith(".jsonl"):
            by_key.setdefault(stem[:-6].lower(), path)
    return by_key, files


def _archived_body_indexed(
    index: tuple[dict[str, Path], list[Path]], source_id: str
) -> Path | None:
    by_key, files = index
    if not files:
        return None
    direct = by_key.get(source_id.lower())
    if direct is not None:
        return direct
    if _UUID_RE.fullmatch(source_id):
        return None
    for path in files:
        if source_id in path.name:
            return path
    return None


def _archived_body(root: Path, source_id: str) -> Path | None:
    return _archived_body_indexed(_archived_index(root), source_id)


def _resolve_body(
    root: Path,
    rollout: str | None,
    source_id: str,
    *,
    archived_index: tuple[dict[str, Path], list[Path]] | None = None,
) -> Path | None:
    if rollout:
        path = Path(rollout).expanduser()
        if _rollout_file(root, path):
            return path
    if archived_index is not None:
        return _archived_body_indexed(archived_index, source_id)
    return _archived_body(root, source_id)


_ZSTD_UNAVAILABLE = "zstd rollout requires compression.zstd (3.14+) or backports.zstd"


def _zstd_decoder() -> Any:
    """The zstd module to decode with, or ``None`` (see the module docstring)."""
    from local_operator.session.compression import zstd_decoder

    return zstd_decoder()


@contextmanager
def _text_handle(path: Path, root: Path | None) -> Iterator[TextIO]:
    # Both the initial header probe and the eventual mapping must open from
    # the trusted root. A path that was safe during discovery can rotate.
    source = (
        _open_rollout(root, path)
        if root is not None
        else store.open_source_file(path.parent, name=path.name)
    )
    with source as handle:
        if os.fstat(handle.fileno()).st_size > store.MAX_SOURCE_BYTES:
            raise UnsupportedBody(f"rollout exceeds the {store.MAX_SOURCE_BYTES} byte import cap")
        if path.suffix != ".zst":
            with io.TextIOWrapper(handle, encoding="utf-8", errors="replace") as text:
                yield text
            return
        zstd = _zstd_decoder()
        if zstd is None:
            raise UnsupportedBody(_ZSTD_UNAVAILABLE)
        # Both stdlib and backports accept an open binary file. Passing the
        # pathname here would reopen it outside the descriptor-relative walk.
        opener = getattr(zstd, "open", None)
        try:
            if opener is not None:
                with opener(handle, "rt", encoding="utf-8") as text:
                    yield text
            else:
                with zstd.ZstdFile(handle, "rb") as raw:
                    yield io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
        except getattr(zstd, "ZstdError", OSError) as exc:
            raise UnsupportedBody(f"zstd rollout unreadable: {type(exc).__name__}") from exc


@dataclass(frozen=True, slots=True)
class _Identity:
    source_id: str
    spawn_parent: str | None
    parent: str | None
    history_start: int


@dataclass(slots=True, kw_only=True)
class _CodexSession(SourceSession):
    # Pin just the header used for expansion, never the size or mtime: a live
    # journal may append turns between selection and the session callback.
    identity: _Identity | None = field(default=None, repr=False)


def _identity(meta: dict[str, Any]) -> _Identity:
    sid = meta.get("id")
    if not isinstance(sid, str) or not sid.strip():
        raise UnsupportedBody("codex_invalid_session_meta")
    source = json_object(meta.get("source"))
    agent = json_object(source.get("subagent"))
    spawn = json_object(agent.get("thread_spawn"))
    parent = spawn.get("parent_thread_id")
    declared = meta.get("parent_thread_id", parent)
    if "thread_spawn" in agent and (
        not isinstance(parent, str) or not parent.strip() or parent == sid or declared != parent
    ):
        raise UnsupportedBody("codex_invalid_spawn_parent")
    if declared is not None and not isinstance(declared, str):
        raise UnsupportedBody("codex_invalid_spawn_parent")
    start = meta.get("subagent_history_start_ordinal")
    if start is None:
        start = 0
    if type(start) is not int or start < 0:
        raise UnsupportedBody("codex_invalid_history_start")
    return _Identity(sid, parent, declared, start)


def _session_meta(path: Path) -> dict[str, Any]:
    """Discover by the explicit header, not the filename or a guessed UUID."""
    try:
        with _text_handle(path, resolve_root()) as handle:
            for _ in range(_META_SCAN_LINES):
                line = handle.readline(store.MAX_LINE_BYTES + 1)
                if not line or len(line) > store.MAX_LINE_BYTES:
                    break  # A continuation of this line is not a new header.
                try:
                    record = json.loads(line, object_pairs_hook=_index_object)
                except _DuplicateKey:
                    break
                except (ValueError, RecursionError):
                    continue
                if isinstance(record, dict) and record.get("type") == "session_meta":
                    return json_object(record.get("payload"))
    except (OSError, UnsupportedBody, TypeError, ValueError, EOFError):
        pass
    return {}


def _source_id_from_body(path: Path) -> str:
    value = _session_meta(path).get("id")
    return value if isinstance(value, str) else ""


def _link_spawns(rows: list[SourceSession], *, verify_edges: bool) -> None:
    """Only an explicit spawn authorizes expansion. A fork alone never does."""
    for row in rows:
        if row.availability != "full":
            continue
        try:
            identity = _identity(_session_meta(row.path))
        except UnsupportedBody:
            row.availability = "unsupported"
            continue
        if identity.source_id != row.source_id:
            # A stale SQLite pointer is not evidence for this conversation.
            row.availability = "unsupported"
            continue
        if isinstance(row, _CodexSession):
            row.identity = identity
        if identity.spawn_parent:
            # A spawn may also have forked_from_id: it describes initialization.
            row.kind = "subagent"
            row.parent_source_id = identity.spawn_parent

    if not verify_edges:
        return
    # Browsing only needs a bounded header probe. Admission must also rule out
    # a contradictory *later* header on either endpoint: otherwise a rejected
    # child could still authorize its grandchildren. Skip unrelated roots.
    parents = {row.parent_source_id for row in rows if row.parent_source_id}
    for row in rows:
        if row.availability != "full" or (
            not row.parent_source_id and row.source_id not in parents
        ):
            continue
        try:
            _records(row, headers_only=True)
        except UnsupportedBody:
            row.availability = "unsupported"
            row.warnings.append("codex_invalid_session_meta")
            row.kind = "conversation"
            row.parent_source_id = None


def _rollout_rows(
    handle: TextIO, stats: dict[str, int] | None, *, headers_only: bool
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Count physical records before filtering, in plain and decompressed streams.

    Unlike a generic JSONL reader, we must reject duplicate identity keys and
    enforce the byte ceiling on the *decompressed* data, even on skipped lines.
    """
    consumed = 0

    def readline() -> str:
        nonlocal consumed
        line = handle.readline(store.MAX_LINE_BYTES + 1)
        consumed += len(line) if line.isascii() else len(line.encode("utf-8"))
        if consumed > store.MAX_SOURCE_BYTES:
            raise UnsupportedBody("codex_rollout_exceeds_import_cap")
        return line

    ordinal = -1
    while line := readline():
        ordinal += 1
        if len(line) > store.MAX_LINE_BYTES:
            if stats is not None:
                stats["skipped_lines"] = stats.get("skipped_lines", 0) + 1
                stats["oversized_lines"] = stats.get("oversized_lines", 0) + 1
            while line and not line.endswith("\n"):
                line = readline()
            continue
        # The only JSON escape that can spell a character of session_meta
        # is a Unicode escape. Never decode ordinary turns just to check edges.
        if headers_only and "session_meta" not in line and "\\u" not in line:
            continue
        if not line.strip():
            continue
        try:
            record = json.loads(line, object_pairs_hook=_index_object)
        except _DuplicateKey as exc:
            raise UnsupportedBody("codex_ambiguous_rollout") from exc
        except (ValueError, RecursionError):
            if stats is not None:
                stats["skipped_lines"] = stats.get("skipped_lines", 0) + 1
                stats["malformed_lines"] = stats.get("malformed_lines", 0) + 1
            continue
        if isinstance(record, dict) and (not headers_only or record.get("type") == "session_meta"):
            yield ordinal, record


def _records(
    source: SourceSession | Path,
    stats: dict[str, int] | None = None,
    *,
    headers_only: bool = False,
) -> list[dict[str, Any]]:
    """Validate every header on the actual body handle before yielding any events."""
    session = source if isinstance(source, SourceSession) else None
    path = source if isinstance(source, Path) else source.path
    expected = session.identity if isinstance(session, _CodexSession) else None
    identity = None
    rows: list[dict[str, Any]] = []
    before_header: list[tuple[int, dict[str, Any]]] = []
    try:
        with _text_handle(path, resolve_root() if session is not None else None) as handle:
            stream = _rollout_rows(handle, stats, headers_only=headers_only)
            for count, (ordinal, row) in enumerate(stream, 1):
                if count > MAX_RECORDS:
                    raise UnsupportedBody("codex_rollout_exceeds_import_cap")
                if row.get("type") == "session_meta":
                    current = _identity(json_object(row.get("payload")))
                    if (
                        (session is not None and current.source_id != session.source_id)
                        or (expected is not None and current != expected)
                        or (identity is not None and current != identity)
                    ):
                        raise UnsupportedBody("codex_session_meta_mismatch")
                    if identity is None:
                        identity = current
                        # A header after initial non-meta rows still defines a
                        # zero-based boundary over the entire original rollout.
                        rows.extend(r for n, r in before_header if n >= current.history_start)
                        before_header.clear()
                        rows.append(row)
                elif identity is None:
                    before_header.append((ordinal, row))
                elif ordinal >= identity.history_start:
                    rows.append(row)
    except (OSError, TypeError, ValueError, EOFError) as exc:
        raise UnsupportedBody(f"rollout unreadable: {type(exc).__name__}") from exc
    if identity is None:
        raise UnsupportedBody("codex_invalid_session_meta")
    return rows


def _text_content(content: Any) -> list[str]:
    out: list[str] = []
    for item in json_list(content):
        if not isinstance(item, dict):
            if isinstance(item, str) and item:
                out.append(item)
            continue
        if item.get("type") in ("input_text", "output_text", "text") and isinstance(
            item.get("text"), str
        ):
            out.append(item["text"])
    return out


def _tool_output(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                out.append(text if isinstance(text, str) else json.dumps(item, ensure_ascii=False))
        return out
    if value is None:
        return []
    return [json.dumps(value, ensure_ascii=False)]


def _arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except ValueError:
            return {"input": value}
        return parsed if isinstance(parsed, dict) else {"input": parsed}
    return {}


def _canonical_texts(records: list[dict[str, Any]]) -> tuple[set[str], set[str], set[str]]:
    users: set[str] = set()
    assistants: set[str] = set()
    calls: set[str] = set()
    for record in records:
        if record.get("type") != "response_item":
            continue
        payload = json_object(record.get("payload"))
        kind = payload.get("type")
        if kind == "message":
            role = payload.get("role")
            text = "\n".join(_text_content(payload.get("content")))
            if role == "user" and text:
                users.add(text)
            elif role == "assistant" and text:
                assistants.add(text)
        elif kind in ("function_call", "custom_tool_call"):
            call_id = payload.get("call_id") or payload.get("id")
            if call_id:
                calls.add(str(call_id))
    return users, assistants, calls


def _rollback(events: list[SourceEvent], turns: int) -> int:
    """Drop the last ``turns`` user turns and everything after their start."""
    if turns <= 0:
        return 0
    user_indexes = [i for i, event in enumerate(events) if event.kind == "user"]
    if len(user_indexes) < turns:
        cut = 0
    else:
        cut = user_indexes[-turns]
    del events[cut:]
    return turns


def _worst_availability(rows: list[SourceSession]) -> Availability:
    if any(row.availability == "full" for row in rows):
        return "full"
    if any(row.availability == "metadata_only" for row in rows):
        return "metadata_only"
    return "unsupported"


def _file_stamp(path: Path) -> tuple[int, ...] | None:
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _db_stamp(database: Path) -> tuple[tuple[int, ...] | None, ...]:
    return (
        _file_stamp(database),
        _file_stamp(Path(str(database) + "-wal")),
        _file_stamp(Path(str(database) + "-shm")),
    )


class _DuplicateKey(ValueError):
    """A syntactically valid record with ambiguous fields, not a torn line."""


def _index_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    entry = dict(items)
    if len(entry) != len(items):
        raise _DuplicateKey  # An ambiguous row must not supersede a usable name.
    return entry


def _sidebar_titles(root: Path, source_ids: Collection[str]) -> dict[str, str]:
    """Join Codex's optional name journal to known IDs, never discover from it."""
    if not source_ids:
        return {}
    try:
        data = store.read_agent_file(root, "session_index.jsonl", limit=store.MAX_LINE_BYTES)
    except (OSError, store.AgentFileTooLarge):
        return {}

    # codex-rs/rollout/src/session_index.rs takes the last usable name in
    # append order, not the greatest updated_at. A torn tail is not a rename.
    titles: dict[str, str] = {}
    for line in io.BytesIO(data):
        try:
            entry = json.loads(line.decode("utf-8"), object_pairs_hook=_index_object)
        except (ValueError, RecursionError):
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("updated_at"), str):
            continue
        sid, name = entry.get("id"), entry.get("thread_name")
        if not isinstance(sid, str) or sid not in source_ids or not isinstance(name, str):
            continue
        if title := usable_title(name, sid):
            titles[sid] = title
    return titles


def _required_word(needle: str) -> str:
    # Whitespace folding, clipping and masking cannot create an ASCII word
    # except in the marker or generated Codex/UTC/hex fallback. Take only a
    # necessary fragment: it can reject a miss but NEVER approve a hit.
    return max(
        (
            word
            for word in re.findall("[a-z]+", needle)
            if word not in REDACTION_MARKER.lower()
            and word not in SOURCE_LABELS["codex"].lower()
            and word not in "utc"
            and not re.fullmatch("[a-f]+", word)
        ),
        default="",
        key=len,
    )


def _possible_match(thread: dict[str, Any], word: str) -> bool:
    # The structured scrubber may decode escaped text or reserialize JSON.
    # Leave such cases, and any potential match, to the real display pipeline.
    for value in (thread.get("title"), thread.get("first_user_message")):
        if isinstance(value, str) and (
            "\\" in value or "{" in value or "__LOP_IMPORT_PATH_" in value or word in value.lower()
        ):
            return True
    return False


def _thread_metadata(root: Path, thread: dict[str, Any], archived_index_fn: Any) -> SourceSession:
    # A rollback can invalidate first_user_message without updating the index.
    # Only use it for index-only rows with no rollout reference or archived
    # body. Search and display must agree without opening a rollout to check.
    sid = str(thread.get("id") or "")
    value = thread.get("title")
    # This derived field lives only as long as the stat-stamped SQLite
    # snapshot. Never cache the separate, append-only sidebar overlay here.
    if "_display_title" not in thread:
        thread["_display_title"] = usable_title(value, sid) if isinstance(value, str) else ""
    title = thread["_display_title"]
    first = thread.get("first_user_message")
    topic = ""
    if (
        not title
        and isinstance(first, str)
        and first
        and not thread.get("rollout_path")
        and _archived_body_indexed(archived_index_fn(), sid) is None
    ):
        topic = topic_title(first, sid)
    return _CodexSession(
        source="codex",
        source_id=sid,
        path=root,
        title=title or None,
        topic=topic,
        created_ts=parse_ts(thread.get("created_at")),
        updated_ts=parse_ts(thread.get("updated_at")),
    )


def _thread_to_session(
    root: Path,
    thread: dict[str, Any],
    reason: str,
    archived_index_fn: Any,
) -> SourceSession:
    source_id = str(thread.get("id") or "")
    rollout = thread.get("rollout_path")
    body: Path | None = None
    if rollout:
        candidate = Path(os.path.expanduser(rollout))
        if _rollout_file(root, candidate):
            body = candidate
    if body is None:
        body = _archived_body_indexed(archived_index_fn(), source_id)
    availability: Availability = "full"
    warning = ""
    if body is None:
        availability = "metadata_only"
        warning = "rollout body unavailable; index metadata only"
    elif body.stat().st_size > store.MAX_SOURCE_BYTES:
        # Compressed size is enough for the guard: a .zst over the cap
        # is refused BEFORE decompression (the decompressed stream is
        # bounded again while reading).
        availability = "unsupported"
        warning = f"rollout exceeds the {store.MAX_SOURCE_BYTES} byte import cap"
    elif body.suffix == ".zst" and _zstd_decoder() is None:
        availability = "unsupported"
        warning = _ZSTD_UNAVAILABLE
    row = _thread_metadata(root, thread, archived_index_fn)
    row.path = body or Path(rollout or root)
    row.cwd = str(thread.get("cwd") or "") or None
    row.message_count = 0
    row.availability = availability
    row.warnings = [item for item in (warning, reason) if item]
    row.model = str(thread.get("model") or "") or None
    return row


class CodexAdapter(SourceAdapter):
    source = "codex"
    label = SOURCE_LABELS["codex"]

    def __init__(self, config: Path | None = None):
        self.config = Path(config) if config is not None else None
        self._thread_warning = ""
        self._browse_lock = threading.Lock()
        self._threads_cache: (
            tuple[Path, tuple[tuple[int, ...] | None, ...], list[dict[str, Any]], str] | None
        ) = None
        self._unindexed_cache: dict[Path, tuple[tuple[int, ...], str, int, float]] = {}
        self._unindexed_cache_bytes = 0

    def probe(self) -> SourceInfo:
        root = resolve_root()
        detected = store.source_exists(_database(root)) or store.source_exists(
            root / "sessions", directory=True
        )
        return SourceInfo(
            source="codex",
            label=self.label,
            root=root,
            detected=detected,
            detail="" if detected else f"no Codex store at {root}",
            detail_key="" if detected else "codex_missing",
            detail_path="" if detected else str(root),
        )

    def detect(self) -> SourceInfo:
        info = self.probe()
        rows: list[SourceSession] = []
        if info.detected:
            try:
                rows = self.list_sessions()
            except (OSError, sqlite3.Error):
                pass
            if not rows and self._thread_warning:
                info.detail = self._thread_warning
        info.session_count = len(rows)
        info.availability = _worst_availability(rows)
        return info

    def _threads(
        self,
        status: store.BrowseStatus | None = None,
        *,
        only_ids: Sequence[str] | None = None,
        all_index_out: tuple[set[str], set[Path]] | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        self._thread_warning = ""
        root = resolve_root()
        database = _database(root)
        try:
            if self.config is None or not store.source_exists(database):
                return [], "thread index unavailable"
            with store.sqlite_snapshot(self.config, database) as snapshot:
                db = store.connect_snapshot(snapshot)
                try:
                    table = db.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='threads'"
                    ).fetchone()
                    if not table:
                        if status is not None:
                            status.complete = False
                        self._thread_warning = "threads table missing"
                        return [], self._thread_warning
                    cols = ",".join(THREAD_COLUMNS)
                    if only_ids is None:
                        rows = db.execute(
                            f"SELECT {cols} FROM threads ORDER BY updated_at DESC"
                        ).fetchall()
                    else:
                        rows = []
                        unique_ids = list(dict.fromkeys(only_ids))
                        for start in range(0, len(unique_ids), _SQLITE_IN_CHUNK):
                            chunk = unique_ids[start : start + _SQLITE_IN_CHUNK]
                            placeholders = ",".join("?" for _ in chunk)
                            rows.extend(
                                db.execute(
                                    f"SELECT {cols} FROM threads WHERE id IN ({placeholders})",
                                    chunk,
                                ).fetchall()
                            )
                        if all_index_out is not None and len({r[0] for r in rows}) < len(
                            unique_ids
                        ):
                            # Some requested IDs were not in SQLite; collect all
                            # indexed IDs + rollout paths from this same snapshot
                            # so unindexed fallback skips every indexed rollout.
                            all_ids, all_paths = all_index_out
                            for tid, rpath in db.execute("SELECT id, rollout_path FROM threads"):
                                if isinstance(tid, str) and tid:
                                    all_ids.add(tid)
                                if isinstance(rpath, str) and rpath:
                                    all_paths.add(Path(os.path.normpath(os.path.expanduser(rpath))))
                finally:
                    db.close()
        except (sqlite3.Error, OSError) as exc:
            if status is not None:
                status.complete = False
            self._thread_warning = f"thread index unreadable ({type(exc).__name__})"
            return [], self._thread_warning
        self._thread_warning = ""
        return [dict(zip(THREAD_COLUMNS, row, strict=False)) for row in rows], ""

    def _threads_cached(
        self, status: store.BrowseStatus | None = None
    ) -> tuple[list[dict[str, Any]], str]:
        root = resolve_root()
        database = _database(root)
        if self.config is None:
            return [], "thread index unavailable"
        try:
            stamp = _db_stamp(database)
        except OSError as exc:
            if status is not None:
                status.complete = False
            self._thread_warning = f"thread index unreadable ({type(exc).__name__})"
            return [], self._thread_warning
        if stamp[0] is None:
            return [], "thread index unavailable"
        with self._browse_lock:
            cached = self._threads_cache
            if cached is not None and cached[0] == database and cached[1] == stamp:
                self._thread_warning = cached[3]
                if cached[3] and status is not None:
                    status.complete = False
                return cached[2], cached[3]
        threads, reason = self._threads(status)
        if not reason:
            approx_bytes = sum(
                len(str(t.get("title") or ""))
                + len(str(t.get("first_user_message") or ""))
                + len(str(t.get("rollout_path") or ""))
                + len(str(t.get("cwd") or ""))
                + 256
                for t in threads
            )
            if approx_bytes <= store.MAX_LINE_BYTES:
                with self._browse_lock:
                    self._threads_cache = (database, stamp, threads, reason)
        return threads, reason

    def _cached_unindexed_id(
        self, path: Path, stamp: tuple[int, ...], size: int, mtime: float, *, use_cache: bool
    ) -> str:
        if use_cache:
            with self._browse_lock:
                entry = self._unindexed_cache.get(path)
                if entry is not None and entry[0] == stamp:
                    return entry[1]
        source_id = _source_id_from_body(path)
        if use_cache:
            entry_bytes = len(bytes(path)) + len(source_id) + 128
            if entry_bytes <= store.MAX_LINE_BYTES:
                with self._browse_lock:
                    old = self._unindexed_cache.pop(path, None)
                    if old is not None:
                        self._unindexed_cache_bytes = max(
                            0,
                            self._unindexed_cache_bytes - (len(bytes(path)) + len(old[1]) + 128),
                        )
                    while (
                        self._unindexed_cache
                        and self._unindexed_cache_bytes + entry_bytes > store.MAX_LINE_BYTES
                    ):
                        evicted = next(iter(self._unindexed_cache))
                        evicted_val = self._unindexed_cache.pop(evicted)
                        self._unindexed_cache_bytes = max(
                            0,
                            self._unindexed_cache_bytes
                            - (len(bytes(evicted)) + len(evicted_val[1]) + 128),
                        )
                    self._unindexed_cache[path] = (stamp, source_id, size, mtime)
                    self._unindexed_cache_bytes += entry_bytes
        return source_id

    def _unindexed_sessions(
        self,
        root: Path,
        indexed_ids: set[str],
        indexed_rollout_paths: set[Path],
        status: store.BrowseStatus | None,
        *,
        use_cache: bool,
        only_ids: set[str] | None = None,
    ) -> list[SourceSession]:
        sessions_root = root / "sessions"
        out: list[SourceSession] = []
        seen_ids = set(indexed_ids)
        claims: dict[str, SourceSession] = {}
        if not (status is not None or sessions_root.is_dir()):
            return out
        candidates = (
            (p for p in status.files(sessions_root) if p.match("rollout-*.jsonl*"))
            if status is not None
            else sessions_root.rglob("rollout-*.jsonl*")
        )
        for path in sorted(candidates):
            # The SQLite row is authoritative for these paths; avoid doing
            # a filesystem walk and an open for every indexed rollout on search.
            if path in indexed_rollout_paths or not _rollout_file(root, path):
                continue
            try:
                st = path.stat()
            except OSError as exc:
                if status is not None:
                    status.complete = False
                key = f"unreadable:{path.name}"
                if key not in seen_ids and (only_ids is None or key in only_ids):
                    seen_ids.add(key)
                    out.append(
                        SourceSession(
                            source="codex",
                            source_id=key,
                            path=path,
                            availability="unsupported",
                            warnings=[f"rollout unreadable: {type(exc).__name__}"],
                        )
                    )
                continue
            if st.st_size > store.MAX_SOURCE_BYTES:
                key = f"unreadable:{path.name}"
                if key not in seen_ids and (only_ids is None or key in only_ids):
                    seen_ids.add(key)
                    out.append(
                        SourceSession(
                            source="codex",
                            source_id=key,
                            path=path,
                            availability="unsupported",
                            warnings=[
                                f"rollout exceeds the {store.MAX_SOURCE_BYTES} byte import cap"
                            ],
                        )
                    )
                continue
            stamp = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            try:
                source_id = self._cached_unindexed_id(
                    path, stamp, st.st_size, st.st_mtime, use_cache=use_cache
                )
            except (UnsupportedBody, OSError, TypeError, ValueError) as exc:
                if status is not None:
                    status.complete = False
                key = f"unreadable:{path.name}"
                if key not in seen_ids and (only_ids is None or key in only_ids):
                    seen_ids.add(key)
                    out.append(
                        SourceSession(
                            source="codex",
                            source_id=key,
                            path=path,
                            availability="unsupported",
                            warnings=[f"rollout unreadable: {type(exc).__name__}"],
                        )
                    )
                continue
            if not source_id:
                if status is not None:
                    status.complete = False
                key = f"unreadable:{path.name}"
                if key not in seen_ids and (only_ids is None or key in only_ids):
                    seen_ids.add(key)
                    out.append(
                        SourceSession(
                            source="codex",
                            source_id=key,
                            path=path,
                            availability="unsupported",
                            warnings=["rollout unreadable or missing session_meta"],
                        )
                    )
                continue
            if only_ids is not None and source_id not in only_ids:
                continue
            if source_id in seen_ids:
                # SQLite owns indexed IDs. Without that authority, two claims
                # invalidate BOTH bodies, even if the parents happen to agree.
                if previous := claims.get(source_id):
                    previous.availability = "unsupported"
                    previous.warnings = ["codex_ambiguous_rollout"]
                    previous.path = sessions_root
                    previous.created_ts = previous.updated_ts = 0.0
                    if status is not None:
                        status.complete = False
                continue
            seen_ids.add(source_id)
            row = _CodexSession(
                source="codex",
                source_id=source_id,
                path=path,
                created_ts=st.st_mtime,
                updated_ts=st.st_mtime,
            )
            claims[source_id] = row
            out.append(row)
        return out

    def browse_page(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        query: str | None = None,
        include_subagents: bool = False,
        status: store.BrowseStatus | None = None,
    ) -> SessionPage:
        cursor_key: tuple[int, str] | None = None
        if cursor is not None:
            ck, cid = decode_cursor(cursor)
            cursor_key = (-ck, cid)
        needle = (query or "").strip().lower()
        required_word = _required_word(needle)
        status = status or store.BrowseStatus()
        root = resolve_root()
        threads, reason = self._threads_cached(status)

        candidates: list[tuple[int, str, dict[str, Any] | SourceSession]] = []
        indexed_ids: set[str] = set()
        indexed_rollout_paths: set[Path] = set()
        for thread in threads:
            source_id = str(thread.get("id") or "")
            if not source_id or source_id in indexed_ids:
                continue
            indexed_ids.add(source_id)
            rollout = thread.get("rollout_path")
            if isinstance(rollout, str) and rollout:
                indexed_rollout_paths.add(Path(os.path.normpath(os.path.expanduser(rollout))))
            updated_ts = parse_ts(thread.get("updated_at"))
            candidates.append(
                (
                    session_rank_key_ns(updated_ts),
                    cursor_tie_breaker(source_id),
                    thread,
                )
            )

        for unindexed in self._unindexed_sessions(
            root, indexed_ids, indexed_rollout_paths, status, use_cache=True
        ):
            indexed_ids.add(unindexed.source_id)
            candidates.append(
                (
                    session_rank_key_ns(unindexed.updated_ts),
                    cursor_tie_breaker(unindexed.source_id),
                    unindexed,
                )
            )

        # Renaming needn't touch SQLite or a rollout. Overlay a fresh index
        # for both search and display, never fold a rename into the SQL cache.
        sidebar_titles = _sidebar_titles(root, indexed_ids)
        candidates.sort(key=lambda item: (-item[0], item[1]))
        total_unfiltered = len(candidates)

        archived_cache: list[tuple[dict[str, Path], list[Path]]] = []

        def get_archived_index() -> tuple[dict[str, Path], list[Path]]:
            if not archived_cache:
                archived_cache.append(_archived_index(root))
            return archived_cache[0]

        # Filter by cursor and query BEFORE resolving body paths on disk.
        selected: list[tuple[int, str, dict[str, Any] | SourceSession]] = []
        need = limit + 1 if limit is not None else None
        for rank_key_ns, cid, item in candidates:
            if cursor_key is not None and (-rank_key_ns, cid) <= cursor_key:
                continue
            if needle:
                sid = item.source_id if isinstance(item, SourceSession) else str(item["id"])
                # A usable sidebar name completely replaces the SQLite fallback.
                # The latter may be an entire pasted prompt: don't redact and
                # normalize all of them on every keystroke just to discard them.
                if sidebar := sidebar_titles.get(sid):
                    if needle not in sidebar.lower():
                        continue
                else:
                    if (
                        required_word
                        and isinstance(item, dict)
                        and not _possible_match(item, required_word)
                    ):
                        continue
                    row = (
                        item
                        if isinstance(item, SourceSession)
                        else _thread_metadata(root, item, get_archived_index)
                    )
                    if not matches_query(row, needle):
                        continue
            selected.append((rank_key_ns, cid, item))
            if need is not None and len(selected) >= need:
                break

        has_more = False
        next_cursor: str | None = None
        if limit is not None and len(selected) > limit:
            has_more = True
            page_items = selected[:limit]
            next_cursor = encode_cursor(page_items[-1][0], page_items[-1][1])
        else:
            page_items = selected

        page_sessions: list[SourceSession] = []
        for _rank_key_ns, _source_id, item in page_items:
            if isinstance(item, SourceSession):
                page_sessions.append(item)
            else:
                page_sessions.append(_thread_to_session(root, item, reason, get_archived_index))
        if include_subagents:
            _link_spawns(page_sessions, verify_edges=False)
        for row in page_sessions:
            row.sidebar_title = sidebar_titles.get(row.source_id)

        return SessionPage(
            sessions=page_sessions,
            complete=status.complete,
            has_more=has_more,
            next_cursor=next_cursor,
            total_count=total_unfiltered if not needle else None,
        )

    def resolve_sessions(
        self,
        session_ids: Sequence[str],
        *,
        include_subagents: bool = False,
        status: store.BrowseStatus | None = None,
        full_validation: bool = True,
    ) -> list[SourceSession]:
        wanted_list = list(dict.fromkeys(session_ids))
        if not wanted_list:
            return []
        wanted = set(wanted_list)
        root = resolve_root()
        all_indexed_ids: set[str] = set()
        all_indexed_rollout_paths: set[Path] = set()
        if full_validation:
            threads, reason = self._threads(
                status,
                only_ids=wanted_list,
                all_index_out=(all_indexed_ids, all_indexed_rollout_paths),
            )
        else:
            all_threads, reason = self._threads_cached(status)
            threads = []
            for t in all_threads:
                tid = str(t.get("id") or "")
                if tid:
                    all_indexed_ids.add(tid)
                rpath = t.get("rollout_path")
                if isinstance(rpath, str) and rpath:
                    all_indexed_rollout_paths.add(Path(os.path.normpath(os.path.expanduser(rpath))))
                if tid in wanted:
                    threads.append(t)

        archived_cache: list[tuple[dict[str, Path], list[Path]]] = []

        def get_archived_index() -> tuple[dict[str, Path], list[Path]]:
            if not archived_cache:
                archived_cache.append(_archived_index(root))
            return archived_cache[0]

        rows: dict[str, SourceSession] = {}
        for thread in threads:
            source_id = str(thread.get("id") or "")
            if not source_id or source_id in rows:
                continue
            all_indexed_ids.add(source_id)
            rollout = thread.get("rollout_path")
            if isinstance(rollout, str) and rollout:
                all_indexed_rollout_paths.add(Path(os.path.normpath(os.path.expanduser(rollout))))
            rows[source_id] = _thread_to_session(root, thread, reason, get_archived_index)

        missing = wanted - set(rows)
        if missing:
            for unindexed in self._unindexed_sessions(
                root,
                all_indexed_ids | set(rows),
                all_indexed_rollout_paths,
                status,
                use_cache=not full_validation,
                only_ids=missing,
            ):
                rows.setdefault(unindexed.source_id, unindexed)

        for sid, title in _sidebar_titles(root, rows).items():
            rows[sid].sidebar_title = title
        result = list(rows.values())
        if include_subagents:
            _link_spawns(result, verify_edges=full_validation)
        result.sort(key=lambda row: (-row.updated_ts, row.source_id))
        return result

    def list_sessions(
        self, *, include_subagents: bool = False, status: store.BrowseStatus | None = None
    ) -> list[SourceSession]:
        root = resolve_root()
        threads, reason = self._threads(status)
        archived_cache: list[tuple[dict[str, Path], list[Path]]] = []

        def get_archived_index() -> tuple[dict[str, Path], list[Path]]:
            if not archived_cache:
                archived_cache.append(_archived_index(root))
            return archived_cache[0]

        rows: dict[str, SourceSession] = {}
        indexed_rollout_paths: set[Path] = set()
        for thread in threads:
            source_id = str(thread.get("id") or "")
            if not source_id:
                continue
            rollout = thread.get("rollout_path")
            if isinstance(rollout, str) and rollout:
                indexed_rollout_paths.add(Path(os.path.normpath(os.path.expanduser(rollout))))
            rows[source_id] = _thread_to_session(root, thread, reason, get_archived_index)

        for unindexed in self._unindexed_sessions(
            root, set(rows), indexed_rollout_paths, status, use_cache=False
        ):
            rows.setdefault(unindexed.source_id, unindexed)

        for sid, title in _sidebar_titles(root, rows).items():
            rows[sid].sidebar_title = title
        result = list(rows.values())
        if include_subagents:
            _link_spawns(result, verify_edges=True)
        result.sort(key=lambda row: row.updated_ts, reverse=True)
        if status is not None and any(row.availability == "unsupported" for row in result):
            status.complete = False
        return result

    def preview_counts(self, session: SourceSession) -> tuple[int, int]:
        """Count readable message/tool rows and compactions without mapping."""
        messages = 0
        compactions = 0
        for record in _records(session):
            kind = record.get("type")
            payload = json_object(record.get("payload"))
            if kind == "compacted":
                compactions += 1
            elif kind == "response_item" and payload.get("type") in (
                "message",
                "function_call",
                "custom_tool_call",
                "function_call_output",
                "custom_tool_call_output",
            ):
                if payload.get("type") == "message" and payload.get("role") == "developer":
                    continue
                messages += 1
        return messages, compactions

    def read_session(self, session: SourceSession) -> Iterator[SourceEvent]:
        if session.availability != "full":
            raise UnsupportedBody(session.warnings[0] if session.warnings else "body unavailable")
        stats: dict[str, int] = {}
        records = _records(session, stats)
        if stats.get("skipped_lines"):
            yield SourceEvent(
                source_event_id="source:skipped-lines",
                kind="unknown",
                ts=session.updated_ts,
                raw_flags={
                    "warning": (
                        f"{stats['skipped_lines']} malformed or oversized source " "line(s) skipped"
                    )
                },
            )
        if not records:
            return
        canonical_users, canonical_assistants, canonical_calls = _canonical_texts(records)
        events: list[SourceEvent] = []
        pending: SourceEvent | None = None
        model: str | None = session.model
        tool_names: dict[str, str] = {}
        title = session.title

        def flush() -> None:
            nonlocal pending
            if pending is not None:
                events.append(pending)
                pending = None

        def assistant_event(
            payload: dict[str, Any], record: dict[str, Any], *, synthetic: str | None = None
        ) -> SourceEvent:
            return SourceEvent(
                source_event_id=str(payload.get("id") or f"assistant:{len(events)}"),
                parent_source_event_id=None,
                ts=parse_ts(record.get("timestamp")),
                kind="assistant",
                tool_calls=[],
                thinking=[],
                synthetic=synthetic,
            )

        for record in records:
            kind = record.get("type")
            payload = json_object(record.get("payload"))
            ts = parse_ts(record.get("timestamp"))
            if kind == "session_meta":
                model = model or payload.get("model_provider")
                continue
            if kind == "turn_context":
                next_model = payload.get("model")
                if isinstance(next_model, str) and next_model and next_model != model:
                    flush()
                    model = next_model
                    events.append(
                        SourceEvent(
                            source_event_id=f"model:{len(events)}",
                            parent_source_event_id=None,
                            ts=ts,
                            kind="model_change",
                            model=model,
                        )
                    )
                continue
            if kind == "response_item":
                item_type = payload.get("type")
                if item_type == "message":
                    role = payload.get("role")
                    text = _text_content(payload.get("content"))
                    if role == "developer":
                        continue
                    if role == "user":
                        flush()
                        if text:
                            events.append(
                                SourceEvent(
                                    source_event_id=str(payload.get("id") or f"user:{len(events)}"),
                                    parent_source_event_id=None,
                                    ts=ts,
                                    kind="user",
                                    text=["\n".join(text)],
                                )
                            )
                    elif role == "assistant":
                        if not text:
                            continue
                        if pending is None or pending.tool_calls:
                            flush()
                            pending = assistant_event(payload, record)
                        pending.text.extend(text)
                    continue
                if item_type in ("function_call", "custom_tool_call"):
                    call_id = str(payload.get("call_id") or payload.get("id") or "")
                    name = str(payload.get("name") or "")
                    if not call_id or not name:
                        continue
                    tool_names[call_id] = name
                    if pending is None:
                        pending = assistant_event(payload, record)
                    pending.tool_calls.append(
                        {
                            "id": call_id,
                            "name": name,
                            "arguments": _arguments(
                                payload.get("input")
                                if item_type == "custom_tool_call"
                                else payload.get("arguments")
                            ),
                        }
                    )
                    continue
                if item_type in ("function_call_output", "custom_tool_call_output"):
                    flush()
                    call_id = str(payload.get("call_id") or "")
                    if not call_id:
                        continue
                    events.append(
                        SourceEvent(
                            source_event_id=f"tool:{call_id}",
                            parent_source_event_id=None,
                            ts=ts,
                            kind="tool_result",
                            tool_result={
                                "tool_call_id": call_id,
                                "tool_name": tool_names.get(call_id, ""),
                                "content": _tool_output(payload.get("output")),
                                "is_error": False,
                            },
                        )
                    )
                    continue
                if item_type in ("web_search_call", "tool_search_call"):
                    flush()
                    call_id = str(payload.get("call_id") or payload.get("id") or "")
                    name = "web_search" if item_type == "web_search_call" else "tool_search"
                    if call_id:
                        tool_names[call_id] = name
                        events.append(
                            SourceEvent(
                                source_event_id=f"tool:{call_id}",
                                parent_source_event_id=None,
                                ts=ts,
                                kind="assistant",
                                tool_calls=[
                                    {
                                        "id": call_id,
                                        "name": name,
                                        "arguments": _arguments(
                                            payload.get("action") or payload.get("arguments")
                                        ),
                                    }
                                ],
                            )
                        )
                    continue
                if item_type == "reasoning":
                    if pending is None:
                        pending = assistant_event(payload, record)
                    pending.thinking.append("reasoning")
                    continue
                continue
            if kind == "event_msg":
                event_type = payload.get("type")
                if event_type == "thread_name_updated":
                    value = payload.get("thread_name") or payload.get("name")
                    if isinstance(value, str) and value.strip():
                        title = value.strip()
                        events.append(
                            SourceEvent(
                                source_event_id=f"title:{len(events)}",
                                parent_source_event_id=None,
                                ts=ts,
                                kind="title",
                                text=[title],
                            )
                        )
                    continue
                if event_type == "thread_rolled_back":
                    flush()
                    _rollback(events, int(payload.get("num_turns") or 0))
                    continue
                if event_type in ("user_message", "agent_message", "agent_reasoning"):
                    text = payload.get("message") or payload.get("text")
                    if not isinstance(text, str) or not text:
                        continue
                    if event_type == "user_message":
                        if text in canonical_users:
                            continue
                        flush()
                        events.append(
                            SourceEvent(
                                source_event_id=f"user:{len(events)}",
                                parent_source_event_id=None,
                                ts=ts,
                                kind="user",
                                text=[text],
                            )
                        )
                    elif event_type == "agent_message":
                        if text in canonical_assistants:
                            continue
                        if pending is None or pending.tool_calls:
                            flush()
                            pending = assistant_event(payload, record)
                        pending.text.append(text)
                    else:
                        if pending is None:
                            pending = assistant_event(payload, record)
                        pending.thinking.append("reasoning")
                    continue
                continue
            if kind == "compacted":
                flush()
                summary = str(payload.get("message") or "").strip()
                replacement = json_list(payload.get("replacement_history"))
                details: dict[str, Any] = {
                    "window_id": payload.get("window_id"),
                    "window_number": payload.get("window_number"),
                    "previous_window_id": payload.get("previous_window_id"),
                    "replacement_history_count": len(replacement),
                }
                encrypted = None
                for item in replacement:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "compaction" and isinstance(
                        item.get("encrypted_content"), str
                    ):
                        encrypted = item
                        break
                    if item.get("type") == "compaction_summary":
                        encrypted = item
                        break
                if encrypted is not None:
                    blob = json.dumps(encrypted, sort_keys=True).encode()
                    details["encrypted_item_sha256"] = hashlib.sha256(blob).hexdigest()
                    details["encrypted_item_bytes"] = len(blob)
                events.append(
                    SourceEvent(
                        source_event_id=f"compaction:{len(events)}",
                        parent_source_event_id=None,
                        ts=ts,
                        kind="compaction",
                        compaction=CompactionInfo(
                            summary=summary or "Context compacted by Codex.",
                            tokens_before=0,
                            details=details,
                        ),
                    )
                )
                for ordinal, item in enumerate(replacement):
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") in ("compaction", "compaction_summary"):
                        continue
                    synthetic = "replacement_history"
                    item_type = item.get("type")
                    if item_type == "message":
                        role = item.get("role")
                        text = _text_content(item.get("content"))
                        if role == "user" and text:
                            events.append(
                                SourceEvent(
                                    source_event_id=f"replacement:{ordinal}",
                                    parent_source_event_id=None,
                                    ts=ts,
                                    kind="user",
                                    text=["\n".join(text)],
                                    synthetic=synthetic,
                                )
                            )
                        elif role == "assistant" and text:
                            events.append(
                                SourceEvent(
                                    source_event_id=f"replacement:{ordinal}",
                                    parent_source_event_id=None,
                                    ts=ts,
                                    kind="assistant",
                                    text=text,
                                    synthetic=synthetic,
                                )
                            )
                    elif item_type in ("function_call", "custom_tool_call"):
                        call_id = str(item.get("call_id") or item.get("id") or "")
                        name = str(item.get("name") or "")
                        if call_id and name:
                            tool_names[call_id] = name
                            events.append(
                                SourceEvent(
                                    source_event_id=f"replacement:{ordinal}",
                                    parent_source_event_id=None,
                                    ts=ts,
                                    kind="assistant",
                                    tool_calls=[
                                        {
                                            "id": call_id,
                                            "name": name,
                                            "arguments": _arguments(
                                                item.get("input")
                                                if item_type == "custom_tool_call"
                                                else item.get("arguments")
                                            ),
                                        }
                                    ],
                                    synthetic=synthetic,
                                )
                            )
                    elif item_type in ("function_call_output", "custom_tool_call_output"):
                        call_id = str(item.get("call_id") or "")
                        if call_id:
                            events.append(
                                SourceEvent(
                                    source_event_id=f"replacement:{ordinal}",
                                    parent_source_event_id=None,
                                    ts=ts,
                                    kind="tool_result",
                                    tool_result={
                                        "tool_call_id": call_id,
                                        "tool_name": tool_names.get(call_id, ""),
                                        "content": _tool_output(item.get("output")),
                                        "is_error": False,
                                    },
                                    synthetic=synthetic,
                                )
                            )
                continue
        flush()
        for event in events:
            yield event

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]:
        root = resolve_root()
        records: list[MemoryRecord] = []
        agents = root / "AGENTS.md"
        if agents.is_file() and store.is_confined(root, agents):
            try:
                text = agents.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            if text:
                records.append(
                    MemoryRecord(
                        source_id="AGENTS.md",
                        title="Codex instructions (AGENTS.md)",
                        body=text,
                        tags=["codex", "instructions"],
                        created_ts=agents.stat().st_mtime,
                        uri=str(agents),
                        status="candidate",
                        scope_hint="instruction",
                    )
                )
        database = root / "memories_1.sqlite"
        if self.config is None or not database.exists():
            return records
        try:
            with store.sqlite_snapshot(self.config, database) as snapshot:
                db = store.connect_snapshot(snapshot)
                try:
                    table = db.execute(
                        "SELECT name FROM sqlite_master "
                        "WHERE type='table' AND name='stage1_outputs'"
                    ).fetchone()
                    if not table:
                        return records
                    rows = db.execute(
                        "SELECT raw_memory, rollout_summary, rollout_slug, "
                        "generated_at, usage_count FROM stage1_outputs "
                        "ORDER BY generated_at DESC LIMIT 5000"
                    ).fetchall()
                finally:
                    db.close()
        except (sqlite3.Error, OSError):
            return records
        for index, row in enumerate(rows):
            raw, summary, slug, generated_at, _usage = row
            text = str(raw or summary or "").strip()
            if not text:
                continue
            paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
            for offset, paragraph in enumerate(paragraphs[:8]):
                title = str(slug or "").strip() or paragraph.splitlines()[0][:150]
                records.append(
                    MemoryRecord(
                        source_id=f"stage1:{index}:{offset}",
                        title=title[:150],
                        body=paragraph,
                        tags=["codex"],
                        created_ts=parse_ts(generated_at),
                        source_time=parse_ts(generated_at) or None,
                        uri=str(database),
                        status="candidate",
                        scope_hint="work",
                        source_kind="summary",
                    )
                )
                if len(records) >= 5000:
                    return records
        return records
