"""Read already extracted, officially exported ChatGPT conversation arrays.

OpenAI documents the packaging, not the graph schema. The pinned third-party
parser and format notes in the harness-import guide ground the subset here.
Only user-visible text and stable graph provenance cross this adapter boundary.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import stat
from collections.abc import Iterator, Sequence, Set
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from local_operator.harness_import import store
from local_operator.harness_import.sources.base import (
    ArchiveScan,
    UnsupportedBody,
    json_object,
    parse_ts,
)
from local_operator.harness_import.types import (
    ImportWarning,
    MemoryRecord,
    SourceEvent,
    SourceInfo,
    SourceSession,
)

_INBOX = ("imports", "inbox", "chatgpt")
_ARCHIVE = re.compile(r"conversations(?:-[0-9]+)?\.json")
_ID = re.compile(r"[A-Za-z0-9_-]+")
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_WIDGET_ESCAPE = re.compile(r"<escape>(.)</escape>", re.DOTALL)
_DUPLICATE = "Duplicate conversation ID; only the newest export entry was selected."


def _identifier(value: object) -> str | None:
    return value if isinstance(value, str) and _ID.fullmatch(value) else None


def _epoch(value: object) -> float:
    try:
        seconds = parse_ts(value)
        # Some numeric JSON values parse but cannot be displayed as dates.
        dt.datetime.fromtimestamp(seconds, dt.timezone.utc)
        return seconds
    except (ValueError, OverflowError, OSError):
        return 0.0


@dataclass(frozen=True, slots=True)
class _ArchiveStamp:
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int

    @classmethod
    def from_stat(cls, value: os.stat_result) -> _ArchiveStamp:
        if not stat.S_ISREG(value.st_mode):
            raise UnsupportedBody(
                "Expected a regular conversation JSON file, not a link or device."
            )
        if value.st_size > store.MAX_SOURCE_BYTES:
            raise UnsupportedBody(
                f"JSON file exceeds the {store.MAX_SOURCE_BYTES} byte import cap."
            )
        return cls(value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


@dataclass(slots=True)
class _ChatGPTSession(SourceSession):
    archive_stamp: _ArchiveStamp | None = None
    events: tuple[SourceEvent, ...] = ()


def _archive_stamp(inbox: int, name: str) -> _ArchiveStamp:
    if not _ARCHIVE.fullmatch(name):
        raise UnsupportedBody("Not a supported conversation JSON filename.")
    return _ArchiveStamp.from_stat(os.stat(name, dir_fd=inbox, follow_symlinks=False))


def _read_archive(inbox: int, name: str) -> tuple[_ArchiveStamp, list[Any]]:
    stamp = _archive_stamp(inbox, name)
    # Pin the actual inode via the inbox fd. NONBLOCK also prevents a regular
    # file replaced by a FIFO after stat() from blocking the import worker.
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=inbox)
    with os.fdopen(fd, "rb") as handle:
        if _ArchiveStamp.from_stat(os.fstat(fd)) != stamp:
            raise UnsupportedBody("Conversation JSON changed while opening it; retry the import.")
        body = handle.read(stamp.size + 1)
        if (
            len(body) != stamp.size
            or _ArchiveStamp.from_stat(os.fstat(fd)) != stamp
            or _archive_stamp(inbox, name) != stamp
        ):
            raise UnsupportedBody("Conversation JSON changed while reading it; retry the import.")
    try:
        records = json.loads(body)
    except (ValueError, RecursionError) as exc:
        # Parser errors can contain arbitrary source data. Report only the kind.
        raise UnsupportedBody("Unreadable conversation JSON.") from exc
    if not isinstance(records, list):
        raise UnsupportedBody("Expected a JSON array of exported conversations.")
    return stamp, records


def _active_lineage(raw: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    nodes = json_object(raw.get("mapping"))
    cursor = _identifier(raw.get("current_node"))
    if cursor is None:
        raise UnsupportedBody("Malformed active path: missing or invalid current_node.")
    lineage: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    while cursor is not None:
        if cursor in seen:
            raise UnsupportedBody("Malformed active path: cycle in the parent links.")
        seen.add(cursor)
        node = nodes.get(cursor)
        if not isinstance(node, dict) or node.get("id", cursor) != cursor:
            raise UnsupportedBody("Malformed active path: referenced node is missing or invalid.")
        lineage.append((cursor, node))
        parent = node.get("parent")
        if parent is None and ("parent" in node or node.get("message") is None):
            break  # Exported structural roots can omit the field instead of using null.
        cursor = _identifier(parent)
        if cursor is None:
            raise UnsupportedBody("Malformed active path: missing or invalid parent link.")
    # Never reconstruct a path from children, timestamps, or another leaf:
    # doing that could silently replace the answer the user actually viewed.
    lineage.reverse()
    return lineage


def _render_text(message: dict[str, Any], warnings: set[str]) -> list[str]:
    content = json_object(message.get("content"))
    metadata = json_object(message.get("metadata"))
    if metadata.get("attachments"):
        warnings.add("Attachments omitted; only their accompanying text can be imported.")
    if metadata.get("citations") or metadata.get("content_references"):
        warnings.add("Rich references and citation metadata omitted.")
    if content.get("content_type") not in ("text", "multimodal_text"):
        warnings.add("Unsupported message content or summary omitted.")
        return []
    if metadata.get("model_dil_v2"):
        fallback = json_object(metadata["model_dil_v2"]).get("fallbackMarkdown")
        warnings.add("Interactive reply omitted or represented by its exported Markdown only.")
        return [_WIDGET_ESCAPE.sub(r"\1", fallback)] if isinstance(fallback, str) else []
    parts = content.get("parts")
    if not isinstance(parts, list):
        warnings.add("Unsupported message content or summary omitted.")
        return []
    text: list[str] = []
    for part in parts:
        if isinstance(part, str):
            text.append(part)
        elif (
            isinstance(part, dict)
            and part.get("content_type") == "text"
            and isinstance(part.get("text"), str)
        ):
            text.append(part["text"])
        elif isinstance(part, dict) and "asset_pointer" in part:
            warnings.add("Attachments omitted; only their accompanying text can be imported.")
        else:
            warnings.add("Unsupported message content or summary omitted.")
    return text


def _events(lineage: list[tuple[str, dict[str, Any]]], warnings: set[str]) -> Iterator[SourceEvent]:
    parent: str | None = None
    for node_id, node in lineage:
        message = json_object(node.get("message"))
        role = json_object(message.get("author")).get("role")
        metadata = json_object(message.get("metadata"))
        renderable_role = role in ("user", "assistant")
        hidden = metadata.get("is_visually_hidden_from_conversation") or metadata.get(
            "is_thinking_preamble_message"
        )
        text: list[str] = []
        if renderable_role and not hidden and message.get("recipient") in (None, "all"):
            text = _render_text(message, warnings)
        elif node.get("message") is not None:
            warnings.add("Hidden, non-chat, or tool messages omitted.")
        # Preserve whitespace parts in an otherwise non-empty user turn.
        if not any(part.strip() for part in text):
            text = []
        if any(_SURROGATE.search(part) for part in text):
            warnings.add("Malformed Unicode in message text was replaced.")
            text = [_SURROGATE.sub("\ufffd", part) for part in text]
        if text:
            kind: Literal["user", "assistant"] = "user" if role == "user" else "assistant"
            yield SourceEvent(node_id, kind, parent, _epoch(message.get("create_time")), text)
        else:
            # A silent node carries parent/leaf identity only, not its hidden text.
            yield SourceEvent(node_id, "unknown", parent, raw_flags={"silent": True})
        parent = node_id


def _conversation(
    raw: dict[str, Any], source_id: str, path: Path, stamp: _ArchiveStamp, *, keep_body: bool
) -> _ChatGPTSession:
    title = raw.get("title")
    created = _epoch(raw.get("create_time"))
    session = _ChatGPTSession(
        source="chatgpt",
        source_id=source_id,
        path=path,
        title=title if isinstance(title, str) else None,
        created_ts=created,
        updated_ts=_epoch(raw.get("update_time")) or created,
        archive_stamp=stamp,
    )
    try:
        lineage = _active_lineage(raw)
    except UnsupportedBody as exc:
        session.availability = "unsupported"
        session.warnings.append(str(exc))
        return session

    warnings: set[str] = set()
    omitted = len(raw["mapping"]) - len(lineage)
    if omitted:
        warnings.add(f"Alternate branches omitted ({omitted} off-path node(s)).")
    events = tuple(_events(lineage, warnings))
    # The validated current_node may be silent, but it is still the leaf.
    # Use the same canonical event marker that Pi and omp use for metadata leaves.
    events[-1].active_leaf = True
    session.message_count = sum(event.kind != "unknown" for event in events)
    if not session.message_count:
        session.availability = "unsupported"
        warnings.add("No supported user or assistant text on the active path.")
    session.warnings = sorted(warnings)
    if keep_body and session.availability == "full":
        session.events = events
    return session


class ChatGPTAdapter:
    source = "chatgpt"

    def __init__(self, config: Path):
        self._config = config.absolute()
        self.root = self._config.joinpath(*_INBOX)

    @contextmanager
    def _open_inbox(self) -> Iterator[int]:
        # No inbox component can redirect the read outside the chosen config.
        # Resolve each component by fd so a check-then-open race cannot follow a link.
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with ExitStack() as stack:
            fd = os.open(self._config, flags)
            stack.callback(os.close, fd)
            for part in _INBOX:
                fd = os.open(part, flags, dir_fd=fd)
                stack.callback(os.close, fd)
            yield fd

    def detect(self) -> SourceInfo:
        return self.scan(snapshot_ids=set()).info

    def list_sessions(self, *, include_subagents: bool = False) -> list[SourceSession]:
        return self.scan(snapshot_ids=None).sessions

    def scan(self, *, snapshot_ids: Set[str] | None) -> ArchiveScan:
        by_id: dict[str, SourceSession] = {}
        duplicates: set[str] = set()
        warnings: list[ImportWarning] = []
        found = False
        try:
            with self._open_inbox() as inbox:
                for name in sorted(os.listdir(inbox)):
                    if not _ARCHIVE.fullmatch(name):
                        continue
                    found = True
                    try:
                        stamp, records = _read_archive(inbox, name)
                    except (OSError, UnsupportedBody) as exc:
                        reason = (
                            str(exc) if isinstance(exc, UnsupportedBody) else type(exc).__name__
                        )
                        warnings.append(
                            ImportWarning(
                                self.source, "", "archive_unreadable", f"{name}: {reason}"
                            )
                        )
                        continue
                    invalid = 0
                    for record in records:
                        raw = json_object(record)
                        source_id = _identifier(raw.get("id")) or _identifier(
                            raw.get("conversation_id")
                        )
                        if source_id is None or not isinstance(raw.get("mapping"), dict):
                            invalid += 1
                            continue
                        row = _conversation(
                            raw,
                            source_id,
                            self.root / name,
                            stamp,
                            keep_body=snapshot_ids is None or source_id in snapshot_ids,
                        )
                        prior = by_id.get(source_id)
                        if prior is not None:
                            duplicates.add(source_id)
                            if prior.updated_ts >= row.updated_ts:
                                continue
                        by_id[source_id] = row
                    if invalid:
                        warnings.append(
                            ImportWarning(
                                self.source,
                                "",
                                "invalid_conversation",
                                f"{name}: {invalid} record(s) lacked a conversation ID or mapping.",
                            )
                        )
                    # Do not hold decoded shards across the job; only requested
                    # text/lineage snapshots survive this catalog pass.
                    del records
        except FileNotFoundError:
            pass  # No staged export is normal; named file failures are handled above.
        except OSError as exc:
            found = True
            warnings.append(
                ImportWarning(
                    self.source, "", "archive_unreadable", f"ChatGPT inbox: {type(exc).__name__}"
                )
            )

        for source_id in duplicates:
            by_id[source_id].warnings.append(_DUPLICATE)
        sessions = sorted(by_id.values(), key=lambda row: (-row.updated_ts, row.source_id))
        info = SourceInfo(
            source="chatgpt",
            label="ChatGPT",
            root=self.root,
            detected=found,
            session_count=len(sessions),
            availability=(
                "full"
                if any(row.availability == "full" for row in sessions) or not (sessions or warnings)
                else "unsupported"
            ),
            detail=warnings[0].message if warnings else "",
        )
        return ArchiveScan(info, sessions, warnings)

    def _checked_snapshot(self, session: SourceSession) -> _ChatGPTSession:
        if (
            not isinstance(session, _ChatGPTSession)
            or not session.events
            or session.path.parent != self.root
        ):
            raise UnsupportedBody("No readable ChatGPT snapshot was selected.")
        # Disk bytes were read under the confined fds during selection. Recheck
        # the named file before using the snapshot, including idempotent skips.
        try:
            with self._open_inbox() as inbox:
                if _archive_stamp(inbox, session.path.name) == session.archive_stamp:
                    return session
        except (OSError, UnsupportedBody):
            pass
        raise UnsupportedBody(
            "Selected conversation JSON changed or is unavailable; retry the import."
        )

    def snapshot_fingerprint(self, session: SourceSession) -> dict[str, Any]:
        row = self._checked_snapshot(session)
        # Hash what can reach the native session, not shard order, ignored fields,
        # mtimes, or another conversation that happened to share the file.
        digest = hashlib.sha256()

        def add(value: object) -> None:
            digest.update(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode())
            digest.update(b"\n")

        add((row.title, row.created_ts, row.updated_ts))
        for event in row.events:
            add(
                (
                    event.source_event_id,
                    event.parent_source_event_id,
                    event.kind,
                    event.ts,
                    event.text,
                )
            )
        return {"kind": "chatgpt-conversation-v1", "sha256": digest.hexdigest()}

    def read_session(self, session: SourceSession) -> Iterator[SourceEvent]:
        yield from self._checked_snapshot(session).events

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]:
        return []
