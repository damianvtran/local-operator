"""Read already extracted, officially exported ChatGPT conversation arrays.

OpenAI documents the packaging, not the graph schema. The pinned third-party
parser and format notes in the harness-import guide ground the subset here.
Only user-visible text and stable graph provenance cross this adapter boundary.
"""

from __future__ import annotations

import codecs
import datetime as dt
import hashlib
import io
import json
import os
import re
import stat
import threading
from collections.abc import Iterator, Sequence, Set
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, Literal

from local_operator.harness_import import store
from local_operator.harness_import.sources.base import (
    ArchiveScan,
    UnsupportedBody,
    decode_cursor,
    json_object,
    paginate_sessions,
    parse_ts,
)
from local_operator.harness_import.titles import (
    SOURCE_LABELS,
    topic_title,
    usable_title,
)
from local_operator.harness_import.types import (
    ImportDiagnostic,
    ImportWarning,
    MemoryRecord,
    SessionPage,
    SourceEvent,
    SourceInfo,
    SourceSession,
)
from local_operator.i18n.keys import wire_harness_import_detail as _copy

_INBOX = ("imports", "inbox", "chatgpt")
_ARCHIVE = re.compile(r"conversations(?:-[0-9]+)?\.json")
_ID = re.compile(r"[A-Za-z0-9_-]+")
_SURROGATE = re.compile(r"[\ud800-\udbff][\udc00-\udfff]|[\ud800-\udfff]")
_WIDGET_ESCAPE = re.compile(r"<escape>(.)</escape>", re.DOTALL)
_JSON_SPACE = re.compile(rb"[\t\n\r ]*")
_JSON_SCALAR_END = re.compile(rb"[\t\n\r ,\]]")
_JSON_STRUCTURE = re.compile(rb'["\\{}\[\]]')
_JSON_STRING_SPECIAL = re.compile(rb'["\\\x00-\x1f]')
_JSON_DIGITS = re.compile(rb"[0-9]+")
_JSON_HEX_DIGITS = b"0123456789abcdefABCDEF"
_JSON_LITERALS = {ord("t"): b"true", ord("f"): b"false", ord("n"): b"null"}
_SCAN_CHUNK_BYTES = io.DEFAULT_BUFFER_SIZE


def _safe_unicode(text: str) -> tuple[str, bool]:
    replaced = False

    def scalar(match: re.Match[str]) -> str:
        nonlocal replaced
        units = match[0]
        if len(units) == 2:
            # A pair split across adjacent fragments is still one character.
            return chr(0x10000 + ((ord(units[0]) - 0xD800) << 10) + ord(units[1]) - 0xDC00)
        replaced = True
        return "\ufffd"

    return _SURROGATE.sub(scalar, text), replaced


def _bad_unicode() -> ImportDiagnostic:
    return ImportDiagnostic(
        "Malformed Unicode in imported text was replaced.", _copy.chatgpt_malformed_unicode
    )


def _identifier(value: object) -> str | None:
    return value if isinstance(value, str) and _ID.fullmatch(value) else None


def _source_id(raw: dict[str, Any]) -> str | None:
    return _identifier(raw.get("id")) or _identifier(raw.get("conversation_id"))


def _epoch(value: object) -> float:
    try:
        seconds = parse_ts(value)
        # Some numeric JSON values parse but cannot be displayed as dates.
        dt.datetime.fromtimestamp(seconds, dt.timezone.utc)
        return seconds
    except (ValueError, OverflowError, OSError):
        return 0.0


class _ArchiveIssue(UnsupportedBody):
    def __init__(
        self,
        diagnostic: str,
        *,
        kind: Literal["changed", "file_size"],
        limit: int = 0,
    ):
        super().__init__(diagnostic)
        self.kind = kind
        self.limit = limit

    def warning(self, name: str) -> ImportDiagnostic:
        if self.kind == "file_size":
            key = partial(_copy.chatgpt_archive_oversized, file=name, limit=self.limit)
        else:
            key = partial(_copy.chatgpt_archive_changed, file=name)
        return ImportDiagnostic(f"{name}: {self}", key)


def _archive_warning(name: str, exc: OSError | UnsupportedBody) -> ImportDiagnostic:
    if isinstance(exc, _ArchiveIssue):
        return exc.warning(name)
    # Never put parser context, filesystem diagnostics or raw text on the wire.
    reason = str(exc) if isinstance(exc, UnsupportedBody) else type(exc).__name__
    return ImportDiagnostic(
        f"{name}: {reason}", partial(_copy.chatgpt_archive_unreadable, file=name)
    )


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
            raise _ArchiveIssue(
                f"JSON file exceeds the {store.MAX_SOURCE_BYTES} byte import cap.",
                kind="file_size",
                limit=store.MAX_SOURCE_BYTES,
            )
        return cls(value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


@dataclass(slots=True)
class _ChatGPTSession(SourceSession):
    archive_stamp: _ArchiveStamp | None = None
    record_offset: int = 0
    record_length: int = 0
    snapshot_sha256: str = ""

    def to_dict(self, *, localized: bool = False) -> dict[str, Any]:
        # The pinned locator is private; browser/desktop listings get an inbox-
        # relative path, never the host's absolute config path.
        row = SourceSession.to_dict(self, localized=localized)
        row["path"] = str(Path(*_INBOX) / self.path.name)
        return row


def _archive_stamp(inbox: int, name: str) -> _ArchiveStamp:
    if not _ARCHIVE.fullmatch(name):
        raise UnsupportedBody("Not a supported conversation JSON filename.")
    return _ArchiveStamp.from_stat(os.stat(name, dir_fd=inbox, follow_symlinks=False))


@contextmanager
def _open_archive(
    inbox: int, name: str, expected: _ArchiveStamp | None = None
) -> Iterator[tuple[BinaryIO, _ArchiveStamp]]:
    stamp = _archive_stamp(inbox, name)
    if expected is not None and stamp != expected:
        raise _ArchiveIssue(
            "Selected conversation JSON changed or is unavailable; retry the import.",
            kind="changed",
        )
    # Pin the actual inode via the inbox fd. NONBLOCK also prevents a regular
    # file replaced by a FIFO after stat() from blocking the import worker.
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=inbox)
    with os.fdopen(fd, "rb") as handle:
        if _ArchiveStamp.from_stat(os.fstat(fd)) != stamp:
            raise _ArchiveIssue(
                "Conversation JSON changed while opening it; retry the import.", kind="changed"
            )
        yield handle, stamp
        if _ArchiveStamp.from_stat(os.fstat(fd)) != stamp or _archive_stamp(inbox, name) != stamp:
            raise _ArchiveIssue(
                "Conversation JSON changed while reading it; retry the import.", kind="changed"
            )


class _ChunkReader:
    def __init__(self, handle: BinaryIO, size: int):
        self.handle = handle
        self.size = size
        self.chunk = b""
        self.pos = self.end = 0

    @property
    def offset(self) -> int:
        return self.end - len(self.chunk) + self.pos

    def _available(self) -> bool:
        if self.pos == len(self.chunk):
            remaining = self.size - self.end
            if not remaining:
                return False
            self.chunk = self._read_chunk(min(_SCAN_CHUNK_BYTES, remaining))
            self.pos = 0
            if not self.chunk:
                raise _ArchiveIssue(
                    "Conversation JSON changed while reading it; retry the import.", kind="changed"
                )
            self.end += len(self.chunk)
        return True

    def _read_chunk(self, count: int) -> bytes:
        return self.handle.read(count)

    def _space(self) -> int | None:
        while self._available():
            match = _JSON_SPACE.match(self.chunk, self.pos)
            assert match is not None  # zero or more ASCII JSON whitespace bytes
            self.pos = match.end()
            if self.pos < len(self.chunk):
                return self.chunk[self.pos]
        return None


class _ArrayFramer(_ChunkReader):
    """Frame byte ranges; stdlib JSON decodes bounded records only."""

    def __init__(self, handle: BinaryIO, size: int):
        super().__init__(handle, size)
        # Preserve the stdlib's UTF-8 BOM support. Export shards are UTF-8.
        self.chunk = handle.read(min(3, size))
        self.pos = 3 if self.chunk == b"\xef\xbb\xbf" else 0
        self.end = len(self.chunk)

    def _value(self, first: int) -> bytearray | None:
        record: bytearray | None = bytearray()
        limit = store.MAX_LINE_BYTES

        def take(end: int) -> None:
            nonlocal record
            if record is not None:
                if len(record) + end - self.pos > limit:
                    # Drop the body buffer, not the obligation to prove syntax.
                    record = None
                else:
                    record.extend(self.chunk[self.pos : end])
            self.pos = end

        if first not in b'"{[':
            while self._available():
                end = _JSON_SCALAR_END.search(self.chunk, self.pos)
                take(end.start() if end else len(self.chunk))
                if end:
                    break
            return record

        closing = bytearray()  # one byte per delimiter, including for skipped values
        quoted = False
        escaped_at = -1
        while self._available():
            base = self.end - len(self.chunk)
            for match in _JSON_STRUCTURE.finditer(self.chunk, self.pos):
                symbol = match[0]
                if quoted:
                    if base + match.start() == escaped_at:
                        continue
                    if symbol == b"\\":
                        escaped_at = base + match.end()
                    elif symbol == b'"':
                        quoted = False
                elif symbol == b'"':
                    quoted = True
                elif symbol in (b"{", b"["):
                    # Even delimiter tracking is bounded; a readable record
                    # cannot contain more nesting than its entire byte budget.
                    if len(closing) == limit:
                        raise UnsupportedBody("Unreadable conversation JSON.")
                    closing.append(ord("}") if symbol == b"{" else ord("]"))
                elif symbol in (b"}", b"]"):
                    if not closing or closing.pop() != symbol[0]:
                        raise UnsupportedBody("Unreadable conversation JSON.")
                if not closing and not quoted:
                    take(match.end())
                    return record
            take(len(self.chunk))
        raise UnsupportedBody("Unreadable conversation JSON.")

    def records(self) -> Iterator[tuple[int, bytearray | None]]:
        if self._space() != ord("["):
            raise UnsupportedBody("Expected a JSON array of exported conversations.")
        self.pos += 1
        first = self._space()
        if first != ord("]"):
            while first is not None and first not in b",]":
                start = self.offset
                yield start, self._value(first)
                separator = self._space()
                if separator == ord("]"):
                    break
                if separator != ord(","):
                    raise UnsupportedBody("Unreadable conversation JSON.")
                self.pos += 1
                first = self._space()
            else:
                raise UnsupportedBody("Unreadable conversation JSON.")
        self.pos += 1
        if self._space() is not None:
            raise UnsupportedBody("Unreadable conversation JSON.")


class _SkippedRecordValidator(_ChunkReader):
    """Recognize JSON, without materializing a value or retaining its tokens.

    Only used where the stdlib cannot decode within the record cap. UTF-8
    state spans chunks; strings and numbers retain no body, and the grammar
    stack uses one byte per open container, bounded by the framer's cap.
    """

    def __init__(self, handle: BinaryIO, size: int):
        super().__init__(handle, size)
        self._utf8 = codecs.getincrementaldecoder("utf-8")()

    def _read_chunk(self, count: int) -> bytes:
        chunk = super()._read_chunk(count)
        self._utf8.decode(chunk, final=self.end + len(chunk) == self.size)
        return chunk

    def _peek(self) -> int:
        return self.chunk[self.pos] if self._available() else -1

    def _expect(self, accepted: bytes) -> None:
        char = self._peek()
        if char < 0 or char not in accepted:
            raise ValueError
        self.pos += 1

    def _string(self) -> None:
        self._expect(b'"')
        while self._available():
            match = _JSON_STRING_SPECIAL.search(self.chunk, self.pos)
            if match is None:
                self.pos = len(self.chunk)
                continue
            self.pos = match.end()
            char = match[0]
            if char == b'"':
                return
            if char != b"\\":
                break
            if self._peek() == ord("u"):
                self.pos += 1
                for _ in range(4):
                    self._expect(_JSON_HEX_DIGITS)
            else:
                self._expect(b'"\\/bfnrt')
        raise ValueError

    def _digits(self) -> None:
        self._expect(b"0123456789")
        while self._available():
            match = _JSON_DIGITS.match(self.chunk, self.pos)
            if match is None:
                break
            self.pos = match.end()

    def _number(self) -> None:
        if self._peek() == ord("-"):
            self.pos += 1
        if self._peek() == ord("0"):
            self.pos += 1
        else:
            self._digits()
        if self._peek() == ord("."):
            self.pos += 1
            self._digits()
        if self._peek() in (ord("e"), ord("E")):
            self.pos += 1
            if self._peek() in (ord("-"), ord("+")):
                self.pos += 1
            self._digits()

    def _member(self) -> None:
        self._space()
        self._string()
        self._space()
        self._expect(b":")

    def validate(self) -> None:
        closing = bytearray()
        limit = store.MAX_LINE_BYTES
        while True:
            first = self._space()
            if first in (ord("["), ord("{")):
                self.pos += 1
                end = ord("]") if first == ord("[") else ord("}")
                if self._space() == end:
                    self.pos += 1  # Only a newly opened container may be empty.
                else:
                    if len(closing) == limit:
                        raise ValueError
                    closing.append(end)
                    if end == ord("}"):
                        self._member()
                    continue
            elif first == ord('"'):
                self._string()
            elif first is not None and first in _JSON_LITERALS:
                for char in _JSON_LITERALS[first]:
                    self._expect(bytes((char,)))
            else:
                self._number()

            # A complete value is followed by a comma, its container's end,
            # or EOF. A comma returns to the value loop, never the empty case.
            while closing:
                next_char = self._space()
                if next_char == closing[-1]:
                    closing.pop()
                    self.pos += 1
                elif next_char == ord(","):
                    self.pos += 1
                    if closing[-1] == ord("}"):
                        self._member()
                    break
                else:
                    raise ValueError
            else:
                if self._space() is not None:
                    raise ValueError
                return


def _validate_skipped_record(handle: BinaryIO, offset: int, length: int) -> None:
    # Revisit just this range on the same pinned inode. Keep the framer's
    # position past its buffered chunk (which may already hold the next row).
    resume = handle.tell()
    try:
        handle.seek(offset)
        _SkippedRecordValidator(handle, length).validate()
    except ValueError as exc:
        raise UnsupportedBody("Unreadable conversation JSON.") from exc
    finally:
        handle.seek(resume)


def _decode_record(body: bytes | bytearray) -> Any:
    def reject_non_json_number(_: str) -> None:
        raise ValueError("Non-JSON numeric constant")

    try:
        return json.loads(body.decode("utf-8"), parse_constant=reject_non_json_number)
    except (ValueError, RecursionError) as exc:
        # Parser errors can contain arbitrary source data. Report only the kind.
        raise UnsupportedBody("Unreadable conversation JSON.") from exc


def _read_archive(
    inbox: int, name: str
) -> Iterator[tuple[_ArchiveStamp, int, int, str | None, Any]]:
    with _open_archive(inbox, name) as (handle, stamp):
        framer = _ArrayFramer(handle, stamp.size)
        for offset, body in framer.records():
            if body is None:
                length = framer.offset - offset
                _validate_skipped_record(handle, offset, length)
                yield stamp, offset, length, None, None
            else:
                # This digest binds the approved record bytes, not the shard's
                # layout or path. The separate replay hash defines idempotency.
                digest = hashlib.sha256(body).hexdigest()
                yield stamp, offset, len(body), digest, _decode_record(body)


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


def _render_text(message: dict[str, Any], warnings: set[str]) -> str:
    content = json_object(message.get("content"))
    metadata = json_object(message.get("metadata"))
    if metadata.get("attachments"):
        warnings.add(ImportDiagnostic.from_message(_copy.chatgpt_attachments_omitted))
    if metadata.get("citations") or metadata.get("content_references"):
        warnings.add(ImportDiagnostic.from_message(_copy.chatgpt_references_omitted))
    unsupported = ImportDiagnostic(
        "Unsupported message content or summary omitted.", _copy.chatgpt_unsupported_content
    )
    if content.get("content_type") not in ("text", "multimodal_text"):
        warnings.add(unsupported)
        return ""
    if metadata.get("model_dil_v2"):
        fallback = json_object(metadata["model_dil_v2"]).get("fallbackMarkdown")
        warnings.add(ImportDiagnostic.from_message(_copy.chatgpt_interactive_reply))
        if isinstance(fallback, str) and fallback.strip():
            return _WIDGET_ESCAPE.sub(r"\1", fallback)
        # An unhydrated widget is not evidence that its ordinary text is absent.
    parts = content.get("parts")
    if not isinstance(parts, list):
        warnings.add(unsupported)
        return ""
    # As in the pinned renderer, adjacent text fragments are seamless; only
    # an intervening omitted block breaks a run. Preserve whitespace verbatim.
    runs: list[str] = []
    fragments: list[str] = []
    for part in parts:
        if isinstance(part, str):
            fragments.append(part)
        elif (
            isinstance(part, dict)
            and part.get("content_type") == "text"
            and isinstance(part.get("text"), str)
        ):
            fragments.append(part["text"])
        else:
            runs.append("".join(fragments))
            fragments.clear()
            if isinstance(part, dict) and "asset_pointer" in part:
                warnings.add(ImportDiagnostic.from_message(_copy.chatgpt_attachments_omitted))
            else:
                warnings.add(unsupported)
    runs.append("".join(fragments))
    return "\n".join(filter(None, runs))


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
        text = ""
        # Newer exports omit channel. When present, admit only documented
        # display channels: "all" is a recipient, not a visibility marker.
        channel = message.get("channel")
        if (
            renderable_role
            and not hidden
            and channel in (None, "final", "commentary")
            and message.get("recipient") in (None, "all")
        ):
            text = _render_text(message, warnings)
        elif node.get("message") is not None:
            warnings.add(ImportDiagnostic.from_message(_copy.chatgpt_non_chat_omitted))
        # Native mapping owns redaction and counts. Pass one message boundary
        # so credentials split across fragments are not missed or pre-scrubbed.
        if text.strip():
            clean, replaced = _safe_unicode(text)
            if replaced:
                warnings.add(_bad_unicode())
            kind: Literal["user", "assistant"] = "user" if role == "user" else "assistant"
            event = SourceEvent(node_id, kind, parent, _epoch(message.get("create_time")), [clean])
        else:
            # A silent node carries parent/leaf identity only, not its hidden text.
            event = SourceEvent(node_id, "unknown", parent, raw_flags={"silent": True})
        event.active_leaf = node_id == lineage[-1][0]
        yield event
        parent = node_id


def _snapshot_sha256(row: _ChatGPTSession, events: Iterator[SourceEvent]) -> str:
    # Hash what can reach the native session, not shard order, ignored fields,
    # mtimes, or another conversation that happened to share the file.
    digest = hashlib.sha256()

    def add(value: object) -> None:
        digest.update(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode())
        digest.update(b"\n")

    add((row.title, row.created_ts, row.updated_ts))
    for event in events:
        add((event.source_event_id, event.parent_source_event_id, event.kind, event.ts, event.text))
    return digest.hexdigest()


def _conversation(
    raw: dict[str, Any],
    source_id: str,
    path: Path,
    stamp: _ArchiveStamp,
    offset: int,
    length: int,
    digest: str,
    *,
    fingerprint: bool,
) -> _ChatGPTSession:
    title = raw.get("title")
    safe_title, replaced = _safe_unicode(title) if isinstance(title, str) else (None, False)
    warnings: set[str] = set()
    if replaced:
        warnings.add(_bad_unicode())
    created = _epoch(raw.get("create_time"))
    session = _ChatGPTSession(
        source="chatgpt",
        source_id=source_id,
        path=path,
        # Discovery titles go straight to desktop JSON, before native title
        # normalization. json.loads accepts escaped unpaired UTF-16 surrogates.
        title=safe_title,
        created_ts=created,
        updated_ts=_epoch(raw.get("update_time")) or created,
        archive_stamp=stamp,
        record_offset=offset,
        record_length=length,
        snapshot_digest=digest,
    )
    try:
        lineage = _active_lineage(raw)
    except UnsupportedBody as exc:
        session.availability = "unsupported"
        warnings.add(ImportDiagnostic(str(exc), _copy.chatgpt_malformed_path))
        session.warnings = sorted(warnings)
        return session

    omitted = len(raw["mapping"]) - len(lineage)
    if omitted:
        warnings.add(
            ImportDiagnostic(
                f"Alternate branches omitted ({omitted} off-path node(s)).",
                partial(_copy.chatgpt_alternate_branches, count=omitted),
            )
        )
    count = 0
    needs_topic = not usable_title(session.title, source_id)

    def count_events() -> Iterator[SourceEvent]:
        nonlocal count
        for event in _events(lineage, warnings):
            count += event.kind != "unknown"
            # Only events on the validated, visible lineage can supply a topic.
            if needs_topic and not session.topic and event.kind == "user":
                session.topic = topic_title(event.text[0], source_id)
            yield event

    if fingerprint:
        # The job can later verify the stamp and skip an unchanged import
        # without seeking its record. Keep only the digest, never the events.
        session.snapshot_sha256 = _snapshot_sha256(session, count_events())
    else:
        for _ in count_events():
            pass
    session.message_count = count
    if not count:
        session.availability = "unsupported"
        warnings.add(ImportDiagnostic.from_message(_copy.chatgpt_no_supported_text))
    session.warnings = sorted(warnings)
    return session


def _copy_session(row: SourceSession) -> SourceSession:
    return replace(row, warnings=list(row.warnings))


def _scan_bytes(scan: ArchiveScan) -> int:
    return sum(
        len(row.source_id)
        + len(str(row.title or "").encode("utf-8", errors="ignore"))
        + len(row.topic.encode("utf-8"))
        + sum(len(str(w)) for w in row.warnings)
        + 256
        for row in scan.sessions
    )


class ChatGPTAdapter:
    source = "chatgpt"
    label = SOURCE_LABELS["chatgpt"]

    def __init__(self, config: Path):
        self._config = config.absolute()
        self.root = self._config.joinpath(*_INBOX)
        self._browse_lock = threading.Lock()
        self._browse_cache: tuple[tuple[tuple[str, _ArchiveStamp], ...], ArchiveScan] | None = None

    def _scan_is_patched(self) -> bool:
        return "scan" in self.__dict__ or type(self).scan is not ChatGPTAdapter.scan

    def _inbox_stamps(self) -> tuple[tuple[str, _ArchiveStamp], ...] | None:
        try:
            with self._open_inbox() as inbox:
                stamps: list[tuple[str, _ArchiveStamp]] = []
                for name in sorted(os.listdir(inbox)):
                    if not _ARCHIVE.fullmatch(name):
                        continue
                    stamps.append((name, _archive_stamp(inbox, name)))
                return tuple(stamps)
        except FileNotFoundError:
            return ()
        except (OSError, UnsupportedBody):
            return None

    def _cached_scan(self) -> ArchiveScan:
        if self._scan_is_patched():
            return self.scan(snapshot_ids=set())
        stamps = self._inbox_stamps()
        if stamps is not None:
            with self._browse_lock:
                cached = self._browse_cache
                if cached is not None and cached[0] == stamps:
                    return ArchiveScan(
                        replace(cached[1].info),
                        [_copy_session(s) for s in cached[1].sessions],
                        list(cached[1].warnings),
                    )
        result = self.scan(snapshot_ids=set())
        if stamps is not None and _scan_bytes(result) <= store.MAX_LINE_BYTES:
            stored = ArchiveScan(
                replace(result.info),
                [_copy_session(s) for s in result.sessions],
                list(result.warnings),
            )
            with self._browse_lock:
                self._browse_cache = (stamps, stored)
        return result

    def browse_page(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        query: str | None = None,
        include_subagents: bool = False,
        status: store.BrowseStatus | None = None,
    ) -> SessionPage:
        if cursor is not None:
            decode_cursor(cursor)
        scan = self._cached_scan()
        complete = not any(not w.session_id for w in scan.warnings)
        if status is not None and not complete:
            status.complete = False
        sessions = (
            scan.sessions
            if include_subagents
            else [s for s in scan.sessions if s.kind != "subagent"]
        )
        return paginate_sessions(
            sessions,
            limit=limit,
            cursor=cursor,
            query=query,
            complete=complete,
            total_if_unfiltered=len(sessions),
        )

    def resolve_sessions(
        self,
        session_ids: Sequence[str],
        *,
        include_subagents: bool = False,
        status: store.BrowseStatus | None = None,
        full_validation: bool = True,
        warnings_out: list[ImportWarning] | None = None,
    ) -> list[SourceSession]:
        wanted = set(session_ids)
        if not wanted:
            return []
        if self._scan_is_patched():
            scan = self.scan(snapshot_ids=wanted if full_validation else set())
            if status is not None and any(not w.session_id for w in scan.warnings):
                status.complete = False
            if warnings_out is not None:
                warnings_out.extend(scan.warnings)
            return [
                s
                for s in scan.sessions
                if s.source_id in wanted and (include_subagents or s.kind != "subagent")
            ]

        if not full_validation:
            scan = self._cached_scan()
            if status is not None and any(not w.session_id for w in scan.warnings):
                status.complete = False
            if warnings_out is not None:
                warnings_out.extend(scan.warnings)
            return [
                s
                for s in scan.sessions
                if s.source_id in wanted and (include_subagents or s.kind != "subagent")
            ]

        # full_validation=True: if browse cache stamps still match, seek directly
        # to the K verified byte ranges instead of reparsing whole archive shards.
        stamps = self._inbox_stamps()
        cached_scan: ArchiveScan | None = None
        if stamps is not None:
            with self._browse_lock:
                if self._browse_cache is not None and self._browse_cache[0] == stamps:
                    cached_scan = self._browse_cache[1]
        if cached_scan is not None:
            matching: list[_ChatGPTSession] = [
                s
                for s in cached_scan.sessions
                if isinstance(s, _ChatGPTSession)
                and s.source_id in wanted
                and (include_subagents or s.kind != "subagent")
            ]
            by_shard: dict[str, list[_ChatGPTSession]] = {}
            for row in matching:
                by_shard.setdefault(row.path.name, []).append(row)
            resolved: list[SourceSession] = []
            try:
                with self._open_inbox() as inbox:
                    for shard_name, shard_rows in by_shard.items():
                        expected_stamp = shard_rows[0].archive_stamp
                        if expected_stamp is None:
                            raise UnsupportedBody("missing archive stamp")
                        with _open_archive(inbox, shard_name, expected_stamp) as (handle, stamp):
                            for row in shard_rows:
                                if (
                                    row.archive_stamp != stamp
                                    or not 0 < row.record_length <= store.MAX_LINE_BYTES
                                    or not 0 < row.record_offset <= stamp.size - row.record_length
                                ):
                                    raise UnsupportedBody("invalid cached range")
                                handle.seek(row.record_offset)
                                body = handle.read(row.record_length)
                                if len(body) != row.record_length:
                                    raise UnsupportedBody("truncated range")
                                digest = hashlib.sha256(body).hexdigest()
                                if digest != row.snapshot_digest:
                                    raise UnsupportedBody("digest changed")
                                raw = json_object(_decode_record(body))
                                if _source_id(raw) != row.source_id:
                                    raise UnsupportedBody("source_id changed")
                                fresh = _conversation(
                                    raw,
                                    row.source_id,
                                    row.path,
                                    stamp,
                                    row.record_offset,
                                    row.record_length,
                                    digest,
                                    fingerprint=True,
                                )
                                for warning in row.warnings:
                                    if warning not in fresh.warnings:
                                        fresh.warnings.append(warning)
                                resolved.append(fresh)
                if status is not None and any(not w.session_id for w in cached_scan.warnings):
                    status.complete = False
                if warnings_out is not None:
                    warnings_out.extend(cached_scan.warnings)
                resolved.sort(key=lambda row: (-row.updated_ts, row.source_id))
                return resolved
            except (OSError, UnsupportedBody):
                pass

        scan = self.scan(snapshot_ids=wanted)
        if status is not None and any(not w.session_id for w in scan.warnings):
            status.complete = False
        if warnings_out is not None:
            warnings_out.extend(scan.warnings)
        return [
            s
            for s in scan.sessions
            if s.source_id in wanted and (include_subagents or s.kind != "subagent")
        ]

    @contextmanager
    def _open_inbox(self) -> Iterator[int]:
        # No inbox component can redirect the read outside the chosen config.
        # Resolve each component by fd so a check-then-open race cannot follow a link.
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        directory = getattr(os, "O_DIRECTORY", 0)
        if not (
            nofollow
            and directory
            and os.open in os.supports_dir_fd
            and os.listdir in os.supports_fd
        ):
            # A missing staged inbox is normal on platforms without dir_fd opens
            # (e.g. Windows): raise FileNotFoundError so probe()/scan() report
            # absence rather than unreadable, while still failing closed if an
            # inbox directory or link actually exists there.
            try:
                os.lstat(self.root)
            except FileNotFoundError:
                raise FileNotFoundError(self.root) from None
            raise OSError("confined ChatGPT inbox reads are unavailable on this platform")
        flags = os.O_RDONLY | directory | nofollow
        with ExitStack() as stack:
            fd = os.open(self._config, flags)
            stack.callback(os.close, fd)
            for part in _INBOX:
                fd = os.open(part, flags, dir_fd=fd)
                stack.callback(os.close, fd)
            yield fd

    def probe(self) -> SourceInfo:
        # Probe names only. Access errors are unknown, not presence or absence.
        # Never expose an absolute config path in Settings.
        try:
            with self._open_inbox() as inbox:
                found = any(_ARCHIVE.fullmatch(name) for name in os.listdir(inbox))
        except FileNotFoundError:
            found = False
        return SourceInfo("chatgpt", "ChatGPT", Path(*_INBOX), found)

    def detect(self) -> SourceInfo:
        return self.scan(snapshot_ids=set()).info

    def list_sessions(self, *, include_subagents: bool = False) -> list[SourceSession]:
        return self.scan(snapshot_ids=set()).sessions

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
                    path = self.root / name
                    # Publish a shard's rows and duplicate decisions only after
                    # validating all JSON values, EOF and file identity.
                    # A malformed tail cannot make a partial shard authoritative.
                    rows: list[_ChatGPTSession] = []
                    invalid = 0
                    oversized = 0
                    try:
                        for stamp, offset, length, digest, record in _read_archive(inbox, name):
                            if digest is None:
                                oversized += 1
                                continue
                            raw = json_object(record)
                            source_id = _source_id(raw)
                            if source_id is None or not isinstance(raw.get("mapping"), dict):
                                invalid += 1
                            else:
                                rows.append(
                                    _conversation(
                                        raw,
                                        source_id,
                                        path,
                                        stamp,
                                        offset,
                                        length,
                                        digest,
                                        fingerprint=(
                                            snapshot_ids is None or source_id in snapshot_ids
                                        ),
                                    )
                                )
                            # Drop the graph before decoding the next record.
                            del record, raw
                    except (OSError, UnsupportedBody) as exc:
                        warnings.append(
                            ImportWarning(
                                self.source, "", "archive_unreadable", _archive_warning(name, exc)
                            )
                        )
                        continue
                    for row in rows:
                        source_id = row.source_id
                        prior = by_id.get(source_id)
                        if prior is not None:
                            duplicates.add(source_id)
                            if prior.updated_ts >= row.updated_ts:
                                continue
                        by_id[source_id] = row
                    if oversized:
                        limit = store.MAX_LINE_BYTES
                        warnings.append(
                            ImportWarning(
                                self.source,
                                "",
                                "archive_record_oversized",
                                ImportDiagnostic(
                                    f"{name}: {oversized} conversation record(s) exceeded the "
                                    f"{limit} byte import cap.",
                                    partial(_copy.chatgpt_record_oversized, file=name, limit=limit),
                                ),
                            )
                        )
                    if invalid:
                        warnings.append(
                            ImportWarning(
                                self.source,
                                "",
                                "invalid_conversation",
                                ImportDiagnostic(
                                    f"{name}: {invalid} record(s) lacked a conversation ID "
                                    "or mapping.",
                                    partial(
                                        _copy.chatgpt_invalid_records, file=name, count=invalid
                                    ),
                                ),
                            )
                        )
                    del rows
        except FileNotFoundError:
            pass  # No staged export is normal; named file failures are handled above.
        except OSError as exc:
            found = True
            warnings.append(
                ImportWarning(
                    self.source, "", "archive_unreadable", _archive_warning("ChatGPT", exc)
                )
            )

        for source_id in duplicates:
            by_id[source_id].warnings.append(
                ImportDiagnostic(
                    "Duplicate conversation ID; only the newest export entry was selected.",
                    _copy.chatgpt_duplicate_id,
                )
            )
        sessions = sorted(by_id.values(), key=lambda row: (-row.updated_ts, row.source_id))
        info = SourceInfo(
            source="chatgpt",
            label=self.label,
            root=Path(*_INBOX),  # Config-relative in browse output; not a disk locator.
            detected=found,
            session_count=len(sessions),
            availability=(
                "full"
                if any(row.availability == "full" for row in sessions) or not (sessions or warnings)
                else "unsupported"
            ),
            # Filenames belong in Preview/Result Details, not source browsing.
        )
        return ArchiveScan(info, sessions, warnings)

    def _locator(self, session: SourceSession) -> tuple[_ChatGPTSession, _ArchiveStamp]:
        if (
            not isinstance(session, _ChatGPTSession)
            or session.archive_stamp is None
            or session.availability != "full"
            or session.path.parent != self.root
            or not 0 < session.record_length <= store.MAX_LINE_BYTES
            or not 0 < session.record_offset <= session.archive_stamp.size - session.record_length
        ):
            raise UnsupportedBody(
                ImportDiagnostic(
                    "No readable ChatGPT snapshot was selected.",
                    partial(_copy.chatgpt_archive_changed, file=session.path.name),
                )
            )
        return session, session.archive_stamp

    def snapshot_fingerprint(self, session: SourceSession) -> dict[str, Any]:
        row, stamp = self._locator(session)
        try:
            with self._open_inbox() as inbox:
                if _archive_stamp(inbox, row.path.name) == stamp:
                    sha = row.snapshot_sha256 or _snapshot_sha256(row, self.read_session(row))
                    return {"kind": "chatgpt-conversation-v1", "sha256": sha}
        except (OSError, UnsupportedBody):
            pass
        raise self._changed_snapshot(row)

    def read_session(self, session: SourceSession) -> Iterator[SourceEvent]:
        row, stamp = self._locator(session)
        try:
            with (
                self._open_inbox() as inbox,
                _open_archive(inbox, row.path.name, stamp) as (handle, _),
            ):
                handle.seek(row.record_offset)
                body = handle.read(row.record_length)
            if (
                len(body) == row.record_length
                and hashlib.sha256(body).hexdigest() == row.snapshot_digest
            ):
                raw = json_object(_decode_record(body))
                if _source_id(raw) == row.source_id:
                    lineage = _active_lineage(raw)
                    del body, raw
                    yield from _events(lineage, set())
                    return
        except (OSError, UnsupportedBody):
            pass
        raise self._changed_snapshot(row)

    @staticmethod
    def _changed_snapshot(row: _ChatGPTSession) -> UnsupportedBody:
        return UnsupportedBody(
            ImportDiagnostic(
                "Selected conversation JSON changed or is unavailable; retry the import.",
                partial(_copy.chatgpt_archive_changed, file=row.path.name),
            )
        )

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]:
        return []
