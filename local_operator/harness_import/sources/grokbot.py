"""Grok Bot desktop v1 transcript replicas, not an export of cloud history.

See the pinned synthetic replicas and independent examples in the import guide.
One key is a sliding window on one Bot in one account. Only its exact sibling
roster may supply a name; never consult an account selector, journal or drafts.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import os
import re
import stat
import sys
import threading
from collections.abc import Callable, Iterator, Sequence, Set
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal, TypeGuard

from local_operator.ansi import strip_control_sequences
from local_operator.harness_import import store
from local_operator.harness_import.sources.base import (
    ArchiveScan,
    UnsupportedBody,
    cursor_tie_breaker,
    decode_cursor,
    encode_cursor,
    json_object,
    matches_query,
    paginate_sessions,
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
from local_operator.redaction_shapes import REDACTION_MARKER

_LABEL = SOURCE_LABELS["grokbot"]
_INBOX = ("imports", "inbox", "grokbot")
_NATIVE = (_LABEL, "sand-client-persistence")
_BOT_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_KEY = re.compile(
    rb"sand\.client\.slice\.account\.(?:grok|google-oauth2)%7Cuser_[A-Za-z0-9_-]+"
    rb"\.transcript\.replicas\." + _BOT_ID.pattern.encode("ascii")
)
_TOKEN = re.compile(r"[a-zA-Z0-9_-]+(?:[.:][a-zA-Z0-9_-]+)*")
_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
_REFERENCE = re.compile(r"(?i)://|\b(?:data|file|mailto|javascript):|(?:^|\s)(?:[~.]?/|\w:\\)")
# The directory names alone are public setup instructions. Protect real account
# slots, lookup keys, reversible blob names and paths into the private store.
_SLICE_PREFIX = base64.b32encode(b"sand.client.slice.account").decode()
_STORE = r"(?:sand-client-persistence|imports[/\\]inbox[/\\]grokbot)"
# Keep punctuation around a pasted path, including Markdown and sentence
# endings, but match the spaces in the desktop installation as part of it.
_PATH_PREFIX = (
    r"(?<![^\s`\"'(<\[=])(?:file://|[a-z]:|~)?[/\\][^\s`\"'<>=(\[]*?"
    r"(?:Application Support[/\\])?(?:Grok Bot[/\\])?"
)
_PATH_TAIL = r"[^\s`\"'<>]*[^\s`\"'<>,.;:!?)}\]]"
_PRIVATE = re.compile(
    r"(?:sand\.client\.slice\.account\.)?(?:grok|google-oauth2)(?:%7c|\|)user_[a-z0-9_-]+"
    r"(?:\.transcript\.replicas\.[0-9a-f-]+)?"
    rf"|\b{_SLICE_PREFIX}[a-z2-7]+\.blob"
    rf"|{_PATH_PREFIX}{_STORE}\b(?:[/\\](?:{_PATH_TAIL})?)?"
    rf"|{_STORE}[/\\]{_PATH_TAIL}",
    re.I | re.ASCII,
)
_MAX_INT = 2**53 - 1  # Exact integer range of the Electron writer.


def snapshot_label(sid: str) -> str:
    # Only the digest is public. Never include the account or filename in diagnostics.
    return f"{_LABEL} · {sid[:8]}"


def _transcript_key(name: str) -> bytes | None:
    # Decode the directory entry, never the file. Even a different spelling of
    # the same key (unused bits in the final quintet) is not a second authority.
    match = re.fullmatch(r"([a-z2-7]+)\.blob", name)
    if not match:
        return None
    stem = match[1].upper().encode("ascii")
    try:
        key = base64.b32decode(stem + b"=" * (-len(stem) % 8))
    except ValueError:
        return None
    if base64.b32encode(key).rstrip(b"=") != stem or not _KEY.fullmatch(key):
        return None
    return key


def _identity(name: str) -> str | None:
    key = _transcript_key(name)
    if key is None:
        return None
    # The complete key includes both the account slot and Bot UUID. Neither the
    # slot nor its reversible filename belongs in paths, titles or manifests.
    return hashlib.sha256(key).hexdigest()


@dataclass(slots=True)
class _Replica(SourceSession):
    filename: str = field(default="", repr=False)
    directory_id: tuple[int, int] | None = field(default=None, repr=False)


def _stamp(meta: os.stat_result) -> tuple[int, ...]:
    if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
        raise OSError
    if meta.st_size > store.MAX_LINE_BYTES:
        raise OverflowError
    return meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns


def _read(directory: int, name: str, sid: str) -> bytes:
    if not sid or _identity(name) != sid:
        raise OSError
    return _read_blob(directory, name)


def _read_blob(directory: int, name: str) -> bytes:
    # Check the named file, opened inode and final directory entry. A live
    # client can replace a window by rename as well as rewriting it in place.
    before = _stamp(os.stat(name, dir_fd=directory, follow_symlinks=False))
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        if _stamp(os.fstat(fd)) != before:
            raise OSError
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(before[2] + 1)
        if len(raw) != before[2] or _stamp(os.fstat(fd)) != before:
            raise OSError
        if _stamp(os.stat(name, dir_fd=directory, follow_symlinks=False)) != before:
            raise OSError
        return raw
    finally:
        os.close(fd)


def _object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(items) != len(result):
        raise ValueError  # Ambiguous role/content, even in a nested message.
    return result


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError
    return number


def _number(value: object) -> TypeGuard[int]:
    return type(value) is int and 0 <= value <= _MAX_INT


def _token(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and bool(_TOKEN.fullmatch(value))
        and not (_REFERENCE.search(value) or _PRIVATE.search(value))
    )


def _chat_text(value: Any) -> str:
    # Malformed Unicode is not a well-formed text turn. For valid text strip
    # terminal controls *before* matching locators split by e.g. ANSI colour.
    if not isinstance(value, str) or re.search(r"[\ud800-\udfff]", value):
        return ""
    text = strip_control_sequences(value) if _CONTROLS.search(value) else value
    clean, hits = _PRIVATE.subn(REDACTION_MARKER, text)
    if hits and not clean.replace(REDACTION_MARKER, "").strip(" \t\r\n`\"'()[]<>{}.,;:!?"):
        return ""
    return clean if clean.strip() else ""


def _history(value: Any) -> bool:
    # Historical fields and interactive cards are not authorized chat bodies.
    # Keep the stricter all-or-nothing projection for those untrusted shapes.
    return (
        isinstance(value, str)
        and bool(value.strip())
        and not (_CONTROLS.search(value) or _PRIVATE.search(value) or _REFERENCE.search(value))
    )


def _fields(row: dict[str, Any], **tests: Callable[[Any], bool]) -> dict[str, Any]:
    return {key: row[key] for key, valid in tests.items() if key in row and valid(row[key])}


def _participant(row: dict[str, Any], out: dict[str, Any]) -> bool:
    # Even an invalid/empty participant object is NOT evidence of human authorship.
    for key in ("fromAgent", "toAgent", "participant", "sender", "author"):
        actor = row.get(key)
        if isinstance(actor, dict):
            out[key] = _fields(actor, id=_token, name=_history, kind=_token, role=_token)
        elif _token(actor):
            out[key] = actor
    out.update(
        _fields(
            row,
            groupId=_token,
            participantId=_token,
            fromAgentId=_token,
            toAgentId=_token,
            isGroup=lambda v: type(v) is bool,
        )
    )
    return row.get("isGroup", False) is not False or any(
        value is not None and re.search(r"agent|participant|sender|author|group", key, re.I)
        for key, value in row.items()
        if key != "isGroup"
    )


def _attachment(row: dict[str, Any]) -> dict[str, Any]:
    return _fields(
        row,
        file_name=lambda v: _history(v) and not re.search(r"[/\\:]", v),
        width=_number,
        height=_number,
        byteSize=_number,
    )


def _interactive(row: dict[str, Any], message: dict[str, Any], out: dict[str, Any]) -> None:
    # Positive projection only. A secret request, form response, tool payload
    # or signed URL may contain secrets which have no recognizable text shape.
    kind = message.get("type")
    dest = out["message"]
    if kind == "attachment":
        dest.update(_attachment(message))
    elif kind in ("email-draft", "slack-draft"):
        dest["draft"] = _fields(
            json_object(message.get("draft")), subject=_history, target=_history, body=_history
        )
    elif kind == "widget":
        dest["widget"] = _fields(json_object(message.get("widget")), prompt=_history)
    elif kind == "user-form":
        dest["formRequest"] = _fields(json_object(message.get("formRequest")), title=_history)
    elif kind == "secret-request" and type(row.get("secretProvided")) is bool:
        out["secretProvided"] = row["secretProvided"]


def _references(row: dict[str, Any]) -> dict[str, Any]:
    out = _fields(
        row,
        requestId=_token,
        replyTo=_token,
        replyToId=_token,
        replyToMessageId=_token,
        replyToEntryId=_token,
        replyToRequestId=_token,
        inReplyTo=_token,
        parentId=_token,
        wake=_token,
        isStreaming=lambda v: type(v) is bool,
        isDraft=lambda v: type(v) is bool,
        isPending=lambda v: type(v) is bool,
    )
    for key in ("replyTo", "reply", "wake"):
        if isinstance(row.get(key), dict):
            out[key] = _fields(
                row[key],
                id=_token,
                messageId=_token,
                entryId=_token,
                requestId=_token,
                kind=_token,
                type=_token,
            )
    return out


def _unsettled(row: dict[str, Any]) -> bool:
    return any(
        row.get(key, False) is not False
        for key in ("isStreaming", "streaming", "isDraft", "isPending")
    ) or row.get("status") not in (None, "complete", "completed", "sent", "done")


@dataclass(slots=True)
class _Entry:
    fields: dict[str, Any]
    role: Literal["user", "assistant"] | None = None
    text: str = ""
    omitted: bool = False
    incomplete: bool = False


def _project(row: dict[str, Any], group: bool) -> _Entry:
    kind = row["kind"]
    out = _fields(row, kind=_token, id=_token, seq=_number, timestampMs=_number)
    out.update(_references(row))
    handoff = _participant(row, out)
    entry = _Entry(out)
    if kind in ("message", "send-message"):
        entry.incomplete = _unsettled(row)
        message = row if kind == "message" else json_object(row.get("message"))
        role = row.get("role")
        if kind == "message":
            if role not in ("user", "assistant"):
                raise ValueError
            out["role"] = role
            dest = out
            if role == "user" and row.get("wake") is not None:
                handoff = True
        else:
            if not _token(message.get("type")):
                raise ValueError
            dest = out["message"] = _fields(message, type=_token, role=_token)
            out.update(_fields(row, role=_token))
            dest.update(_references(message))
            handoff |= _participant(message, dest)
            if message.get("type") != "text":
                _interactive(row, message, out)
                entry.omitted = out != row
                return entry
            # A send-message is a Bot send, including background wake-ups.
            # Never turn a contradictory or nested role into a human turn.
            handoff |= role not in (None, "assistant") or message.get("role") not in (
                None,
                "assistant",
            )
            role = "assistant"
        # Only the known text envelopes authorize content. An alternative
        # discriminator or an embedded secret response is not a chat body.
        if (
            message.get("type", "text") != "text"
            or "message" in message
            or any(
                key in body
                for body in (row, message)
                for key in (
                    "secretRequest",
                    "secretProvided",
                    "respondedValue",
                    "formRequest",
                    "draft",
                )
            )
        ):
            entry.omitted = True
            return entry
        content = message.get("content")
        entry.incomplete |= _unsettled(message)
        if not (handoff or group or entry.incomplete):
            # Sanitization affects fidelity, not delivery state. Comparing the
            # projected text also counts a scrubbed turn once, not once per hit.
            entry.text = _chat_text(content)
            if not entry.text:
                entry.omitted = True
                return entry
            entry.role = role
            dest["content"] = entry.text
            entry.omitted = out != row
            del dest["content"]  # Do not duplicate native content in provenance.
            return entry
        if _history(content):
            dest["content"] = content
    elif kind == "user-attachment":
        out.update(_attachment(row))
    elif kind == "event":
        out["event"] = _fields(
            json_object(row.get("event")), kind=_token, type=_token, status=_token, tool=_token
        )
    elif kind == "notice":
        out.update(_fields(row, text=_history))
    entry.omitted = out != row
    return entry


def _document(raw: bytes) -> dict[str, Any]:
    return json_object(
        json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_object,
            parse_constant=_finite,
            parse_float=_finite,
        )
    )


def _blob_name(key: bytes) -> str:
    return base64.b32encode(key).rstrip(b"=").decode("ascii").lower() + ".blob"


class _RosterTitles:
    """One optional read per encountered account, outside the transcript cache."""

    def __init__(self, directory: int):
        self.directory = directory
        self.entries = frozenset(os.listdir(directory))
        self._titles: dict[bytes, dict[str, str]] = {}

    def enrich(self, row: _Replica) -> None:
        if row.availability == "unsupported" or not (key := _transcript_key(row.filename)):
            return
        account, bot = key.split(b".transcript.replicas.")
        if account not in self._titles:
            self._titles[account] = self._load(account)
        if title := self._titles[account].get(bot.decode("ascii")):
            row.sidebar_title = title

    def _load(self, account: bytes) -> dict[str, str]:
        name = _blob_name(account + b".roster.last-roster")
        # Even on a case-insensitive volume require the exact canonical spelling.
        if name not in self.entries:
            return {}
        try:
            document = _document(_read_blob(self.directory, name))
        except (OSError, ValueError, OverflowError, RecursionError):
            return {}
        version = document.get("schemaVersion")
        rows = json_object(document.get("value")).get("rows")
        if type(version) is not int or version != 1 or not isinstance(rows, list):
            return {}
        titles: dict[str, str] = {}
        for item in rows:
            record = json_object(item)
            bot = record.get("id")
            if not isinstance(bot, str) or not _BOT_ID.fullmatch(bot):
                continue
            key = account + b".transcript.replicas." + bot.encode("ascii")
            if _blob_name(key) not in self.entries:
                continue
            if bot in titles:  # No file-order tie breaking for ambiguous IDs.
                titles[bot] = ""
                continue
            titles[bot] = ""
            for field_name in ("name", "title"):
                text = _chat_text(record.get(field_name))
                if not text or _BOT_ID.search(text.lower()):
                    continue
                if title := usable_title(text, hashlib.sha256(key).hexdigest()):
                    titles[bot] = title
                    break
        return titles


def _timestamp(value: Any) -> TypeGuard[int]:
    return _number(value) and 0 < value < 253402300800000  # UTC through year 9999


def _snapshot(document: dict[str, Any]) -> tuple[list[_Entry], bool, dict[str, Any]]:
    version = document.get("schemaVersion")
    value = json_object(document.get("value"))
    rows = value.get("entries")
    if type(version) is not int or version != 1 or not isinstance(rows, list) or not rows:
        raise ValueError
    for key in ("persistedAt", "precedingTimestampMs", "acceptedSequenceHint"):
        if value.get(key) is not None and not _number(value[key]):
            raise ValueError
    entries: list[_Entry] = []
    ids: set[str] = set()
    sequences: set[int] = set()
    incomplete = bool(value.get("precedingTimestampMs"))
    hints = _fields(
        value,
        epochHint=_token,
        acceptedSequenceHint=_number,
        precedingTimestampMs=_number,
        persistedAt=_number,
    )
    hints["schemaVersion"] = version
    group = _participant(value, hints)
    for index, row in enumerate(rows, 1):
        record = json_object(row)
        rid, ts, seq = record.get("id"), record.get("timestampMs"), record.get("seq")
        if not _token(rid) or rid in ids or not _token(record.get("kind")):
            raise ValueError
        # Milliseconds even in small examples; never infer seconds or import time.
        if not _timestamp(ts):
            raise ValueError
        ids.add(rid)
        if seq is not None:
            if not _number(seq) or not seq or seq in sequences:
                raise ValueError
            sequences.add(seq)
            incomplete |= seq != index
        entry = _project(record, group)
        entries.append(entry)
        incomplete |= entry.incomplete
    # Some v1 writers supply neither seq nor a hint. Missing history is always
    # possible; reserve the stronger warning for evidence of gaps or interruption.
    hint = value.get("acceptedSequenceHint")
    incomplete |= bool(sequences) and len(sequences) != len(entries)
    incomplete |= hint is not None and hint != (max(sequences) if sequences else len(entries))
    return entries, incomplete, hints


def _unreadable_diagnostic(file: str) -> ImportDiagnostic:
    return ImportDiagnostic.from_message(partial(_copy.chatgpt_archive_unreadable, file=file))


def _cache_bytes(name: str, row: _Replica, warnings: Sequence[ImportWarning]) -> int:
    return (
        len(name)
        + len(row.source_id)
        + len(str(row.title or "").encode("utf-8", errors="ignore"))
        + sum(len(str(w)) for w in row.warnings)
        + sum(len(str(w.message)) for w in warnings)
        + 256
    )


class GrokBotAdapter:
    source = "grokbot"
    label = _LABEL

    def __init__(self, config: Path):
        self.config = config
        self._browse_lock = threading.Lock()
        self._file_cache: dict[
            tuple[tuple[int, int], str],
            tuple[tuple[int, ...], _Replica, list[ImportWarning]],
        ] = {}
        self._file_cache_bytes = 0

    def _scan_is_patched(self) -> bool:
        return "scan" in self.__dict__ or type(self).scan is not GrokBotAdapter.scan

    def _cache_put(
        self,
        key: tuple[tuple[int, int], str],
        stamp: tuple[int, ...],
        row: _Replica,
        warnings: list[ImportWarning],
    ) -> None:
        size = _cache_bytes(key[1], row, warnings)
        if size > store.MAX_LINE_BYTES:
            return
        stored_row = replace(row, warnings=list(row.warnings))
        stored_warnings = list(warnings)
        with self._browse_lock:
            old = self._file_cache.pop(key, None)
            if old is not None:
                self._file_cache_bytes = max(
                    0, self._file_cache_bytes - _cache_bytes(key[1], old[1], old[2])
                )
            while self._file_cache and self._file_cache_bytes + size > store.MAX_LINE_BYTES:
                evicted = next(iter(self._file_cache))
                evicted_val = self._file_cache.pop(evicted)
                self._file_cache_bytes = max(
                    0,
                    self._file_cache_bytes
                    - _cache_bytes(evicted[1], evicted_val[1], evicted_val[2]),
                )
            self._file_cache[key] = (stamp, stored_row, stored_warnings)
            self._file_cache_bytes += size

    def _inspect_one(
        self,
        directory: int,
        dir_id: tuple[int, int],
        name: str,
        sid: str,
        *,
        full_validation: bool,
    ) -> tuple[_Replica, list[ImportWarning]]:
        key = (dir_id, name)
        before_stamp: tuple[int, ...] | None = None
        if not full_validation:
            try:
                before_stamp = _stamp(os.stat(name, dir_fd=directory, follow_symlinks=False))
            except (OSError, OverflowError):
                before_stamp = None
            if before_stamp is not None:
                with self._browse_lock:
                    cached = self._file_cache.get(key)
                    if cached is not None and cached[0] == before_stamp:
                        return replace(cached[1], warnings=list(cached[1].warnings)), list(
                            cached[2]
                        )
        row = _Replica(
            "grokbot",
            sid,
            Path(sid),
            filename=name,
            snapshot_digest="",
            directory_id=dir_id,
        )
        row_warnings: list[ImportWarning] = []
        self._inspect(directory, row, row_warnings)
        if not full_validation and before_stamp is not None and row.snapshot_digest:
            try:
                after_stamp = _stamp(os.stat(name, dir_fd=directory, follow_symlinks=False))
                if after_stamp == before_stamp:
                    self._cache_put(key, after_stamp, row, row_warnings)
            except (OSError, OverflowError):
                pass
        return row, row_warnings

    def browse_page(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        query: str | None = None,
        include_subagents: bool = False,
        status: store.BrowseStatus | None = None,
    ) -> SessionPage:
        del include_subagents
        cursor_key: tuple[int, str] | None = None
        if cursor is not None:
            ck, cid = decode_cursor(cursor)
            cursor_key = (-ck, cid)
        needle = (query or "").strip().lower()
        status = status or store.BrowseStatus()

        if self._scan_is_patched():
            scan = self.scan(snapshot_ids=set())
            complete = not any(not w.session_id for w in scan.warnings)
            if not complete:
                status.complete = False
            return paginate_sessions(
                scan.sessions,
                limit=limit,
                cursor=cursor,
                query=query,
                complete=complete,
                total_if_unfiltered=len(scan.sessions),
            )

        matched: list[tuple[int, str, SourceSession]] = []
        total_unfiltered = 0
        try:
            with self._directory() as (directory, _detail):
                parent = os.fstat(directory)
                dir_id = (parent.st_dev, parent.st_ino)
                candidates: list[tuple[int, str, str, str]] = []
                rosters = _RosterTitles(directory)
                for name in sorted(rosters.entries):
                    sid = _identity(name)
                    if sid is None:
                        continue
                    try:
                        meta = os.stat(name, dir_fd=directory, follow_symlinks=False)
                        rank_key = meta.st_mtime_ns
                    except OSError:
                        rank_key = 0
                    candidates.append((rank_key, cursor_tie_breaker(sid), sid, name))
                candidates.sort(key=lambda item: (-item[0], item[1]))
                total_unfiltered = len(candidates)

                need = limit + 1 if limit is not None else None
                for rank_key, cid, sid, name in candidates:
                    if cursor_key is not None and (-rank_key, cid) <= cursor_key:
                        continue
                    row, _ = self._inspect_one(directory, dir_id, name, sid, full_validation=False)
                    rosters.enrich(row)
                    if needle and not matches_query(row, needle):
                        continue
                    matched.append((rank_key, cid, row))
                    if need is not None and len(matched) >= need:
                        break
        except FileNotFoundError:
            return SessionPage(
                [],
                complete=status.complete,
                total_count=0 if (not needle and cursor is None) else None,
            )
        except OSError:
            status.complete = False
            return SessionPage([], complete=False)

        has_more = False
        next_cursor: str | None = None
        if limit is not None and len(matched) > limit:
            has_more = True
            page_items = matched[:limit]
            next_cursor = encode_cursor(page_items[-1][0], page_items[-1][1])
        else:
            page_items = matched

        return SessionPage(
            sessions=[row for _, _, row in page_items],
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
        warnings_out: list[ImportWarning] | None = None,
    ) -> list[SourceSession]:
        del include_subagents
        wanted = set(session_ids)
        if not wanted:
            return []
        if self._scan_is_patched():
            scan = self.scan(snapshot_ids=wanted if full_validation else set())
            if status is not None and any(not w.session_id for w in scan.warnings):
                status.complete = False
            if warnings_out is not None:
                warnings_out.extend(scan.warnings)
            return [s for s in scan.sessions if s.source_id in wanted]

        rows: list[SourceSession] = []
        try:
            with self._directory() as (directory, _detail):
                parent = os.fstat(directory)
                dir_id = (parent.st_dev, parent.st_ino)
                rosters = _RosterTitles(directory)
                for name in sorted(rosters.entries):
                    sid = _identity(name)
                    if sid is None or sid not in wanted:
                        continue
                    row, row_warnings = self._inspect_one(
                        directory, dir_id, name, sid, full_validation=full_validation
                    )
                    rosters.enrich(row)
                    rows.append(row)
                    if warnings_out is not None:
                        warnings_out.extend(row_warnings)
        except FileNotFoundError:
            return []
        except OSError:
            if status is not None:
                status.complete = False
            if warnings_out is not None:
                warnings_out.append(
                    ImportWarning(
                        self.source, "", "grokbot_unreadable", _unreadable_diagnostic(_LABEL)
                    )
                )
            return []
        rows.sort(key=lambda row: (-row.updated_ts, row.source_id))
        return rows

    @contextlib.contextmanager
    def _directory(self) -> Iterator[tuple[int, str]]:
        if not (
            getattr(os, "O_NOFOLLOW", 0)
            and getattr(os, "O_DIRECTORY", 0)
            and os.open in os.supports_dir_fd
            and os.listdir in os.supports_fd
        ):
            raise OSError
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with contextlib.ExitStack() as stack:

            def pin(root: Path, parts: tuple[str, ...]) -> int:
                parent = os.open(root, flags)
                stack.callback(os.close, parent)
                for part in parts:
                    parent = os.open(part, flags, dir_fd=parent)
                    stack.callback(os.close, parent)
                return parent

            # An existing inbox (even empty) is an explicit scope override.
            # Do not silently fall through on permission failures or links.
            try:
                directory = pin(self.config, _INBOX)
                detail = str(Path(*_INBOX))
            except FileNotFoundError:
                if sys.platform == "darwin":
                    parts = ("Library", "Application Support")
                elif sys.platform == "linux":
                    parts = (".config",)
                else:
                    raise
                directory = pin(Path.home(), (*parts, *_NATIVE))
                detail = str(Path("~", *parts, *_NATIVE))
            yield directory, detail

    def probe(self) -> SourceInfo:
        # Settings polls this. Neither parse bodies nor open non-transcript slices.
        try:
            with self._directory() as (directory, detail):
                count = sum(_identity(name) is not None for name in os.listdir(directory))
        except FileNotFoundError:
            return SourceInfo("grokbot", _LABEL, None, False)
        # Let discovery distinguish an inconclusive probe (e.g. permission
        # denied) from a confirmed absence. Never fall back to another store.
        return SourceInfo("grokbot", _LABEL, None, bool(count), count, detail=detail)

    def detect(self) -> SourceInfo:
        return self.scan(snapshot_ids=set()).info

    def scan(self, *, snapshot_ids: Set[str] | None) -> ArchiveScan:
        del snapshot_ids  # Keep digests only; reread the selected replicas on demand.
        sessions: list[SourceSession] = []
        warnings: list[ImportWarning] = []
        detail = ""
        try:
            with self._directory() as (directory, detail):
                parent = os.fstat(directory)
                rosters = _RosterTitles(directory)
                for name in sorted(rosters.entries):
                    sid = _identity(name)
                    if sid is None:
                        continue
                    # SourceSession.path is public, including in on-disk manifests.
                    row = _Replica(
                        "grokbot",
                        sid,
                        Path(sid),
                        filename=name,
                        snapshot_digest="",
                        directory_id=(parent.st_dev, parent.st_ino),
                    )
                    self._inspect(directory, row, warnings)
                    rosters.enrich(row)
                    sessions.append(row)
        except FileNotFoundError:
            pass
        except OSError:
            warnings.append(
                ImportWarning(self.source, "", "grokbot_unreadable", _unreadable_diagnostic(_LABEL))
            )
        sessions.sort(key=lambda row: (-row.updated_ts, row.source_id))
        info = SourceInfo(
            "grokbot",
            _LABEL,
            None,
            bool(sessions or warnings),
            len(sessions),
            availability="unsupported",
            detail=detail,
        )
        if any(s.availability == "full" for s in sessions):
            info.availability = "full"
        elif any(s.availability == "metadata_only" for s in sessions):
            info.availability = "metadata_only"
        return ArchiveScan(info, sessions, warnings)

    def _inspect(self, directory: int, row: _Replica, warnings: list[ImportWarning]) -> None:
        sid = row.source_id

        def report(code: str, message: ImportDiagnostic) -> None:
            row.warnings.append(message)
            warnings.append(ImportWarning(self.source, sid, code, message))

        diagnostic = ImportDiagnostic.from_message
        row.availability = "unsupported"
        try:
            raw = _read(directory, row.filename, sid)
            row.snapshot_digest = hashlib.sha256(raw).hexdigest()
            document = _document(raw)
            # Even a non-importable window may have a useful last-seen date.
            # Never trust content or authorship from an unknown schema.
            rows = json_object(document.get("value")).get("entries")
            if isinstance(rows, list):
                times = (json_object(record).get("timestampMs") for record in rows)
                row.updated_ts = max((ts for ts in times if _timestamp(ts)), default=0) / 1000
            version = document.get("schemaVersion")
            if type(version) is int and version != 1:
                report("grokbot_version", diagnostic(_copy.grokbot_version))
                return
            entries, incomplete, _ = _snapshot(document)
        except OSError:
            report(
                "grokbot_unreadable",
                _unreadable_diagnostic(snapshot_label(sid)),
            )
            return
        except OverflowError:
            report(
                "grokbot_oversized",
                diagnostic(
                    partial(
                        _copy.chatgpt_archive_oversized,
                        file=snapshot_label(sid),
                        limit=store.MAX_LINE_BYTES,
                    )
                ),
            )
            return
        except (ValueError, RecursionError):
            report("grokbot_invalid", diagnostic(_copy.grokbot_invalid))
            return
        row.created_ts = entries[0].fields["timestampMs"] / 1000
        row.updated_ts = entries[-1].fields["timestampMs"] / 1000
        replay = sum(entry.role is not None for entry in entries)
        # An entirely inert window cannot create a usable conversation. Still
        # surface its counts, but don't write an empty completed chat.
        row.availability = "full" if replay else "metadata_only"
        row.message_count = replay
        # Never use handoffs, drafts, notices or Bot output as a human topic.
        for entry in entries:
            if entry.role == "user" and (heading := topic_title(entry.text, sid)):
                row.title = heading
                break
        if not replay:
            report("grokbot_no_chat", diagnostic(_copy.grokbot_no_chat))
        report("grokbot_snapshot", diagnostic(_copy.grokbot_snapshot))
        if incomplete:
            report("grokbot_incomplete", diagnostic(_copy.grokbot_incomplete))
        report(
            "grokbot_counts",
            diagnostic(
                partial(
                    _copy.grokbot_counts,
                    replay=replay,
                    history=len(entries) - replay,
                    omitted=sum(entry.omitted for entry in entries),
                )
            ),
        )

    def list_sessions(self, *, include_subagents: bool = False) -> list[SourceSession]:
        return self.scan(snapshot_ids=set()).sessions

    def _selected(self, session: SourceSession) -> bytes:
        if (
            isinstance(session, _Replica)
            and session.source == self.source
            and session.availability == "full"
        ):
            try:
                with self._directory() as (directory, _):
                    # Removing a staged override must not redirect this selection
                    # into a different directory (even with the same filename).
                    parent = os.fstat(directory)
                    if (parent.st_dev, parent.st_ino) != session.directory_id:
                        raise OSError
                    raw = _read(directory, session.filename, session.source_id)
                if hashlib.sha256(raw).hexdigest() == session.snapshot_digest:
                    return raw
            except (OSError, OverflowError):
                pass  # Never interpolate a filesystem exception into the result.
        raise UnsupportedBody(
            ImportDiagnostic.from_message(
                partial(_copy.chatgpt_archive_changed, file=snapshot_label(session.source_id))
            )
        )

    def snapshot_fingerprint(self, session: SourceSession) -> dict[str, Any]:
        # Approval and rereads pin the original bytes. Idempotency instead
        # ignores a cache flush with no conversation change; keep the first
        # captured persistedAt in provenance and never mutate an old target.
        document = _document(self._selected(session))
        document["value"].pop("persistedAt", None)
        body = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        return {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}

    def read_session(self, session: SourceSession) -> Iterator[SourceEvent]:
        entries, _, hints = _snapshot(_document(self._selected(session)))
        for ordinal, entry in enumerate(entries):
            ts = entry.fields["timestampMs"] / 1000
            details = {
                "record": "grokbot_entry",
                "ordinal": ordinal,
                "entry": entry.fields,
                "replay_role": entry.role,
                "omitted": entry.omitted,
            }
            if ordinal == 0:
                details["snapshot"] = hints
            # Local row keys never bypass the mapper's provenance redaction with
            # a foreign ID. No parent link is implied by seq, request or order.
            yield SourceEvent(f"entry:{ordinal}", "source_provenance", ts=ts, raw_flags=details)
            if entry.role:
                yield SourceEvent(f"chat:{ordinal}", entry.role, ts=ts, text=[entry.text])

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]:
        return []
