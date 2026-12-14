"""Read staged OpenCode v2.0.27 ``session export`` stdout, never the live store.

The transfer is one ordered, settled session per JSON file. Its shape and replay
semantics are pinned to anomalyco/opencode@1f4d07a (schema/session-{transfer,message}
and core/session/{transfer,history,projector}). V1's message/part format is not
this contract. Paths and provider checkpoint data in an export are not authority.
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
import threading
from collections.abc import Callable, Iterator, Sequence, Set
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

from local_operator.harness.types import ImageContent, TextContent
from local_operator.harness_import import store
from local_operator.harness_import.mapping import MAX_IMAGE_BYTES
from local_operator.harness_import.redact import redact_value
from local_operator.harness_import.sources.base import (
    ArchiveScan,
    decode_cursor,
    json_list,
    json_object,
    paginate_sessions,
)
from local_operator.harness_import.titles import (
    SOURCE_LABELS,
    topic_title,
    usable_title,
)
from local_operator.harness_import.types import (
    CompactionInfo,
    ImportWarning,
    MemoryRecord,
    SessionPage,
    SourceEvent,
    SourceInfo,
    SourceSession,
)
from local_operator.media import (
    SUPPORTED_IMAGE_MIME_TYPES,
    image_structure_fault,
    sniff_image,
)

_INBOX = ("imports", "inbox", "opencode")
_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,249}\.json")
_SESSION_ID = re.compile(r"ses_[A-Za-z0-9_-]{1,128}")
_MESSAGE_ID = re.compile(r"msg_[A-Za-z0-9_-]{1,128}")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}")
# Keep normal layout characters but reject terminal controls and binary text.
_TEXT_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_PROVIDER_STATE_OMITTED = "opencode_provider_state_not_restored"
# Unlike a journal this JSON document is a single materialized record. Reuse
# the existing per-record ceiling, not the much larger streaming-body limit.
_EXPORT_BYTES = store.MAX_LINE_BYTES
# Native Message JSON validation and pydantic-core decoding of a framed
# transcript row first refused 198 and 197 nested argument containers respectively
# (array, object and mixed trees, counting the argument object). Leave room for
# extra transport framing without depending on the interpreter's current stack.
_MAX_TOOL_INPUT_DEPTH = 192


class _ExportError(ValueError):
    """A fixed diagnostic code, never the foreign payload or path."""


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _identifier(pattern: re.Pattern[str], value: object) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _time(value: object) -> float:
    # The pinned schema always writes DateTimeUtcFromMillis, even for epochs
    # below the shared timestamp helper's heuristic cutoff (including fixtures).
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if 0 < value <= 8_640_000_000_000_000:  # JavaScript Date's range
            return value / 1000.0
    return 0.0


def _model(value: object) -> str | None:
    ref = json_object(value)
    provider, name, variant = (_text(ref.get(key)) for key in ("providerID", "id", "variant"))
    if not provider or not name:
        return None
    return f"{provider}/{name}#{variant}" if variant else f"{provider}/{name}"


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(items) != len(result):
        raise _ExportError("opencode_duplicate_json_key")
    return result


def _finite_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise _ExportError("opencode_nonfinite_json_number")
    return number


def _document(raw: bytes) -> dict[str, Any]:
    try:
        return json_object(
            json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=_finite_number,
                parse_float=_finite_number,
            )
        )
    except _ExportError:
        raise
    except (ValueError, RecursionError) as exc:
        raise _ExportError("opencode_invalid_json") from exc


def _read_file(directory: int, name: str) -> bytes:
    if not _FILENAME.fullmatch(name):
        raise _ExportError("opencode_unsafe_filename")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        meta = os.fstat(fd)
        # A link into the inbox does not grant authority over an outside inode.
        if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
            raise _ExportError("opencode_unsafe_export_file")
        if meta.st_size > _EXPORT_BYTES:
            raise _ExportError("opencode_export_over_import_cap")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(_EXPORT_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > _EXPORT_BYTES:
        raise _ExportError("opencode_export_over_import_cap")
    return raw


def _timeline(info: dict[str, Any], messages: list[Any]) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    if "revert" in info:
        revert = json_object(info["revert"])
        boundary = _identifier(_MESSAGE_ID, revert.get("messageID"))
        hits = [i for i, row in enumerate(messages) if json_object(row).get("id") == boundary]
        # V2 commits a staged revert by deleting at and after the boundary.
        # A legacy part-level or dangling boundary does not establish that cut.
        if boundary is None or len(hits) != 1 or "partID" in revert:
            raise _ExportError("opencode_revert_boundary_unsupported")
        messages = messages[: hits[0]]
        warnings.append("opencode_staged_revert_applied_without_file_changes")
    active: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in messages:
        record = json_object(row)
        rid = _identifier(_MESSAGE_ID, record.get("id"))
        times = json_object(record.get("time"))
        if rid is None or not _time(times.get("created")):
            warnings.append("opencode_invalid_message_identity_or_time")
        elif rid in seen:
            warnings.append("opencode_duplicate_message_id_skipped")
        else:
            seen.add(rid)
            kind = record.get("type")
            if (kind == "assistant" and not _time(times.get("completed"))) or (
                kind in ("shell", "compaction") and record.get("status") == "running"
            ):
                warnings.append("opencode_unsettled_message_skipped")
            else:
                active.append(record)
    return active, list(dict.fromkeys(warnings))


def _session(path: Path, digest: str, document: dict[str, Any]) -> SourceSession:
    info = json_object(document.get("info"))
    sid = _identifier(_SESSION_ID, info.get("id"))
    if sid is None:
        raise _ExportError("opencode_invalid_session_id")
    parent = _identifier(_SESSION_ID, info.get("parentID"))
    fork = _identifier(_SESSION_ID, json_object(info.get("fork")).get("sessionID"))
    times = json_object(info.get("time"))
    session = SourceSession(
        source="opencode",
        source_id=sid,
        path=path,
        # Pin the exact bytes the scan classified, including unavailable IDs
        # that must not be promoted during the agent's approval prompt.
        snapshot_digest=digest,
        title=_text(info.get("title")),
        cwd=_text(json_object(info.get("location")).get("directory")),
        model=_model(info.get("model")),
        created_ts=_time(times.get("created")),
        updated_ts=_time(times.get("updated")),
        kind="subagent" if "parentID" in info else "conversation",
        parent_source_id=parent,
        fork_parent_source_id=fork if fork != sid else None,
    )
    messages = document.get("messages")
    if not (
        session.cwd
        and _text(info.get("projectID"))
        and session.created_ts
        and session.updated_ts
        and isinstance(messages, list)
        and not any("info" in json_object(row) and "parts" in json_object(row) for row in messages)
    ):
        _unsupported(session, "opencode_export_schema_unsupported")
        return session
    if session.kind == "subagent" and (parent is None or parent == sid):
        _unsupported(session, "opencode_invalid_parent_id")
        return session
    if "fork" in info and session.fork_parent_source_id is None:
        session.warnings.append("opencode_invalid_fork_id")
    try:
        active, warnings = _timeline(info, messages)
        session.warnings.extend(warnings)
        if messages and not _has_replayable_history(active, session.warnings):
            _unsupported(session, "opencode_export_schema_unsupported")
            return session
    except _ExportError as exc:
        _unsupported(session, str(exc))
        return session
    # Use the post-revert timeline, and only the prompt itself. Skills and
    # attachments can also be replayed in a user event but are not requests.
    if not usable_title(session.title, sid):
        for row in active:
            if row.get("type") == "user":
                session.topic = topic_title(_text(row.get("text")), sid)
                if session.topic:
                    break
    session.message_count = sum(
        row.get("type") in ("user", "assistant", "synthetic", "skill", "shell") for row in active
    )
    session.compaction_count = sum(_portable_compaction(row) for row in active)
    if session.model is None:
        session.model = next(
            (model for row in reversed(active) if (model := _model(row.get("model")))), None
        )
    return session


def _unsupported(session: SourceSession, code: str) -> None:
    session.availability = "unsupported"
    if code not in session.warnings:
        session.warnings.append(code)


def _validate_parent_links(sessions: dict[str, SourceSession]) -> None:
    # Parent IDs are not filename selectors. Verify the chain solely against
    # this scan so orphans, cycles and children of ambiguous exports stay inert.
    valid: dict[str, bool] = {}
    for sid in sessions:
        chain: set[str] = set()
        cursor: str | None = sid
        while cursor is not None and cursor not in chain and cursor not in valid:
            candidate = sessions.get(cursor)
            if candidate is None or candidate.availability != "full":
                valid[cursor] = False
                break
            chain.add(cursor)
            cursor = candidate.parent_source_id
        rooted = cursor is None or valid.get(cursor, False)
        valid.update(dict.fromkeys(chain, rooted))
    for sid, session in sessions.items():
        if session.kind == "subagent" and session.availability == "full" and not valid[sid]:
            _unsupported(session, "opencode_parent_export_unavailable")


def _file_stamp(meta: os.stat_result) -> tuple[int, ...]:
    return meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns


def _cache_entry_bytes(name: str, entry: SourceSession | str) -> int:
    if isinstance(entry, str):
        return len(name) + len(entry) + 96
    return (
        len(name)
        + len(entry.source_id)
        + len(str(entry.title or "").encode("utf-8", errors="ignore"))
        + len(entry.topic.encode("utf-8"))
        + sum(len(str(w)) for w in entry.warnings)
        + 256
    )


class OpenCodeAdapter:
    source = "opencode"
    label = SOURCE_LABELS["opencode"]

    def __init__(self, config: Path):
        self.config = Path(config)
        self.root = self.config.joinpath(*_INBOX)
        self._browse_lock = threading.Lock()
        self._file_cache: dict[str, tuple[tuple[int, ...], str, SourceSession | str]] = {}
        self._file_cache_bytes = 0

    def _scan_is_patched(self) -> bool:
        return "scan" in self.__dict__ or type(self).scan is not OpenCodeAdapter.scan

    def _cache_put(
        self, name: str, stamp: tuple[int, ...], digest: str, value: SourceSession | str
    ) -> None:
        size = _cache_entry_bytes(name, value)
        if size > store.MAX_LINE_BYTES:
            return
        old = self._file_cache.pop(name, None)
        if old is not None:
            self._file_cache_bytes = max(
                0, self._file_cache_bytes - _cache_entry_bytes(name, old[2])
            )
        while self._file_cache and self._file_cache_bytes + size > store.MAX_LINE_BYTES:
            evicted = next(iter(self._file_cache))
            evicted_val = self._file_cache.pop(evicted)
            self._file_cache_bytes = max(
                0, self._file_cache_bytes - _cache_entry_bytes(evicted, evicted_val[2])
            )
        stored = (
            replace(value, warnings=list(value.warnings))
            if isinstance(value, SourceSession)
            else value
        )
        self._file_cache[name] = (stamp, digest, stored)
        self._file_cache_bytes += size

    def _browse_scan(self) -> ArchiveScan:
        if self._scan_is_patched():
            return self.scan(snapshot_ids=set())
        sessions: dict[str, SourceSession] = {}
        warnings: list[ImportWarning] = []
        detected = False
        with self._browse_lock:
            try:
                with self._directory() as directory:
                    detected = True
                    names = sorted(n for n in os.listdir(directory) if n.lower().endswith(".json"))
                    present = set(names)
                    for stale in [k for k in self._file_cache if k not in present]:
                        old = self._file_cache.pop(stale)
                        self._file_cache_bytes = max(
                            0, self._file_cache_bytes - _cache_entry_bytes(stale, old[2])
                        )
                    for name in names:
                        if not _FILENAME.fullmatch(name):
                            code = "opencode_unsafe_filename"
                            warnings.append(ImportWarning(self.source, "", code, code))
                            continue
                        cached_hit: SourceSession | str | None = None
                        stamp: tuple[int, ...] | None = None
                        try:
                            meta = os.stat(name, dir_fd=directory, follow_symlinks=False)
                            if (
                                stat.S_ISREG(meta.st_mode)
                                and meta.st_nlink == 1
                                and meta.st_size <= _EXPORT_BYTES
                            ):
                                stamp = _file_stamp(meta)
                                saved = self._file_cache.get(name)
                                if saved is not None and saved[0] == stamp:
                                    cached_hit = (
                                        replace(saved[2], warnings=list(saved[2].warnings))
                                        if isinstance(saved[2], SourceSession)
                                        else saved[2]
                                    )
                            else:
                                old = self._file_cache.pop(name, None)
                                if old is not None:
                                    self._file_cache_bytes = max(
                                        0,
                                        self._file_cache_bytes - _cache_entry_bytes(name, old[2]),
                                    )
                        except OSError:
                            pass

                        if isinstance(cached_hit, str):
                            warnings.append(ImportWarning(self.source, "", cached_hit, cached_hit))
                            continue
                        if isinstance(cached_hit, SourceSession):
                            row = cached_hit
                        else:
                            try:
                                raw = _read_file(directory, name)
                                digest = hashlib.sha256(raw).hexdigest()
                                row = _session(self.root / name, digest, _document(raw))
                                if stamp is not None:
                                    after = os.stat(name, dir_fd=directory, follow_symlinks=False)
                                    if (
                                        stat.S_ISREG(after.st_mode)
                                        and after.st_nlink == 1
                                        and _file_stamp(after) == stamp
                                    ):
                                        self._cache_put(name, stamp, digest, row)
                            except OSError:
                                code = "opencode_export_unreadable"
                                warnings.append(ImportWarning(self.source, "", code, code))
                                continue
                            except _ExportError as exc:
                                code = str(exc)
                                warnings.append(ImportWarning(self.source, "", code, code))
                                if stamp is not None:
                                    self._cache_put(name, stamp, "", code)
                                continue

                        original = sessions.get(row.source_id)
                        if original is None:
                            sessions[row.source_id] = row
                        elif original.snapshot_digest != row.snapshot_digest:
                            _unsupported(original, "opencode_conflicting_exports_for_id")
                        elif "opencode_duplicate_export_skipped" not in original.warnings:
                            original.warnings.append("opencode_duplicate_export_skipped")
            except FileNotFoundError:
                self._file_cache.clear()
                self._file_cache_bytes = 0
            except OSError:
                code = "opencode_inbox_unreadable"
                warnings.append(ImportWarning(self.source, "", code, code))

        _validate_parent_links(sessions)
        rows: list[SourceSession] = sorted(
            sessions.values(), key=lambda row: (-row.updated_ts, row.source_id)
        )
        full = any(row.availability == "full" for row in rows)
        info = SourceInfo(
            source="opencode",
            label=self.label,
            root=self.root,
            detected=detected,
            session_count=len(rows),
            availability="full" if full else "unsupported",
        )
        return ArchiveScan(info, rows, warnings)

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
        scan = self._browse_scan()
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
        full_validation: bool = False,
    ) -> list[SourceSession]:
        wanted = set(session_ids)
        if not wanted:
            return []
        scan = self.scan(snapshot_ids=set()) if full_validation else self._browse_scan()
        if status is not None and any(not w.session_id for w in scan.warnings):
            status.complete = False
        return [
            s
            for s in scan.sessions
            if s.source_id in wanted and (include_subagents or s.kind != "subagent")
        ]

    @contextlib.contextmanager
    def _directory(self) -> Iterator[int]:
        if not (
            getattr(os, "O_NOFOLLOW", 0)
            and getattr(os, "O_DIRECTORY", 0)
            and os.open in os.supports_dir_fd
            and os.listdir in os.supports_fd
        ):
            raise OSError("confined directory operations unavailable")
        # Pin every component below the config root for discovery and reread.
        # A resolve-then-open path would let a component be swapped to a link.
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with contextlib.ExitStack() as stack:
            parent = os.open(self.config, flags)
            stack.callback(os.close, parent)
            for component in _INBOX:
                parent = os.open(component, flags, dir_fd=parent)
                stack.callback(os.close, parent)
            yield parent

    def scan(self, *, snapshot_ids: Set[str] | None) -> ArchiveScan:
        # A file belongs to one ID. Keep a digest, not a batch of bodies in RAM;
        # fingerprint and mapping will reread that same file through the inbox.
        del snapshot_ids
        sessions: dict[str, SourceSession] = {}
        warnings: list[ImportWarning] = []
        detected = False
        try:
            with self._directory() as directory:
                detected = True
                for name in sorted(os.listdir(directory)):
                    if not name.lower().endswith(".json"):
                        continue
                    try:
                        raw = _read_file(directory, name)
                        digest = hashlib.sha256(raw).hexdigest()
                        row = _session(self.root / name, digest, _document(raw))
                    except OSError:
                        code = "opencode_export_unreadable"
                        warnings.append(ImportWarning(self.source, "", code, code))
                        continue
                    except _ExportError as exc:
                        warnings.append(ImportWarning(self.source, "", str(exc), str(exc)))
                        continue
                    original = sessions.get(row.source_id)
                    if original is None:
                        sessions[row.source_id] = row
                    elif original.snapshot_digest != row.snapshot_digest:
                        _unsupported(original, "opencode_conflicting_exports_for_id")
                    elif "opencode_duplicate_export_skipped" not in original.warnings:
                        original.warnings.append("opencode_duplicate_export_skipped")
        except FileNotFoundError:
            pass  # Missing inbox is normal; discovery must not create it.
        except OSError:
            code = "opencode_inbox_unreadable"
            warnings.append(ImportWarning(self.source, "", code, code))
        _validate_parent_links(sessions)
        rows: list[SourceSession] = sorted(
            sessions.values(), key=lambda row: (-row.updated_ts, row.source_id)
        )
        full = any(row.availability == "full" for row in rows)
        info = SourceInfo(
            source="opencode",
            label=self.label,
            root=self.root,
            detected=detected,
            session_count=len(rows),
            availability="full" if full else "unsupported",
        )
        return ArchiveScan(info, rows, warnings)

    def probe(self) -> SourceInfo:
        try:
            with self._directory():
                detected = True
        except FileNotFoundError:
            detected = False
        return SourceInfo("opencode", "OpenCode", self.root, detected)

    def detect(self) -> SourceInfo:
        return self.scan(snapshot_ids=set()).info

    def list_sessions(self, *, include_subagents: bool = False) -> list[SourceSession]:
        rows = self.scan(snapshot_ids=set()).sessions
        return [row for row in rows if include_subagents or row.kind != "subagent"]

    def _selected_bytes(self, session: SourceSession) -> tuple[bytes, str]:
        if not (
            session.snapshot_digest is not None
            and session.source == self.source
            and _identifier(_SESSION_ID, session.source_id)
            and session.availability == "full"
            and session.path.parent == self.root
        ):
            raise _ExportError("opencode_session_not_importable")
        try:
            with self._directory() as directory:
                raw = _read_file(directory, session.path.name)
        except OSError as exc:
            raise _ExportError("opencode_selected_export_unreadable") from exc
        digest = hashlib.sha256(raw).hexdigest()
        if digest != session.snapshot_digest:
            raise _ExportError("opencode_selected_export_changed")
        return raw, digest

    def snapshot_fingerprint(self, session: SourceSession) -> dict[str, Any]:
        raw, digest = self._selected_bytes(session)
        return {"size": len(raw), "sha256": digest}

    def read_session(self, session: SourceSession) -> Iterator[SourceEvent]:
        raw, _ = self._selected_bytes(session)
        document = _document(raw)
        info = json_object(document.get("info"))
        if info.get("id") != session.source_id or info.get("parentID") != session.parent_source_id:
            raise _ExportError("opencode_selected_identity_changed")
        active, _ = _timeline(info, json_list(document.get("messages")))
        yield from _events(info, active, session)

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]:
        return []  # No memory/instructions or permissions are installed from a transfer.


def _portable_mime(mime: str) -> bool:
    return mime == "text/plain" or mime in SUPPORTED_IMAGE_MIME_TYPES


def _embedded_attachment(data: object, mime: str) -> tuple[TextContent | ImageContent | None, str]:
    if not _portable_mime(mime):
        return None, "opencode_attachment_mime_not_restored"
    if not isinstance(data, str) or not data:
        return None, "opencode_attachment_bytes_missing"
    limit, over_cap = (
        (_EXPORT_BYTES, "opencode_export_over_import_cap")
        if mime == "text/plain"
        else (MAX_IMAGE_BYTES, "opencode_image_over_import_cap")
    )
    if len(data) > 4 * ((limit + 2) // 3):
        return None, over_cap
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        return None, "opencode_attachment_bytes_invalid"
    if len(raw) > limit:
        return None, over_cap
    if mime == "text/plain":
        # The pinned prompt renderer handles text/plain as text. Do not guess
        # encodings/MIME, include the origin path, or forward bytes as a file.
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None, "opencode_attachment_bytes_invalid"
        if not text or _TEXT_CONTROLS.search(text):
            return None, "opencode_attachment_bytes_invalid"
        return TextContent(text=f"\n\n[opencode_attachment:text/plain]\n{text}"), ""
    image = sniff_image(raw)
    if image is None or image.mime_type != mime or image_structure_fault(raw, image) is not None:
        return None, "opencode_image_payload_invalid"
    return ImageContent(data=data, mime_type=mime), ""


def _historical_text(kind: str, text: str) -> str:
    # These technical labels stay in ordinary history, never a system message,
    # tool call, executable instruction, or a persistent agent profile.
    return f"[opencode_history:{kind}]\n{text}"


def _prompt_event(record: dict[str, Any], rid: str, ts: float) -> SourceEvent:
    blocks: list[TextContent | ImageContent] = []
    event = SourceEvent(rid, "user", ts=ts, ordered_content=blocks)
    if record.get("agents") or record.get("skills"):
        event.warnings.append("opencode_prompt_mentions_not_installed")
    # OpenCode places already-backed skill text before the user's prompt.
    for skill in json_list(record.get("skills")):
        if (text := _text(json_object(skill).get("text"))) and text.strip():
            blocks.append(TextContent(text=_historical_text("skill", text) + "\n\n"))
    text = record.get("text")
    if isinstance(text, str):
        if text:
            blocks.append(TextContent(text=text))
    else:
        event.warnings.append("opencode_invalid_user_text")
    files = record.get("files")
    if "files" in record and not isinstance(files, list):
        event.warnings.append("opencode_prompt_attachments_unsupported")
    for value in json_list(files):
        file = json_object(value)
        origin = json_object(file.get("source")).get("type")
        if origin not in ("inline", "uri") or (origin == "uri" and not file.get("data")):
            event.warnings.append("opencode_external_attachment_not_restored")
            continue
        # The URI is only origin metadata here. The official prompt file shape
        # has its own embedded bytes; never dereference or copy the origin URI.
        block, warning = _embedded_attachment(file.get("data"), _text(file.get("mime")) or "")
        if block is not None:
            blocks.append(block)
        else:
            event.warnings.append(warning)
    return event


def _tool_result(part: dict[str, Any], rid: str, call_id: str, name: str, ts: float) -> SourceEvent:
    state = json_object(part.get("state"))
    error = state.get("status") == "error"
    blocks: list[TextContent | ImageContent] = []
    event = SourceEvent(rid, "tool_result", ts=ts, ordered_content=blocks)
    for value in json_list(state.get("content")):
        item = json_object(value)
        if item.get("type") == "text" and (text := _text(item.get("text"))):
            blocks.append(TextContent(text=text))
        elif item.get("type") == "file":
            mime = _text(item.get("mime")) or ""
            if not _portable_mime(mime):
                event.warnings.append("opencode_attachment_mime_not_restored")
                continue
            uri = _text(item.get("uri")) or ""
            prefix = f"data:{mime};base64,"
            if not uri.startswith(prefix):
                event.warnings.append(  # i18n: ignore existing typed omission codes, not prose
                    "opencode_attachment_bytes_invalid"
                    if uri.startswith("data:")
                    else "opencode_external_attachment_not_restored"
                )
                continue
            block, warning = _embedded_attachment(uri[len(prefix) :], mime)
            if block is not None:
                blocks.append(block)
            else:
                event.warnings.append(warning)
        else:
            event.warnings.append("opencode_tool_content_unsupported")
    error_text = _text(json_object(state.get("error")).get("message")) if error else None
    if error_text and not any(isinstance(b, TextContent) and b.text == error_text for b in blocks):
        blocks.append(TextContent(text=error_text))
    if not blocks:
        # Retain a terminal result even when its only content was a missing
        # file. Otherwise the next model would see an unpaired historical call.
        blocks.append(TextContent(text="[opencode_tool_output_not_restored]"))
        event.warnings.append("opencode_tool_output_not_restored")
    event.tool_result = {
        "tool_call_id": call_id,
        "tool_name": name,
        "is_error": error,
    }
    return event


class _SettledTool(NamedTuple):
    part: dict[str, Any]
    identity: str
    name: str
    arguments: dict[str, Any]


def _check_tool_input(arguments: dict[str, Any]) -> None:
    # The export JSON decoder can admit trees that native redaction and replay
    # cannot consume. Inspect containers in place: O(depth) stack, no copies,
    # redaction, or serialization of unapproved content during discovery.
    levels: list[Iterator[object]] = [iter(arguments.values())]
    while levels:
        for value in levels[-1]:
            if not isinstance(value, (dict, list)):
                continue
            if len(levels) >= _MAX_TOOL_INPUT_DEPTH:
                raise _ExportError("opencode_tool_input_nesting_unsupported")
            levels.append(iter(value.values() if isinstance(value, dict) else value))
            break
        else:
            levels.pop()


def _assistant_parts(
    record: dict[str, Any], warn: Callable[[str], None]
) -> Iterator[str | _SettledTool]:
    # Discovery and replay agree on which parts can carry native history. The
    # replay iterator checks the pinned bytes again before handing args to the
    # recursive redactors and native transcript encoder.
    if "providerState" in record:
        warn(_PROVIDER_STATE_OMITTED)
    content = record.get("content")
    if not isinstance(content, list):
        warn("opencode_assistant_content_unsupported")
    seen: set[str] = set()
    for value in json_list(content):
        part = json_object(value)
        kind = part.get("type")
        text = part.get("text")
        if kind == "text" and isinstance(text, str):
            if "state" in part:
                warn(_PROVIDER_STATE_OMITTED)
            yield text
        elif kind == "reasoning":
            warn("opencode_reasoning_not_restored")
        elif kind == "tool":
            state = json_object(part.get("state"))
            identity = _text(part.get("id"))
            name = _identifier(_TOOL_NAME, part.get("name"))
            if not identity or not name or state.get("status") not in ("completed", "error"):
                warn("opencode_tool_record_not_settled_or_invalid")
                continue
            if identity in seen:
                warn("opencode_duplicate_tool_id_skipped")
                continue
            seen.add(identity)
            arguments = json_object(state.get("input"))
            _check_tool_input(arguments)
            yield _SettledTool(part, identity, name, arguments)
        else:
            warn("opencode_assistant_content_unsupported")


def _assistant_events(record: dict[str, Any], rid: str, ts: float) -> Iterator[SourceEvent]:
    assistant = SourceEvent(rid, "assistant", ts=ts)
    results: list[SourceEvent] = []
    last_local_call_text_end = 0

    def warn(code: str) -> None:
        # Hosted tool checkpoints can start a new assistant event mid-record.
        assistant.warnings.append(code)

    for payload in _assistant_parts(record, warn):
        if isinstance(payload, str):
            assistant.text.append(payload)
            continue
        part, identity, name, arguments = payload
        # Provider call IDs are opaque and may repeat across turns. Namespace
        # the pairing deterministically without introducing foreign identifiers.
        digest = hashlib.sha256(json.dumps([rid, identity]).encode()).hexdigest()[:24]
        call_id = f"call_{digest}"
        tool_times = json_object(part.get("time"))
        result_ts = _time(tool_times.get("completed")) or ts
        hosted = part.get("executed") is True
        if hosted and results:
            # OpenCode nests hosted pairs inside the assistant content.
            # Native replay needs contiguous call/result groups: settle a
            # preceding local batch before starting this hosted pair. Text
            # after that batch still introduces the hosted call, not the
            # earlier local calls.
            leading_hosted_text = assistant.text[last_local_call_text_end:]
            del assistant.text[last_local_call_text_end:]
            yield assistant
            yield from results
            assistant = SourceEvent(
                f"{rid}:hosted:{digest}",
                "assistant",
                ts=_time(tool_times.get("created")) or ts,
                text=leading_hosted_text,
            )
            results = []
        args, _ = redact_value(arguments, provenance=True)
        assistant.tool_calls.append({"id": call_id, "name": name, "arguments": args})
        if "providerState" in part or "providerResultState" in part:
            assistant.warnings.append(_PROVIDER_STATE_OMITTED)
        result_id = f"{rid}:tool:{digest}"
        if hosted:
            yield assistant
            yield _tool_result(part, result_id, call_id, name, result_ts)
            assistant = SourceEvent(f"{rid}:after:{digest}", "assistant", ts=result_ts)
        else:
            results.append(_tool_result(part, result_id, call_id, name, result_ts))
            last_local_call_text_end = len(assistant.text)
    if (
        any(text.strip() for text in assistant.text)
        or assistant.tool_calls
        or assistant.source_event_id == rid
    ):
        yield assistant
        yield from results
    elif assistant.warnings:
        # A warning after the last hosted checkpoint does not make a new turn.
        yield SourceEvent(
            assistant.source_event_id,
            "unknown",
            ts=assistant.ts,
            raw_flags={"silent": True},
            warnings=assistant.warnings,
        )


def _portable_compaction(row: dict[str, Any]) -> bool:
    return (
        row.get("type") == "compaction"
        and row.get("status") == "completed"
        and "providerContext" not in row
        and isinstance(row.get("summary"), str)
        and isinstance(row.get("recent"), str)
        and bool(row["summary"].strip() or row["recent"].strip())
    )


def _compaction(record: dict[str, Any], rid: str, ts: float) -> SourceEvent:
    if record.get("status") != "completed":
        return SourceEvent(rid, "unknown", ts=ts, warnings=["opencode_compaction_not_completed"])
    summary, recent = (_text(record.get(key)) or "" for key in ("summary", "recent"))
    snapshot: dict[str, Any] = {"format": "opencode_v2", "summary": summary, "recent": recent}
    if record.get("reason") in ("manual", "auto"):
        snapshot["reason"] = record["reason"]
    if model := _model(record.get("model")):
        snapshot["model"] = model
    # These counters describe the summarizer request, NOT the context before
    # the cut. The export has no token budget or exact pre-cut token count.
    usage = json_object(record.get("tokens"))
    counters = {key: usage.get(key) for key in ("input", "output", "reasoning")}
    cache = json_object(usage.get("cache"))
    counters.update(cache_read=cache.get("read"), cache_write=cache.get("write"))
    snapshot["request_usage"] = {
        key: value for key, value in counters.items() if type(value) is int and 0 <= value < 2**53
    }
    snapshot["source_context_limits_available"] = False
    if not _portable_compaction(record):
        warning = "opencode_compaction_has_no_portable_boundary"
        return SourceEvent(
            rid,
            "source_provenance",
            ts=ts,
            raw_flags={"record": "compaction", "status": "completed", **snapshot},
            warnings=[warning],
        )
    # OpenCode replaces the preceding context with the textual checkpoint;
    # `recent` is already flattened source text, not a pointer into old rows.
    # Keep the archive on disk and use the native summary slot for both texts.
    replay = summary
    if recent.strip():
        replay += f"\n\n<recent-context>\n{recent}\n</recent-context>"
    warnings = [_PROVIDER_STATE_OMITTED] if "providerState" in record else []
    return SourceEvent(
        rid,
        "compaction",
        ts=ts,
        compaction=CompactionInfo(summary=replay, preserve_data=snapshot, retain_none=True),
        warnings=warnings,
    )


def _historical_event(record: dict[str, Any], kind: str, rid: str, ts: float) -> SourceEvent:
    if kind == "shell":
        if json_object(record.get("metadata")).get("background") is True:
            # Same as upstream replay: the completion comes through a synthetic
            # inbox record; replaying both would give the result twice.
            return SourceEvent(rid, "unknown", ts=ts, raw_flags={"silent": True})
        status = record.get("status")
        command = _text(record.get("command"))
        if status in ("exited", "timeout", "killed") and command and command.strip():
            output = json_object(record.get("output"))
            saved_output = _text(output.get("output")) or ""
            text = f"status={status}\ncommand:\n{command}\noutput:\n{saved_output}"
            if type(record.get("exit")) in (int, float):
                text += f"\nexit={record['exit']}"
            if output.get("truncated") is True:
                text += "\n[opencode_shell_output_truncated]"
            return SourceEvent(rid, "user", ts=ts, text=[_historical_text(kind, text)])
    elif (text := _text(record.get("text"))) and text.strip():
        return SourceEvent(rid, "user", ts=ts, text=[_historical_text(kind, text)])
    return SourceEvent(rid, "unknown", ts=ts, warnings=["opencode_message_type_not_restored"])


def _record_events(record: dict[str, Any], rid: str, ts: float) -> Iterator[SourceEvent]:
    kind = record.get("type")
    if kind == "user":
        yield _prompt_event(record, rid, ts)
    elif kind == "assistant":
        yield from _assistant_events(record, rid, ts)
    elif kind == "compaction":
        yield _compaction(record, rid, ts)
    elif kind in ("shell", "synthetic", "skill"):
        yield _historical_event(record, kind, rid, ts)
    elif kind == "agent-switched":
        yield SourceEvent(
            rid,
            "source_provenance",
            ts=ts,
            raw_flags={"record": "agent_switched", "agent": _text(record.get("agent"))},
        )
    elif kind not in ("idle", "model-switched"):
        yield SourceEvent(rid, "unknown", ts=ts, warnings=["opencode_message_type_not_restored"])


def _has_replayable_history(records: list[dict[str, Any]], warnings: list[str]) -> bool:
    # An envelope alone is not replayable. After finding proof, skip other
    # lookahead work but still validate the arguments of every replayed tool.
    omissions: dict[str, None] = {}
    replayable = False
    for record in records:
        kind = record.get("type")
        if kind == "assistant":
            for payload in _assistant_parts(record, omissions.setdefault):
                if isinstance(payload, _SettledTool) or payload.strip():
                    replayable = True
            continue
        if replayable:
            continue
        if kind == "user" and (text := _text(record.get("text"))) and text.strip():
            replayable = True
            continue
        for event in _record_events(record, record["id"], 0.0):
            if (
                event.kind == "compaction"
                or any(t.strip() for t in event.text)
                or any(
                    isinstance(block, ImageContent) or block.text.strip()
                    for block in event.ordered_content or ()
                )
            ):
                replayable = True
                break
            omissions.update(dict.fromkeys(event.warnings))
    if not replayable:
        warnings.extend(code for code in omissions if code not in warnings)
    return replayable


def _events(
    info: dict[str, Any], records: list[dict[str, Any]], session: SourceSession
) -> Iterator[SourceEvent]:
    provenance: dict[str, Any] = {"record": "session_info", "format": "opencode_v2"}
    for key, value in (
        ("project_id", _text(info.get("projectID"))),
        ("agent", _text(info.get("agent"))),
        ("current_model", session.model),
        ("parent_id", session.parent_source_id),
        ("fork_session_id", session.fork_parent_source_id),
    ):
        if value:
            provenance[key] = value
    boundary = json_object(json_object(info.get("fork")).get("boundary"))
    if session.fork_parent_source_id and boundary.get("type") in ("before", "through"):
        if boundary_id := _identifier(_MESSAGE_ID, boundary.get("messageID")):
            provenance["fork_boundary"] = {"type": boundary["type"], "message_id": boundary_id}
    parent = "session_info"
    yield SourceEvent(parent, "source_provenance", ts=session.created_ts, raw_flags=provenance)
    last_model: str | None = None
    for record in records:
        rid, kind = record["id"], record.get("type")
        ts = _time(json_object(record.get("time")).get("created"))
        model = _model(record.get("model"))
        if kind == "model-switched" or (kind == "assistant" and model and model != last_model):
            if model:
                model_id = rid if kind == "model-switched" else f"{rid}:model"
                yield SourceEvent(model_id, "model_change", parent, ts, model=model)
                parent, last_model = model_id, model
            if kind == "model-switched":
                continue
        for event in _record_events(record, rid, ts):
            event.parent_source_event_id = parent
            event.active_leaf = event.kind in ("user", "assistant", "tool_result", "compaction")
            event.warnings = list(dict.fromkeys(event.warnings))
            parent = event.source_event_id
            yield event
