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
from collections.abc import Iterator, Sequence, Set
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_operator.harness.types import ImageContent
from local_operator.harness_import import store
from local_operator.harness_import.mapping import MAX_IMAGE_BYTES
from local_operator.harness_import.redact import redact_value
from local_operator.harness_import.sources.base import (
    ArchiveScan,
    json_list,
    json_object,
)
from local_operator.harness_import.types import (
    CompactionInfo,
    ImportWarning,
    MemoryRecord,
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
# Unlike a journal this JSON document is a single materialized record. Reuse
# the existing per-record ceiling, not the much larger streaming-body limit.
_EXPORT_BYTES = store.MAX_LINE_BYTES


class _ExportError(ValueError):
    """A fixed diagnostic code, never the foreign payload or path."""


@dataclass(slots=True)
class _ExportSession(SourceSession):
    digest: str = ""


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


def _session(path: Path, digest: str, document: dict[str, Any]) -> _ExportSession:
    info = json_object(document.get("info"))
    sid = _identifier(_SESSION_ID, info.get("id"))
    if sid is None:
        raise _ExportError("opencode_invalid_session_id")
    parent = _identifier(_SESSION_ID, info.get("parentID"))
    fork = _identifier(_SESSION_ID, json_object(info.get("fork")).get("sessionID"))
    times = json_object(info.get("time"))
    session = _ExportSession(
        source="opencode",
        source_id=sid,
        path=path,
        digest=digest,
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
    except _ExportError as exc:
        _unsupported(session, str(exc))
        return session
    session.warnings.extend(warnings)
    session.message_count = sum(row.get("type") in ("user", "assistant") for row in active)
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


def _validate_parent_links(sessions: dict[str, _ExportSession]) -> None:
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


class OpenCodeAdapter:
    source = "opencode"

    def __init__(self, config: Path):
        self.config = Path(config)
        self.root = self.config.joinpath(*_INBOX)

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
        sessions: dict[str, _ExportSession] = {}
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
                    elif original.digest != row.digest:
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
            label="OpenCode",
            root=self.root,
            detected=detected,
            session_count=len(rows),
            availability="full" if full else "unsupported",
        )
        return ArchiveScan(info, rows, warnings)

    def detect(self) -> SourceInfo:
        return self.scan(snapshot_ids=set()).info

    def list_sessions(self, *, include_subagents: bool = False) -> list[SourceSession]:
        rows = self.scan(snapshot_ids=set()).sessions
        return [row for row in rows if include_subagents or row.kind != "subagent"]

    def _selected_bytes(self, session: SourceSession) -> tuple[bytes, str]:
        if not (
            isinstance(session, _ExportSession)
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
        if digest != session.digest:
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


def _embedded_image(data: object, mime: object) -> tuple[ImageContent | None, str]:
    if not isinstance(mime, str) or mime not in SUPPORTED_IMAGE_MIME_TYPES:
        return None, "opencode_attachment_mime_not_restored"
    if not isinstance(data, str) or not data:
        return None, "opencode_attachment_bytes_missing"
    if len(data) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        return None, "opencode_image_over_import_cap"
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        return None, "opencode_attachment_bytes_invalid"
    if len(raw) > MAX_IMAGE_BYTES:
        return None, "opencode_image_over_import_cap"
    image = sniff_image(raw)
    if image is None or image.mime_type != mime or image_structure_fault(raw, image) is not None:
        return None, "opencode_image_payload_invalid"
    return ImageContent(data=data, mime_type=mime), ""


def _prompt_event(record: dict[str, Any], rid: str, ts: float) -> SourceEvent:
    text = record.get("text")
    event = SourceEvent(rid, "user", ts=ts, text=[text] if isinstance(text, str) else [])
    if not isinstance(text, str):
        event.warnings.append("opencode_invalid_user_text")
    if record.get("agents") or record.get("skills"):
        event.warnings.append("opencode_prompt_mentions_not_installed")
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
        image, warning = _embedded_image(file.get("data"), file.get("mime"))
        if image is not None:
            event.images.append(image)
        else:
            event.warnings.append(warning)
    return event


def _tool_result(part: dict[str, Any], rid: str, call_id: str, name: str, ts: float) -> SourceEvent:
    state = json_object(part.get("state"))
    error = state.get("status") == "error"
    texts: list[str] = []
    event = SourceEvent(rid, "tool_result", ts=ts)
    for value in json_list(state.get("content")):
        item = json_object(value)
        if item.get("type") == "text" and (text := _text(item.get("text"))):
            texts.append(text)
        elif item.get("type") == "file":
            mime = item.get("mime")
            if not isinstance(mime, str) or mime not in SUPPORTED_IMAGE_MIME_TYPES:
                event.warnings.append("opencode_attachment_mime_not_restored")
                continue
            uri = _text(item.get("uri")) or ""
            prefix = f"data:{mime};base64,"
            if not uri.startswith(prefix):
                event.warnings.append("opencode_external_attachment_not_restored")
                continue
            image, warning = _embedded_image(uri[len(prefix) :], mime)
            if image is not None:
                event.images.append(image)
            else:
                event.warnings.append(warning)
        else:
            event.warnings.append("opencode_tool_content_unsupported")
    error_text = _text(json_object(state.get("error")).get("message")) if error else None
    if error_text and error_text not in texts:
        texts.append(error_text)
    if not texts and not event.images:
        # Retain a terminal result even when its only content was a missing
        # file. Otherwise the next model would see an unpaired historical call.
        texts.append("[opencode_tool_output_not_restored]")
        event.warnings.append("opencode_tool_output_not_restored")
    event.tool_result = {
        "content": texts,
        "tool_call_id": call_id,
        "tool_name": name,
        "is_error": error,
    }
    return event


def _assistant_events(record: dict[str, Any], rid: str, ts: float) -> Iterator[SourceEvent]:
    assistant = SourceEvent(rid, "assistant", ts=ts)
    results: list[SourceEvent] = []
    seen: set[str] = set()
    if "providerState" in record:
        assistant.warnings.append("opencode_provider_state_not_restored")
    content = record.get("content")
    if not isinstance(content, list):
        assistant.warnings.append("opencode_assistant_content_unsupported")
    for value in json_list(content):
        part = json_object(value)
        kind = part.get("type")
        if kind == "text" and isinstance(part.get("text"), str):
            assistant.text.append(part["text"])
        elif kind == "reasoning":
            assistant.warnings.append("opencode_reasoning_not_restored")
        elif kind == "tool":
            state = json_object(part.get("state"))
            identity = _text(part.get("id"))
            name = _identifier(_TOOL_NAME, part.get("name"))
            if not identity or not name or state.get("status") not in ("completed", "error"):
                assistant.warnings.append("opencode_tool_record_not_settled_or_invalid")
                continue
            if identity in seen:
                assistant.warnings.append("opencode_duplicate_tool_id_skipped")
                continue
            seen.add(identity)
            # Provider call IDs are opaque and may repeat across turns. Namespace
            # the pairing deterministically without introducing foreign identifiers.
            digest = hashlib.sha256(json.dumps([rid, identity]).encode()).hexdigest()[:24]
            call_id = f"call_{digest}"
            args, _ = redact_value(json_object(state.get("input")), provenance=True)
            assistant.tool_calls.append({"id": call_id, "name": name, "arguments": args})
            tool_times = json_object(part.get("time"))
            result_ts = _time(tool_times.get("completed")) or ts
            results.append(_tool_result(part, f"{rid}:tool:{digest}", call_id, name, result_ts))
        else:
            assistant.warnings.append("opencode_assistant_content_unsupported")
    yield assistant
    yield from results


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
    warnings = ["opencode_provider_state_not_restored"] if "providerState" in record else []
    return SourceEvent(
        rid,
        "compaction",
        ts=ts,
        compaction=CompactionInfo(summary=replay, preserve_data=snapshot, retain_none=True),
        warnings=warnings,
    )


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
        events: Sequence[SourceEvent] | Iterator[SourceEvent]
        if kind == "user":
            events = (_prompt_event(record, rid, ts),)
        elif kind == "assistant":
            events = _assistant_events(record, rid, ts)
        elif kind == "compaction":
            events = (_compaction(record, rid, ts),)
        elif kind == "agent-switched":
            events = (
                SourceEvent(
                    rid,
                    "source_provenance",
                    ts=ts,
                    raw_flags={"record": "agent_switched", "agent": _text(record.get("agent"))},
                ),
            )
        elif kind == "idle":
            continue  # End-of-turn bookkeeping; it has no message content.
        else:
            events = (
                SourceEvent(rid, "unknown", ts=ts, warnings=["opencode_message_type_not_restored"]),
            )
        for event in events:
            event.parent_source_event_id = parent
            event.active_leaf = event.kind in ("user", "assistant", "tool_result", "compaction")
            event.warnings = list(dict.fromkeys(event.warnings))
            parent = event.source_event_id
            yield event
