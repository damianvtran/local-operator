"""Read the native step journal at Google's documented local transcriptPath.

https://antigravity.google/docs/hooks.md documents the paths, not the schema.
The accepted dialect and step-index association are from the pinned native
fixture and TestAntigravityNative in amxv/agentscript (58dbb7a). This is not a
reader for its stream/ACP formats, arbitrary exports, or Antigravity state.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Final, NoReturn

from local_operator.harness_import import store
from local_operator.harness_import.sources.base import UnsupportedBody, parse_ts
from local_operator.harness_import.types import (
    IMAGE_BLOB_MISSING,
    Availability,
    MemoryRecord,
    SourceEvent,
    SourceInfo,
    SourceSession,
)

_SOURCE: Final = "antigravity"
_ROOTS = {"app": "antigravity", "cli": "antigravity-cli", "ide": "antigravity-ide"}
_CONVERSATION_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_LOG_DIR = (".system_generated", "logs")
_FILENAME = "transcript.jsonl"
# Native system steps describe foreign state, not instructions for this agent.
# The pinned TestAntigravitySystemAndLegacyToolSteps establishes these pairs.
_SYSTEM_STEPS = frozenset(
    {"CHECKPOINT", "CONVERSATION_HISTORY", "EPHEMERAL_MESSAGE", "SYSTEM_MESSAGE", "ERROR_MESSAGE"}
)
_RECORD_SOURCE = {
    "USER_INPUT": "USER_EXPLICIT",
    "PLANNER_RESPONSE": "MODEL",
    "GENERIC": "MODEL",
    **dict.fromkeys(_SYSTEM_STEPS, "SYSTEM"),
}
_LONE_SURROGATE = re.compile(r"[\ud800-\udfff]")
_META_BOUNDARY = re.compile(r"</USER_REQUEST>\r?\n<ADDITIONAL_METADATA>")
_COMMAND_EXIT = re.compile(r"Command exited with code (-?[0-9]+)\.")
_TERMINAL_RESULTS = frozenset({"DONE", "ERROR"})


@dataclass(slots=True)
class _Step:
    index: int
    kind: str
    ts: float
    content: str
    status: str
    error: str
    thinking: str
    calls: list[dict[str, Any]]
    has_media: bool


@dataclass(frozen=True, slots=True)
class JournalSnapshot:
    fingerprint: dict[str, int | str]
    previous_prefix_sha256: str | None
    events: Iterator[SourceEvent]


def _invalid_json_constant(_value: str) -> NoReturn:
    raise ValueError("non-JSON numeric constant")


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number outside finite range")
    return number


def _validate_json_strings(value: object) -> None:
    # JSON decoding accepts escaped lone UTF-16 surrogates. Reject them at any
    # depth (including tool argument keys), before strict HTTP JSON encoding.
    if isinstance(value, str):
        if _LONE_SURROGATE.search(value):
            raise ValueError("unpaired surrogate in JSON string")
    elif isinstance(value, list):
        for item in value:
            _validate_json_strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _validate_json_strings(key)
            _validate_json_strings(item)


def _steps(handle: BinaryIO, *, observe: Callable[[bytes], None] | None = None) -> Iterator[_Step]:
    """Validate and decode only the journal, with the shared source byte bounds."""
    if os.fstat(handle.fileno()).st_size > store.MAX_SOURCE_BYTES:
        raise UnsupportedBody("antigravity_transcript_exceeds_import_cap")
    seen: set[int] = set()
    consumed = 0
    for line, raw in enumerate(iter(lambda: handle.readline(store.MAX_LINE_BYTES + 1), b""), 1):
        consumed += len(raw)
        if consumed > store.MAX_SOURCE_BYTES or len(raw) > store.MAX_LINE_BYTES:
            raise UnsupportedBody(f"antigravity_transcript_exceeds_import_cap: line {line}")
        if observe is not None:
            observe(raw)
        if not raw.strip():
            continue
        try:
            record = json.loads(
                raw.decode("utf-8"),
                parse_constant=_invalid_json_constant,
                parse_float=_finite_json_float,
            )
            _validate_json_strings(record)
        except (ValueError, RecursionError) as exc:
            raise UnsupportedBody(f"antigravity_malformed_json: line {line}") from exc
        if not isinstance(record, dict):
            raise UnsupportedBody(f"antigravity_unsupported_record: line {line}")
        index, kind = record.get("step_index"), record.get("type")
        if (
            type(index) is not int
            or index < 0
            or not isinstance(kind, str)
            or kind not in _RECORD_SOURCE
            or record.get("source") != _RECORD_SOURCE[kind]
        ):
            raise UnsupportedBody(f"antigravity_unsupported_record: line {line}")
        if index in seen:
            raise UnsupportedBody(f"antigravity_duplicate_step_index: line {line}")
        seen.add(index)
        created, content, status, error, thinking = (
            record.get(field, "")
            for field in ("created_at", "content", "status", "error", "thinking")
        )
        calls, media = record.get("tool_calls", []), record.get("media", [])
        if (
            not all(isinstance(value, str) for value in (created, content, status, error, thinking))
            or not isinstance(media, list)
            or not isinstance(calls, list)
            or (calls and kind != "PLANNER_RESPONSE")
            or any(
                not isinstance(call, dict)
                or not isinstance(call.get("name"), str)
                or not call["name"].strip()
                or not isinstance(call.get("args"), dict)
                for call in calls
            )
        ):
            raise UnsupportedBody(f"antigravity_unsupported_record_fields: line {line}")
        ts = parse_ts(created)
        if created and (not ts or not math.isfinite(ts)):
            raise UnsupportedBody(f"antigravity_invalid_created_at: line {line}")
        if kind == "USER_INPUT":
            request = _user_text(content)
            if request is None:
                raise UnsupportedBody(f"antigravity_ambiguous_user_envelope: line {line}")
            content = request
        yield _Step(index, kind, ts, content, status, error, thinking, calls, bool(media))
    if not seen:
        raise UnsupportedBody("antigravity_empty_transcript")


def _user_text(content: str) -> str | None:
    prefix, end = "<USER_REQUEST>", "</USER_REQUEST>"
    meta_start, meta_end = "<ADDITIONAL_METADATA>", "</ADDITIONAL_METADATA>"
    wrapper = content.lstrip()
    if not wrapper.startswith(prefix):
        return content
    body = wrapper[len(prefix) :].rstrip()
    boundaries = _META_BOUNDARY.finditer(body)
    boundary = next(boundaries, None)
    if boundary is not None:
        # The pinned fixture separates the tags with a newline, not inline.
        # Two such separators are indistinguishable; choosing the last can
        # replay ambient metadata as user text.
        if next(boundaries, None) is not None or not body.endswith(meta_end):
            return None
        metadata_end = len(body) - len(meta_end)
        if any(body.find(tag, boundary.end(), metadata_end) >= 0 for tag in (meta_start, meta_end)):
            return None
        return body[: boundary.start()]
    if body.endswith(end):
        # In a complete request-only wrapper a bare metadata tag is literal.
        return body[: -len(end)]
    return None


def _is_message(step: _Step) -> bool:
    return step.kind == "GENERIC" or (
        step.kind not in _SYSTEM_STEPS and bool(step.content.strip() or step.calls)
    )


def _journal_state(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _session_from_file(brain: int, name: str, session: SourceSession) -> SourceSession | None:
    try:
        with store.open_source_file(brain, name, *_LOG_DIR, name=_FILENAME) as handle:
            # Counting is a streaming metadata pass. Keep the first user text
            # as a title hint, not the rest of the journal or attachment links.
            info = os.fstat(handle.fileno())
            title_index: int | None = None
            messages = 0
            newest = 0.0
            has_media = False
            has_provenance = False
            for step in _steps(handle):
                if step.ts:
                    session.created_ts = min(session.created_ts or step.ts, step.ts)
                    newest = max(newest, step.ts)
                has_media |= step.has_media
                has_provenance |= step.kind in _SYSTEM_STEPS
                if _is_message(step):
                    messages += 1
                    if step.kind == "USER_INPUT" and (
                        title_index is None or step.index < title_index
                    ):
                        session.title = step.content
                        title_index = step.index
            if _journal_state(os.fstat(handle.fileno())) != _journal_state(info):
                raise UnsupportedBody("antigravity_transcript_changed_during_read")
            session.updated_ts = newest or info.st_mtime
            session.message_count = messages
            if has_media:
                session.warnings.append("antigravity_media_omitted")
            if not messages and not has_provenance:
                # A journal can be valid but contain only unsupported media or
                # empty turns. Do not advertise a target with no imported rows.
                session.availability = "metadata_only"
                session.warnings.append("antigravity_no_importable_events")
    except FileNotFoundError:
        session.availability = "metadata_only"
        session.warnings.append("antigravity_transcript_missing")
    except PermissionError:
        session.availability = "unsupported"
        session.warnings.append("antigravity_transcript_unreadable")
    except UnsupportedBody as exc:
        session.availability = "unsupported"
        session.created_ts = 0.0
        session.title = None
        session.warnings.append(str(exc))
    except OSError:
        # In particular, neither a linked directory nor a linked/special file
        # is a candidate. A bad path does not hide any of its siblings.
        return None
    return session


def _result_failed(step: _Step, name: str) -> bool:
    if step.status == "ERROR" or step.error:
        return True
    if name != "run_command":
        return False
    # The pinned DONE command result records a nonzero exit after timing headers.
    # Inspect that prefix without changing the saved output.
    lines = iter(step.content.splitlines())
    first = next(lines, "")
    while first.startswith(("Created At: ", "Completed At: ")):
        first = next(lines, "")
    match = _COMMAND_EXIT.fullmatch(first)
    return bool(match and match[1].lstrip("-0"))


class AntigravityAdapter:
    source = _SOURCE
    label = "Antigravity"

    def probe(self) -> SourceInfo:
        detected, _ = self._discover(presence_only=True)
        return SourceInfo(
            _SOURCE, self.label, Path.home() / ".gemini" if detected else None, detected
        )

    def detect(self) -> SourceInfo:
        detected, rows = self._discover()
        found = {row.availability for row in rows}
        availability: Availability = "full"
        if found and "full" not in found:
            availability = "metadata_only" if "metadata_only" in found else "unsupported"
        return SourceInfo(
            _SOURCE,
            self.label,
            Path.home() / ".gemini" if detected else None,
            detected,
            session_count=len(rows),
            availability=availability,
        )

    def list_sessions(
        self, *, include_subagents: bool = False, status: store.BrowseStatus | None = None
    ) -> list[SourceSession]:
        _, rows = self._discover(status=status)
        return sorted(rows, key=lambda row: (-row.updated_ts, row.source_id))

    def _discover(
        self, *, presence_only: bool = False, status: store.BrowseStatus | None = None
    ) -> tuple[bool, list[SourceSession]]:
        home = Path.home()
        rows: list[SourceSession] = []
        detected = False
        if os.scandir not in os.supports_fd:
            if presence_only:
                raise OSError("confined discovery unavailable")
            if status is not None:
                status.complete = False
            return detected, rows
        failure: OSError | None = None
        for variant, product in _ROOTS.items():
            components = (".gemini", product, "brain")
            try:
                with (
                    store.open_source_directory(home, *components) as brain,
                    os.scandir(brain) as entries,
                ):
                    if presence_only:
                        return True, []
                    detected = True
                    for entry in entries:
                        name = entry.name
                        if not _CONVERSATION_ID.fullmatch(name):
                            continue
                        try:
                            if not entry.is_dir(follow_symlinks=False):
                                continue
                        except OSError as exc:
                            failure = exc
                            continue
                        # The same UUID may exist in multiple product roots.
                        session = SourceSession(
                            _SOURCE,
                            f"{variant}:{name}",
                            home.joinpath(*components, name, *_LOG_DIR, _FILENAME),
                        )
                        found = _session_from_file(brain, name, session)
                        if found is not None:
                            rows.append(found)
                        if status is not None and (
                            found is None or found.availability == "unsupported"
                        ):
                            status.complete = False
            except FileNotFoundError:
                continue
            except OSError as exc:
                # Keep looking: another product root can prove presence and
                # still supply usable sessions, but not an exhaustive list.
                failure = exc
        if failure is not None:
            if presence_only:
                raise failure
            if status is not None:
                status.complete = False
        return detected, rows

    def open_journal(self, session: SourceSession) -> AbstractContextManager[BinaryIO]:
        """Pin the documented path; never reopen the discovery path directly."""
        variant, _, name = session.source_id.partition(":")
        product = _ROOTS.get(variant)
        if session.source != self.source or not product or not _CONVERSATION_ID.fullmatch(name):
            raise ValueError("antigravity_invalid_conversation_id")
        return store.open_source_file(
            Path.home(), ".gemini", product, "brain", name, *_LOG_DIR, name=_FILENAME
        )

    def read_session(self, session: SourceSession) -> Iterator[SourceEvent]:
        yield from self.read_journal_snapshot(session).events

    def read_journal_snapshot(
        self,
        session: SourceSession,
        *,
        previous_size: int = 0,
        check_cancel: Callable[[], None] | None = None,
    ) -> JournalSnapshot:
        """Hash the exact bytes parsed, including the entire prior source size."""
        digest = hashlib.sha256()
        size = 0
        with self.open_journal(session) as handle:
            info = os.fstat(handle.fileno())
            state = _journal_state(info)
            previous = hashlib.sha256() if 0 < previous_size <= info.st_size else None
            if check_cancel is not None:
                check_cancel()

            def observe(raw: bytes) -> None:
                nonlocal size
                if check_cancel is not None:
                    check_cancel()
                if size + len(raw) > info.st_size:
                    raise UnsupportedBody("antigravity_transcript_changed_during_read")
                digest.update(raw)
                if previous is not None and size < previous_size:
                    previous.update(raw[: previous_size - size])
                size += len(raw)

            # A single bounded pass supplies both the normalized steps and both
            # hashes, so a second read can never attest to different bytes.
            steps = sorted(_steps(handle, observe=observe), key=lambda step: step.index)
            if size != info.st_size or _journal_state(os.fstat(handle.fileno())) != state:
                raise UnsupportedBody("antigravity_transcript_changed_during_read")
            # A rename of an ancestor can leave the open inode unchanged. Verify
            # the route still names this snapshot, without reading a second body.
            try:
                with self.open_journal(session) as current:
                    current_state = _journal_state(os.fstat(current.fileno()))
            except OSError as exc:
                raise UnsupportedBody("antigravity_transcript_changed_during_read") from exc
            if current_state != state:
                raise UnsupportedBody("antigravity_transcript_changed_during_read")
        if check_cancel is not None:
            check_cancel()
        if not any(_is_message(step) or step.kind in _SYSTEM_STEPS for step in steps):
            raise UnsupportedBody("antigravity_no_importable_events")
        return JournalSnapshot(
            {"size": size, "mtime_ns": info.st_mtime_ns, "sha256_full": digest.hexdigest()},
            previous.hexdigest() if previous is not None else None,
            self._events(steps),
        )

    def _events(self, steps: Sequence[_Step]) -> Iterator[SourceEvent]:
        results = {step.index: step for step in steps if step.kind == "GENERIC"}
        paired: dict[int, dict[str, Any]] = {}
        media_warning_emitted = False
        for step in steps:
            event_id = f"step:{step.index}"
            text = [step.content] if step.content else []
            warnings: list[str] = []
            if step.has_media and not media_warning_emitted:
                # URI/mime_type do not prove or contain a validated attachment.
                # Do not follow the URI or retain unverified media as content.
                warnings.append(IMAGE_BLOB_MISSING)
                media_warning_emitted = True
            if step.kind == "USER_INPUT":
                yield SourceEvent(event_id, "user", ts=step.ts, text=text, warnings=warnings)
            elif step.kind == "PLANNER_RESPONSE":
                calls = [
                    {
                        "id": f"call_ag_{step.index}_{slot}",
                        "name": call["name"],
                        "arguments": call["args"],
                    }
                    for slot, call in enumerate(step.calls)
                ]
                batch = [results.get(step.index + 1 + slot) for slot in range(len(calls))]
                # The observed journal assigns one contiguous step slot per
                # call, but can flush those results out of order. Only promote
                # complete, terminal batches to provider-visible tool history.
                if all(row is not None and row.status in _TERMINAL_RESULTS for row in batch):
                    paired.update((step.index + 1 + slot, call) for slot, call in enumerate(calls))
                else:
                    yield SourceEvent(
                        event_id + ":unpaired-calls",
                        "source_provenance",
                        ts=step.ts,
                        raw_flags={"entry_type": "unpaired_tool_calls", "calls": calls},
                        warnings=["antigravity_unpaired_tool_calls"],
                    )
                    calls = []
                yield SourceEvent(
                    event_id,
                    "assistant",
                    ts=step.ts,
                    text=text,
                    thinking=[step.thinking] if step.thinking else [],
                    tool_calls=calls,
                    warnings=warnings,
                )
            elif step.kind == "GENERIC" and step.index in paired:
                call = paired.pop(step.index)
                if step.error and step.error not in step.content:
                    text.append(step.error)
                yield SourceEvent(
                    event_id,
                    "tool_result",
                    ts=step.ts,
                    tool_result={
                        "tool_call_id": call["id"],
                        "tool_name": call["name"],
                        "content": text,
                        "is_error": _result_failed(step, call["name"]),
                    },
                    warnings=warnings,
                )
            else:
                # Checkpoints and system steps supply neither a verified trim
                # nor instructions. Unmatched results also stay out of replay.
                if step.kind == "GENERIC":
                    warnings.append("antigravity_unpaired_tool_result")
                    event_id += ":unpaired-result"
                yield SourceEvent(
                    event_id,
                    "source_provenance",
                    ts=step.ts,
                    text=text,
                    raw_flags={"entry_type": step.kind, "status": step.status, "error": step.error},
                    warnings=warnings,
                )

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]:
        # Hooks document a transcript, not a local memory or instructions store.
        return []
