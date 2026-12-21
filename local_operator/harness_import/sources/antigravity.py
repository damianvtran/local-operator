"""Read the native step journal at Google's documented local transcriptPath.

https://antigravity.google/docs/hooks.md documents the paths, not the schema.
The accepted dialect and step-index association are from the pinned native
fixture and TestAntigravityNative in amxv/agentscript (58dbb7a). This is not a
reader for its stream/ACP formats or arbitrary exports. The optional sidebar
index supplies names and native parent links, never conversation presence.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Final, NoReturn

from local_operator.harness_import import store
from local_operator.harness_import.sources.antigravity_links import (
    conversation_names,
    product_links,
)
from local_operator.harness_import.sources.antigravity_titles import (
    CONVERSATION_ID as _CONVERSATION_ID,
)
from local_operator.harness_import.sources.antigravity_titles import (
    ConversationIndex,
    ConversationTitles,
)
from local_operator.harness_import.sources.base import (
    UnsupportedBody,
    cursor_tie_breaker,
    decode_cursor,
    encode_cursor,
    matches_query,
    parse_ts,
)
from local_operator.harness_import.titles import (
    SOURCE_LABELS,
    fallback_title,
    topic_title,
)
from local_operator.harness_import.types import (
    IMAGE_BLOB_MISSING,
    Availability,
    MemoryRecord,
    SessionPage,
    SourceEvent,
    SourceInfo,
    SourceSession,
)

_SOURCE: Final = "antigravity"
_ROOTS = {"app": "antigravity", "cli": "antigravity-cli", "ide": "antigravity-ide"}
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
_SETTINGS_BOUNDARY = re.compile(r"</ADDITIONAL_METADATA>\r?\n<USER_SETTINGS_CHANGE>")
_SLASH_COMMAND = re.compile(r"/([A-Za-z0-9][A-Za-z0-9._-]{0,63})(?=[ \t\r\n]|\Z)")
_SKILL_TAG = re.compile(r"</?SKILL\b", re.IGNORECASE)
_SKILL = re.compile(
    r'<SKILL>\s*The user requested you read and use the "([^"]+)" skill\. '
    r"The path to the skill file is:\r?\n(/[^\r\n<>]+)(?:\r?\n)?</SKILL>"
)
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
    truncated: frozenset[str]
    exit_code: int | None
    ambiguous: bool
    update: int = 0
    team_key: str | None = None


@dataclass(frozen=True, slots=True)
class JournalSnapshot:
    fingerprint: dict[str, int | str]
    previous_prefix_sha256: str | None
    events: Iterator[SourceEvent]
    team_keys: frozenset[str]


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


# A running tool can publish several progress records at the same step. Keep
# only a digest and an ordinal per such index, never a second copy of the log.
_Seen = dict[int, tuple[bytes, int] | None]


def _parse_step_line(raw: bytes, line: int, seen: _Seen) -> _Step | None:
    if len(raw) > store.MAX_LINE_BYTES:
        raise UnsupportedBody(f"antigravity_transcript_exceeds_import_cap: line {line}")
    if not raw.strip():
        return None
    ambiguous = False

    def decode_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
        # Preserve the existing chat decoder's last value, but don't let an
        # overwritten field (even in another step) authorize a local team.
        nonlocal ambiguous
        result = dict(items)
        ambiguous |= len(items) != len(result)
        return result

    try:
        record = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=decode_object,
            parse_constant=_invalid_json_constant,
            parse_float=_finite_json_float,
        )
        # Strict UTF-8 rejects raw surrogates; json.loads can only emit an
        # unpaired UTF-16 surrogate when the raw bytes contain a \ud/\uD escape.
        if b"\\ud" in raw or b"\\uD" in raw:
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
        # SDK notices share the native system step shape. Never accept
        # SYSTEM_SDK as the author of a replayable role or a tool result.
        or not (
            record.get("source") == _RECORD_SOURCE[kind]
            or (kind == "SYSTEM_MESSAGE" and record.get("source") == "SYSTEM_SDK")
        )
    ):
        raise UnsupportedBody(f"antigravity_unsupported_record: line {line}")
    created, content, status, error, thinking = (
        record.get(field, "") for field in ("created_at", "content", "status", "error", "thinking")
    )
    calls, media = record.get("tool_calls", []), record.get("media", [])
    truncated = record.get("truncated_fields", [])
    exit_code = record.get("exit_code")
    if (
        ("exit_code" in record and type(exit_code) is not int)
        or not isinstance(truncated, list)
        or not all(isinstance(value, str) for value in (created, content, status, error, thinking))
        or not all(isinstance(field, str) and field for field in truncated)
        or not isinstance(media, list)
        or not isinstance(calls, list)
        or (calls and kind != "PLANNER_RESPONSE")
        or any(
            not isinstance(call, dict)
            or not isinstance(call.get("name"), str)
            or not call["name"].strip()
            or ("args" in call and not isinstance(call["args"], dict))
            for call in calls
        )
    ):
        raise UnsupportedBody(f"antigravity_unsupported_record_fields: line {line}")
    ts = parse_ts(created)
    if created and (not ts or not math.isfinite(ts)):
        raise UnsupportedBody(f"antigravity_invalid_created_at: line {line}")
    step = _Step(
        index,
        kind,
        ts,
        content,
        status,
        error,
        thinking,
        calls,
        bool(media),
        frozenset(truncated),
        exit_code,
        ambiguous,
    )
    identity = None
    if kind == "GENERIC" and status == "RUNNING" and created and not (error or media):
        # Only content may evolve. Compare the exact created_at spelling and
        # any extra identity fields too, not a lossy timestamp or just the ID.
        record.pop("content", None)
        try:
            identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).digest()
        except RecursionError as exc:
            raise UnsupportedBody(f"antigravity_malformed_json: line {line}") from exc
    if index in seen:
        prior = seen[index]
        if prior is None or prior[0] != identity:
            raise UnsupportedBody(f"antigravity_duplicate_step_index: line {line}")
        step.update = prior[1] + 1
    seen[index] = (identity, step.update) if identity is not None else None
    if kind == "USER_INPUT":
        request = _parse_request(content)
        if request is None:
            raise UnsupportedBody(f"antigravity_ambiguous_user_envelope: line {line}")
        step.content, step.team_key = request
    if ambiguous or (kind == "USER_INPUT" and truncated):
        step.team_key = ""  # Incomplete evidence cannot authorize a local team.
    return step


def _steps(handle: BinaryIO, *, observe: Callable[[bytes], None] | None = None) -> Iterator[_Step]:
    """Validate and decode only the journal, with the shared source byte bounds."""
    if os.fstat(handle.fileno()).st_size > store.MAX_SOURCE_BYTES:
        raise UnsupportedBody("antigravity_transcript_exceeds_import_cap")
    seen: _Seen = {}
    consumed = 0
    for line, raw in enumerate(iter(lambda: handle.readline(store.MAX_LINE_BYTES + 1), b""), 1):
        consumed += len(raw)
        if consumed > store.MAX_SOURCE_BYTES or len(raw) > store.MAX_LINE_BYTES:
            raise UnsupportedBody(f"antigravity_transcript_exceeds_import_cap: line {line}")
        if observe is not None:
            observe(raw)
        step = _parse_step_line(raw, line, seen)
        if step is not None:
            yield step
    if not seen:
        raise UnsupportedBody("antigravity_empty_transcript")


def _team_key(request: str, metadata: str) -> str | None:
    # Only a leading user command can nominate a team. A native SKILL block
    # may corroborate it or veto attachment (empty key), never nominate one.
    prompt = request.lstrip()
    command = _SLASH_COMMAND.match(prompt)
    if not command:
        return "" if _SKILL_TAG.search(metadata) else None
    if _SLASH_COMMAND.match(prompt[command.end() :].lstrip()):
        return ""  # Multiple leading commands are not a single nomination.
    key = command[1].casefold()
    tags = sum(1 for _ in _SKILL_TAG.finditer(metadata))
    if not tags:
        return key
    skill = _SKILL.search(metadata)
    if tags != 2 or not skill or not skill[1].isascii() or skill[1].casefold() != key:
        return ""
    # This is corroborating text, NOT a path to open, resolve or persist.
    path = skill[2]
    if any(segment in path for segment in ("/../", "/./", "//", "\\", "\0")):
        return ""
    return key if path.endswith(f"/skills/{skill[1]}/SKILL.md") else ""


def _parse_request(content: str) -> tuple[str, str | None] | None:
    prefix, end = "<USER_REQUEST>", "</USER_REQUEST>"
    meta_start, meta_end = "<ADDITIONAL_METADATA>", "</ADDITIONAL_METADATA>"
    settings_start, settings_end = "<USER_SETTINGS_CHANGE>", "</USER_SETTINGS_CHANGE>"
    wrapper = content.lstrip()
    if not wrapper.startswith(prefix):
        return content, "" if _SLASH_COMMAND.match(wrapper) else None
    # Extra tags may be literal user text. Keep that text, but a second
    # possible request must veto nomination, even alongside a valid turn.
    single_request = wrapper.count(prefix) == wrapper.count(end) == 1
    body = wrapper[len(prefix) :].rstrip()
    boundaries = _META_BOUNDARY.finditer(body)
    boundary = next(boundaries, None)
    if boundary is None:
        # In a complete request-only wrapper a bare metadata tag is literal.
        if not body.endswith(end):
            return None
        request = body[: -len(end)]
        return request, _team_key(request, "") if single_request else ""
    # The native journal separates the tags with a newline, not inline. Two
    # such separators are indistinguishable; never guess which ends the prompt.
    if next(boundaries, None) is not None:
        return None
    request = body[: boundary.start()]
    tail = body[boundary.end() :]
    if tail.endswith(settings_end):
        # Only accept one complete metadata/settings pair, in that order. The
        # suffix cannot supply text, a title or even a skill corroboration.
        suffix = _SETTINGS_BOUNDARY.search(tail)
        tags = (prefix, end, meta_start, meta_end, settings_start, settings_end)
        if suffix is None or any(wrapper.count(tag) != 1 for tag in tags):
            return None
        metadata = tail[: suffix.start()]
    elif tail.endswith(meta_end):
        metadata = tail[: -len(meta_end)]
        if any(tag in metadata for tag in (meta_start, meta_end, settings_start, settings_end)):
            return None
    else:
        return None
    return request, _team_key(request, metadata) if single_request else ""


def _is_message(step: _Step) -> bool:
    return step.kind == "GENERIC" or (
        step.kind not in _SYSTEM_STEPS and bool(step.content.strip() or step.calls)
    )


@dataclass(slots=True)
class _JournalTitle:
    # Journals can flush out of order. Prefer an explicit request, then a
    # visible reply for delegated work that has no USER_INPUT. Never sample
    # system/provenance, thinking, calls, or GENERIC (including tool output).
    source_id: str
    rank: tuple[bool, int] | None = None
    text: str | None = None
    saw_user: bool = False

    def consider(self, step: _Step) -> None:
        if step.kind not in ("USER_INPUT", "PLANNER_RESPONSE"):
            return
        self.saw_user |= step.kind == "USER_INPUT"
        rank = (step.kind != "USER_INPUT", step.index)
        if (self.rank is None or rank < self.rank) and (
            heading := topic_title(step.content, self.source_id)
        ):
            self.rank, self.text = rank, heading


def _journal_state(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _session_from_file(brain: int, name: str, session: SourceSession) -> SourceSession | None:
    mtime = 0.0
    try:
        with store.open_source_file(brain, name, *_LOG_DIR, name=_FILENAME) as handle:
            info = os.fstat(handle.fileno())
            mtime = info.st_mtime
            title = _JournalTitle(session.source_id)
            messages = 0
            newest = 0.0
            has_media = False
            truncated = False
            has_provenance = False
            for step in _steps(handle):
                if step.ts:
                    session.created_ts = min(session.created_ts or step.ts, step.ts)
                    newest = max(newest, step.ts)
                has_media |= step.has_media
                truncated |= bool(step.truncated)
                has_provenance |= step.kind in _SYSTEM_STEPS
                if _is_message(step):
                    messages += 1
                    title.consider(step)
            if _journal_state(os.fstat(handle.fileno())) != _journal_state(info):
                raise UnsupportedBody("antigravity_transcript_changed_during_read")
            session.title = title.text
            session.updated_ts = newest or mtime
            session.message_count = messages
            if has_media:
                session.warnings.append("antigravity_media_omitted")
            if truncated:
                session.warnings.append("antigravity_truncated_fields")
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
        session.title = fallback_title(_SOURCE, session.source_id, mtime)
        session.warnings.append(str(exc))
    except OSError:
        # In particular, neither a linked directory nor a linked/special file
        # is a candidate. A bad path does not hide any of its siblings.
        return None
    return session


def _journal_stat(brain: int, name: str) -> os.stat_result:
    """Metadata hint only. Actual reads always pin each component independently."""
    path = name
    for component in (*_LOG_DIR, _FILENAME):
        if not stat.S_ISDIR(os.stat(path, dir_fd=brain, follow_symlinks=False).st_mode):
            raise OSError("unsafe journal directory")
        path += "/" + component
    info = os.stat(path, dir_fd=brain, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        raise OSError("unsafe journal file")
    return info


def _listing(
    brain: int, names: set[str], index: ConversationIndex, include_subagents: bool
) -> tuple[set[str], dict[str, str]]:
    if include_subagents:
        return names, product_links(brain, names, index)
    # Primary browse only needs the *role*. A positive native depth with
    # a same-product parent proves delegated work even if a sidecar names a
    # different parent. Never use that shortcut to publish or expand an edge:
    # both of those reconcile all claims via product_links. Unindexed journals
    # (including pre-ancestry schemas) need sidecar discovery even for roles.
    if not index.parents:
        return names.difference(product_links(brain, names, index)), {}
    primary = {name for name in names if index.parents.get(name) not in names}
    unindexed = names.difference(index.parents)
    for name in unindexed:
        try:
            _journal_stat(brain, name)
        except FileNotFoundError:
            continue  # An unindexed empty folder remains visible as metadata.
        except OSError:
            pass
        primary.difference_update(unindexed.intersection(product_links(brain, names, index)))
        break
    return primary, {}


def _verify_cached_transcript(brain: int, name: str, expected: tuple[int, ...]) -> bool:
    """Confirm no component (including ``name``) was swapped to a link and stat matches."""
    try:
        return _journal_state(_journal_stat(brain, name)) == expected
    except OSError:
        return False


def _meta_bytes(key: tuple[str, str], meta: dict[str, Any]) -> int:
    title = meta.get("title") or ""
    warnings = meta.get("warnings") or ()
    return (
        len(key[0])
        + len(key[1])
        + len(str(title).encode("utf-8", errors="ignore"))
        + len((meta["search_title"] or "").encode("utf-8"))
        + sum(len(str(w)) for w in warnings)
        + 128
    )


def _apply_browse_meta(session: SourceSession, meta: dict[str, Any]) -> SourceSession:
    session.title = meta["title"]
    session.created_ts = meta["created_ts"]
    session.updated_ts = meta["updated_ts"]
    session.message_count = meta["message_count"]
    session.availability = meta["availability"]
    session.warnings = list(meta["warnings"])
    return session


def _browse_session_from_file(
    brain: int, name: str, session: SourceSession, status: store.BrowseStatus | None
) -> tuple[SourceSession | None, tuple[tuple[int, ...], dict[str, Any]] | None]:
    """Bounded head/tail browse inspection; exact counts for files <= 96 KiB."""
    head_bytes = 65_536
    tail_bytes = 32_768
    extra_title_cap = 262_144
    stamp: tuple[int, ...] | None = None
    mtime = 0.0
    try:
        with store.open_source_file(brain, name, *_LOG_DIR, name=_FILENAME) as handle:
            info = os.fstat(handle.fileno())
            mtime = info.st_mtime
            stamp = _journal_state(info)
            if info.st_size > store.MAX_SOURCE_BYTES:
                raise UnsupportedBody("antigravity_transcript_exceeds_import_cap")
            if info.st_size == 0:
                raise UnsupportedBody("antigravity_empty_transcript")
            head_lines, tail_lines, covered = store.read_head_tail_lines(
                handle, file_size=info.st_size, head_bytes=head_bytes, tail_bytes=tail_bytes
            )
            seen: _Seen = {}
            title = _JournalTitle(session.source_id)
            messages = 0
            newest = 0.0
            has_media = False
            truncated = False
            has_provenance = False
            line_no = 0

            def consume(lines: Sequence[bytes], *, until_user: bool = False) -> None:
                nonlocal line_no, messages, newest, has_media, has_provenance, truncated
                for raw in lines:
                    line_no += 1
                    step = _parse_step_line(raw, line_no, seen)
                    if step is None:
                        continue
                    if step.ts:
                        session.created_ts = min(session.created_ts or step.ts, step.ts)
                        newest = max(newest, step.ts)
                    has_media |= step.has_media
                    truncated |= bool(step.truncated)
                    has_provenance |= step.kind in _SYSTEM_STEPS
                    if _is_message(step):
                        messages += 1
                        if not session.sidebar_title:
                            title.consider(step)
                        if until_user and title.saw_user:
                            break

            try:
                consume(head_lines)
                if (
                    not covered
                    and not session.sidebar_title
                    and not title.saw_user
                    and len(head_lines) <= 2
                ):
                    # Only peek past head_bytes when a massive leading SYSTEM_MESSAGE
                    # filled the 64 KiB head window before line-2 USER_INPUT could fit.
                    head_end = sum(len(raw) for raw in head_lines)
                    limit_end = min(extra_title_cap, info.st_size - tail_bytes)
                    if head_end < limit_end:
                        handle.seek(head_end)
                        extra = handle.read(limit_end - head_end)
                        last_nl = extra.rfind(b"\n")
                        if last_nl >= 0:
                            consume(
                                extra[: last_nl + 1].splitlines(keepends=True)[:4], until_user=True
                            )
                if not covered:
                    consume(tail_lines)
                if not seen:
                    raise UnsupportedBody("antigravity_empty_transcript")
            except UnsupportedBody:
                # Re-check inode state before reporting malformed/empty so a live
                # writer appending concurrently reports changed_during_read + incomplete.
                if _journal_state(os.fstat(handle.fileno())) != stamp:
                    raise UnsupportedBody("antigravity_transcript_changed_during_read") from None
                raise
            if _journal_state(os.fstat(handle.fileno())) != stamp:
                raise UnsupportedBody("antigravity_transcript_changed_during_read")
            session.title = title.text
            session.updated_ts = newest or mtime
            session.message_count = messages if covered else None
            if has_media:
                session.warnings.append("antigravity_media_omitted")
            if truncated:
                session.warnings.append("antigravity_truncated_fields")
            if covered and not messages and not has_provenance:
                session.availability = "metadata_only"
                session.warnings.append("antigravity_no_importable_events")
    except FileNotFoundError:
        session.availability = "metadata_only"
        session.warnings.append("antigravity_transcript_missing")
        return session, None
    except PermissionError:
        session.availability = "unsupported"
        session.warnings.append("antigravity_transcript_unreadable")
        if status is not None:
            status.complete = False
        return session, None
    except UnsupportedBody as exc:
        session.availability = "unsupported"
        session.created_ts = 0.0
        session.updated_ts = 0.0
        session.title = fallback_title(_SOURCE, session.source_id, mtime)
        session.message_count = None
        session.warnings = [str(exc)]
        if str(exc) == "antigravity_transcript_changed_during_read":
            if status is not None:
                status.complete = False
            return session, None
    except OSError:
        # Symlink (ELOOP), FIFO, or non-regular file: skip without poisoning complete.
        return None, None
    if stamp is None:
        return session, None
    meta = {
        # None means the sidebar won. If it goes away, recompute the fallback
        # from the body instead of treating its absence as a search miss.
        "search_title": None if session.sidebar_title else session.display_title.lower(),
        "title": session.title,
        "created_ts": session.created_ts,
        "updated_ts": session.updated_ts,
        "message_count": session.message_count,
        "availability": session.availability,
        "warnings": list(session.warnings),
    }
    return session, (stamp, meta)


def _result_failed(step: _Step, name: str) -> bool:
    if step.status == "ERROR" or step.error or step.exit_code:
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


@contextmanager
def _open_product(home: Path, product: str) -> Iterator[tuple[int, int]]:
    # Pin the same product directory for the journal tree and its sibling index.
    with (
        store.open_source_directory(home, ".gemini", product) as root,
        store.open_source_directory(root, "brain") as brain,
    ):
        yield root, brain


class AntigravityAdapter:
    source = _SOURCE
    label = SOURCE_LABELS[_SOURCE]

    def __init__(self) -> None:
        self._titles = ConversationTitles()
        self._browse_lock = threading.Lock()
        self._browse_cache: dict[tuple[str, str], tuple[tuple[int, ...], dict[str, Any]]] = {}
        self._browse_cache_bytes = 0

    def _cache_get(
        self, key: tuple[str, str], stamp: tuple[int, ...] | None
    ) -> dict[str, Any] | None:
        if stamp is None:
            return None
        with self._browse_lock:
            entry = self._browse_cache.get(key)
            if entry is not None and entry[0] == stamp:
                return entry[1]
        return None

    def _cache_evict(self, key: tuple[str, str]) -> None:
        with self._browse_lock:
            old = self._browse_cache.pop(key, None)
            if old is not None:
                self._browse_cache_bytes = max(
                    0, self._browse_cache_bytes - _meta_bytes(key, old[1])
                )

    def _cache_put(
        self, key: tuple[str, str], stamp: tuple[int, ...], meta: dict[str, Any]
    ) -> None:
        size = _meta_bytes(key, meta)
        if size > store.MAX_LINE_BYTES:
            return
        with self._browse_lock:
            old = self._browse_cache.pop(key, None)
            if old is not None:
                self._browse_cache_bytes = max(
                    0, self._browse_cache_bytes - _meta_bytes(key, old[1])
                )
            while self._browse_cache and self._browse_cache_bytes + size > store.MAX_LINE_BYTES:
                evicted_key = next(iter(self._browse_cache))
                evicted_val = self._browse_cache.pop(evicted_key)
                self._browse_cache_bytes = max(
                    0, self._browse_cache_bytes - _meta_bytes(evicted_key, evicted_val[1])
                )
            self._browse_cache[key] = (stamp, meta)
            self._browse_cache_bytes += size

    def _materialize_browse(
        self,
        brain: int,
        variant: str,
        name: str,
        path: Path,
        stat_stamp: tuple[int, ...] | None,
        status: store.BrowseStatus | None,
        sidebar: str | None,
        needle: str = "",
    ) -> SourceSession | None:
        key = (variant, name)
        session = SourceSession(_SOURCE, f"{variant}:{name}", path, sidebar_title=sidebar)
        cached = self._cache_get(key, stat_stamp)
        if (
            cached is not None
            and stat_stamp is not None
            and (sidebar or cached["search_title"] is not None)
        ):
            if _verify_cached_transcript(brain, name, stat_stamp):
                return _apply_browse_meta(session, cached)
            self._cache_evict(key)
        found, cacheable = _browse_session_from_file(brain, name, session, status)
        if cacheable is not None:
            self._cache_put(key, cacheable[0], cacheable[1])
            # Cold untitled misses needn't run the full redactor twice.
            fallback = cacheable[1]["search_title"]
            if needle and fallback is not None and needle not in fallback:
                return None
        return found

    def child_links(self) -> dict[str, str]:
        """Expand imports only across present journals in the same native product."""
        links: dict[str, str] = {}
        if os.scandir not in os.supports_fd:
            return links
        for variant, product in _ROOTS.items():
            try:
                with _open_product(Path.home(), product) as (root, brain):
                    names = conversation_names(brain, None)
                    index = self._titles.index_for_root(variant, root)
                    parents = product_links(brain, names, index)
                    # Missing-journal folders still have browse metadata, but do
                    # not turn a single selection into thousands of empty picks.
                    present = set()
                    for name in set(parents).union(parents.values()):
                        try:
                            _journal_stat(brain, name)
                        except OSError:
                            continue
                        present.add(name)
                    for child, parent in parents.items():
                        if child in present and parent in present:
                            links[f"{variant}:{child}"] = f"{variant}:{parent}"
            except OSError:
                continue
        return links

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
        status = status or store.BrowseStatus()
        home = Path.home()
        if os.scandir not in os.supports_fd:
            status.complete = False
            return SessionPage([], complete=False)

        candidates: list[tuple[int, str, str, str, tuple[int, ...] | None, bool]] = []
        with ExitStack() as stack:
            products: dict[str, int] = {}
            titles: dict[str, Mapping[str, str]] = {}
            parents: dict[str, dict[str, str]] = {}
            for variant, product in _ROOTS.items():
                try:
                    root, brain = stack.enter_context(_open_product(home, product))
                except FileNotFoundError:
                    continue
                except OSError:
                    status.complete = False
                    continue
                products[variant] = brain
                try:
                    names = conversation_names(brain, status)
                except OSError:
                    status.complete = False
                    continue
                index = self._titles.index_for_root(variant, root)
                titles[variant] = index.titles
                names, parents[variant] = _listing(brain, names, index, include_subagents)
                for name in names:
                    sid = f"{variant}:{name}"
                    # Only the visible, re-sanitized label is searchable. Reject
                    # definite misses before inspecting even the journal header.
                    sidebar = index.search_titles.get(name)
                    if needle and sidebar and needle not in sidebar:
                        continue
                    stat_stamp: tuple[int, ...] | None = None
                    missing = False
                    try:
                        st = _journal_stat(brain, name)
                    except (FileNotFoundError, PermissionError) as exc:
                        missing = isinstance(exc, FileNotFoundError)
                        if not missing:
                            status.complete = False
                        if (
                            needle
                            and not sidebar
                            and needle not in fallback_title(_SOURCE, sid, 0).lower()
                        ):
                            continue
                        try:
                            directory = os.stat(name, dir_fd=brain, follow_symlinks=False)
                            if not stat.S_ISDIR(directory.st_mode):
                                continue
                            rank_key = directory.st_mtime_ns
                        except FileNotFoundError:
                            continue
                        except OSError:
                            status.complete = False
                            rank_key = 0
                    except OSError:
                        continue
                    else:
                        rank_key = st.st_mtime_ns
                        stat_stamp = _journal_state(st)
                        if needle and not sidebar:
                            cached = self._cache_get((variant, name), stat_stamp)
                            if (
                                cached is not None
                                and cached["search_title"] is not None
                                and needle not in cached["search_title"]
                            ):
                                continue
                    candidates.append(
                        (rank_key, cursor_tie_breaker(sid), variant, name, stat_stamp, missing)
                    )

            candidates.sort(key=lambda item: (-item[0], item[1]))
            matched: list[tuple[int, str, SourceSession]] = []
            need = limit + 1 if limit is not None else None
            for rank_key, cid, variant, name, stat_stamp, missing in candidates:
                if cursor_key is not None and (-rank_key, cid) <= cursor_key:
                    continue
                product = _ROOTS[variant]
                path = home.joinpath(".gemini", product, "brain", name, *_LOG_DIR, _FILENAME)
                sidebar = titles[variant].get(name)
                if missing:
                    # The no-follow metadata walk already found ENOENT under a
                    # real folder. Don't open that route again for every page;
                    # never cache absence, and always recheck on selection.
                    found = SourceSession(
                        _SOURCE,
                        f"{variant}:{name}",
                        path,
                        sidebar_title=sidebar,
                        availability="metadata_only",
                        warnings=["antigravity_transcript_missing"],
                    )
                else:
                    found = self._materialize_browse(
                        products[variant], variant, name, path, stat_stamp, status, sidebar, needle
                    )
                    if found is None:
                        continue
                if parent := parents[variant].get(name):
                    found.kind = "subagent"
                    found.parent_source_id = f"{variant}:{parent}"
                if needle and not matches_query(found, needle):
                    continue
                matched.append((rank_key, cid, found))
                if need is not None and len(matched) >= need:
                    break

        has_more = False
        next_cursor: str | None = None
        if limit is not None and len(matched) > limit:
            has_more = True
            page_items = matched[:limit]
            next_cursor = encode_cursor(page_items[-1][0], page_items[-1][1])
        else:
            page_items = matched

        page_sessions = [row for _, _, row in page_items]
        total_count = (
            len(page_sessions) if (not needle and cursor is None and not has_more) else None
        )
        return SessionPage(
            sessions=page_sessions,
            complete=status.complete,
            has_more=has_more,
            next_cursor=next_cursor,
            total_count=total_count,
        )

    def resolve_sessions(
        self,
        session_ids: Sequence[str],
        *,
        include_subagents: bool = False,
        status: store.BrowseStatus | None = None,
        full_validation: bool = True,
    ) -> list[SourceSession]:
        by_variant: dict[str, list[str]] = {}
        for sid in dict.fromkeys(session_ids):
            variant, sep, name = sid.partition(":")
            if sep and variant in _ROOTS and _CONVERSATION_ID.fullmatch(name):
                by_variant.setdefault(variant, []).append(name)
        if not by_variant:
            return []
        # This is annotation, not expansion: resolve only the requested IDs.
        parents = self.child_links() if include_subagents and full_validation else {}
        home = Path.home()
        rows: list[SourceSession] = []
        with ExitStack() as stack:
            for variant, names in by_variant.items():
                product = _ROOTS[variant]
                components = (".gemini", product, "brain")
                try:
                    root, brain = stack.enter_context(_open_product(home, product))
                except FileNotFoundError:
                    continue
                except OSError:
                    if status is not None:
                        status.complete = False
                    continue
                index = self._titles.index_for_root(variant, root)
                titles = index.titles
                if include_subagents and not full_validation:
                    # A check mirrors the list, including metadata-only roles.
                    # Only full imports require journals at both ends of an edge.
                    try:
                        links = product_links(brain, conversation_names(brain, status), index)
                    except OSError:
                        if status is not None:
                            status.complete = False
                        continue
                    parents.update({f"{variant}:{k}": f"{variant}:{v}" for k, v in links.items()})
                for name in names:
                    try:
                        dir_stat = os.stat(name, dir_fd=brain, follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    except PermissionError:
                        if status is not None:
                            status.complete = False
                        continue
                    except OSError:
                        continue
                    if not stat.S_ISDIR(dir_stat.st_mode):
                        continue
                    path = home.joinpath(*components, name, *_LOG_DIR, _FILENAME)
                    if full_validation:
                        session = SourceSession(_SOURCE, f"{variant}:{name}", path)
                        found = _session_from_file(brain, name, session)
                        if (
                            status is not None
                            and found is not None
                            and found.availability == "unsupported"
                            and any(
                                w
                                in (
                                    "antigravity_transcript_unreadable",
                                    "antigravity_transcript_changed_during_read",
                                )
                                for w in found.warnings
                            )
                        ):
                            status.complete = False
                    else:
                        try:
                            stat_stamp = _journal_state(_journal_stat(brain, name))
                        except (FileNotFoundError, PermissionError):
                            stat_stamp = None
                        except OSError:
                            continue
                        found = self._materialize_browse(
                            brain, variant, name, path, stat_stamp, status, titles.get(name)
                        )
                    if found is not None:
                        found.sidebar_title = titles.get(name)
                        if parent := parents.get(found.source_id):
                            found.kind = "subagent"
                            found.parent_source_id = parent
                        rows.append(found)
        rows.sort(key=lambda row: (-row.updated_ts, row.source_id))
        return rows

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
        _, rows = self._discover(status=status, include_subagents=include_subagents)
        return sorted(rows, key=lambda row: (-row.updated_ts, row.source_id))

    def _discover(
        self,
        *,
        presence_only: bool = False,
        status: store.BrowseStatus | None = None,
        include_subagents: bool = False,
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
                with _open_product(home, product) as (root, brain):
                    if presence_only:
                        with os.scandir(brain):
                            return True, []
                    detected = True
                    names = conversation_names(brain, status)
                    index = self._titles.index_for_root(variant, root)
                    names, parents = _listing(brain, names, index, include_subagents)
                    for name in names:
                        # The same UUID may exist in multiple product roots.
                        session = SourceSession(
                            _SOURCE,
                            f"{variant}:{name}",
                            home.joinpath(*components, name, *_LOG_DIR, _FILENAME),
                        )
                        found = _session_from_file(brain, name, session)
                        if found is not None:
                            found.sidebar_title = index.titles.get(name)
                            if parent := parents.get(name):
                                found.kind = "subagent"
                                found.parent_source_id = f"{variant}:{parent}"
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
            frozenset(step.team_key for step in steps if step.team_key is not None),
        )

    def _events(self, steps: Sequence[_Step]) -> Iterator[SourceEvent]:
        results = {step.index: step for step in steps if step.kind == "GENERIC"}
        paired: dict[int, dict[str, Any]] = {}
        # The transcript keeps every inert record. Surface each reason once,
        # not once per call/progress update in a long journal.
        emitted: set[str] = set()

        def once(code: str) -> list[str]:
            if code in emitted:
                return []
            emitted.add(code)
            return [code]

        for step in steps:
            event_id = f"step:{step.index}"
            text = [step.content] if step.content else []
            warnings: list[str] = []
            if step.has_media:
                # URI/mime_type do not prove or contain a validated attachment.
                # Do not follow the URI or retain unverified media as content.
                warnings.extend(once(IMAGE_BLOB_MISSING))
            if step.kind == "USER_INPUT":
                yield SourceEvent(event_id, "user", ts=step.ts, text=text, warnings=warnings)
            elif step.kind == "PLANNER_RESPONSE":
                calls = [
                    {
                        "id": f"call_ag_{step.index}_{slot}",
                        "name": call["name"],
                        **({"arguments": call["args"]} if "args" in call else {}),
                    }
                    for slot, call in enumerate(step.calls)
                ]
                batch = [results.get(step.index + 1 + slot) for slot in range(len(calls))]
                # The observed journal assigns one contiguous step slot per
                # call, but can flush those results out of order. Only promote
                # complete, terminal batches to provider-visible tool history.
                # A name-only call still owns its slot. Never invent arguments
                # or shift a sibling into that slot; keep the whole batch inert.
                # Truncated tool fields can still *look* like valid dictionaries.
                # Neither partial arguments nor partial results prove a pair.
                if not calls or (
                    not step.ambiguous
                    and step.truncated <= {"content", "thinking"}
                    and all("arguments" in call for call in calls)
                    and all(
                        row is not None
                        and not row.ambiguous
                        and not row.truncated
                        and row.status in _TERMINAL_RESULTS
                        for row in batch
                    )
                ):
                    paired.update((step.index + 1 + slot, call) for slot, call in enumerate(calls))
                else:
                    yield SourceEvent(
                        event_id + ":unpaired-calls",
                        "source_provenance",
                        ts=step.ts,
                        raw_flags={"entry_type": "unpaired_tool_calls", "calls": calls},
                        warnings=once("antigravity_unpaired_tool_calls")
                        + (warnings if not text else []),
                    )
                    if not text:
                        # A tool-only step is already retained as provenance.
                        # Don't count a synthetic empty assistant as lost text.
                        continue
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
                    warnings.extend(once("antigravity_unpaired_tool_result"))
                    event_id += ":unpaired-result"
                    if step.update:
                        event_id += f":update:{step.update}"
                yield SourceEvent(
                    event_id,
                    "source_provenance",
                    ts=step.ts,
                    text=text,
                    raw_flags={
                        "entry_type": step.kind,
                        "status": step.status,
                        "error": step.error,
                        **({"exit_code": step.exit_code} if step.exit_code is not None else {}),
                    },
                    warnings=warnings,
                )

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]:
        # Hooks document a transcript, not a local memory or instructions store.
        return []
