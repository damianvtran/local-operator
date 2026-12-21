"""omp (oh-my-pi) adapter and shared Pi-family JSONL reader.

omp's JSONL is authoritative: ``session-index.db`` is stale and ``history.db``
only fills a few titles. Messages, metadata and compactions hang off a
``parentId`` tree. Pi restores the last tree entry; omp can instead restore
its captured active leaf when a later entry was written on another branch.
Follow the replayed cursor, not timestamps, and then apply omp's reset boundary.

Discovery uses omp's own resolver: ``PI_CODING_AGENT_DIR``, else
``PI_CONFIG_DIR`` (default ``~/.omp``) plus ``agent``, with
``OMP_PROFILE``/``PI_PROFILE`` selecting ``profiles/<name>/agent``. There is no
``OMP_HOME``.
"""

from __future__ import annotations

import base64
import errno
import hashlib
import json
import os
import re
import stat
import threading
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from io import TextIOWrapper
from pathlib import Path
from typing import Any, BinaryIO

from local_operator.harness.types import ImageContent
from local_operator.harness_import import store
from local_operator.harness_import.mapping import MAX_IMAGE_BYTES
from local_operator.harness_import.sources.base import (
    cursor_tie_breaker,
    decode_cursor,
    encode_cursor,
    json_list,
    json_object,
    json_text,
    matches_query,
    paginate_sessions,
    parse_ts,
)
from local_operator.harness_import.sources.children import linked_ids
from local_operator.harness_import.sources.pi_children import (
    EmbeddedSession,
    embedded_records,
    embedded_rows,
    run_parent,
)
from local_operator.harness_import.titles import (
    SOURCE_LABELS,
    topic_title,
    usable_title,
)
from local_operator.harness_import.types import (
    IMAGE_BLOB_MISSING,
    Availability,
    CompactionInfo,
    MemoryRecord,
    SessionPage,
    SourceEvent,
    SourceInfo,
    SourceKind,
    SourceSession,
)
from local_operator.media import (
    SUPPORTED_IMAGE_MIME_TYPES,
    image_structure_fault,
    sniff_image,
)

_MAX_RECORDS = 200_000
_BLOB_REF = re.compile(r"blob:sha256:([0-9a-f]{64})")
# The persisted TypeScript schema represents token counts as JS numbers.
_MAX_SAFE_TOKEN_COUNT = (1 << 53) - 1
_COMPACTION_METHODS = frozenset(
    {"remote", "snapcompact", "handoff", "soft", "spotlight", "shake", "smolscan"}
)
_PROVIDER_ARCHIVES = ("openaiRemoteCompaction", "anthropicCompaction", "snapcompact")


def default_pi_agent_dir() -> Path | None:
    """Recognise only the documented Pi default, not an alias of another store."""
    try:
        root = Path.home().resolve() / ".pi" / "agent"
        sessions = root / "sessions"
        if root.resolve() == root and sessions.resolve() == sessions:
            return root
    except (OSError, RuntimeError):
        pass
    return None


def resolve_agent_dir() -> Path:
    explicit = os.environ.get("PI_CODING_AGENT_DIR", "").strip()
    config_root = Path(os.environ.get("PI_CONFIG_DIR", "").strip() or "~/.omp").expanduser()
    profile = os.environ.get("OMP_PROFILE", "").strip() or os.environ.get("PI_PROFILE", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    return (config_root / "profiles" / profile if profile else config_root) / "agent"


def _shares_pi_sessions(root: Path) -> bool:
    pi = default_pi_agent_dir()
    try:
        return pi is not None and (root / "sessions").resolve() == pi / "sessions"
    except (OSError, RuntimeError):
        return False


def _session_files(
    agent_dir: Path, *, pi: bool, status: store.BrowseStatus | None = None
) -> Iterator[Path]:
    sessions = agent_dir / "sessions"
    if status is not None:
        candidates = (
            p
            for p in status.files(sessions, subdirs=("*",) if pi else None)
            if p.suffix == ".jsonl"
        )
    else:
        candidates = sessions.glob("*/*.jsonl") if pi else sessions.rglob("*.jsonl")
    for path in sorted(candidates):
        if path.name.startswith(".") or not store.is_confined(sessions, path):
            continue
        if path.is_file():
            yield path


@contextmanager
def _journal(root: Path, path: Path) -> Iterator[tuple[TextIOWrapper, BinaryIO]]:
    parts = path.relative_to(root / "sessions").parts
    with store.open_source_file(root / "sessions", *parts[:-1], name=parts[-1]) as handle:
        if os.fstat(handle.fileno()).st_size > store.MAX_SOURCE_BYTES:
            raise ValueError(f"source exceeds the {store.MAX_SOURCE_BYTES} byte import cap")
        with TextIOWrapper(handle, encoding="utf-8", errors="replace") as stream:
            yield stream, handle


def _may_embed(handle: BinaryIO, size: int) -> bool:
    """Rule out absent Pi agents without decoding every unrelated journal.

    The tool name must occur literally or via a JSON Unicode escape. Carry
    overlap across chunks, and treat escapes as a reason to parse, not skip.
    """
    marker = b'"subagent"'
    tail = b""
    while size:
        chunk = handle.read(min(size, store.FINGERPRINT_PREFIX))
        if not chunk:
            raise ValueError("source changed while scanning")
        size -= len(chunk)
        data = tail + chunk
        if marker in data or b"\\u" in data:
            return True
        tail = data[-len(marker) :]
    return False


def _read_header(
    path: Path,
    *,
    pi: bool,
    prefer_pi: bool = False,
    stream: TextIOWrapper | None = None,
    prefix: list[dict[str, Any]] | None = None,
    stats: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    records = (
        store.iter_jsonl_stream(stream, stats=stats)
        if stream is not None
        else store.iter_jsonl(path)
    )
    for number, record in records:
        header = record.get("type") == "session"
        pi_v3 = number == 1 and header and record.get("version") == 3 and bool(_entry_id(record))
        if (pi and not pi_v3) or (prefer_pi and pi_v3):
            return None
        if header:
            return record
        # omp's fixed-width title slot can precede the session header.
        if number > 64:
            return None
        if prefix is not None:
            prefix.append(record)
    return None


@dataclass(slots=True, kw_only=True)
class _JournalSession(SourceSession):
    """Keep the enumerated link private; never open a path supplied by a header."""

    header_parent: str | None = field(repr=False)
    launcher: _JournalSession | None = field(default=None, repr=False, compare=False)


def _entry_id(record: dict[str, Any]) -> str:
    rid = record.get("id")
    return rid if isinstance(rid, str) else ""


def _omp_leaf(entries: list[dict[str, Any]], indexed: dict[str, dict[str, Any]]) -> str | None:
    # oh-my-pi 6db4edd2, session-entries.ts:572–596. Missing means
    # self-selection; an explicit null clears the leaf. When a captured leaf
    # no longer exists, fall back only to a row that originally selected itself.
    if not entries:
        return None
    last = entries[-1]
    leaf = last.get("activeLeafId", _entry_id(last))
    if leaf is None or (isinstance(leaf, str) and leaf in indexed):
        return leaf
    for entry in reversed(entries):
        rid = _entry_id(entry)
        if entry.get("activeLeafId", rid) == rid:
            return rid
    return None


def _path_ids(parents: dict[str, str | None], leaf: str | None) -> tuple[list[str], bool]:
    path: list[str] = []
    seen: set[str] = set()
    cursor: str | None = leaf
    while cursor and cursor in parents and cursor not in seen:
        path.append(cursor)
        seen.add(cursor)
        cursor = parents[cursor]
    return path[::-1], bool(cursor)


def _parent_id(record: dict[str, Any]) -> str | None:
    parent = record.get("parentId")
    return parent if isinstance(parent, str) and parent else None


class _BranchTopics:
    """Propagate only a bounded heading, not messages, along observed parent links."""

    def __init__(self, pi: bool) -> None:
        self.pi = pi
        self.topics: dict[str, str] = {}
        self.leaf: str | None = None
        self.last_self_selected = ""

    def observe(self, record: dict[str, Any], sid: str) -> None:
        rid = _entry_id(record)
        kind = record.get("type")
        if not rid or kind == "session" or (not self.pi and kind == "title"):
            return
        # A reset, explicit null cursor, or jump to another branch must not
        # advertise a cleared or off-branch request in the session picker.
        leaf = rid if self.pi else record.get("activeLeafId", rid)
        self.leaf = leaf if isinstance(leaf, str) else None
        if leaf == rid:
            self.last_self_selected = rid
        topic = self.topics.get(_parent_id(record) or "", "")
        if kind == "reset_boundary":
            topic = ""
        if not topic and kind == "message":
            message = json_object(record.get("message"))
            if message.get("role") == "user":
                content = message.get("content")
                if isinstance(content, list):
                    content = "\n".join(
                        block if isinstance(block, str) else block["text"]
                        for block in content
                        if isinstance(block, str)
                        or (
                            isinstance(block, dict)
                            and block.get("type") == "text"
                            and isinstance(block.get("text"), str)
                        )
                    )
                if isinstance(content, str):
                    topic = topic_title(content, sid)
        self.topics[rid] = topic

    @property
    def heading(self) -> str:
        if self.leaf is None:
            return ""
        # Same missing-cursor fallback as _omp_leaf; an explicit null stays clear.
        return self.topics.get(self.leaf, self.topics.get(self.last_self_selected, ""))


def _metadata(
    path: Path, *, pi: bool, stream: TextIOWrapper | None = None, stamp: tuple[int, ...] = ()
) -> dict[str, Any]:
    """Light scan for listing: title, model, counts, timestamps, parent."""
    result = {
        "title": None,
        "title_source": None,
        "model": None,
        "messages": 0,
        "compactions": 0,
        "created": 0.0,
        "updated": 0.0,
        "parent": None,
        "header": {},
    }
    parents: dict[str, str | None] = {}
    models: dict[str, str] = {}
    leaf = ""
    topics = _BranchTopics(pi)
    sid = path.stem
    embedded: dict[str, list[EmbeddedSession]] = {}
    ambiguous = False
    stats: dict[str, int] = {}
    records = (
        store.iter_jsonl_stream(stream, stats=stats)
        if stream is not None
        else store.iter_jsonl(path)
    )
    position = 0
    for ordinal, record in records:
        start = position
        if pi and stamp and stream is not None:
            # A text seek cookie points to the next decoded entry even when the
            # reader buffered later lines. Only embedded results retain it.
            position = stream.tell()
        kind = record.get("type")
        if kind == "session" and not result["header"]:
            sid = str(record.get("id") or path.stem)
            result["header"] = record
            result["created"] = parse_ts(record.get("timestamp"))
            result["parent"] = record.get("parentSession")
            result["updated"] = max(result["updated"], parse_ts(record.get("timestamp")))
            continue
        topics.observe(record, sid)
        rid = _entry_id(record)
        if pi and rid:
            if rid in parents or kind == "session":
                ambiguous = True
            parents[rid] = _parent_id(record)
            leaf = rid
        if pi and kind == "session_info":
            name = record.get("name")
            result["title"] = (name.strip() or None) if isinstance(name, str) else None
        if not pi and kind in ("title", "title_change"):
            value = record.get("title")
            if isinstance(value, str) and value.strip():
                result["title"] = value.strip()
                result["title_source"] = record.get("source")
                result["updated"] = max(result["updated"], parse_ts(record.get("timestamp")))
            continue
        if kind == "model_change":
            model = record.get("modelId" if pi else "model")
            if isinstance(model, str) and model:
                if pi:
                    models[rid] = model
                else:
                    result["model"] = model
        if kind == "message":
            message = json_object(record.get("message"))
            role = message.get("role")
            if role in ("user", "assistant"):
                result["messages"] += 1
            if role == "toolResult":
                result["messages"] += 1
                if pi and stamp and rid and message.get("toolName") == "subagent":
                    cwd = result["header"].get("cwd")
                    embedded[rid] = list(
                        embedded_rows(
                            message,
                            path=path,
                            stamp=stamp,
                            position=start,
                            parent=sid,
                            entry=rid,
                            ts=parse_ts(record.get("timestamp")),
                            cwd=cwd if isinstance(cwd, str) else None,
                        )
                    )
        elif not pi and kind == "custom_message":
            if record.get("attribution") == "user":
                result["messages"] += 1
        elif kind == "compaction":
            result["compactions"] += 1
        result["updated"] = max(result["updated"], parse_ts(record.get("timestamp")))
        if ordinal > _MAX_RECORDS:
            ambiguous = True
            break
    result["topic"] = topics.heading
    if pi and (models or embedded):
        active, broken = _path_ids(parents, leaf)
        result["model"] = next((models[rid] for rid in reversed(active) if rid in models), None)
        # A capped prefix, contradictory IDs or broken ancestry cannot prove
        # which tool results were on the selected Pi branch.
        if embedded and not ambiguous and not broken and not stats.get("skipped_lines"):
            result["embedded"] = [row for rid in active for row in embedded.get(rid, ())]
    return result


def _worst_availability(rows: list[SourceSession]) -> Availability:
    if any(row.availability == "full" for row in rows):
        return "full"
    if any(row.availability == "metadata_only" for row in rows):
        return "metadata_only"
    return "unsupported"


def encode_cwd(cwd: str) -> str:
    """omp's ``--private-tmp--`` form for an absolute cwd.

    Used for MATCHING rather than decoding: the encoding maps both ``/`` and a
    literal ``-`` to ``-``, so a decoded path can never be trusted to equal the
    original (``/tmp/synthetic-omp`` would decode as ``/tmp/synthetic/omp``).
    Encoding the selected sessions' real cwds avoids guessing.
    """
    return "--" + cwd.strip("/").replace("/", "-") + "--"


class _BlobReader:
    def __init__(self, root: Path):
        self.root = root
        # A tiny journal of repeated refs must not expand without limit. Reuse
        # the source body budget for aggregate blob bytes, even mismatched ones.
        self.remaining = store.MAX_SOURCE_BYTES

    def read(self, digest: str) -> bytes:
        raw = store.read_agent_file(
            self.root, digest, subdirectory="blobs", limit=min(MAX_IMAGE_BYTES, self.remaining)
        )
        self.remaining -= len(raw)
        return raw


def _image(block: dict[str, Any], blobs: _BlobReader) -> tuple[ImageContent | None, str]:
    """Decode documented image blocks, never fetch a path or a URL."""
    data = block.get("data")
    mime = block.get("mimeType") or block.get("mime_type")
    if not isinstance(data, str) or not data:
        return None, "image_inline_invalid"
    if mime is not None and (not isinstance(mime, str) or mime not in SUPPORTED_IMAGE_MIME_TYPES):
        return None, "image_mime_unsupported"
    ref = _BLOB_REF.fullmatch(data)
    if ref is not None:
        digest = ref[1]
        try:
            raw = blobs.read(digest)
        except FileNotFoundError:
            return None, IMAGE_BLOB_MISSING
        except store.AgentFileTooLarge:
            return None, "image_blob_over_import_cap"
        except OSError:
            return None, "image_blob_unreadable"
        if hashlib.sha256(raw).hexdigest() != digest:
            return None, "image_blob_sha256_mismatch"
    else:
        # JPEG is the one supported inline encoding with a slash prefix.
        # Check its decoded image signature below, not just the prefix.
        if (
            ":" in data
            or data.startswith("\\")
            or (data.startswith("/") and not data.startswith("/9j/"))
        ):
            return None, "unsupported_image_reference"
        try:
            raw = base64.b64decode(data, validate=True)
        except (ValueError, TypeError):
            return None, "image_inline_invalid"
        if len(raw) > MAX_IMAGE_BYTES:
            return None, "image_inline_over_import_cap"
    info = sniff_image(raw)
    if (
        info is None
        or info.mime_type not in SUPPORTED_IMAGE_MIME_TYPES
        or (mime and mime != info.mime_type)
    ):
        return None, "image_payload_mime_mismatch"
    # A matching digest only authenticates the bytes named by the journal.
    # Validate the actual container before making those bytes native history.
    if image_structure_fault(raw, info) is not None:
        return None, "image_payload_structure_invalid"
    return (
        ImageContent(
            data=base64.b64encode(raw).decode("ascii") if ref else data,
            mime_type=info.mime_type,
        ),
        "",
    )


def _compaction_event(
    record: dict[str, Any], rid: str, parent: str | None, ts: float, *, pi: bool
) -> SourceEvent:
    summary = record.get("summary")
    first_kept = record.get("firstKeptEntryId")
    tokens = record.get("tokensBefore")
    # Extension details and provider snapshots can carry whole histories,
    # including media locators, inline bytes and signatures. Project a closed,
    # fixed-size set of scalars instead of redacting and copying opaque trees.
    preserve: dict[str, Any] = {}
    artifact: dict[str, Any] = {}
    method = record.get("method")
    if isinstance(method, str) and method in _COMPACTION_METHODS:
        artifact["method"] = method
    after = record.get("tokensAfter")
    if type(after) is int and 0 <= after <= _MAX_SAFE_TOKEN_COUNT:
        artifact["tokensAfter"] = after
    for flag in ("fromExtension", "fromHook"):
        if type(record.get(flag)) is bool:
            artifact[flag] = record[flag]
    if artifact:
        preserve["artifact_metadata"] = artifact
    foreign = json_object(record.get("preserveData"))
    archives = [key for key in _PROVIDER_ARCHIVES if key in foreign]
    warnings = []
    if record.get("systemMessage"):
        warnings.append("source_compaction_system_checkpoint_omitted")
    if archives:
        preserve["omitted_archives"] = archives
        warnings.append("source_compaction_archive_provenance_only")
    return SourceEvent(
        source_event_id=rid or f"compaction:{ts}",
        parent_source_event_id=parent,
        ts=ts,
        kind="compaction",
        compaction=CompactionInfo(
            # Both upstream schemas require the canonical summary. Do not
            # promote optional display/provider metadata into replay text.
            summary=summary if isinstance(summary, str) else "",
            first_kept_source_id=first_kept if isinstance(first_kept, str) else None,
            tokens_before=(
                tokens if type(tokens) is int and 0 <= tokens <= _MAX_SAFE_TOKEN_COUNT else 0
            ),
            preserve_data=preserve,
            summary_source_id=rid or None,
            retain_none=(bool(rid) and first_kept == rid) or (not pi and first_kept == ""),
        ),
        warnings=warnings,
    )


def _file_stamp(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _decode_jsonl_lines(lines: Sequence[bytes]) -> Iterator[tuple[int, dict[str, Any]]]:
    for number, raw in enumerate(lines, 1):
        if len(raw) > store.MAX_LINE_BYTES:
            continue
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        try:
            value = json.loads(text)
        except ValueError:
            continue
        if isinstance(value, dict):
            yield number, value


def _quick_browse_meta(
    path: Path,
    *,
    pi: bool,
    prefer_pi: bool,
    handle: BinaryIO | None = None,
    file_size: int | None = None,
) -> dict[str, Any] | None:
    """Single-pass head/tail browse metadata; exact counts when file <= 96 KiB."""
    with ExitStack() as stack:
        if handle is None:
            handle = stack.enter_context(path.open("rb"))
        st = os.fstat(handle.fileno())
        size = st.st_size if file_size is None else file_size
        if size > store.MAX_SOURCE_BYTES:
            raise ValueError(f"source exceeds the {store.MAX_SOURCE_BYTES} byte import cap")
        head_lines, tail_lines, covered = store.read_head_tail_lines(
            handle, file_size=size, head_bytes=65_536, tail_bytes=32_768
        )
        header: dict[str, Any] | None = None
        slot_title: str | None = None
        for number, record in _decode_jsonl_lines(head_lines):
            is_header = record.get("type") == "session"
            pi_v3 = (
                number == 1 and is_header and record.get("version") == 3 and bool(_entry_id(record))
            )
            if (pi and not pi_v3) or (prefer_pi and pi_v3):
                return None
            if is_header:
                header = record
                break
            # omp rewrites the 256-byte v1 slot in place, before the header.
            # A sampled title_change can predate a rename hidden in the gap.
            if (
                not covered
                and not pi
                and number == 1
                and len(head_lines[0]) == 256
                and record.get("type") == "title"
                and record.get("v") == 1
            ):
                value = record.get("title")
                if isinstance(value, str):
                    slot_title = value.strip()
            if number > 64:
                return None
        if header is None:
            return None

        title: str | None = None
        model: str | None = None
        created = parse_ts(header.get("timestamp"))
        updated = created
        parent = header.get("parentSession")
        cwd = header.get("cwd") if isinstance(header.get("cwd"), str) else None
        sid = str(header.get("id") or path.stem)

        if covered:
            topics = _BranchTopics(pi)
            messages = 0
            compactions = 0
            parents: dict[str, str | None] = {}
            models: dict[str, str] = {}
            leaf = ""
            header_seen = False
            for ordinal, record in _decode_jsonl_lines(head_lines):
                kind = record.get("type")
                if kind == "session" and not header_seen:
                    header_seen = True
                    updated = max(updated, parse_ts(record.get("timestamp")))
                    continue
                topics.observe(record, sid)
                rid = _entry_id(record)
                if pi and rid:
                    parents[rid] = _parent_id(record)
                    leaf = rid
                if pi and kind == "session_info":
                    name = record.get("name")
                    title = (name.strip() or None) if isinstance(name, str) else None
                if not pi and kind in ("title", "title_change"):
                    value = record.get("title")
                    if isinstance(value, str) and value.strip():
                        title = value.strip()
                        updated = max(updated, parse_ts(record.get("timestamp")))
                    continue
                if kind == "model_change":
                    m = record.get("modelId" if pi else "model")
                    if isinstance(m, str) and m:
                        if pi:
                            models[rid] = m
                        else:
                            model = m
                if kind == "message":
                    message = json_object(record.get("message"))
                    role = message.get("role")
                    if role in ("user", "assistant", "toolResult"):
                        messages += 1
                elif not pi and kind == "custom_message":
                    if record.get("attribution") == "user":
                        messages += 1
                elif kind == "compaction":
                    compactions += 1
                updated = max(updated, parse_ts(record.get("timestamp")))
                if ordinal > _MAX_RECORDS:
                    break
            if pi and models:
                active, _ = _path_ids(parents, leaf)
                model = next((models[rid] for rid in reversed(active) if rid in models), None)
            return {
                "id": sid,
                "cwd": cwd,
                "title": title,
                "topic": topics.heading,
                "model": model,
                "messages": messages,
                "compactions": compactions,
                "created": created or updated,
                "updated": updated,
                "parent": parent,
            }

        # A gap can hide a reset, the final leaf, or a cursor's target. Only
        # explicit names survive sampling; never infer a branch from two windows.
        for chunk in (head_lines, tail_lines):
            for _number, record in _decode_jsonl_lines(chunk):
                kind = record.get("type")
                if pi and kind == "session_info":
                    name = record.get("name")
                    title = (name.strip() or None) if isinstance(name, str) else None
                elif not pi and kind in ("title", "title_change"):
                    value = record.get("title")
                    if isinstance(value, str) and value.strip():
                        title = value.strip()
                elif kind == "model_change":
                    m = record.get("modelId" if pi else "model")
                    if isinstance(m, str) and m:
                        model = m
                updated = max(updated, parse_ts(record.get("timestamp")))
        if not updated:
            updated = st.st_mtime
        return {
            "id": sid,
            "cwd": cwd,
            "title": slot_title if usable_title(slot_title, sid) else title,
            "model": model,
            "messages": None,
            "compactions": 0,
            "created": created or updated,
            "updated": updated,
            "parent": parent,
        }


def _browse_meta_bytes(path: Path, meta: dict[str, Any] | None) -> int:
    base = len(bytes(path)) + 128
    if meta is None:
        return base
    return (
        base
        + len(str(meta.get("id") or ""))
        + len(str(meta.get("title") or "").encode("utf-8", errors="ignore"))
        + len(str(meta.get("topic") or "").encode("utf-8"))
        + len(str(meta.get("cwd") or ""))
        + len(str(meta.get("model") or ""))
        + len(str(meta.get("parent") or ""))
        + sum(
            len(row.source_id)
            + len(row.topic.encode("utf-8"))
            + len(row.model or "")
            + 128
            + len(row.slots) * 8
            for row in meta.get("embedded", ())
        )
    )


class PiFamilyAdapter:
    source: SourceKind
    label: str

    def __init__(self) -> None:
        self._browse_lock = threading.Lock()
        self._browse_cache: dict[Path, tuple[tuple[int, ...], bool, dict[str, Any] | None]] = {}
        self._browse_cache_bytes = 0

    def _agent_dir(self) -> Path | None:
        raise NotImplementedError

    def _cache_evict(self, path: Path) -> None:
        with self._browse_lock:
            old = self._browse_cache.pop(path, None)
            if old is not None:
                self._browse_cache_bytes = max(
                    0, self._browse_cache_bytes - _browse_meta_bytes(path, old[2])
                )

    def _cache_put(
        self, path: Path, stamp: tuple[int, ...], prefer_pi: bool, meta: dict[str, Any] | None
    ) -> None:
        size = _browse_meta_bytes(path, meta)
        if size > store.MAX_LINE_BYTES:
            return
        with self._browse_lock:
            old = self._browse_cache.pop(path, None)
            if old is not None:
                self._browse_cache_bytes = max(
                    0, self._browse_cache_bytes - _browse_meta_bytes(path, old[2])
                )
            while self._browse_cache and self._browse_cache_bytes + size > store.MAX_LINE_BYTES:
                evicted = next(iter(self._browse_cache))
                evicted_val = self._browse_cache.pop(evicted)
                self._browse_cache_bytes = max(
                    0, self._browse_cache_bytes - _browse_meta_bytes(evicted, evicted_val[2])
                )
            self._browse_cache[path] = (stamp, prefer_pi, meta)
            self._browse_cache_bytes += size

    def _scan_browse_candidates(
        self,
        sessions_dir: Path,
        *,
        pi: bool,
        include_subagents: bool,
        status: store.BrowseStatus,
    ) -> list[tuple[int, str, tuple[str, ...], Path, tuple[int, ...]]]:
        """Confined os.scandir walk; skips omp artifact subtrees unless include_subagents."""
        candidates: list[tuple[int, str, tuple[str, ...], Path, tuple[int, ...]]] = []
        if os.scandir not in os.supports_fd:
            # Fallback to status.files if fd scandir unavailable.
            for path in _session_files(
                sessions_dir.parent, pi=pi and not include_subagents, status=status
            ):
                rel = path.relative_to(sessions_dir)
                if not include_subagents and len(rel.parts) > 2:
                    continue
                if pi and len(rel.parts) != 2 and (len(rel.parts) < 5 or not run_parent(path)):
                    continue
                try:
                    st = os.stat(path, follow_symlinks=False)
                except OSError:
                    status.complete = False
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                candidates.append(
                    (st.st_mtime_ns, rel.as_posix(), rel.parts, path, _file_stamp(st))
                )
            return candidates

        def walk(dir_fd: int, rel_parts: tuple[str, ...], dir_path: Path) -> None:
            depth = len(rel_parts)
            try:
                with os.scandir(dir_fd) as entries:
                    entry_list = list(entries)
                siblings = (
                    {entry.name for entry in entry_list} if pi and include_subagents else set()
                )
            except OSError:
                status.complete = False
                return
            for entry in entry_list:
                name = entry.name
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError:
                    status.complete = False
                    continue
                if is_dir:
                    if not include_subagents and depth >= 1:
                        # Ordinary browsing never descends into run artifacts.
                        continue
                    if pi and depth >= 1:
                        # Each nested launcher introduces a new stem/runId/run-N trio.
                        if depth % 3 == 0 and not re.fullmatch(r"run-[0-9]+", name):
                            continue
                        if depth % 3 == 1 and f"{name}.jsonl" not in siblings:
                            continue
                    try:
                        with store.open_source_directory(dir_fd, name) as child_fd:
                            walk(child_fd, (*rel_parts, name), dir_path / name)
                    except ValueError:
                        status.complete = False
                    except OSError as exc:
                        if exc.errno not in (errno.ENOENT, errno.ELOOP, errno.ENOTDIR):
                            status.complete = False
                    continue
                if name.startswith(".") or not name.endswith(".jsonl"):
                    continue
                if pi and depth != 1 and (depth % 3 != 1 or name != "session.jsonl"):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    status.complete = False
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                parts = (*rel_parts, name)
                candidates.append(
                    (st.st_mtime_ns, "/".join(parts), parts, dir_path / name, _file_stamp(st))
                )

        try:
            with store.open_source_directory(sessions_dir) as root_fd:
                walk(root_fd, (), sessions_dir)
        except FileNotFoundError:
            return []
        except OSError as exc:
            if exc.errno != errno.ELOOP:
                status.complete = False
            return []
        return candidates

    def _row_from_meta(
        self,
        path: Path,
        root: Path,
        meta: dict[str, Any],
        *,
        known_ids: dict[str, str],
    ) -> tuple[_JournalSession, str | None]:
        parent = meta.get("parent")
        nested = _is_nested(path, root)
        fork_parent: str | None = None
        fork_parent_path: str | None = None
        if not nested and isinstance(parent, str) and Path(parent).is_absolute():
            fork_parent_path = os.path.normpath(parent)
            fork_parent = known_ids.get(fork_parent_path)
        row = _JournalSession(
            source=self.source,
            source_id=str(meta["id"]),
            header_parent=parent,
            path=path,
            fork_parent_source_id=fork_parent,
            title=meta.get("title"),
            topic=meta.get("topic") or "",
            cwd=meta.get("cwd"),
            created_ts=meta.get("created") or float(meta.get("updated") or 0.0),
            updated_ts=meta.get("updated") or 0.0,
            message_count=meta.get("messages"),
            compaction_count=meta.get("compactions") or 0,
            kind="subagent" if nested else "conversation",
            availability="full",
            model=meta.get("model"),
        )
        return row, fork_parent_path

    def _family_meta(
        self,
        root: Path,
        path: Path,
        stamp: tuple[int, ...],
        *,
        pi: bool,
        prefer_pi: bool,
        wanted: set[str] | None,
        full_validation: bool,
    ) -> dict[str, Any] | None:
        with _journal(root, path) as (stream, handle):
            if _file_stamp(os.fstat(stream.fileno())) != stamp:
                raise ValueError("source changed while scanning")
            with self._browse_lock:
                cached = self._browse_cache.get(path)
            if cached and cached[:2] == (stamp, prefer_pi) and cached[2] is not None:
                meta = cached[2]
                selected = wanted is None or meta["id"] in wanted
                # Ordinary browse rows can have guessed file-stem IDs. Only
                # reuse a relationship from a verified family header.
                if meta.get("family_header") and (
                    not selected or not full_validation or meta.get("validated")
                ):
                    return meta

            header = _read_header(path, pi=pi, prefer_pi=prefer_pi, stream=stream)
            if not header or not (sid := _entry_id(header)):
                return None
            parent = header.get("parentSession")
            if _is_nested(path, root) and (pi or parent is not None):
                # A launcher is a sibling of the artifact directory at *each*
                # level, not just any known session named by parentSession.
                # Preserve dotted stems and never resolve a supplied path.
                launcher = (
                    run_parent(path) if pi else path.parent.with_name(path.parent.name + ".jsonl")
                )
                if launcher is None or parent != os.path.abspath(launcher):
                    return None
            selected = wanted is None or sid in wanted
            if not pi and not selected:
                if _file_stamp(os.fstat(stream.fileno())) != stamp:
                    raise ValueError("source changed while scanning")
                return {"id": sid, "parent": parent}

            stream.seek(0)
            may_embed = pi and _may_embed(handle, stamp[2])
            stream.seek(0)
            if may_embed or (selected and full_validation):
                meta = _metadata(path, pi=pi, stream=stream, stamp=stamp if may_embed else ())
                meta.pop("header", None)
                meta["validated"] = True
            else:
                meta = _quick_browse_meta(path, pi=pi, prefer_pi=prefer_pi, handle=handle) or {}
            meta.update(
                id=sid,
                parent=parent,
                cwd=header.get("cwd") if isinstance(header.get("cwd"), str) else None,
            )
            if _file_stamp(os.fstat(stream.fileno())) != stamp:
                raise ValueError("source changed while scanning")
            meta["family_header"] = True
            self._cache_put(path, stamp, prefer_pi, meta)
            return meta

    def _family_rows(
        self,
        *,
        status: store.BrowseStatus,
        wanted: set[str] | None = None,
        full_validation: bool = True,
    ) -> list[SourceSession]:
        """Opt-in inventory. No source-provided path is ever opened.

        An empty wanted set is the link-only pass: omp needs just headers.
        Pi can embed children anywhere, including a gap invisible to head/tail
        sampling. Cache only metadata and seek cookies, tied to the opened file.
        """
        root = self._agent_dir()
        if root is None:
            return []
        pi = self.source == "pi"
        shared = not pi and _shares_pi_sessions(root)
        files = self._scan_browse_candidates(
            root / "sessions", pi=pi, include_subagents=True, status=status
        )
        rows: list[SourceSession] = []
        paths: dict[str, _JournalSession] = {}
        for _, _, parts, path, stamp in sorted(files, key=lambda item: item[1]):
            try:
                meta = self._family_meta(
                    root,
                    path,
                    stamp,
                    pi=pi,
                    prefer_pi=shared and len(parts) == 2,
                    wanted=wanted,
                    full_validation=full_validation,
                )
            except (OSError, ValueError, RecursionError):
                status.complete = False
                continue
            if meta is None:
                continue
            journal, _ = self._row_from_meta(path, root, meta, known_ids={})
            paths[os.path.abspath(path)] = journal
            rows.append(journal)
            # Per-request objects: neither service mutations nor caller changes
            # to public rows may alter a cached slot's identity or ancestry.
            rows.extend(
                replace(child, warnings=[], alternate_paths=[])
                for child in meta.get("embedded", ())
            )

        counts = Counter(row.source_id for row in rows)
        roots: list[str] = []
        links: dict[str, str] = {}
        for row in rows:
            sid = row.source_id
            if counts[sid] != 1:
                continue
            parent_id = row.parent_source_id
            if isinstance(row, _JournalSession) and isinstance(row.header_parent, str):
                launcher = paths.get(row.header_parent)
                if launcher is not None:
                    parent_id = launcher.source_id
                    if row.kind == "subagent":
                        row.launcher = launcher
            if row.kind == "conversation":
                roots.append(sid)
                row.fork_parent_source_id = parent_id
            elif parent_id and counts[parent_id] == 1:
                links[sid] = parent_id
        # Reachability discards cycles and whole chains rooted at an unknown
        # or ambiguous launcher, not just the edge with the bad reference.
        verified = set(linked_ids(roots, links))
        result: list[SourceSession] = []
        for row in rows:
            sid = row.source_id
            if sid in verified:
                row.parent_source_id = links.get(sid)
            elif (
                pi
                or shared
                or counts[sid] != 1
                or not isinstance(row, _JournalSession)
                or row.header_parent is not None
            ):
                continue
            # Historical standalone omp artifacts are still individually
            # browseable, but without a verified edge never follow a selection.
            result.append(row)
        return result

    def child_links(self) -> dict[str, str]:
        return {
            row.source_id: row.parent_source_id
            for row in self._family_rows(status=store.BrowseStatus(), wanted=set())
            if row.parent_source_id
        }

    def browse_page(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        query: str | None = None,
        include_subagents: bool = False,
        status: store.BrowseStatus | None = None,
    ) -> SessionPage:
        if include_subagents:
            status = status or store.BrowseStatus()
            rows = self._family_rows(status=status, full_validation=False)
            return paginate_sessions(
                rows, limit=limit, cursor=cursor, query=query, complete=status.complete
            )
        cursor_key: tuple[int, str] | None = None
        if cursor is not None:
            ck, cid = decode_cursor(cursor)
            cursor_key = (-ck, cid)
        needle = (query or "").strip().lower()
        status = status or store.BrowseStatus()
        root = self._agent_dir()
        if root is None:
            return SessionPage(
                [],
                complete=status.complete,
                total_count=0 if (not needle and cursor is None) else None,
            )
        sessions_dir = root / "sessions"
        pi = self.source == "pi"
        shared = not pi and _shares_pi_sessions(root)
        candidates = self._scan_browse_candidates(
            sessions_dir, pi=pi, include_subagents=include_subagents, status=status
        )
        ranked_candidates = [
            (mtime_ns, cursor_tie_breaker(rel_posix), rel_parts, path, stamp)
            for mtime_ns, rel_posix, rel_parts, path, stamp in candidates
        ]
        ranked_candidates.sort(key=lambda item: (-item[0], item[1]))

        with self._browse_lock:
            known_ids = {
                os.path.abspath(p): str(val[2]["id"])
                for p, val in self._browse_cache.items()
                if val[2] is not None
            }

        matched: list[tuple[int, str, SourceSession]] = []
        fork_refs: list[tuple[SourceSession, str]] = []
        need = limit + 1 if limit is not None else None
        for mtime_ns, cid, rel_parts, path, stamp in ranked_candidates:
            if not rel_parts:
                continue
            if cursor_key is not None and (-mtime_ns, cid) <= cursor_key:
                continue
            parent_parts, filename = rel_parts[:-1], rel_parts[-1]
            prefer_pi = shared and len(rel_parts) == 2

            meta_loaded = False
            meta: dict[str, Any] | None = None
            with self._browse_lock:
                cached = self._browse_cache.get(path)
                if cached is not None and cached[0] == stamp and cached[1] == prefer_pi:
                    meta = cached[2]
                    meta_loaded = True
            if meta_loaded:
                # Re-verify directory confinement & non-symlink before trusting cache.
                hit_ok = False
                try:
                    with store.open_source_directory(sessions_dir, *parent_parts) as dir_fd:
                        cur = os.stat(filename, dir_fd=dir_fd, follow_symlinks=False)
                        hit_ok = stat.S_ISREG(cur.st_mode) and _file_stamp(cur) == stamp
                except (OSError, ValueError):
                    hit_ok = False
                if not hit_ok:
                    self._cache_evict(path)
                    meta_loaded = False

            row: SourceSession | None = None
            fork_path: str | None = None
            if not meta_loaded:
                try:
                    with store.open_source_file(
                        sessions_dir, *parent_parts, name=filename
                    ) as handle:
                        opened_st = os.fstat(handle.fileno())
                        opened_stamp = _file_stamp(opened_st)
                        meta = _quick_browse_meta(
                            path,
                            pi=pi,
                            prefer_pi=prefer_pi,
                            handle=handle,
                            file_size=opened_st.st_size,
                        )
                        if _file_stamp(os.fstat(handle.fileno())) == opened_stamp:
                            self._cache_put(path, opened_stamp, prefer_pi, meta)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOENT):
                        continue
                    status.complete = False
                    row = SourceSession(
                        source=self.source,
                        source_id=f"unreadable:{path.name}",
                        path=path,
                        availability="unsupported",
                        warnings=[f"source unreadable: {exc}"],
                    )
                except ValueError as exc:
                    status.complete = False
                    row = SourceSession(
                        source=self.source,
                        source_id=f"unreadable:{path.name}",
                        path=path,
                        availability="unsupported",
                        warnings=[f"source unreadable: {exc}"],
                    )

            if row is None:
                if meta is None:
                    continue
                row, fork_path = self._row_from_meta(path, root, meta, known_ids=known_ids)
                known_ids[os.path.abspath(path)] = row.source_id
                if fork_path is not None:
                    fork_refs.append((row, fork_path))

            if needle and not matches_query(row, needle):
                continue
            matched.append((mtime_ns, cid, row))
            if need is not None and len(matched) >= need:
                break

        for row, fork_path in fork_refs:
            if row.fork_parent_source_id is None:
                row.fork_parent_source_id = known_ids.get(fork_path)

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
        wanted = set(session_ids)
        if not wanted:
            return []
        if include_subagents:
            rows = self._family_rows(
                status=status or store.BrowseStatus(),
                wanted=wanted,
                full_validation=full_validation,
            )
            return sorted(
                (row for row in rows if row.source_id in wanted),
                key=lambda row: (-row.updated_ts, row.source_id),
            )
        root = self._agent_dir()
        if root is None:
            return []
        sessions_dir = root / "sessions"
        pi = self.source == "pi"
        shared = not pi and _shares_pi_sessions(root)
        status = status or store.BrowseStatus()

        with self._browse_lock:
            cached_paths: list[Path] = [
                p
                for p, val in self._browse_cache.items()
                if val[2] is not None and str(val[2]["id"]) in wanted
            ]
            known_ids = {
                os.path.abspath(p): str(val[2]["id"])
                for p, val in self._browse_cache.items()
                if val[2] is not None
            }

        all_candidates = self._scan_browse_candidates(
            sessions_dir, pi=pi, include_subagents=include_subagents, status=status
        )
        by_path = {path: (rel_parts, stamp) for _, _, rel_parts, path, stamp in all_candidates}

        prioritized: list[Path] = []
        seen_paths: set[Path] = set()
        for path in cached_paths:
            if path in by_path and path not in seen_paths:
                seen_paths.add(path)
                prioritized.append(path)
        for _, _, _, path, _ in all_candidates:
            if path in seen_paths:
                continue
            name = path.name
            if any(sid in name or f"unreadable:{name}" == sid for sid in wanted):
                seen_paths.add(path)
                prioritized.append(path)
        remaining = [path for _, _, _, path, _ in all_candidates if path not in seen_paths]

        found: dict[str, SourceSession] = {}
        fork_refs: list[tuple[SourceSession, str]] = []

        def inspect_path(path: Path, *, header_prefilter: bool) -> None:
            rel_parts, stamp = by_path[path]
            if not rel_parts:
                return
            parent_parts, filename = rel_parts[:-1], rel_parts[-1]
            prefer_pi = shared and len(rel_parts) == 2
            if not full_validation:
                with self._browse_lock:
                    cached = self._browse_cache.get(path)
                if cached is not None and cached[0] == stamp and cached[1] == prefer_pi:
                    hit_ok = False
                    try:
                        with store.open_source_directory(sessions_dir, *parent_parts) as dir_fd:
                            cur = os.stat(filename, dir_fd=dir_fd, follow_symlinks=False)
                            hit_ok = stat.S_ISREG(cur.st_mode) and _file_stamp(cur) == stamp
                    except (OSError, ValueError):
                        hit_ok = False
                    if hit_ok:
                        if cached[2] is None:
                            return
                        sid = str(cached[2]["id"])
                        if sid in wanted and sid not in found:
                            row, fork_path = self._row_from_meta(
                                path, root, cached[2], known_ids=known_ids
                            )
                            found[sid] = row
                            known_ids[os.path.abspath(path)] = sid
                            if fork_path is not None:
                                fork_refs.append((row, fork_path))
                        return
                    self._cache_evict(path)
                try:
                    with store.open_source_file(
                        sessions_dir, *parent_parts, name=filename
                    ) as handle:
                        opened_st = os.fstat(handle.fileno())
                        opened_stamp = _file_stamp(opened_st)
                        meta = _quick_browse_meta(
                            path,
                            pi=pi,
                            prefer_pi=prefer_pi,
                            handle=handle,
                            file_size=opened_st.st_size,
                        )
                        if _file_stamp(os.fstat(handle.fileno())) == opened_stamp:
                            self._cache_put(path, opened_stamp, prefer_pi, meta)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOENT):
                        return
                    status.complete = False
                    unreadable_id = f"unreadable:{path.name}"
                    if unreadable_id in wanted:
                        found[unreadable_id] = SourceSession(
                            source=self.source,
                            source_id=unreadable_id,
                            path=path,
                            availability="unsupported",
                            warnings=[f"source unreadable: {exc}"],
                        )
                    return
                except ValueError as exc:
                    status.complete = False
                    unreadable_id = f"unreadable:{path.name}"
                    if unreadable_id in wanted:
                        found[unreadable_id] = SourceSession(
                            source=self.source,
                            source_id=unreadable_id,
                            path=path,
                            availability="unsupported",
                            warnings=[f"source unreadable: {exc}"],
                        )
                    return
                if meta is None:
                    return
                sid = str(meta["id"])
                if sid in wanted and sid not in found:
                    row, fork_path = self._row_from_meta(path, root, meta, known_ids=known_ids)
                    found[sid] = row
                    known_ids[os.path.abspath(path)] = sid
                    if fork_path is not None:
                        fork_refs.append((row, fork_path))
                return

            # full_validation=True: fresh _read_header + _metadata, never cached.
            if not store.is_confined(sessions_dir, path):
                return
            try:
                header = _read_header(path, pi=pi, prefer_pi=prefer_pi)
                if header is None:
                    return
                sid = str(header.get("id") or path.stem)
                if header_prefilter and sid not in wanted:
                    return
                if sid not in wanted or sid in found:
                    return
                meta = _metadata(path, pi=pi)
            except (OSError, ValueError) as exc:
                status.complete = False
                unreadable_id = f"unreadable:{path.name}"
                if unreadable_id in wanted:
                    found[unreadable_id] = SourceSession(
                        source=self.source,
                        source_id=unreadable_id,
                        path=path,
                        availability="unsupported",
                        warnings=[f"source unreadable: {exc}"],
                    )
                return
            parent = header.get("parentSession")
            row = _JournalSession(
                source=self.source,
                source_id=sid,
                header_parent=parent,
                path=path,
                title=meta.get("title"),
                topic=meta.get("topic") or "",
                cwd=header.get("cwd") if isinstance(header.get("cwd"), str) else None,
                created_ts=meta.get("created") or float(meta.get("updated") or 0.0),
                updated_ts=meta.get("updated") or 0.0,
                message_count=meta.get("messages"),
                compaction_count=meta.get("compactions") or 0,
                kind="conversation",
                availability="full",
                model=meta.get("model"),
            )
            found[sid] = row
            known_ids[os.path.abspath(path)] = sid
            if isinstance(parent, str) and Path(parent).is_absolute():
                fork_refs.append((row, os.path.normpath(parent)))

        for path in prioritized:
            if len(found) >= len(wanted):
                break
            inspect_path(path, header_prefilter=False)
        if len(found) < len(wanted):
            for path in remaining:
                if len(found) >= len(wanted):
                    break
                inspect_path(path, header_prefilter=True)

        candidate_by_abspath = {os.path.abspath(path): path for _, _, _, path, _ in all_candidates}
        for row, fork_path in fork_refs:
            if row.fork_parent_source_id is None:
                origin_id = known_ids.get(fork_path)
                if origin_id is None and full_validation:
                    # Only inspect a fork origin already present in our own
                    # confined scan, never an arbitrary source-supplied path.
                    origin_path = candidate_by_abspath.get(fork_path)
                    if origin_path is not None and store.is_confined(sessions_dir, origin_path):
                        rel_parts, _ = by_path[origin_path]
                        prefer_pi = shared and len(rel_parts) == 2
                        try:
                            origin_header = _read_header(origin_path, pi=pi, prefer_pi=prefer_pi)
                            if origin_header is not None:
                                origin_id = str(origin_header.get("id") or origin_path.stem)
                                known_ids[fork_path] = origin_id
                        except (OSError, ValueError):
                            pass
                row.fork_parent_source_id = origin_id

        rows = list(found.values())
        rows.sort(key=lambda row: (-row.updated_ts, row.source_id))
        return rows

    def probe(self) -> SourceInfo:
        root = self._agent_dir()
        detected = bool(root and store.source_exists(root / "sessions", directory=True))
        if detected and root is not None and self.source == "omp" and _shares_pi_sessions(root):
            # A shared directory needs a format check, not metadata for every
            # transcript. Stop at the first top-level header owned by omp.
            detected = False
            status = store.BrowseStatus()
            for path in _session_files(root, pi=False, status=status):
                if _is_nested(path, root):
                    continue
                try:
                    prefer_pi = len(path.relative_to(root / "sessions").parts) == 2
                    if _read_header(path, pi=False, prefer_pi=prefer_pi) is not None:
                        detected = True
                        break
                except (OSError, ValueError):
                    status.complete = False
            if not detected and not status.complete:
                raise OSError("shared store probe incomplete")
        return self._info(root, detected, [])

    def detect(self) -> SourceInfo:
        root = self._agent_dir()
        detected = bool(root and (root / "sessions").is_dir())
        rows: list[SourceSession] = []
        if detected:
            try:
                rows = self.list_sessions()
            except OSError:
                rows = []
        # A shared directory alone does not prove an omp store is present.
        if detected and root is not None and self.source == "omp" and _shares_pi_sessions(root):
            detected = bool(rows)
        return self._info(root, detected, rows)

    def _info(self, root: Path | None, detected: bool, rows: list[SourceSession]) -> SourceInfo:
        return SourceInfo(
            source=self.source,
            label=self.label,
            root=root,
            detected=detected,
            session_count=len(rows),
            availability=_worst_availability(rows),
            detail="no omp agent directory found" if not detected and self.source == "omp" else "",
            detail_key="omp_missing" if not detected and self.source == "omp" else "",
        )

    def list_sessions(
        self, *, include_subagents: bool = False, status: store.BrowseStatus | None = None
    ) -> list[SourceSession]:
        if include_subagents:
            rows = self._family_rows(status=status or store.BrowseStatus())
            return sorted(rows, key=lambda row: (-row.updated_ts, row.source_id))
        root = self._agent_dir()
        if root is None:
            return []
        pi = self.source == "pi"
        shared = not pi and _shares_pi_sessions(root)
        rows: list[SourceSession] = []
        fork_parents: list[tuple[SourceSession, str]] = []
        for path in _session_files(root, pi=pi, status=status):
            if _is_nested(path, root):
                continue
            try:
                # Claim a matching header-first v3 file in Pi's layout only
                # once. An omp title slot disambiguates even with a v3 header.
                prefer_pi = shared and len(path.relative_to(root / "sessions").parts) == 2
                header = _read_header(path, pi=pi, prefer_pi=prefer_pi)
                if header is None:
                    continue
                meta = _metadata(path, pi=pi)
            except (OSError, ValueError) as exc:
                if status is not None:
                    status.complete = False
                rows.append(
                    SourceSession(
                        source=self.source,
                        source_id=f"unreadable:{path.name}",
                        path=path,
                        availability="unsupported",
                        warnings=[f"source unreadable: {exc}"],
                    )
                )
                continue
            parent = header.get("parentSession")
            row = _JournalSession(
                source=self.source,
                source_id=str(header.get("id") or path.stem),
                header_parent=parent,
                path=path,
                title=meta.get("title"),
                topic=meta.get("topic") or "",
                cwd=header.get("cwd") if isinstance(header.get("cwd"), str) else None,
                created_ts=meta.get("created") or float(meta.get("updated") or 0.0),
                updated_ts=meta.get("updated") or 0.0,
                message_count=meta.get("messages"),
                compaction_count=meta.get("compactions") or 0,
                kind="conversation",
                availability="full",
                model=meta.get("model"),
            )
            rows.append(row)
            if isinstance(parent, str) and Path(parent).is_absolute():
                fork_parents.append((row, parent))
        # Recognise an origin id only from this scan, never by opening a
        # source-supplied path or guessing the id from its filename.
        ids = {
            os.path.abspath(row.path): row.source_id for row in rows if row.availability == "full"
        }
        for row, parent in fork_parents:
            row.fork_parent_source_id = ids.get(os.path.normpath(parent))
        rows.sort(key=lambda row: row.updated_ts, reverse=True)
        return rows

    def preview_counts(self, session: SourceSession) -> tuple[int, int]:
        """Listing metadata only; preview must not build the mapped graph."""
        return int(session.message_count or 0), int(session.compaction_count or 0)

    def snapshot_fingerprint(self, session: SourceSession) -> dict[str, Any]:
        """A slot is a snapshot, not an appendable view of the parent file."""
        root = self._agent_dir()
        if root is None or not isinstance(session, EmbeddedSession) or not session.snapshot_digest:
            raise ValueError("embedded_pi_session_changed")
        with _journal(root, session.path) as (stream, _):
            if _file_stamp(os.fstat(stream.fileno())) != session.stamp:
                raise ValueError("embedded_pi_session_changed")
        return {"kind": "pi-subagent-v1", "sha256": session.snapshot_digest}

    def _verified_header(
        self,
        root: Path,
        row: _JournalSession,
        stream: TextIOWrapper,
        *,
        prefix: list[dict[str, Any]] | None = None,
        stats: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        pi = self.source == "pi"
        header = _read_header(
            row.path,
            pi=pi,
            prefer_pi=not pi
            and len(row.path.relative_to(root / "sessions").parts) == 2
            and _shares_pi_sessions(root),
            stream=stream,
            prefix=prefix,
            stats=stats,
        )
        if (
            header is None
            or _entry_id(header) != row.source_id
            or header.get("parentSession") != row.header_parent
        ):
            raise ValueError("session_identity_changed")
        return header

    def _records(
        self, root: Path, session: SourceSession, stats: dict[str, int]
    ) -> Iterator[dict[str, Any]]:
        with _journal(root, session.path) as (stream, _):
            if isinstance(session, EmbeddedSession):
                # The stamp covers the entire chain, not just this result. An
                # appended branch switch can invalidate an unchanged slot.
                if self.source != "pi" or _file_stamp(os.fstat(stream.fileno())) != session.stamp:
                    raise ValueError("embedded_pi_session_changed")
                stream.seek(session.position)
                _, record = next(store.iter_jsonl_stream(stream), (0, {}))
                if _file_stamp(os.fstat(stream.fileno())) != session.stamp:
                    raise ValueError("embedded_pi_session_changed")
                yield from embedded_records(session, record)
                return
            if not isinstance(session, _JournalSession):
                raise ValueError("session_identity_changed")
            # Selection and mapping can straddle a rotation. Validate the very
            # stream we consume, not an earlier open or a cached browse header.
            # Changes before this open (including a normal append) are fine.
            stamp = _file_stamp(os.fstat(stream.fileno()))
            prefix: list[dict[str, Any]] = []
            header = self._verified_header(root, session, stream, prefix=prefix, stats=stats)
            yield from prefix
            yield header
            for _, record in store.iter_jsonl_stream(stream, stats=stats):
                if record.get("type") == "session":
                    raise ValueError("session_identity_changed")
                yield record
            if stamp != _file_stamp(os.fstat(stream.fileno())):
                raise ValueError("source changed while reading")
            # A stable parentSession string alone doesn't prove the launcher
            # still owns that path. Check only independently discovered headers.
            launcher = session.launcher
            while launcher is not None:
                with _journal(root, launcher.path) as (parent_stream, _):
                    self._verified_header(root, launcher, parent_stream)
                launcher = launcher.launcher

    def read_session(self, session: SourceSession) -> Iterator[SourceEvent]:
        root = self._agent_dir()
        if root is None or not store.is_confined(root / "sessions", session.path):
            raise ValueError("session_outside_source_root")
        blobs = _BlobReader(root.resolve())
        pi = self.source == "pi"
        stats: dict[str, int] = {}
        records: list[dict[str, Any]] = []
        parent_session: str | None = None
        for record in self._records(root, session, stats):
            if record.get("type") == "session":
                if isinstance(record.get("parentSession"), str):
                    parent_session = record["parentSession"]
                continue
            records.append(record)
            if len(records) > _MAX_RECORDS:
                # A capped prefix does not tell us which branch was open.
                raise ValueError("session_entry_limit_exceeded")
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
        if parent_session and session.kind == "conversation":
            yield SourceEvent(
                source_event_id="source:fork-parent",
                kind="source_provenance",
                ts=session.created_ts,
                raw_flags={"parent_session": parent_session},
            )

        # The physical title slot is folded into the header by omp's loader;
        # it is not a tree entry, even if it carries extraneous cursor fields.
        tree = [
            record
            for record in records
            if _entry_id(record) and (pi or record.get("type") != "title")
        ]
        indexed = {_entry_id(record): record for record in tree}
        leaf = (_entry_id(tree[-1]) if tree else None) if pi else _omp_leaf(tree, indexed)
        path, broken = _path_ids({rid: _parent_id(record) for rid, record in indexed.items()}, leaf)
        branch_warnings = []
        if broken:
            branch_warnings.append("session_incomplete_parent_chain")
        if len(indexed) > len(path):
            branch_warnings.append(f"off_branch_entries_omitted: {len(indexed) - len(path)}")
        if not pi:
            reset = next(
                (
                    index
                    for index in range(len(path) - 1, -1, -1)
                    if indexed[path[index]].get("type") == "reset_boundary"
                ),
                -1,
            )
            if reset >= 0:
                # Retain the cursor marker for the manifest, never its parent
                # chain: that would resurrect pre-clear history on replay.
                path = path[reset:]
        if leaf is None and branch_warnings:
            # Give an explicitly cleared journal a native, resumable row even
            # without a title; provenance is inert in the model history.
            yield SourceEvent(
                "source:empty-branch",
                "source_provenance",
                raw_flags={"entry_type": "empty_active_branch"},
                warnings=branch_warnings,
            )
        active = [indexed[rid] for rid in path]
        path_set = set(path)
        is_title = ("session_info",) if pi else ("title", "title_change")
        titles = [record for record in records if record.get("type") in is_title]
        if not pi:
            # Keep the existing omp title-slot ordering, independent of the tree.
            active = [record for record in titles if _entry_id(record) not in path_set] + active
        elif titles and _entry_id(titles[-1]) not in path_set:
            # Pi's session name is global; even an off-branch name/clear wins.
            active.append(titles[-1])

        previous_model: str | None = None
        for record in active:
            event = next(self._events(record, blobs), None)
            if event and not pi and event.kind == "model_change" and event.model:
                if event.model == previous_model:
                    event = None
                else:
                    previous_model = event.model
            rid = _entry_id(record)
            if event is None and rid:
                # Even an omitted entry can be a parent or a compaction anchor.
                event = SourceEvent(rid, "unknown", _parent_id(record), raw_flags={"silent": True})
            if event is not None:
                event.active_leaf = bool(leaf and rid == leaf)
                if event.active_leaf:
                    event.warnings.extend(branch_warnings)
                yield event

    def _events(self, record: dict[str, Any], blobs: _BlobReader) -> Iterator[SourceEvent]:
        kind = record.get("type")
        ts = parse_ts(record.get("timestamp"))
        rid = _entry_id(record)
        parent = _parent_id(record)
        pi = self.source == "pi"
        if (pi and kind == "session_info") or (not pi and kind in ("title", "title_change")):
            value = record.get("name" if pi else "title")
            title = value.strip() if isinstance(value, str) else ""
            if title or pi:
                yield SourceEvent(
                    source_event_id=rid or f"title:{ts}",
                    parent_source_event_id=parent,
                    ts=ts,
                    kind="title",
                    text=[title],
                    raw_flags={"user_set": bool(title) and (pi or record.get("source") == "user")},
                )
            return
        if kind == "model_change":
            model = record.get("modelId" if pi else "model")
            if isinstance(model, str) and model:
                yield SourceEvent(
                    source_event_id=rid or f"model:{ts}",
                    parent_source_event_id=parent,
                    ts=ts,
                    kind="model_change",
                    model=model,
                    raw_flags=(
                        {"provider": record["provider"]}
                        if isinstance(record.get("provider"), str)
                        else {}
                    ),
                )
            return
        if not pi and kind == "reset_boundary":
            # This is the new root, not a conversation turn. Keep it resumable
            # when the user cleared the session but has not sent another turn.
            yield SourceEvent(rid, "source_provenance", ts=ts, raw_flags={"entry_type": kind})
            return
        if kind == "compaction":
            yield _compaction_event(record, rid, parent, ts, pi=pi)
            return
        if kind == "branch_summary":
            yield SourceEvent(
                source_event_id=rid,
                parent_source_event_id=parent,
                ts=ts,
                kind="branch_summary",
                text=[json_text(record.get("summary"))],
                raw_flags={
                    "from_id": record.get("fromId"),
                    "details": json_object(record.get("details")),
                },
                warnings=["branch_summary_provenance_only"],
            )
            return
        if kind == "context_edit":
            # This replacement affects only source model context. Do not turn
            # it into a conversation turn or apply it to a native row.
            yield SourceEvent(
                source_event_id=rid,
                parent_source_event_id=parent,
                ts=ts,
                kind="source_provenance",
                raw_flags={"entry_type": "context_edit", "target_id": record.get("targetId")},
                warnings=["context_edit_not_applied"],
            )
            return
        if kind == "custom_message":
            if pi:
                yield SourceEvent(
                    rid, "unknown", parent, ts, warnings=["source_extension_message_omitted"]
                )
                return
            if record.get("attribution") != "user":
                return
            text = json_text(record.get("content"))
            if text.strip():
                yield SourceEvent(
                    source_event_id=rid or f"custom:{ts}",
                    parent_source_event_id=parent,
                    ts=ts,
                    kind="user",
                    text=["[imported from omp] " + text],
                    raw_flags={"custom_type": record.get("customType"), "synthetic": True},
                )
            return
        if kind != "message":
            return
        message = json_object(record.get("message"))
        role = message.get("role")
        if role == "system":
            yield SourceEvent(
                rid, "unknown", parent, ts, warnings=["source_system_message_omitted"]
            )
            return
        if role not in ("user", "assistant", "toolResult"):
            return
        text_blocks: list[str] = []
        images: list[ImageContent] = []
        thinking: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        warnings: list[str] = []
        content = message.get("content")
        for block in [content] if isinstance(content, str) else json_list(content):
            if not isinstance(block, dict):
                if isinstance(block, str):
                    text_blocks.append(block)
                continue
            block_type = block.get("type")
            if block_type == "text":
                value = block.get("text")
                if isinstance(value, str) and value:
                    text_blocks.append(value)
            elif block_type == "thinking":
                value = block.get("thinking") or block.get("summary")
                if isinstance(value, str) and value:
                    thinking.append(value)
            elif block_type == "toolCall":
                call_id = block.get("id") or f"{rid}:call:{len(tool_calls)}"
                arguments = block.get("arguments")
                if not isinstance(arguments, dict):
                    arguments = {}
                raw = (
                    block.get("partialArgs") if isinstance(block.get("partialArgs"), str) else None
                )
                tool_calls.append(
                    {
                        "id": str(call_id),
                        "name": str(block.get("name") or "unknown"),
                        "arguments": arguments,
                        "raw_arguments": raw,
                    }
                )
            elif block_type == "image":
                image, warning = _image(block, blobs)
                if image is not None:
                    images.append(image)
                if warning:
                    warnings.append(warning)
            elif block_type == "image_url":
                warnings.append("unsupported_image_reference")
        if role in ("user", "assistant"):
            yield SourceEvent(
                source_event_id=rid or f"{role}:{ts}",
                parent_source_event_id=parent,
                ts=ts,
                kind=role,
                text=text_blocks,
                images=images,
                thinking=thinking,
                tool_calls=tool_calls,
                warnings=warnings,
            )
        elif role == "toolResult":
            yield SourceEvent(
                source_event_id=rid or f"tool:{ts}",
                parent_source_event_id=parent,
                ts=ts,
                kind="tool_result",
                images=images,
                warnings=warnings,
                tool_result={
                    "tool_call_id": str(
                        message.get("toolCallId") or message.get("tool_call_id") or ""
                    ),
                    "tool_name": str(message.get("toolName") or message.get("tool_name") or ""),
                    "content": text_blocks,
                    "is_error": bool(message.get("isError") or message.get("is_error")),
                },
            )


class OmpAdapter(PiFamilyAdapter):
    source = "omp"
    label = SOURCE_LABELS["omp"]

    def _agent_dir(self) -> Path | None:
        return resolve_agent_dir()

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]:
        """cwd-keyed ``memories/<encoded>/`` files; durable facts only.

        No real omp memory tree exists on this machine, so this path is exercised
        with synthetic fixtures. The scope classification is conservative: a
        file named ``learned.md`` is work state; only ``MEMORY.md`` bullets that
        already look like durable personal facts are candidates for global.
        """
        root = self._agent_dir()
        if root is None:
            return []
        memory_root = root / "memories"
        if not memory_root.is_dir():
            return []
        records: list[MemoryRecord] = []
        for path in sorted(memory_root.rglob("*.md")):
            if not store.is_confined(memory_root, path):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            encoded = path.parent.name
            matching = [row.cwd for row in sessions if row.cwd and encode_cwd(row.cwd) == encoded]
            cwd = matching[0] if len(matching) == 1 else None
            for index, line in enumerate(text.splitlines()):
                stripped = line.strip()
                if not stripped.startswith(("- ", "* ")):
                    continue
                body = stripped[2:].strip()
                if not body:
                    continue
                records.append(
                    MemoryRecord(
                        source_id=f"{path.name}:{index}",
                        title=body[:150],
                        body=body,
                        tags=["omp", path.stem],
                        created_ts=path.stat().st_mtime,
                        source_time=None,
                        uri=str(path),
                        status="candidate",
                        scope_hint="work" if path.name == "learned.md" else "personal",
                        cwd=cwd,
                    )
                )
        return records


def _is_nested(path: Path, agent_dir: Path) -> bool:
    """A nested transcript lives below the encoded-cwd directory."""
    try:
        relative = path.relative_to(agent_dir / "sessions")
    except ValueError:
        return True
    return len(relative.parts) > 2
