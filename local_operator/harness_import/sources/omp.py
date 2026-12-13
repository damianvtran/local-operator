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
import hashlib
import os
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from local_operator.harness.types import ImageContent
from local_operator.harness_import import store
from local_operator.harness_import.mapping import MAX_IMAGE_BYTES
from local_operator.harness_import.sources.base import (
    json_list,
    json_object,
    json_text,
    parse_ts,
)
from local_operator.harness_import.types import (
    IMAGE_BLOB_MISSING,
    Availability,
    CompactionInfo,
    MemoryRecord,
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


def _read_header(path: Path, *, pi: bool, prefer_pi: bool = False) -> dict[str, Any] | None:
    for number, record in store.iter_jsonl(path):
        header = record.get("type") == "session"
        pi_v3 = number == 1 and header and record.get("version") == 3 and bool(_entry_id(record))
        if (pi and not pi_v3) or (prefer_pi and pi_v3):
            return None
        if header:
            return record
        # omp's fixed-width title slot can precede the session header.
        if number > 64:
            return None
    return None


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


def _metadata(path: Path, *, pi: bool) -> dict[str, Any]:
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
    for ordinal, record in store.iter_jsonl(path):
        kind = record.get("type")
        if kind == "session" and not result["header"]:
            result["header"] = record
            result["created"] = parse_ts(record.get("timestamp"))
            result["parent"] = record.get("parentSession")
            result["updated"] = max(result["updated"], parse_ts(record.get("timestamp")))
            continue
        rid = _entry_id(record)
        if pi and rid:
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
        elif not pi and kind == "custom_message":
            if record.get("attribution") == "user":
                result["messages"] += 1
        elif kind == "compaction":
            result["compactions"] += 1
        result["updated"] = max(result["updated"], parse_ts(record.get("timestamp")))
        if ordinal > _MAX_RECORDS:
            break
    if pi and models:
        active, _ = _path_ids(parents, leaf)
        result["model"] = next((models[rid] for rid in reversed(active) if rid in models), None)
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


class PiFamilyAdapter:
    source: SourceKind
    label: str

    def _agent_dir(self) -> Path | None:
        raise NotImplementedError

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
        root = self._agent_dir()
        if root is None:
            return []
        pi = self.source == "pi"
        shared = not pi and _shares_pi_sessions(root)
        rows: list[SourceSession] = []
        fork_parents: list[tuple[SourceSession, str]] = []
        for path in _session_files(root, pi=pi, status=status):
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
            # A top-level fork/clone points to its origin too. Only transcripts
            # inside an omp artifact directory are nested subagent sessions.
            nested = not pi and _is_nested(path, root)
            if nested and not include_subagents:
                continue
            row = SourceSession(
                source=self.source,
                source_id=str(header.get("id") or path.stem),
                path=path,
                title=meta.get("title"),
                cwd=header.get("cwd") if isinstance(header.get("cwd"), str) else None,
                created_ts=meta.get("created") or float(meta.get("updated") or 0.0),
                updated_ts=meta.get("updated") or 0.0,
                message_count=meta.get("messages"),
                compaction_count=meta.get("compactions") or 0,
                parent_source_id=parent if nested and isinstance(parent, str) else None,
                kind="subagent" if nested else "conversation",
                availability="full",
                model=meta.get("model"),
            )
            rows.append(row)
            if not nested and isinstance(parent, str) and Path(parent).is_absolute():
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

    def read_session(self, session: SourceSession) -> Iterator[SourceEvent]:
        root = self._agent_dir()
        if root is None or not store.is_confined(root / "sessions", session.path):
            raise ValueError("session_outside_source_root")
        blobs = _BlobReader(root.resolve())
        pi = self.source == "pi"
        stats: dict[str, int] = {}
        records: list[dict[str, Any]] = []
        parent_session: str | None = None
        for _, record in store.iter_jsonl(session.path, stats=stats):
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
    label = "omp (oh-my-pi)"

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
