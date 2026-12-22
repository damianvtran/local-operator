"""Claude Code adapter (projects/ and jobs/ transcripts).

The embedded record ``sessionId`` is authoritative: job copies can contain
records from more than one session, so grouping happens by that field rather
than by filename. A job copy is recorded as an alternate path and its job
``state.json`` supplies the fork parent.

**Compaction boundaries are continuations, not new sessions.** The real job
body has two ``compact_boundary`` rows with ``parentUuid: null``; one global
``parentUuid`` walk loses most of the conversation. We segment at every boundary,
emit every pre-boundary segment as archive rows before its compaction marker,
and walk each segment's own branch tree. The synthetic summary row's uuid is the
compaction ROW id; the kept window starts at the first retained message after it.
"""

from __future__ import annotations

import io
import json
import os
import re
import stat
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import groupby
from pathlib import Path
from typing import Any, BinaryIO, Literal

from local_operator.atomic_files import is_link
from local_operator.harness.types import ImageContent
from local_operator.harness_import import store
from local_operator.harness_import.memory import MAX_MEMORY_RECORDS
from local_operator.harness_import.sources.base import (
    SourceAdapter,
    cursor_tie_breaker,
    decode_cursor,
    encode_cursor,
    json_object,
    matches_query,
    paginate_sessions,
    parse_ts,
    session_rank_key_ns,
)
from local_operator.harness_import.sources.children import linked_ids
from local_operator.harness_import.sources.claude_desktop import (
    DesktopTitleCache,
    DesktopTitles,
)
from local_operator.harness_import.sources.claude_project_memory import (
    ClaudeMemoryRead,
    ClaudeSession,
    project_component,
    read_project_memory,
)
from local_operator.harness_import.titles import (
    SOURCE_LABELS,
    topic_title,
    usable_title,
)
from local_operator.harness_import.types import (
    Availability,
    ClaudeProjectPin,
    CompactionInfo,
    MemoryRecord,
    SessionPage,
    SourceEvent,
    SourceInfo,
    SourceSession,
)

#: Bounded per-file parse; a larger body is refused rather than silently cut.
MAX_RECORDS = 200_000
_BROWSE_FULL_THRESHOLD = 128 * 1024


def resolve_root() -> Path:
    explicit = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    return Path(explicit).expanduser() if explicit else Path("~/.claude").expanduser()


def _is_boundary(record: dict[str, Any]) -> bool:
    if record.get("type") == "system" and record.get("subtype") == "compact_boundary":
        return True
    if record.get("type") == "summary":
        return True
    return bool(record.get("isCompactSummary"))


def _is_sidechain(record: dict[str, Any]) -> bool:
    return bool(record.get("isSidechain"))


def _is_meta(record: dict[str, Any]) -> bool:
    return bool(record.get("isMeta"))


def _uuid(record: dict[str, Any]) -> str:
    return str(record.get("uuid") or "")


def _blocks(record: dict[str, Any]) -> list[dict[str, Any]]:
    message = json_object(record.get("message"))
    content = message.get("content")
    if isinstance(content, list):
        return [block for block in content if isinstance(block, dict)]
    return []


def _plain_text(record: dict[str, Any]) -> str:
    message = json_object(record.get("message"))
    content = message.get("content")
    if isinstance(content, str):
        return content
    out: list[str] = []
    for block in _blocks(record):
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            out.append(block["text"])
    return "\n".join(out)


def _collect_titles(info: dict[str, Any], record: dict[str, Any]) -> None:
    if record.get("sessionId") not in (None, "", info["session_id"]):
        return
    titles = info["titles"]
    kind = record.get("type")
    if kind == "custom-title" and isinstance(record.get("customTitle"), str):
        titles["custom"] = record["customTitle"]
    elif kind == "ai-title" and isinstance(record.get("aiTitle"), str):
        titles["ai"] = record["aiTitle"]


def _active_topic(records: list[dict[str, Any]], sid: str) -> str:
    # A prompt is eligible only on the same session and compacted ancestry
    # replay uses. Never assemble events or retain message bodies in the index.
    for segment, path_ids, _ in _active_segments(_session_records(records, sid)):
        for record in segment:
            if (
                record.get("type") == "user"
                and _uuid(record) in path_ids
                and not (_is_meta(record) or _is_sidechain(record))
                and json_object(record.get("message")).get("role", "user") == "user"
                and not any(block.get("type") == "tool_result" for block in _blocks(record))
            ):
                if heading := topic_title(_plain_text(record), sid):
                    return heading
    return ""


def _scan_title(scan: dict[str, Any], sid: str) -> str | None:
    # Merged sessions can obtain their native name from a different file.
    for key in ("custom", "ai"):
        if title := usable_title(scan["titles"].get(key), sid):
            return title
    return None


def _warm_files(root: Path, cancelled: threading.Event) -> Iterator[tuple[Path, int]]:
    """Never enumerate through links during unsolicited work, even before a leaf exists."""
    if os.scandir not in os.supports_fd:
        return

    def walk(parent: int, path: Path, jobs_depth: int | None) -> Iterator[tuple[Path, int]]:
        if cancelled.is_set():
            return
        try:
            with store.open_source_directory(parent, path.name) as fd, os.scandir(fd) as entries:
                for entry in entries:
                    if cancelled.is_set():
                        return
                    if jobs_depth == 1 and entry.name != "tmp":
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if jobs_depth != 0:
                            depth = None if jobs_depth is None else jobs_depth - 1
                            yield from walk(fd, path / entry.name, depth)
                    elif not jobs_depth and entry.name.endswith(".jsonl"):
                        if not _sidecar_path(path / entry.name):
                            yield path / entry.name, fd
        except (OSError, ValueError):
            return  # An unavailable subtree can still be retried on demand.

    try:
        with store.open_source_directory(root) as fd:
            yield from walk(fd, root / "projects", None)
            yield from walk(fd, root / "jobs", 2)
    except OSError:
        return


# Claude's agent journals use the *parent's* sessionId. They cannot enter
# normal session grouping, even as fallback paths: a sidecar could otherwise
# win canonical precedence or contaminate the parent's title, count and replay.
_AGENT_PREFIX = "claude-agent:"


def _sidecar_path(path: Path) -> bool:
    return "subagents" in path.parts and path.name.startswith("agent-")


def _unique_metadata(items: list[tuple[str, Any]]) -> dict[str, Any]:
    # Never let JSON key order decide which SDK parent gets a transcript.
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate_claude_metadata_key")
    return obj


def _agent_parent(root: Path, path: Path, parent: str) -> str | None:
    """The optional SDK sidecar can narrow the parent to another agent."""
    try:
        with store.open_source_file(
            root, *path.parent.relative_to(root).parts, name=path.stem + ".meta.json"
        ) as metadata:
            data = metadata.read(store.MAX_LINE_BYTES + 1)
    except FileNotFoundError:
        return parent
    if len(data) > store.MAX_LINE_BYTES:
        return None
    value = json.loads(data, object_pairs_hook=_unique_metadata)
    if not isinstance(value, dict):
        return None
    agent = value.get("parentAgentId")
    if agent is None:
        return parent
    if not isinstance(agent, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", agent):
        return None
    return f"{_AGENT_PREFIX}{parent}:{agent}"


def _agent_files(root: Path) -> dict[str, tuple[Path, str]]:
    """Inventory native siblings only; never derive a path from a requested ID."""
    projects = root / "projects"
    files: dict[str, tuple[Path, str]] = {}
    ambiguous: set[str] = set()
    # The wire ID has no project component. Even a second canonical journal
    # *without* agents makes automatic expansion of that ID ambiguous. Inventory
    # names alongside sidecars; open only the prospective parents, once each.
    canonical: dict[str, str | None] = {}
    candidates: list[tuple[Path, str, str, str]] = []
    if is_link(projects):
        return files
    for path in projects.rglob("*.jsonl"):
        parts = path.relative_to(projects).parts
        if len(parts) == 2:
            canonical[path.stem] = None if path.stem in canonical else parts[0]
            continue
        if len(parts) < 4 or parts[2] != "subagents" or not path.name.startswith("agent-"):
            continue
        project, parent = parts[:2]
        agent = path.stem.removeprefix("agent-")
        if all(re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in (parent, agent)):
            candidates.append((path, project, parent, agent))

    # Establish one verified project per root *before* joining SDK links by
    # ID. A parentAgentId in another project must never satisfy this claim.
    parents: dict[str, bool] = {}
    for path, project, parent, agent in candidates:
        if canonical.get(parent) != project:
            continue
        if parent not in parents:
            try:
                with store.open_source_file(root, "projects", project, name=parent + ".jsonl") as f:
                    parents[parent] = _first_session_id(f) == parent
            except (OSError, ValueError, RecursionError):
                parents[parent] = False
        if not parents[parent]:
            continue
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                continue
            owner = _agent_parent(root, path, parent)
        except (OSError, ValueError, RecursionError):
            continue
        if owner is None:
            continue
        sid = f"{_AGENT_PREFIX}{parent}:{agent}"
        if sid in files:
            ambiguous.add(sid)
        files[sid] = path, owner
    roots = {parent for parent, valid in parents.items() if valid}
    links = {sid: owner for sid, (_, owner) in files.items() if sid not in ambiguous}
    return {sid: files[sid] for sid in linked_ids(roots, links) if sid in files}


def _confined_records(
    root: Path, path: Path, stats: dict[str, int] | None
) -> Iterator[tuple[int, dict[str, Any]]]:
    # Fingerprinting a safe path does not make a later reopen of that path safe.
    with store.open_source_file(root, *path.parent.relative_to(root).parts, name=path.name) as raw:
        size = os.fstat(raw.fileno()).st_size
        if size > store.MAX_SOURCE_BYTES:
            raise ValueError("claude_source_too_large")
        with io.TextIOWrapper(raw, encoding="utf-8", errors="replace") as text:
            yield from store.iter_jsonl_stream(text, stats=stats, max_chars=size)


def _agent_records(
    root: Path, path: Path, sid: str, stats: dict[str, int] | None = None
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Project only this verified agent onto its own local branch namespace."""
    _, parent, agent = sid.split(":")
    for n, record in _confined_records(root, path, stats):
        if record.get("sessionId") != parent or record.get("agentId", agent) != agent:
            continue
        if record.get(
            "isSidechain", record.get("agentId") == agent
        ) is not True and not _is_boundary(record):
            continue
        # Reuse Claude's segment/active-branch mapper without teaching it
        # to admit inline sidechains in parent transcripts.
        yield n, {**record, "sessionId": sid, "isSidechain": False}


def _agent_rows(root: Path, wanted: set[str] | None = None) -> list[SourceSession]:
    rows = []
    for sid, (path, parent) in _agent_files(root).items():
        if wanted is not None and sid not in wanted:
            continue
        try:
            scan = _summarize(
                _agent_records(root, path, sid),
                collect_topic=path.lstat().st_size <= _BROWSE_FULL_THRESHOLD,
            )
        except (OSError, ValueError, RecursionError):
            continue
        if not scan["messages"]:
            continue
        rows.append(
            SourceSession(
                source="claude",
                source_id=sid,
                path=path,
                kind="subagent",
                parent_source_id=parent,
                topic=scan.get("topic", ""),
                created_ts=scan["created"],
                updated_ts=scan["updated"],
                cwd=scan["cwd"],
                message_count=scan["messages"],
                compaction_count=scan["compactions"],
                model=scan["model"],
            )
        )
    return rows


def _warn_inline(rows: list[SourceSession], groups: dict[str, dict[str, Any]]) -> None:
    # Inline branches lack a verified separate agent identity. Only report
    # those actually seen, never a blanket warning on every opted-in parent.
    for row in rows:
        if groups.get(row.source_id, {}).get("scan", {}).get("inline_sidechain"):
            row.warnings.append("claude_inline_sidechain_skipped")


def _candidates(root: Path) -> Iterator[Path]:
    projects = root / "projects"
    if projects.is_dir():
        yield from (p for p in projects.rglob("*.jsonl") if not _sidecar_path(p))
    jobs = root / "jobs"
    if jobs.is_dir():
        yield from jobs.glob("*/tmp/*.jsonl")


def _files(root: Path) -> list[Path]:
    # Projects must precede jobs when merging alternate transcript copies.
    projects, jobs = root / "projects", root / "jobs"
    return sorted(
        (
            path
            for path in _candidates(root)
            if store.is_confined(projects if path.is_relative_to(projects) else jobs, path)
        ),
        key=lambda path: (path.is_relative_to(jobs), path),
    )


def _job_state(path: Path, root: Path) -> dict[str, Any]:
    """The job's own state.json, for fork provenance. Never auth/settings."""
    try:
        relative = path.relative_to(root / "jobs")
    except ValueError:
        return {}
    if len(relative.parts) < 2:
        return {}
    state_path = root / "jobs" / relative.parts[0] / "state.json"
    try:
        value = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _record_cost(record: dict[str, Any]) -> int:
    return 1 if record.get("type") in ("user", "assistant") else 0


def _scan_group(path: Path) -> dict[str, Any]:
    """Light scan of one file: session id, title, times, counts, cwd, model."""
    return _summarize(
        store.iter_jsonl(path), collect_topic=path.stat().st_size <= _BROWSE_FULL_THRESHOLD
    )


def _decode_head_tail(
    lines: Sequence[bytes], cancelled: threading.Event | None = None
) -> Iterator[dict[str, Any]]:
    for raw in lines:
        if cancelled is not None and cancelled.is_set():
            return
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
            yield value


def _browse_summarize(
    path: Path,
    *,
    handle: BinaryIO | None = None,
    size: int | None = None,
    cancelled: threading.Event | None = None,
) -> dict[str, Any]:
    """Fast browse summary: full ``_summarize`` for <= 128 KiB, head+tail for larger bodies."""
    if handle is None:
        st = path.stat()
        file_size = st.st_size
        if file_size > store.MAX_SOURCE_BYTES:
            raise ValueError(f"source exceeds the {store.MAX_SOURCE_BYTES} byte import cap")
        if file_size <= _BROWSE_FULL_THRESHOLD:
            return _scan_group(path)
        with path.open("rb") as opened:
            return _browse_summarize(path, handle=opened, size=file_size, cancelled=cancelled)

    st = os.fstat(handle.fileno())
    file_size = st.st_size if size is None else size
    if file_size > store.MAX_SOURCE_BYTES:
        raise ValueError(f"source exceeds the {store.MAX_SOURCE_BYTES} byte import cap")
    if file_size <= _BROWSE_FULL_THRESHOLD:
        text = io.TextIOWrapper(handle, encoding="utf-8", errors="replace")
        try:
            return _summarize(store.iter_jsonl_stream(text, max_chars=file_size), cancelled)
        finally:
            text.detach()

    head_lines, tail_lines, _covered = store.read_head_tail_lines(
        handle, file_size=file_size, head_bytes=65_536, tail_bytes=65_536
    )
    info: dict[str, Any] = {
        "session_id": None,
        "titles": {},
        "created": 0.0,
        "updated": 0.0,
        "messages": None,
        "compactions": 0,
        "cwd": None,
        "model": None,
        "legacy_summaries": 0,
    }
    for chunk in (head_lines, tail_lines):
        for record in _decode_head_tail(chunk, cancelled):
            sid = record.get("sessionId")
            if isinstance(sid, str) and sid and info["session_id"] is None:
                info["session_id"] = sid
            ts = parse_ts(record.get("timestamp"))
            if ts:
                info["created"] = ts if not info["created"] else min(info["created"], ts)
                info["updated"] = max(info["updated"], ts)
            kind = record.get("type")
            _collect_titles(info, record)
            if kind in ("user", "assistant") and not _is_meta(record) and not _is_sidechain(record):
                if isinstance(record.get("cwd"), str) and not info["cwd"]:
                    info["cwd"] = record["cwd"]
                message = json_object(record.get("message"))
                if kind == "assistant" and isinstance(message.get("model"), str):
                    info["model"] = message["model"]
    if cancelled is not None and cancelled.is_set():
        return {}
    if not info["updated"]:
        info["updated"] = st.st_mtime
    return info


def _merge_message_counts(a: int | None, b: int | None) -> int | None:
    if a is None or b is None:
        return None
    return max(a, b)


def _summarize(
    records: Iterator[tuple[int, dict[str, Any]]],
    cancelled: threading.Event | None = None,
    *,
    collect_topic: bool = True,
) -> dict[str, Any]:
    # Only a complete small file can prove a branch within the browse budget.
    # The full validation path streams larger files without buffering them.
    sample: list[dict[str, Any]] = []
    info: dict[str, Any] = {
        "session_id": None,
        "titles": {},
        "created": 0.0,
        "updated": 0.0,
        "messages": 0,
        "compactions": 0,
        "cwd": None,
        "model": None,
        "legacy_summaries": 0,
    }
    for ordinal, record in records:
        if cancelled is not None and cancelled.is_set():
            return {}
        if collect_topic:
            sample.append(record)
        sid = record.get("sessionId")
        if isinstance(sid, str) and sid and info["session_id"] is None:
            info["session_id"] = sid
        ts = parse_ts(record.get("timestamp"))
        if ts:
            info["created"] = ts if not info["created"] else min(info["created"], ts)
            info["updated"] = max(info["updated"], ts)
        kind = record.get("type")
        if _is_sidechain(record):
            info["inline_sidechain"] = True
        _collect_titles(info, record)
        if kind in ("user", "assistant") and not _is_meta(record) and not _is_sidechain(record):
            info["messages"] += _record_cost(record)
            if isinstance(record.get("cwd"), str) and not info["cwd"]:
                info["cwd"] = record["cwd"]
            message = json_object(record.get("message"))
            if kind == "assistant" and isinstance(message.get("model"), str):
                info["model"] = message["model"]
        if kind == "system" and record.get("subtype") == "compact_boundary":
            info["compactions"] += 1
        elif kind == "summary":
            # A modern compaction has a boundary AND a summary row; counting
            # both would double the listing. Legacy stores have summaries only.
            info["legacy_summaries"] += 1
        if ordinal > MAX_RECORDS:
            break
    else:
        if sample and (sid := info["session_id"]) and not _scan_title(info, sid):
            info["topic"] = _active_topic(sample, sid)
    if not info["compactions"]:
        info["compactions"] = info["legacy_summaries"]
    return info


def _history_only(root: Path, seen: set[str]) -> list[SourceSession]:
    """Prompt-history rows with no body anywhere: listed, never imported."""
    history = root / "history.jsonl"
    if not store.source_exists(history) or not store.is_confined(root, history):
        return []
    rows: dict[str, dict[str, Any]] = {}
    for _, record in store.iter_jsonl(history):
        sid = record.get("sessionId")
        display = record.get("display")
        if not isinstance(sid, str) or not sid or sid in seen:
            continue
        entry = rows.setdefault(sid, {"title": None, "ts": 0.0})
        if isinstance(display, str) and display.strip() and entry["title"] is None:
            entry["title"] = display.strip()
        entry["ts"] = max(entry["ts"], parse_ts(record.get("timestamp")))
    return [
        SourceSession(
            source="claude",
            source_id=sid,
            path=history,
            title=entry["title"],
            created_ts=entry["ts"],
            updated_ts=entry["ts"],
            availability="metadata_only",
            warnings=["conversation body unavailable; prompt history only"],
        )
        for sid, entry in rows.items()
    ]


def _enrich_titles(
    root: Path, rows: list[SourceSession], groups: dict[str, dict[str, Any]]
) -> None:
    desktop = DesktopTitles(root)
    for row in rows:
        group = groups.get(row.source_id)
        desktop.enrich(row, group["scan"]["titles"].get("custom") if group else None)


def _worst_availability(rows: list[SourceSession]) -> Availability:
    if any(row.availability == "full" for row in rows):
        return "full"
    if any(row.availability == "metadata_only" for row in rows):
        return "metadata_only"
    return "unsupported"


def _unreadable(path: Path, exc: Exception) -> SourceSession:
    return SourceSession(
        source="claude",
        source_id=f"unreadable:{path.name}",
        path=path,
        availability="unsupported",
        warnings=[f"source unreadable: {exc}"],
    )


def _stamp(stat: os.stat_result) -> tuple[int, ...]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _browse_files_with_stats(
    root: Path, status: store.BrowseStatus, index: dict[Path, tuple[tuple[int, ...], bytes]]
) -> dict[Path, tuple[tuple[int, ...] | None, int]]:
    """Keep project precedence. Fast hits never open a body or follow a link."""
    result: dict[Path, tuple[tuple[int, ...] | None, int]] = {}
    for base, subdirs in ((root / "projects", None), (root / "jobs", ("*", "tmp"))):
        candidates = sorted(
            p
            for p in status.files(base, subdirs=subdirs)
            if p.name.endswith(".jsonl") and not _sidecar_path(p)
        )
        for parent, paths in groupby(candidates, key=lambda p: p.parent):
            # Resolve no absolute path per warm hit. Pin the whole parent chain
            # once per directory; only an unchanged non-link can reuse metadata.
            # For links, misses and platforms without dir_fd, keep the existing
            # foreground confinement policy before any path-based body read.
            files = list(paths)
            hits: dict[Path, tuple[int, ...]] = {}
            mtimes: dict[Path, int] = {}
            try:
                with store.open_source_directory(root, *parent.relative_to(root).parts) as fd:
                    for path in files:
                        try:
                            info = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
                        except OSError:
                            continue
                        if stat.S_ISREG(info.st_mode):
                            stamp = _stamp(info)
                            mtimes[path] = info.st_mtime_ns
                            saved = index.get(path)
                            if saved is not None and saved[0] == stamp:
                                hits[path] = stamp
            except (OSError, ValueError):
                pass
            for path in files:
                if path in hits:
                    result[path] = (hits[path], mtimes[path])
                elif store.is_confined(base, path):
                    mtime = mtimes.get(path)
                    if mtime is None:
                        try:
                            mtime = path.stat().st_mtime_ns
                        except OSError:
                            mtime = 0
                    result[path] = (None, mtime)
    return result


def _safe_component(name: str) -> bool:
    return name not in ("", ".", "..") and not any(c in name for c in ("/", "\\", "\0"))


def _peek_session_id(path: Path) -> str | None:
    """Read only the leading lines of ``path`` to discover its embedded ``sessionId``."""
    with path.open("rb") as handle:
        return _first_session_id(handle)


def _first_session_id(handle: BinaryIO) -> str | None:
    # Keep the existing 64-record probe but never parse a clipped prefix as
    # a complete record. A valid first user message can be larger than 64 KiB.
    for _ in range(64):
        raw = handle.readline(store.MAX_LINE_BYTES + 1)
        if not raw or len(raw) > store.MAX_LINE_BYTES:
            break
        if not raw.strip():
            continue
        try:
            record = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if isinstance(record, dict):
            sid = record.get("sessionId")
            if isinstance(sid, str) and sid:
                return sid
    return None


class ClaudeAdapter(SourceAdapter):
    source = "claude"
    label = SOURCE_LABELS["claude"]

    def __init__(self) -> None:
        self._browse_lock = threading.Lock()
        self._desktop_titles = DesktopTitleCache()
        self._index: dict[Path, tuple[tuple[int, ...], bytes]] = {}
        self._index_bytes = 0
        self._sid_cache: dict[Path, tuple[tuple[int, ...], str | None]] = {}
        self._sid_cache_bytes = 0
        self._history_cache: tuple[Path, tuple[int, ...], dict[str, dict[str, Any]]] | None = None

    def _index_put(self, path: Path, stamp: tuple[int, ...], payload: bytes) -> None:
        entry_size = len(payload) + len(bytes(path))
        if entry_size > store.MAX_LINE_BYTES:
            return
        old = self._index.pop(path, None)
        if old is not None:
            self._index_bytes = max(0, self._index_bytes - (len(old[1]) + len(bytes(path))))
        while self._index and self._index_bytes + entry_size > store.MAX_LINE_BYTES:
            evicted = next(iter(self._index))
            _, old_payload = self._index.pop(evicted)
            self._index_bytes = max(0, self._index_bytes - (len(old_payload) + len(bytes(evicted))))
        self._index[path] = (stamp, payload)
        self._index_bytes += entry_size

    def _sid_cache_put(self, path: Path, stamp: tuple[int, ...], sid: str | None) -> None:
        limit = store.MAX_LINE_BYTES // 4
        entry_size = len(bytes(path)) + len(sid or "") + 64
        if entry_size > limit:
            return
        old = self._sid_cache.pop(path, None)
        if old is not None:
            self._sid_cache_bytes = max(
                0, self._sid_cache_bytes - (len(bytes(path)) + len(old[1] or "") + 64)
            )
        while self._sid_cache and self._sid_cache_bytes + entry_size > limit:
            evicted = next(iter(self._sid_cache))
            _, old_sid = self._sid_cache.pop(evicted)
            self._sid_cache_bytes = max(
                0, self._sid_cache_bytes - (len(bytes(evicted)) + len(old_sid or "") + 64)
            )
        self._sid_cache[path] = (stamp, sid)
        self._sid_cache_bytes += entry_size

    def _cached_history(
        self, root: Path, status: store.BrowseStatus | None = None
    ) -> dict[str, dict[str, Any]]:
        """Stat-stamped parse of confined history.jsonl."""
        history = root / "history.jsonl"
        stamp: tuple[int, ...] | None = None
        try:
            with store.open_source_directory(root) as root_fd:
                info = os.stat("history.jsonl", dir_fd=root_fd, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    if not store.is_confined(root, history):
                        return {}
                    info = history.stat()
                stamp = _stamp(info)
        except FileNotFoundError:
            self._history_cache = None
            return {}
        except OSError:
            try:
                if not store.source_exists(history) or not store.is_confined(root, history):
                    return {}
                stamp = _stamp(history.stat())
            except OSError:
                if status is None:
                    raise
                status.complete = False
                return {}

        if (
            self._history_cache is not None
            and self._history_cache[0] == history
            and self._history_cache[1] == stamp
        ):
            return self._history_cache[2]

        rows: dict[str, dict[str, Any]] = {}
        try:
            for _, record in store.iter_jsonl(history):
                sid = record.get("sessionId")
                display = record.get("display")
                if not isinstance(sid, str) or not sid:
                    continue
                entry = rows.setdefault(sid, {"title": None, "ts": 0.0})
                if isinstance(display, str) and display.strip() and entry["title"] is None:
                    entry["title"] = display.strip()
                entry["ts"] = max(entry["ts"], parse_ts(record.get("timestamp")))
        except OSError:
            if status is None:
                raise
            status.complete = False
            return {}
        approx = sum(len(sid) + len(str(e["title"] or "")) + 64 for sid, e in rows.items())
        if approx <= store.MAX_LINE_BYTES:
            self._history_cache = (history, stamp, rows)
        return rows

    def warm_browse(self, cancelled: threading.Event) -> None:
        """One desktop-only metadata pass; never visit history, state or memory.

        Use the existing one-source read ceiling across the whole warmup. The
        foreground walk fills any gaps and ignores files removed in the interim.
        A user already browsing owns the index; never queue a second scan.
        """
        if not self._browse_lock.acquire(blocking=False):
            return
        try:
            if cancelled.is_set() or self._index:
                return
            root = resolve_root()
            remaining = store.MAX_SOURCE_BYTES
            budget = store.MAX_LINE_BYTES
            for path, parent in _warm_files(root, cancelled):
                if cancelled.is_set() or not remaining or not budget:
                    break
                try:
                    # Do not follow any links or block on special files during
                    # unsolicited work. Foreground policy remains authoritative.
                    with store.open_source_file(parent, name=path.name) as handle:
                        opened = os.fstat(handle.fileno())
                        before = _stamp(opened)
                        size = opened.st_size
                        if size > remaining:
                            break
                        remaining -= size
                        result = _browse_summarize(
                            path, handle=handle, size=size, cancelled=cancelled
                        )
                    if cancelled.is_set():
                        break
                    if _stamp(os.stat(path.name, dir_fd=parent, follow_symlinks=False)) == before:
                        payload = json.dumps(result).encode()
                        entry_size = len(payload) + len(bytes(path))
                        budget -= entry_size
                        if budget < 0:
                            break
                        self._index[path] = (before, payload)
                        self._index_bytes += entry_size
                except (ValueError, OSError, OverflowError):
                    continue
        finally:
            self._browse_lock.release()

    def browse_page(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        query: str | None = None,
        include_subagents: bool = False,
        status: store.BrowseStatus | None = None,
    ) -> SessionPage:
        """Paginated newest-first browse backed by the stat-stamped metadata index."""
        cursor_key: tuple[int, str] | None = None
        if cursor is not None:
            ck, cid = decode_cursor(cursor)
            cursor_key = (-ck, cid)
        needle = (query or "").strip().lower()

        with self._browse_lock:
            status = status or store.BrowseStatus()
            root = resolve_root()
            files = _browse_files_with_stats(root, status, self._index)
            # Evict deleted files and replaced symlinks immediately.
            stale_index = [p for p in self._index if p not in files]
            for stale in stale_index:
                _, old_payload = self._index.pop(stale)
                self._index_bytes = max(
                    0, self._index_bytes - (len(old_payload) + len(bytes(stale)))
                )
            stale_sids = [p for p in self._sid_cache if p not in files]
            for stale in stale_sids:
                _, old_sid = self._sid_cache.pop(stale)
                self._sid_cache_bytes = max(
                    0, self._sid_cache_bytes - (len(bytes(stale)) + len(old_sid or "") + 64)
                )

            def indexed(path: Path) -> dict[str, Any]:
                hit_stamp, _ = files[path]
                before = hit_stamp or _stamp(path.stat())
                saved = self._index.get(path)
                if saved and saved[0] == before:
                    return json.loads(saved[1])
                result = _browse_summarize(path)
                if _stamp(path.stat()) == before:
                    self._index_put(path, before, json.dumps(result).encode())
                return result

            if include_subagents or (limit is None and cursor is None and not needle):
                history_rows = self._cached_history(root, status)
                rows = self._list_sessions(
                    indexed, include_subagents, root, files, status, history_rows=history_rows
                )
                if include_subagents:
                    return paginate_sessions(
                        rows,
                        limit=limit,
                        cursor=cursor,
                        query=query,
                        complete=status.complete,
                        total_if_unfiltered=len(rows),
                    )
                return SessionPage(
                    sessions=rows,
                    complete=status.complete,
                    has_more=False,
                    next_cursor=None,
                    total_count=len(rows),
                )

            projects_root = root / "projects"
            project_files: list[Path] = []
            job_files: list[Path] = []
            for path in files:
                if path.is_relative_to(projects_root):
                    project_files.append(path)
                else:
                    job_files.append(path)

            # Eagerly index job files (typically few/small) so alternates and
            # fork parents attach cleanly to their canonical sessionId.
            job_groups: dict[str, dict[str, Any]] = {}
            unreadable_jobs: list[tuple[int, str, SourceSession]] = []
            for path in job_files:
                _, mtime_ns = files[path]
                try:
                    scan = indexed(path)
                except (OSError, ValueError) as exc:
                    status.complete = False
                    row = _unreadable(path, exc)
                    unreadable_jobs.append((mtime_ns, path.relative_to(root).as_posix(), row))
                    continue
                sid = scan.get("session_id")
                if not sid:
                    continue
                group = job_groups.setdefault(
                    sid,
                    {
                        "alternates": [],
                        "scan": {**scan, "titles": dict(scan["titles"])},
                        "job": {},
                        "mtime_ns": mtime_ns,
                    },
                )
                group["alternates"].append(path)
                group["mtime_ns"] = max(group["mtime_ns"], mtime_ns)
                job = _job_state(path, root)
                if job:
                    group["job"] = job
                current = group["scan"]
                current["created"] = min(
                    filter(None, [current["created"], scan["created"]]), default=0.0
                )
                current["updated"] = max(current["updated"], scan["updated"])
                current["messages"] = _merge_message_counts(current["messages"], scan["messages"])
                current["compactions"] = max(current["compactions"], scan["compactions"])
                current["titles"] = {**scan["titles"], **current["titles"]}
                current["cwd"] = current["cwd"] or scan["cwd"]
                current["model"] = current["model"] or scan["model"]

            history_rows = self._cached_history(root, status)
            stem_counts: dict[str, int] = {}
            for p in project_files:
                stem_counts[p.stem] = stem_counts.get(p.stem, 0) + 1
            need_sid_reconcile = any(sid not in stem_counts for sid in history_rows) or any(
                sid not in stem_counts for sid in job_groups
            )

            def group_key_for(path: Path) -> str:
                hit_stamp, _ = files[path]
                saved = self._index.get(path)
                if hit_stamp is not None and saved is not None and saved[0] == hit_stamp:
                    try:
                        sid = json.loads(saved[1]).get("session_id")
                        if isinstance(sid, str) and sid:
                            return sid
                    except ValueError:
                        pass
                if need_sid_reconcile or stem_counts.get(path.stem, 0) > 1:
                    try:
                        stamp = hit_stamp or _stamp(path.stat())
                    except OSError:
                        return path.stem
                    cached_sid = self._sid_cache.get(path)
                    if cached_sid is not None and cached_sid[0] == stamp:
                        return cached_sid[1] or path.stem
                    try:
                        peeked = _peek_session_id(path)
                    except OSError:
                        return path.stem
                    self._sid_cache_put(path, stamp, peeked)
                    if peeked:
                        return peeked
                return path.stem

            project_groups: dict[str, list[Path]] = {}
            for path in project_files:
                project_groups.setdefault(group_key_for(path), []).append(path)

            known_project_keys = set(project_groups)
            candidates: list[tuple[int, str, str, Any]] = []
            for group_key, group_paths in project_groups.items():
                mtime_ns = max(files[p][1] for p in group_paths)
                jg = job_groups.get(group_key)
                if jg is not None:
                    mtime_ns = max(mtime_ns, jg["mtime_ns"])
                candidates.append(
                    (
                        mtime_ns,
                        cursor_tie_breaker(f"project:{group_key}"),
                        "project_group",
                        group_paths,
                    )
                )
            for sid, jg in job_groups.items():
                if sid not in known_project_keys:
                    candidates.append(
                        (jg["mtime_ns"], cursor_tie_breaker(f"job:{sid}"), "job", (sid, jg))
                    )
            for mtime_ns, rel_cid, row in unreadable_jobs:
                candidates.append((mtime_ns, cursor_tie_breaker(rel_cid), "unreadable", row))
            history_path = root / "history.jsonl"
            for sid, entry in history_rows.items():
                if sid in known_project_keys or sid in job_groups:
                    continue
                candidates.append(
                    (
                        session_rank_key_ns(entry["ts"]),
                        cursor_tie_breaker(f"history:{sid}"),
                        "history",
                        (sid, entry),
                    )
                )

            candidates.sort(key=lambda item: (-item[0], item[1]))

            matched: list[tuple[int, str, SourceSession]] = []
            desktop = DesktopTitles(root, self._desktop_titles)
            seen_sids: set[str] = set()
            need = limit + 1 if limit is not None else None
            for rank_key_ns, cid, kind, payload in candidates:
                if cursor_key is not None and (-rank_key_ns, cid) <= cursor_key:
                    continue
                emitted_rows: list[SourceSession] = []
                if kind == "unreadable":
                    emitted_rows.append(payload)
                elif kind == "history":
                    sid, entry = payload
                    if sid in seen_sids:
                        continue
                    seen_sids.add(sid)
                    emitted_rows.append(
                        SourceSession(
                            source="claude",
                            source_id=sid,
                            path=history_path,
                            title=entry["title"],
                            created_ts=entry["ts"],
                            updated_ts=entry["ts"],
                            availability="metadata_only",
                            warnings=["conversation body unavailable; prompt history only"],
                        )
                    )
                    desktop.enrich(emitted_rows[-1])
                elif kind == "job":
                    sid, jg = payload
                    if sid in seen_sids:
                        continue
                    seen_sids.add(sid)
                    scan = jg["scan"]
                    alternates = jg["alternates"]
                    job = jg["job"]
                    primary = alternates[0] if alternates else root
                    title = _scan_title(scan, sid)
                    emitted_rows.append(
                        ClaudeSession(
                            source="claude",
                            source_id=sid,
                            path=primary,
                            project_claims=frozenset(),
                            alternate_paths=[p for p in alternates if p != primary],
                            fork_parent_source_id=job.get("forkParentSessionId"),
                            title=title,
                            topic=scan.get("topic", "") if len(alternates) == 1 else "",
                            cwd=scan["cwd"] or job.get("cwd"),
                            created_ts=scan["created"] or parse_ts(job.get("createdAt")),
                            updated_ts=scan["updated"] or parse_ts(job.get("updatedAt")),
                            message_count=scan["messages"],
                            compaction_count=scan["compactions"],
                            availability="full",
                            model=scan["model"],
                        )
                    )
                    desktop.enrich(emitted_rows[-1], scan["titles"].get("custom"))
                else:
                    group_paths: list[Path] = payload
                    local_groups: dict[str, dict[str, Any]] = {}
                    for path in group_paths:
                        try:
                            scan = indexed(path)
                        except (OSError, ValueError) as exc:
                            status.complete = False
                            emitted_rows.append(_unreadable(path, exc))
                            continue
                        sid = scan.get("session_id")
                        if not sid or sid in seen_sids:
                            continue
                        lg = local_groups.setdefault(
                            sid,
                            {
                                "canonical": path,
                                "project_claims": set(),
                                "scan": {**scan, "titles": dict(scan["titles"])},
                            },
                        )
                        lg["canonical"] = path
                        lg["scan"]["topic"] = scan.get("topic", "")
                        if comp := project_component(root, path, sid):
                            lg["project_claims"].add(comp)
                        current = lg["scan"]
                        current["created"] = min(
                            filter(None, [current["created"], scan["created"]]), default=0.0
                        )
                        current["updated"] = max(current["updated"], scan["updated"])
                        current["messages"] = _merge_message_counts(
                            current["messages"], scan["messages"]
                        )
                        current["compactions"] = max(current["compactions"], scan["compactions"])
                        current["titles"] = {**scan["titles"], **current["titles"]}
                        current["cwd"] = current["cwd"] or scan["cwd"]
                        current["model"] = current["model"] or scan["model"]
                    for sid, lg in local_groups.items():
                        seen_sids.add(sid)
                        merged = lg["scan"]
                        canonical = lg["canonical"]
                        alternates: list[Path] = []
                        job: dict[str, Any] = {}
                        jg = job_groups.get(sid)
                        if jg is not None:
                            jscan = jg["scan"]
                            alternates = list(jg["alternates"])
                            job = jg["job"]
                            merged["created"] = min(
                                filter(None, [merged["created"], jscan["created"]]), default=0.0
                            )
                            merged["updated"] = max(merged["updated"], jscan["updated"])
                            merged["messages"] = _merge_message_counts(
                                merged["messages"], jscan["messages"]
                            )
                            merged["compactions"] = max(merged["compactions"], jscan["compactions"])
                            merged["titles"] = {**jscan["titles"], **merged["titles"]}
                            merged["cwd"] = merged["cwd"] or jscan["cwd"]
                            merged["model"] = merged["model"] or jscan["model"]
                        title = _scan_title(merged, sid)
                        emitted_rows.append(
                            ClaudeSession(
                                source="claude",
                                source_id=sid,
                                path=canonical,
                                project_claims=frozenset(lg["project_claims"]),
                                alternate_paths=alternates,
                                fork_parent_source_id=job.get("forkParentSessionId"),
                                title=title,
                                topic=merged.get("topic", "") if not alternates else "",
                                cwd=merged["cwd"] or job.get("cwd"),
                                created_ts=merged["created"] or parse_ts(job.get("createdAt")),
                                updated_ts=merged["updated"] or parse_ts(job.get("updatedAt")),
                                message_count=merged["messages"],
                                compaction_count=merged["compactions"],
                                availability="full",
                                model=merged["model"],
                            )
                        )
                        desktop.enrich(emitted_rows[-1], merged["titles"].get("custom"))

                for row in emitted_rows:
                    if needle and not matches_query(row, needle):
                        continue
                    matched.append((rank_key_ns, cid, row))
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

    def browse_sessions(
        self, *, include_subagents: bool = False, status: store.BrowseStatus | None = None
    ) -> list[SourceSession]:
        """Re-walk confined paths even on concurrent Refresh. Only per-file
        metadata is reusable: job state, grouping, history-only rows and project
        claims must reflect the current files. Preview/import always scan afresh.
        """
        return self.browse_page(
            limit=None, include_subagents=include_subagents, status=status
        ).sessions

    def child_links(self) -> dict[str, str]:
        return {sid: owner for sid, (_, owner) in _agent_files(resolve_root()).items()}

    def resolve_sessions(
        self,
        session_ids: Sequence[str],
        *,
        include_subagents: bool = False,
        status: store.BrowseStatus | None = None,
        full_validation: bool = True,
    ) -> list[SourceSession]:
        """O(K) resolution preserving multi-project claims, job alternates and history."""
        root = resolve_root()
        child_ids = {sid for sid in session_ids if sid.startswith(_AGENT_PREFIX)}
        children = _agent_rows(root, child_ids) if include_subagents and child_ids else []
        wanted = set(session_ids) - child_ids
        if not wanted:
            return children
        projects = root / "projects"
        jobs = root / "jobs"
        candidate_paths: list[Path] = []
        seen_paths: set[Path] = set()

        def dir_accessible(path: Path) -> bool:
            try:
                return path.is_dir()
            except OSError:
                if status is not None:
                    status.complete = False
                return False

        def add_candidate(path: Path, base: Path) -> None:
            if path in seen_paths:
                return
            try:
                if store.is_confined(base, path) and path.is_file():
                    seen_paths.add(path)
                    candidate_paths.append(path)
            except OSError:
                if status is not None:
                    status.complete = False

        # 1. Direct project paths across all project subdirs (preserves project_claims).
        safe_wanted = [sid for sid in wanted if _safe_component(sid)]
        projects_ok = dir_accessible(projects)
        if projects_ok:
            try:
                with os.scandir(projects) as entries:
                    for entry in entries:
                        try:
                            if not entry.is_dir(follow_symlinks=False):
                                continue
                        except OSError:
                            if status is not None:
                                status.complete = False
                            continue
                        proj_dir = projects / entry.name
                        for sid in safe_wanted:
                            target = proj_dir / f"{sid}.jsonl"
                            try:
                                exists = target.exists()
                            except OSError:
                                if status is not None:
                                    status.complete = False
                                # Keep checking remaining readable sibling project dirs.
                                break
                            if exists:
                                add_candidate(target, projects)
            except OSError:
                if status is not None:
                    status.complete = False

        # 2. Index hints (catches nested or differently-named files already seen).
        with self._browse_lock:
            for path, (_, payload) in list(self._index.items()):
                try:
                    meta = json.loads(payload)
                except ValueError:
                    continue
                if meta.get("session_id") in wanted:
                    base = projects if path.is_relative_to(projects) else jobs
                    add_candidate(path, base)

        # 3. Job copies (typically few; attach alternate_paths & forkParentSessionId).
        if dir_accessible(jobs):
            try:
                for path in sorted(jobs.glob("*/tmp/*.jsonl")):
                    add_candidate(path, jobs)
            except OSError:
                if status is not None:
                    status.complete = False

        candidate_paths.sort(key=lambda path: (path.is_relative_to(jobs), path))

        def scan_one(path: Path) -> dict[str, Any]:
            if full_validation:
                return _scan_group(path)
            with self._browse_lock:
                before = _stamp(path.stat())
                saved = self._index.get(path)
                if saved and saved[0] == before:
                    return json.loads(saved[1])
            result = _browse_summarize(path)
            try:
                after = _stamp(path.stat())
            except OSError:
                return result
            if after == before:
                with self._browse_lock:
                    self._index_put(path, before, json.dumps(result).encode())
            return result

        groups: dict[str, dict[str, Any]] = {}
        unreadable_rows: list[SourceSession] = []

        def merge_paths(paths: Iterable[Path]) -> None:
            for path in paths:
                try:
                    scan = scan_one(path)
                except (OSError, ValueError) as exc:
                    if status is not None:
                        status.complete = False
                    if f"unreadable:{path.name}" in wanted:
                        unreadable_rows.append(_unreadable(path, exc))
                    continue
                sid = scan.get("session_id")
                if not sid or sid not in wanted:
                    continue
                group = groups.setdefault(
                    sid,
                    {
                        "canonical": None,
                        "project_claims": set(),
                        "alternates": [],
                        "scan": {**scan, "titles": dict(scan["titles"])},
                        "job": {},
                    },
                )
                job = _job_state(path, root)
                if path.is_relative_to(projects):
                    group["canonical"] = path
                    group["scan"]["topic"] = scan.get("topic", "")
                    if component := project_component(root, path, sid):
                        group["project_claims"].add(component)
                else:
                    group["alternates"].append(path)
                if job:
                    group["job"] = job
                current = group["scan"]
                current["created"] = min(
                    filter(None, [current["created"], scan["created"]]), default=0.0
                )
                current["updated"] = max(current["updated"], scan["updated"])
                current["messages"] = _merge_message_counts(current["messages"], scan["messages"])
                current["compactions"] = max(current["compactions"], scan["compactions"])
                current["titles"] = {**scan["titles"], **current["titles"]}
                current["cwd"] = current["cwd"] or scan["cwd"]
                current["model"] = current["model"] or scan["model"]

        merge_paths(candidate_paths)
        found_ids = set(groups) | {r.source_id for r in unreadable_rows}
        missing = wanted - found_ids
        jobs_only = {sid for sid, g in groups.items() if g["canonical"] is None}
        if (missing or jobs_only) and projects_ok:
            # Fallback for IDs not found at projects/*/{sid}.jsonl (nested subagent
            # paths, files whose filename != embedded sessionId, or job-only matches
            # that may still have a canonical project copy).
            extra_paths: list[Path] = []
            try:
                walker = (
                    (p for p in status.files(projects) if p.name.endswith(".jsonl"))
                    if status is not None
                    else projects.rglob("*.jsonl")
                )
                for path in sorted(walker):
                    if (
                        not _sidecar_path(path)
                        and path not in seen_paths
                        and store.is_confined(projects, path)
                    ):
                        seen_paths.add(path)
                        extra_paths.append(path)
            except OSError:
                if status is not None:
                    status.complete = False
            if extra_paths:
                merge_paths(extra_paths)
                found_ids = set(groups) | {r.source_id for r in unreadable_rows}
                missing = wanted - found_ids

        rows: list[SourceSession] = list(unreadable_rows)
        for sid, group in groups.items():
            scan = group["scan"]
            canonical = group["canonical"]
            alternates = group["alternates"]
            job = group["job"]
            title = _scan_title(scan, sid)
            primary = canonical or (alternates[0] if alternates else root)
            other_paths = [p for p in alternates if p != primary]
            rows.append(
                ClaudeSession(
                    source="claude",
                    source_id=sid,
                    path=primary,
                    project_claims=frozenset(group["project_claims"]),
                    alternate_paths=other_paths,
                    fork_parent_source_id=job.get("forkParentSessionId"),
                    title=title,
                    topic=scan.get("topic", "") if not other_paths else "",
                    cwd=scan["cwd"] or job.get("cwd"),
                    created_ts=scan["created"] or parse_ts(job.get("createdAt")),
                    updated_ts=scan["updated"] or parse_ts(job.get("updatedAt")),
                    message_count=scan["messages"],
                    compaction_count=scan["compactions"],
                    availability="full",
                    model=scan["model"],
                )
            )

        if missing:
            try:
                if full_validation:
                    history_sessions = _history_only(root, found_ids)
                    rows.extend(s for s in history_sessions if s.source_id in missing)
                else:
                    with self._browse_lock:
                        hrows = self._cached_history(root, status)
                    history_path = root / "history.jsonl"
                    for sid in missing:
                        entry = hrows.get(sid)
                        if entry is not None:
                            rows.append(
                                SourceSession(
                                    source="claude",
                                    source_id=sid,
                                    path=history_path,
                                    title=entry["title"],
                                    created_ts=entry["ts"],
                                    updated_ts=entry["ts"],
                                    availability="metadata_only",
                                    warnings=["conversation body unavailable; prompt history only"],
                                )
                            )
            except OSError:
                if status is None:
                    raise
                status.complete = False

        _enrich_titles(root, rows, groups)
        if include_subagents:
            _warn_inline(rows, groups)
        rows.extend(children)
        rows.sort(key=lambda row: (-row.updated_ts, row.source_id))
        return rows

    def probe(self) -> SourceInfo:
        root = resolve_root()
        # History survives transcript deletion. Its metadata-only rows should
        # remain reachable even when the projects and jobs trees are gone.
        detected = (
            store.source_exists(root / "projects", directory=True)
            or store.source_exists(root / "jobs", directory=True)
            or (
                store.source_exists(root / "history.jsonl")
                and store.is_confined(root, root / "history.jsonl")
            )
        )
        return SourceInfo(
            source="claude",
            label=self.label,
            root=root,
            detected=detected,
            detail="" if detected else f"no Claude store at {root}",
            detail_key="" if detected else "claude_missing",
            detail_path="" if detected else str(root),
        )

    def detect(self) -> SourceInfo:
        info = self.probe()
        rows: list[SourceSession] = []
        if info.detected:
            try:
                rows = self.list_sessions()
            except OSError:
                pass
        info.session_count = len(rows)
        info.availability = _worst_availability(rows)
        return info

    def list_sessions(self, *, include_subagents: bool = False) -> list[SourceSession]:
        root = resolve_root()
        return self._list_sessions(_scan_group, include_subagents, root, _files(root))

    def _list_sessions(
        self,
        scan_file: Callable[[Path], dict[str, Any]],
        include_subagents: bool,
        root: Path,
        files: Iterable[Path],
        status: store.BrowseStatus | None = None,
        *,
        history_rows: dict[str, dict[str, Any]] | None = None,
    ) -> list[SourceSession]:
        groups: dict[str, dict[str, Any]] = {}
        rows: list[SourceSession] = []
        for path in files:
            try:
                scan = scan_file(path)
            except (OSError, ValueError) as exc:
                if status is not None:
                    status.complete = False
                rows.append(_unreadable(path, exc))
                continue
            sid = scan["session_id"]
            if not sid:
                continue
            group = groups.setdefault(
                sid,
                {
                    "canonical": None,
                    "project_claims": set(),
                    "alternates": [],
                    "scan": {**scan, "titles": dict(scan["titles"])},
                    "job": {},
                },
            )
            job = _job_state(path, root)
            if path.is_relative_to(root / "projects"):
                # Keep legacy transcript precedence, but remember *all* top-level
                # claims before that precedence collapses them to one session.
                group["canonical"] = path
                group["scan"]["topic"] = scan.get("topic", "")
                if component := project_component(root, path, sid):
                    group["project_claims"].add(component)
            else:
                group["alternates"].append(path)
            if job:
                group["job"] = job
            current = group["scan"]
            current["created"] = min(
                filter(None, [current["created"], scan["created"]]), default=0.0
            )
            current["updated"] = max(current["updated"], scan["updated"])
            current["messages"] = _merge_message_counts(current["messages"], scan["messages"])
            current["compactions"] = max(current["compactions"], scan["compactions"])
            current["titles"] = {**scan["titles"], **current["titles"]}
            current["cwd"] = current["cwd"] or scan["cwd"]
            current["model"] = current["model"] or scan["model"]
        for sid, group in groups.items():
            scan = group["scan"]
            canonical = group["canonical"]
            alternates = group["alternates"]
            job = group["job"]
            title = _scan_title(scan, sid)
            primary = canonical or (alternates[0] if alternates else root)
            other_paths = [p for p in alternates if p != primary]
            rows.append(
                ClaudeSession(
                    source="claude",
                    source_id=sid,
                    path=primary,
                    project_claims=frozenset(group["project_claims"]),
                    alternate_paths=other_paths,
                    fork_parent_source_id=job.get("forkParentSessionId"),
                    title=title,
                    topic=scan.get("topic", "") if not other_paths else "",
                    cwd=scan["cwd"] or job.get("cwd"),
                    created_ts=scan["created"] or parse_ts(job.get("createdAt")),
                    updated_ts=scan["updated"] or parse_ts(job.get("updatedAt")),
                    message_count=scan["messages"],
                    compaction_count=scan["compactions"],
                    availability="full",
                    model=scan["model"],
                )
            )
        if history_rows is not None:
            history_path = root / "history.jsonl"
            for sid, entry in history_rows.items():
                if sid in groups:
                    continue
                rows.append(
                    SourceSession(
                        source="claude",
                        source_id=sid,
                        path=history_path,
                        title=entry["title"],
                        created_ts=entry["ts"],
                        updated_ts=entry["ts"],
                        availability="metadata_only",
                        warnings=["conversation body unavailable; prompt history only"],
                    )
                )
        else:
            try:
                rows.extend(_history_only(root, set(groups)))
            except OSError:
                if status is None:
                    raise
                status.complete = False
        _enrich_titles(root, rows, groups)
        if include_subagents:
            _warn_inline(rows, groups)
            rows.extend(_agent_rows(root))
        rows.sort(key=lambda row: row.updated_ts, reverse=True)
        return rows

    def preview_counts(self, session: SourceSession) -> tuple[int, int]:
        """Listing metadata only; preview must not build the mapped graph."""
        return int(session.message_count or 0), int(session.compaction_count or 0)

    def read_session(self, session: SourceSession) -> Iterator[SourceEvent]:
        stats: dict[str, int] = {}
        records = _load_records(session, stats)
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
        previous_model: str | None = None
        for index, (segment, path_ids, marker) in enumerate(_active_segments(records)):
            call_ids = {
                str(block.get("id"))
                for record in segment
                if _uuid(record) in path_ids and record.get("type") == "assistant"
                for block in _blocks(record)
                if block.get("type") == "tool_use" and block.get("id")
            }
            for record in segment:
                if _is_sidechain(record) or _is_meta(record):
                    continue
                rid = _uuid(record)
                kind = record.get("type")
                on_path = rid in path_ids
                if kind == "user":
                    blocks = _blocks(record)
                    results = [b for b in blocks if b.get("type") == "tool_result"]
                    if results:
                        for block in results:
                            call_id = str(block.get("tool_use_id") or "")
                            if call_id not in call_ids:
                                continue
                            yield _tool_result_event(
                                record, block, call_id, f"{rid}:result:{call_id}"
                            )
                        if not on_path:
                            continue
                    if not on_path:
                        continue
                    text = _plain_text(record)
                    images = _images(record)
                    if text.strip() or images:
                        yield SourceEvent(
                            source_event_id=rid or f"user:{index}:{ordinal(record)}",
                            parent_source_event_id=record.get("parentUuid"),
                            ts=parse_ts(record.get("timestamp")),
                            kind="user",
                            text=[text] if text else [],
                            images=images,
                        )
                elif kind == "assistant":
                    if not on_path:
                        continue
                    message = json_object(record.get("message"))
                    model = message.get("model")
                    if isinstance(model, str) and model and model != previous_model:
                        previous_model = model
                        yield SourceEvent(
                            source_event_id=f"{rid}:model",
                            parent_source_event_id=record.get("parentUuid"),
                            ts=parse_ts(record.get("timestamp")),
                            kind="model_change",
                            model=model,
                        )
                    text_blocks: list[str] = []
                    thinking: list[str] = []
                    tool_calls: list[dict[str, Any]] = []
                    for block in _blocks(record):
                        if block.get("type") == "text" and isinstance(block.get("text"), str):
                            text_blocks.append(block["text"])
                        elif block.get("type") == "thinking" and isinstance(
                            block.get("thinking"), str
                        ):
                            thinking.append(block["thinking"])
                        elif block.get("type") == "tool_use":
                            tool_calls.append(
                                {
                                    "id": str(block.get("id") or ""),
                                    "name": str(block.get("name") or ""),
                                    "arguments": (
                                        block.get("input")
                                        if isinstance(block.get("input"), dict)
                                        else {}
                                    ),
                                }
                            )
                    if text_blocks or thinking or tool_calls:
                        yield SourceEvent(
                            source_event_id=rid or f"assistant:{index}:{ordinal(record)}",
                            parent_source_event_id=record.get("parentUuid"),
                            ts=parse_ts(record.get("timestamp")),
                            kind="assistant",
                            text=text_blocks,
                            thinking=thinking,
                            tool_calls=tool_calls,
                        )
            if marker is not None:
                event = _compaction_event(marker)
                if event is not None:
                    yield event

        title = _title(records)
        if title:
            yield SourceEvent(
                source_event_id="title:custom" if title[1] else "title:ai",
                parent_source_event_id=None,
                ts=session.updated_ts,
                kind="title",
                text=[title[0]],
                raw_flags={"user_set": title[1]},
            )

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]:
        return self.read_memory_with_project_scope(sessions).records

    def read_memory_with_project_scope(
        self,
        sessions: Sequence[SourceSession],
        *,
        approved: dict[str, ClaudeProjectPin] | None = None,
    ) -> ClaudeMemoryRead:
        root = resolve_root()
        scoped = read_project_memory(root, sessions, approved=approved)
        # A disappeared approval cohort still needs a project-memory warning,
        # but it must not cause a legacy/global memory-only import.
        if sessions or approved is None:
            legacy = self._read_legacy_memory(root, sessions)
            remaining = max(0, MAX_MEMORY_RECORDS - len(legacy))
            if len(scoped.records) > remaining:
                scoped.notice(
                    "",
                    "limit",
                    "Some Claude project memory was omitted at the memory record limit.",
                )
            scoped.records = legacy + scoped.records[:remaining]
        return scoped

    def _read_legacy_memory(
        self, root: Path, sessions: Sequence[SourceSession]
    ) -> list[MemoryRecord]:
        records: list[MemoryRecord] = []
        for name in ("CLAUDE.md", "CLAUDE.local.md"):
            path = root / name
            if path.is_file() and store.is_confined(root, path):
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                records.append(
                    MemoryRecord(
                        source_id=name,
                        title=f"Claude instructions ({name})",
                        body=text,
                        tags=["claude", "instructions"],
                        created_ts=path.stat().st_mtime,
                        uri=str(path),
                        status="candidate",
                        scope_hint="instruction",
                    )
                )
        user_memory = root / "agent-memory"
        if user_memory.is_dir():
            records.extend(_memory_dir(user_memory, "personal", None))
        for session in sessions:
            # A linked agent's cwd is provenance, not permission to discover
            # another project's memory through a foreign transcript field.
            if session.kind == "subagent" or not session.cwd:
                continue
            cwd = Path(session.cwd).expanduser()
            for name, local in (
                (cwd / ".claude" / "agent-memory", False),
                (cwd / ".claude" / "agent-memory-local", True),
            ):
                if name.is_dir():
                    records.extend(_memory_dir(name, "work", session.source_id, local=local))
        legacy = root / "memory"
        if legacy.is_dir():
            records.extend(_memory_dir(legacy, "work", None))
        return records


def _memory_dir(
    root: Path,
    hint: Literal["personal", "work", "instruction"],
    thread: str | None,
    *,
    local: bool = False,
) -> list[MemoryRecord]:
    records: list[MemoryRecord] = []
    for path in sorted(root.rglob("*.md")):
        if not store.is_confined(root, path):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        heading = ""
        for index, line in enumerate(text.splitlines()):
            stripped = line.strip()
            if stripped.startswith("#"):
                heading = stripped.lstrip("#").strip()
                continue
            if not stripped.startswith(("- ", "* ")):
                continue
            body = stripped[2:].strip()
            if not body:
                continue
            records.append(
                MemoryRecord(
                    source_id=f"{path}:{index}",
                    title=(heading or body)[:150],
                    body=body,
                    tags=["claude", "local" if local else "agent-memory"],
                    created_ts=path.stat().st_mtime,
                    uri=str(path),
                    status="candidate",
                    scope_hint=hint,
                    thread_source_id=thread,
                )
            )
            if len(records) >= 5000:
                return records
    return records


def _load_records(
    session: SourceSession, stats: dict[str, int] | None = None
) -> list[dict[str, Any]]:
    root = resolve_root()
    if session.kind == "subagent":
        _, parent, _ = session.source_id.split(":")
        if _agent_parent(root, session.path, parent) != session.parent_source_id:
            raise ValueError("claude_agent_parent_changed")
        rows = _agent_records(root, session.path, session.source_id, stats)
        records = _session_records((record for _, record in rows), session.source_id)
        if not records:
            raise ValueError("claude_agent_identity_changed")
        return records

    def copies() -> Iterator[dict[str, Any]]:
        for path in (session.path, *session.alternate_paths):
            try:
                for _, record in _confined_records(root, path, stats):
                    yield record
            except FileNotFoundError:
                continue  # A canonical conversation can survive a deleted job copy.

    return _session_records(copies(), session.source_id)


def _session_records(rows: Iterable[dict[str, Any]], sid: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in rows:
        rid = _uuid(record)
        if rid and rid in seen:
            continue
        if record.get("sessionId") not in (None, "", sid) and not _is_boundary(record):
            continue
        if rid:
            seen.add(rid)
        records.append(record)
        if len(records) > MAX_RECORDS:
            return records
    return _include_branch_ancestors(records, sid)


def _include_branch_ancestors(records: list[dict[str, Any]], sid: str) -> list[dict[str, Any]]:
    """Keep no-sessionId rows only when an included row descends from them."""
    parents = {_uuid(record): record.get("parentUuid") for record in records if _uuid(record)}
    included = {
        _uuid(record)
        for record in records
        if record.get("sessionId") == sid or _is_boundary(record)
    }
    cursor = list(included)
    while cursor:
        rid = cursor.pop()
        parent = parents.get(rid)
        if isinstance(parent, str) and parent and parent not in included:
            included.add(parent)
            cursor.append(parent)
    return [
        record
        for record in records
        if not _uuid(record) or _uuid(record) in included or _is_boundary(record)
    ]


def _segment(
    records: list[dict[str, Any]],
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    segments: list[list[dict[str, Any]]] = []
    compactions: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    index = 0
    while index < len(records):
        record = records[index]
        if _is_boundary(record):
            segments.append(current)
            current = []
            summary = None
            if (
                record.get("type") == "system"
                and record.get("subtype") == "compact_boundary"
                and index + 1 < len(records)
                and records[index + 1].get("isCompactSummary")
            ):
                summary = records[index + 1]
                index += 1
            compactions.append(
                {
                    "boundary": record,
                    "summary": (
                        summary
                        if summary is not None
                        else (
                            record
                            if record.get("isCompactSummary") or record.get("type") == "summary"
                            else None
                        )
                    ),
                    "legacy": record.get("type") == "summary",
                }
            )
            index += 1
            continue
        current.append(record)
        index += 1
    segments.append(current)
    return segments, compactions


def _active_segments(
    records: list[dict[str, Any]],
) -> Iterator[tuple[list[dict[str, Any]], set[str], dict[str, Any] | None]]:
    segments, compactions = _segment(records)
    for index, segment in enumerate(segments):
        marker = compactions[index] if index < len(compactions) else None
        logical = marker["boundary"].get("logicalParentUuid") if marker else None
        leaf = logical if isinstance(logical, str) else None
        yield segment, _active_path(segment, leaf), marker


def _active_path(segment: list[dict[str, Any]], explicit_leaf: str | None) -> set[str]:
    by_id = {_uuid(record): record for record in segment if _uuid(record)}
    if explicit_leaf and explicit_leaf in by_id:
        leaf = by_id[explicit_leaf]
    else:
        has_child = {
            str(record.get("parentUuid"))
            for record in segment
            if isinstance(record.get("parentUuid"), str)
        }
        candidates = [
            record
            for record in segment
            if _uuid(record)
            and _uuid(record) not in has_child
            and record.get("type") in ("user", "assistant")
            and not _is_meta(record)
            and not _is_sidechain(record)
        ]
        if not candidates:
            candidates = [
                record
                for record in segment
                if _uuid(record)
                and record.get("type") in ("user", "assistant")
                and not _is_meta(record)
                and not _is_sidechain(record)
            ]
        if not candidates:
            return set()
        leaf = max(candidates, key=lambda record: parse_ts(record.get("timestamp")))
    path_ids: set[str] = set()
    cursor = leaf
    while cursor is not None and _uuid(cursor) and _uuid(cursor) not in path_ids:
        path_ids.add(_uuid(cursor))
        parent = cursor.get("parentUuid")
        cursor = by_id.get(parent) if isinstance(parent, str) else None
    return path_ids


def _images(record: dict[str, Any]) -> list[ImageContent]:
    images: list[ImageContent] = []
    for block in _blocks(record):
        if block.get("type") != "image":
            continue
        source = json_object(block.get("source"))
        if source.get("type") == "base64" and isinstance(source.get("data"), str):
            images.append(
                ImageContent(
                    data=source["data"],
                    mime_type=str(source.get("media_type") or "image/png"),
                )
            )
    return images


def _tool_result_event(
    record: dict[str, Any], block: dict[str, Any], call_id: str, source_event_id: str
) -> SourceEvent:
    content = block.get("content")
    texts: list[str] = []
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                texts.append(str(item.get("text") or ""))
    return SourceEvent(
        source_event_id=source_event_id,
        parent_source_event_id=record.get("parentUuid"),
        ts=parse_ts(record.get("timestamp")),
        kind="tool_result",
        tool_result={
            "tool_call_id": call_id,
            "tool_name": "",
            "content": texts,
            "is_error": bool(block.get("is_error")),
        },
    )


def _compaction_event(compaction: dict[str, Any]) -> SourceEvent | None:
    boundary = json_object(compaction.get("boundary"))
    summary_record = compaction.get("summary") or {}
    if compaction.get("legacy"):
        summary = str(summary_record.get("summary") or "")
    else:
        summary = _plain_text(summary_record)
    metadata = json_object(boundary.get("compactMetadata"))
    summary_id = _uuid(summary_record) or _uuid(boundary)
    if not summary.strip():
        return None
    details: dict[str, Any] = {}
    for key in ("trigger", "postTokens", "cumulativeDroppedTokens", "durationMs"):
        if key in metadata:
            details[key] = metadata[key]
    for key in ("preservedSegment", "preservedMessages"):
        if isinstance(metadata.get(key), dict):
            details[key] = metadata[key]
    if boundary.get("logicalParentUuid"):
        details["logical_parent_uuid"] = boundary["logicalParentUuid"]
    if compaction.get("legacy"):
        details["leaf_uuid"] = summary_record.get("leafUuid")
        details["legacy_summary"] = True
    return SourceEvent(
        source_event_id=summary_id or "compaction",
        parent_source_event_id=boundary.get("parentUuid"),
        ts=parse_ts(summary_record.get("timestamp") or boundary.get("timestamp")),
        kind="compaction",
        compaction=CompactionInfo(
            summary=summary,
            first_kept_source_id=None,
            tokens_before=int(metadata.get("preTokens") or 0),
            details=details,
            summary_source_id=summary_id,
        ),
    )


def _title(records: list[dict[str, Any]]) -> tuple[str, bool] | None:
    custom: str | None = None
    ai: str | None = None
    for record in records:
        if record.get("type") == "custom-title" and isinstance(record.get("customTitle"), str):
            custom = record["customTitle"]
        elif record.get("type") == "ai-title" and isinstance(record.get("aiTitle"), str):
            ai = record["aiTitle"]
    if custom and custom.strip():
        return custom.strip(), True
    if ai and ai.strip():
        return ai.strip(), False
    return None


_ordinal_counter: dict[int, int] = {}


def ordinal(record: dict[str, Any]) -> int:
    """Stable-in-process ordinal for a record lacking a uuid."""
    key = id(record)
    value = _ordinal_counter.get(key, 0)
    _ordinal_counter[key] = value + 1
    return value
