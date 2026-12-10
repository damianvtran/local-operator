"""Default Claude Code auto memory, discovered only beside selected transcripts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Generator, Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from itertools import islice
from pathlib import Path
from typing import BinaryIO

from local_operator.harness_import import store
from local_operator.harness_import.memory import FACT_BODY_BUDGET, MAX_MEMORY_RECORDS
from local_operator.harness_import.redact import redact_text
from local_operator.harness_import.types import MemoryRecord, SourceSession
from local_operator.memory import MemoryError, guard, guard_spelling
from local_operator.redaction_shapes import REDACTION_MARKER

_INDEX = "MEMORY.md"
_TOPIC_TYPES = {"user", "feedback", "project", "reference"}
_INSTRUCTION_FILES = {"claude.md", "claude.local.md", "agents.md"}
_BULLET = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_FENCE = re.compile(r"^(`{3,}|~{3,})(.*)$")
_INDEX_REFERENCE = re.compile(r"\[\[|\[[^\[\]]+\]+\s*[(\[:]")
_INDEX_PATH = re.compile(r"^[`<]?\S+\.md[`>]?(?:$|\s*(?::|[–—])|\s+-)", re.I)
_SAFE_FILENAME = re.compile(r"[A-Za-z0-9_-]{1,64}\.md")


def _component(name: str) -> bool:
    return name not in ("", ".", "..") and not any(c in name for c in ("/", "\\", "\0"))


def _selected_projects(root: Path, sessions: Sequence[SourceSession]) -> dict[str, set[str]]:
    projects: dict[str, set[str]] = {}
    for session in sessions:
        if (
            session.source != "claude"
            or session.availability != "full"
            or session.kind != "conversation"
        ):
            continue
        try:
            parts = session.path.relative_to(root / "projects").parts
        except ValueError:
            continue
        # Jobs, nested subagent logs and raw transcript cwd are not authority.
        if (
            len(parts) == 2
            and parts[1] == f"{session.source_id}.jsonl"
            and all(_component(part) for part in parts)
        ):
            projects.setdefault(parts[0], set()).add(session.source_id)
    return projects


@contextmanager
def _regular_file(parent: int, name: str) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    if not _component(name):
        raise OSError("not a single Claude file name")
    with ExitStack() as stack:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("not a confined regular Claude file")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            yield handle, info


def _proves_project(project_fd: int, sid: str) -> bool:
    # Listing is not authorization: re-check the session ID from the very file
    # opened beneath this descriptor. Stop at the first main conversation row.
    try:
        with _regular_file(project_fd, f"{sid}.jsonl") as (handle, info):
            if info.st_size > store.MAX_SOURCE_BYTES:
                return False
            remaining = info.st_size
            while remaining:
                cap = min(remaining, store.MAX_LINE_BYTES)
                line = handle.readline(cap + 1)
                if not line or len(line) > cap:
                    return False
                remaining -= len(line)
                try:
                    row = json.loads(line.decode("utf-8", errors="replace"))
                except (ValueError, RecursionError):
                    continue
                if not isinstance(row, dict) or not row.get("sessionId"):
                    continue
                if row["sessionId"] != sid:
                    return False
                if row.get("type") in ("user", "assistant") and not (
                    row.get("isSidechain") or row.get("isMeta")
                ):
                    return True
    except OSError:
        pass
    return False


def _digest(name: str) -> str:
    return hashlib.sha256(os.fsencode(name)).hexdigest()[:24]


def _guarded(text: str, field: str) -> str:
    # Review files are not a loophole around the bank's privacy checks. Drop a
    # rejected unit rather than echoing a path or a value the redactor missed.
    try:
        guard(text, field=field)
        guard_spelling(json.dumps(text, ensure_ascii=False), field=field)
    except MemoryError:
        return REDACTION_MARKER
    return text


def _note_parts(text: str, *, index: bool) -> tuple[str, str, list[str]]:
    lines = text.lstrip("\ufeff").splitlines()
    metadata: dict[str, str] = {}
    if lines and lines[0].strip() == "---":
        # Only the familiar scalar hints are needed; never interpret YAML
        # objects, paths, descriptions or arbitrary metadata as memory.
        for end in range(1, len(lines)):
            if lines[end].strip() == "---":
                lines = lines[end + 1 :]
                break
            key, _, value = lines[end].partition(":")
            if key in ("name", "type"):
                metadata[key] = value.strip().strip("\"'")
        else:
            return "", "", []

    heading = ""
    fence = ""
    blocks: list[str] = []
    current: list[str] = []
    for line in [*lines, ""]:
        line = line.strip()
        mark = _FENCE.match(line)
        if fence:
            if mark and mark[1].startswith(fence) and not mark[2].strip():
                fence = ""
            continue
        if mark or not line or line.startswith("#") or _BULLET.match(line):
            if current:
                blocks.append("\n".join(current))
                current.clear()
        if mark:
            fence = mark[1]
        elif line.startswith("#"):
            heading = heading or line.lstrip("#").strip()
        elif line and line not in ("---", "***", "___"):
            line = _BULLET.sub("", line).strip()
            if index:
                # MEMORY.md is primarily navigation. Read topics by their own
                # directory entries, never by resolving any link or pointer.
                if line and not (_INDEX_REFERENCE.search(line) or _INDEX_PATH.match(line)):
                    blocks.append(line)
            elif line:
                current.append(line)
    return metadata.get("name", "") or heading, metadata.get("type", ""), blocks


def _notes(memory_fd: int, project: str, thread: str | None) -> Iterator[MemoryRecord]:
    names = sorted(os.listdir(memory_fd), key=lambda name: (name == _INDEX, name))
    seen: set[str] = set()
    for name in names:
        if not name.endswith(".md") or name.startswith(".") or name.lower() in _INSTRUCTION_FILES:
            continue
        try:
            with _regular_file(memory_fd, name) as (handle, info):
                if info.st_size > store.MAX_LINE_BYTES:
                    continue
                data = handle.read(store.MAX_LINE_BYTES + 1)
                if len(data) > store.MAX_LINE_BYTES:
                    continue
        except OSError:
            continue
        # Clean the document before splitting so multi-line credential shapes
        # (for example, a PEM block) cannot be laundered into fragments.
        text, _ = redact_text(data.decode("utf-8", errors="replace"))
        index = name == _INDEX
        title, kind, blocks = _note_parts(text, index=index)
        file_id = _digest(name)
        label = (
            name
            if _SAFE_FILENAME.fullmatch(name) and _guarded(name, "uri") == name
            else f"topic-{file_id}.md"
        )
        # Keep the identity stable and distinct without persisting the foreign
        # root or a raw, potentially sensitive project-directory name.
        source_id = f"project-memory:{_digest(project)}:{file_id}:{label}"
        uri = f"claude:{source_id}"
        if thread is not None:
            # The existing ledger keys by URI/body, not bank. An explicitly
            # selected different session needs its own deduplication boundary.
            uri += f":session-{_digest(thread)}"
        topics: list[str] = []
        safe_title = _guarded(title, "title") if title else label
        if safe_title == REDACTION_MARKER:
            safe_title = label
        tags = ["claude", "project-memory"]
        if kind in _TOPIC_TYPES:
            tags.append(f"claude-type:{kind}")

        def fact(body: str) -> MemoryRecord:
            return MemoryRecord(
                source_id=source_id,
                title=safe_title[:150],
                body=body,
                tags=tags,
                created_ts=info.st_mtime,
                uri=uri,
                scope_hint="work",
                thread_source_id=thread,
            )

        for block in blocks:
            body = _guarded(block, "body")
            key = " ".join(body.casefold().split())
            if not key or body == REDACTION_MARKER or key in seen:
                continue
            seen.add(key)
            if index:
                yield fact(body)
                continue
            # Inline entries can repeat a paragraph or a line of a real topic.
            # Prefer topic provenance and retain the whole topic where it fits.
            seen.update(" ".join(line.casefold().split()) for line in body.splitlines())
            if topics and len("\n\n".join([*topics, body]).encode()) > FACT_BODY_BUDGET:
                yield fact(_guarded("\n\n".join(topics), "body"))
                topics.clear()
            topics.append(body)
        if topics:
            yield fact(_guarded("\n\n".join(topics), "body"))


def _project_records(
    root: Path, selected: dict[str, set[str]]
) -> Generator[MemoryRecord, None, None]:
    # Pin every component below the configured root. resolve()/is_file() then
    # a path open would let a concurrent symlink swap redirect even an index.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        with ExitStack() as stack:
            root_fd = os.open(root, flags)
            stack.callback(os.close, root_fd)
            projects_fd = os.open("projects", flags, dir_fd=root_fd)
            stack.callback(os.close, projects_fd)
            for project, ids in sorted(selected.items()):
                try:
                    with ExitStack() as project_stack:
                        project_fd = os.open(project, flags, dir_fd=projects_fd)
                        project_stack.callback(os.close, project_fd)
                        proven = [sid for sid in ids if _proves_project(project_fd, sid)]
                        if not proven:
                            continue
                        memory_fd = os.open("memory", flags, dir_fd=project_fd)
                        project_stack.callback(os.close, memory_fd)
                        # There is no project bank. One selected session is
                        # precise; shared notes go to the existing review.
                        thread = proven[0] if len(ids) == 1 else None
                        yield from _notes(memory_fd, project, thread)
                except OSError:
                    continue
    except OSError:
        return


def read_project_memory(root: Path, sessions: Sequence[SourceSession]) -> list[MemoryRecord]:
    selected = _selected_projects(root, sessions)
    if not (
        selected
        and getattr(os, "O_NOFOLLOW", 0)
        and getattr(os, "O_DIRECTORY", 0)
        and os.open in os.supports_dir_fd
        and os.listdir in os.supports_fd
    ):
        return []
    # Close the descriptor walk explicitly even when the existing result cap
    # stops iteration before exhaustion.
    with closing(_project_records(root, selected)) as records:
        return list(islice(records, MAX_MEMORY_RECORDS))
