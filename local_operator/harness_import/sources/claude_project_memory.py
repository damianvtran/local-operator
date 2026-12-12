"""Default Claude Code auto memory, discovered only beside selected transcripts."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import BinaryIO

from markdown_it import MarkdownIt
from markdown_it.rules_inline import image, link
from markdown_it.rules_inline.state_inline import StateInline

from local_operator.harness_import import store
from local_operator.harness_import.memory import (
    FACT_BODY_BUDGET,
    MAX_MEMORY_RECORDS,
    fact_tags,
)
from local_operator.harness_import.redact import redact_text
from local_operator.harness_import.types import (
    ClaudeProjectPin,
    ImportWarning,
    MemoryRecord,
    SourceSession,
)
from local_operator.memory import (
    ITEM_TOKENS,
    MemoryError,
    fact_content_tokens,
    guard,
    guard_claude_project_passage,
    guard_spelling,
)
from local_operator.redaction_shapes import REDACTION_MARKER

_INDEX = "MEMORY.md"
_TOPIC_TYPES = {"user", "feedback", "project", "reference"}
_INSTRUCTION_FILES = {"claude.md", "claude.local.md", "agents.md"}
_BULLET = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_FENCE = re.compile(r"^(`{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^(#{1,6})(?:[ \t]+(.*)|$)")
_INDEX_TITLES = {"memory", "project memory", "memory overview"}
_INDEX_LINK = re.compile(
    r"^(?:\[\[[^\]]+\]\]|\[[^\]]+\]\s*(?:\([^)]*\)|\[[^\]]*\]))"
    r"(?:\s*$|\s*[:–—]|\s+-\s)|^\[[^\]]+\]:"
)
_WHITESPACE = re.compile(r"\s+")
_INDEX_PATH = re.compile(r"^[`<]?\S+\.md[`>]?(?:$|\s*(?::|[–—])|\s+-)", re.I)
_SAFE_FILENAME = re.compile(r"[A-Za-z0-9_-]{1,64}\.md")


def _component(name: str) -> bool:
    return name not in ("", ".", "..") and not any(c in name for c in ("/", "\\", "\0"))


@dataclass(slots=True)
class ClaudeSession(SourceSession):
    # Deliberately absent from SourceSession.to_dict(). The canonical transcript
    # remains unchanged even when more than one project claims this session.
    project_claims: frozenset[str] = field(default_factory=frozenset, repr=False)


@dataclass(slots=True)
class ClaudeMemoryRead:
    records: list[MemoryRecord] = field(default_factory=list)
    pins: dict[str, ClaudeProjectPin] = field(default_factory=dict, repr=False)
    warnings: list[ImportWarning] = field(default_factory=list)
    omitted: int = 0

    def notice(self, sid: str, code: str, message: str) -> None:
        self.warnings.append(ImportWarning("claude", sid, f"claude_project_memory_{code}", message))


def project_component(root: Path, path: Path, sid: str) -> str | None:
    # Jobs, nested subagent logs and raw transcript cwd are not authority.
    try:
        parts = path.relative_to(root / "projects").parts
    except ValueError:
        return None
    if len(parts) == 2 and parts[1] == f"{sid}.jsonl" and all(map(_component, parts)):
        return parts[0]
    return None


def _selected_projects(
    root: Path,
    sessions: Sequence[SourceSession],
    approved: dict[str, ClaudeProjectPin] | None,
    report: ClaudeMemoryRead,
) -> dict[str, set[str]]:
    current: dict[str, str] = {}
    ambiguous: set[str] = set()
    blocked: set[str] = set()
    for session in sessions:
        if (
            not isinstance(session, ClaudeSession)
            or session.availability != "full"
            or session.kind != "conversation"
        ):
            continue
        sid = session.source_id
        if len(session.project_claims) > 1:
            ambiguous.add(sid)
            if approved is None:
                blocked.update(session.project_claims)
            report.notice(
                sid,
                "ambiguous",
                "Claude project memory omitted: multiple projects claim this session.",
            )
            continue
        component = project_component(root, session.path, sid)
        if component is not None and component in session.project_claims:
            current[sid] = component
        elif session.project_claims and approved is None:
            report.notice(
                sid,
                "unverified",
                "Claude project memory omitted: "
                "the selected transcript is not a canonical project claim.",
            )

    projects: dict[str, set[str]] = {}
    if approved is None:
        for sid, component in current.items():
            projects.setdefault(component, set()).add(sid)
    else:
        # Group by the ORIGINAL plans: a disappeared, moved or ambiguous
        # member must not silently narrow the project to a different bank.
        for sid, pin in approved.items():
            projects.setdefault(pin.component, set()).add(sid)
            if current.get(sid) != pin.component:
                blocked.add(pin.component)
                if sid not in ambiguous:
                    report.notice(
                        sid,
                        "changed",
                        "Claude project memory omitted: "
                        "the approved project claim changed or disappeared.",
                    )
        for sid in current.keys() - approved.keys():
            report.notice(
                sid,
                "unverified",
                "Claude project memory omitted: this project was not verified in the preview.",
            )
    return {component: ids for component, ids in projects.items() if component not in blocked}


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
    # Listing is not authorization. Parse through the pinned descriptor with
    # the transcript reader's line-skip rules, not a looser path-based retry.
    try:
        with _regular_file(project_fd, f"{sid}.jsonl") as (handle, info):
            if info.st_size > store.MAX_SOURCE_BYTES:
                return False
            with io.TextIOWrapper(handle, encoding="utf-8", errors="replace") as text:
                for _, row in store.iter_jsonl_stream(text, max_chars=info.st_size):
                    claimed = row.get("sessionId")
                    if not isinstance(claimed, str) or not claimed:
                        continue
                    if claimed != sid:
                        return False
                    if row.get("type") in ("user", "assistant") and not (
                        row.get("isSidechain") or row.get("isMeta")
                    ):
                        # The character bound also limits concurrent growth.
                        # Refuse a proof made from a file altered during it.
                        end = os.fstat(handle.fileno())
                        return (end.st_size, end.st_ctime_ns) == (info.st_size, info.st_ctime_ns)
    except (OSError, RecursionError):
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


def _note_parts(text: str, *, index: bool) -> tuple[str, str, list[tuple[str, str]]] | None:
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
            return None

    title = ""
    fence = ""
    headings: list[tuple[int, str]] = []
    blocks: list[tuple[str, str]] = []
    current: list[str] = []

    def add_block(body: str) -> None:
        # Keep the section context in the body, not just note-level metadata:
        # independent recalls must not turn CI-only rules into global rules.
        qualifier = "\n".join(
            heading
            for depth, heading in headings
            if heading and not (index and depth == 1 and heading.casefold() in _INDEX_TITLES)
        )
        blocks.append((qualifier, body))

    for line in [*lines, ""]:
        line = line.strip()
        mark = _FENCE.match(line)
        if fence:
            if mark and mark[1].startswith(fence) and not mark[2].strip():
                fence = ""
            continue
        heading = _HEADING.match(line)
        if (mark or not line or heading or _BULLET.match(line)) and current:
            add_block("\n".join(current))
            current.clear()
        if mark:
            fence = mark[1]
        elif heading:
            depth = len(heading[1])
            label = re.sub(r"\s+#+$", "", (heading[2] or "").strip())
            title = title or label
            while headings and headings[-1][0] >= depth:
                headings.pop()
            headings.append((depth, label))
        elif line and line not in ("---", "***", "___"):
            line = _BULLET.sub("", line).strip()
            if index:
                # Only link-led index entries are navigation; a prose citation
                # is content. Neither kind grants access to the destination.
                if line and not (_INDEX_LINK.match(line) or _INDEX_PATH.match(line)):
                    add_block(line)
            elif line:
                current.append(line)
    return metadata.get("name", "") or title, metadata.get("type", ""), blocks


def _section_body(qualifier: str, text: str) -> str:
    return f"{qualifier}\n\n{text}" if qualifier else text


def _fits(body: str, title: str, tags: list[str]) -> bool:
    return (
        len(json.dumps(body, ensure_ascii=False).encode()) <= FACT_BODY_BUDGET
        and fact_content_tokens(title, body, tags=tags) <= ITEM_TOKENS
    )


def _split_whitespace(text: str) -> Iterator[re.Match[str]]:
    if "[" not in text or "]" not in text:
        yield from _WHITESPACE.finditer(text)
        return
    # Use the inline parser's source offsets, not rendered labels or URLs:
    # nested brackets, parenthesized destinations and quoted titles can all
    # contain whitespace that is not a safe fact boundary.
    md = MarkdownIt("commonmark")
    source = StateInline(text, md, {}, [])
    spans: list[tuple[int, int]] = []

    def observe(
        rule: Callable[[StateInline, bool], bool], opener: str
    ) -> Callable[[StateInline, bool], bool]:
        def capture(state: StateInline, silent: bool) -> bool:
            start = state.pos
            handled = rule(state, silent)
            if silent or state is not source or not text.startswith(opener, start):
                return handled
            if handled:
                spans.append((start, state.pos))
            else:
                # Reference definitions may be outside this passage. Preserve
                # bracketed citation spellings without resolving their targets.
                label_end = md.helpers.parseLinkLabel(state, start + len(opener) - 1)
                if label_end >= 0:
                    end = label_end + 1
                    if text.startswith("[", end):
                        ref_end = md.helpers.parseLinkLabel(state, end)
                        if ref_end >= 0:
                            end = ref_end + 1
                    spans.append((start, end))
            return handled

        return capture

    md.inline.ruler.at("link", observe(link, "["))
    md.inline.ruler.at("image", observe(image, "!["))
    md.inline.tokenize(source)
    end = 0
    for start, stop in sorted(spans):
        if end < start:
            yield from _WHITESPACE.finditer(text, end, start)
        end = max(end, stop)
    yield from _WHITESPACE.finditer(text, end)


def _bounded_parts(text: str, qualifier: str, title: str, tags: list[str]) -> Iterator[str | None]:
    if _fits(_section_body(qualifier, text), title, tags):
        yield text
        return
    # Split Unicode text between words outside citations. An indivisible
    # over-limit span is reported rather than chopped into malformed facts.
    middle = len(text) // 2
    split = min(
        _split_whitespace(text), key=lambda match: abs(match.start() - middle), default=None
    )
    if split is None:
        yield None
        return
    yield from _bounded_parts(text[: split.start()], qualifier, title, tags)
    yield from _bounded_parts(text[split.end() :], qualifier, title, tags)


def _notes(
    memory_fd: int, project: str, thread: str | None, report: ClaudeMemoryRead
) -> Iterator[MemoryRecord]:
    names = sorted(os.listdir(memory_fd), key=lambda name: (name == _INDEX, name))
    seen: set[tuple[str, str]] = set()
    topic_lines: set[str] = set()
    for name in names:
        if not name.endswith(".md") or name.startswith(".") or name.lower() in _INSTRUCTION_FILES:
            continue
        try:
            with _regular_file(memory_fd, name) as (handle, info):
                if info.st_size > store.MAX_LINE_BYTES:
                    report.omitted += 1
                    continue
                data = handle.read(store.MAX_LINE_BYTES + 1)
                if len(data) > store.MAX_LINE_BYTES:
                    report.omitted += 1
                    continue
        except OSError:
            report.omitted += 1
            continue
        # Clean the document before splitting so multi-line credential shapes
        # (for example, a PEM block) cannot be laundered into fragments.
        text, _ = redact_text(data.decode("utf-8", errors="replace"))
        index = name == _INDEX
        parsed = _note_parts(text, index=index)
        if parsed is None:
            report.omitted += 1
            continue
        title, kind, blocks = parsed
        file_id = _digest(f"{project}\0{name}")
        label = (
            name
            if _SAFE_FILENAME.fullmatch(name) and _guarded(name, "uri") == name
            else f"topic-{file_id}.md"
        )
        # Per-note provenance is opaque and stable, not a serialized project
        # pin (even a stand-alone project hash would expose a scope token).
        source_id = f"project-memory:{file_id}:{label}"
        uri = f"claude:{source_id}"
        if thread is not None:
            # The existing ledger keys by URI/body, not bank. An explicitly
            # selected different session needs its own deduplication boundary.
            uri += f":session-{_digest(thread)}"
        safe_title = _guarded(title, "title") if title else label
        safe_title = label if safe_title == REDACTION_MARKER else safe_title[:150]
        tags = ["claude", "project-memory"]
        if kind in _TOPIC_TYPES:
            tags.append(f"claude-type:{kind}")
        stored_tags = fact_tags("claude", tags)

        def fact(body: str) -> MemoryRecord:
            return MemoryRecord(
                source_id=source_id,
                title=safe_title,
                body=body,
                tags=tags,
                created_ts=info.st_mtime,
                uri=uri,
                scope_hint="work",
                thread_source_id=thread,
            )

        pending = pending_qualifier = ""
        for qualifier, block in blocks:
            phrase = " ".join(block.casefold().split())
            key = (qualifier.casefold(), phrase)
            if key in seen or (index and not qualifier and phrase in topic_lines):
                continue
            seen.add(key)
            # Without a safe qualifier these facts would mean something else.
            if qualifier and (
                not _fits(qualifier, safe_title, stored_tags)
                or _guarded(qualifier, "body") == REDACTION_MARKER
            ):
                report.omitted += 1
                continue
            try:
                guard_claude_project_passage(_section_body(qualifier, block))
            except MemoryError:
                # Discard the whole passage, not just the refused spelling or
                # the part that would retain a recognizable fragment.
                report.omitted += 1
                continue
            for part in _bounded_parts(block, qualifier, safe_title, stored_tags):
                if not part or _guarded(_section_body(qualifier, part), "body") == REDACTION_MARKER:
                    report.omitted += 1
                    continue
                if index:
                    yield fact(_section_body(qualifier, part))
                    continue
                # Prefer a topic over duplicate unqualified index prose, and
                # pack disjoint paragraphs only when their qualifiers agree.
                topic_lines.update(
                    " ".join(line.casefold().split()) for line in (*part.splitlines(), part)
                )
                combined = _section_body(qualifier, f"{pending}\n\n{part}")
                if (
                    pending
                    and qualifier == pending_qualifier
                    and _fits(combined, safe_title, stored_tags)
                    and _guarded(combined, "body") != REDACTION_MARKER
                ):
                    pending = f"{pending}\n\n{part}"
                    continue
                if pending:
                    yield fact(_section_body(pending_qualifier, pending))
                pending, pending_qualifier = part, qualifier
        if pending:
            yield fact(_section_body(pending_qualifier, pending))


def _project_records(
    root: Path,
    selected: dict[str, set[str]],
    approved: dict[str, ClaudeProjectPin] | None,
    report: ClaudeMemoryRead,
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
                sid = min(ids)
                try:
                    with ExitStack() as project_stack:
                        project_fd = os.open(project, flags, dir_fd=projects_fd)
                        project_stack.callback(os.close, project_fd)
                        identity = os.fstat(project_fd)
                        pin = ClaudeProjectPin(project, identity.st_dev, identity.st_ino)
                        if approved is not None and any(approved[item] != pin for item in ids):
                            report.notice(
                                sid,
                                "changed",
                                "Claude project memory omitted: "
                                "the approved project directory changed.",
                            )
                            continue
                        unproven = next(
                            (item for item in sorted(ids) if not _proves_project(project_fd, item)),
                            None,
                        )
                        if unproven is not None:
                            report.notice(
                                unproven,
                                "unverified",
                                "Claude project memory omitted: "
                                "the transcript did not safely prove the selected project.",
                            )
                            continue
                        report.pins.update(dict.fromkeys(ids, pin))
                        try:
                            memory_fd = os.open("memory", flags, dir_fd=project_fd)
                        except FileNotFoundError:
                            # No default auto-memory directory is normal.
                            continue
                        project_stack.callback(os.close, memory_fd)
                        # There is no project bank. One selected session is
                        # precise; shared notes go to the existing review.
                        yield from _notes(
                            memory_fd, project, sid if len(ids) == 1 else None, report
                        )
                except OSError:
                    report.notice(
                        sid,
                        "unverified",
                        "Claude project memory omitted: "
                        "the selected project or memory directory could not be opened safely.",
                    )
    except OSError:
        report.notice(
            "",
            "unverified",
            "Claude project memory omitted: the projects directory could not be opened safely.",
        )


def read_project_memory(
    root: Path,
    sessions: Sequence[SourceSession],
    *,
    approved: dict[str, ClaudeProjectPin] | None = None,
) -> ClaudeMemoryRead:
    report = ClaudeMemoryRead()
    selected = _selected_projects(root, sessions, approved, report)
    if not selected:
        return report
    if not (
        getattr(os, "O_NOFOLLOW", 0)
        and getattr(os, "O_DIRECTORY", 0)
        and os.open in os.supports_dir_fd
        and os.listdir in os.supports_fd
    ):
        report.notice(
            "", "unverified", "Claude project memory omitted: confined file reads are unavailable."
        )
        return report
    # Close the descriptor walk explicitly even when the existing result cap
    # stops iteration before exhaustion.
    with closing(_project_records(root, selected, approved, report)) as records:
        report.records = list(islice(records, MAX_MEMORY_RECORDS))
        if next(records, None) is not None:
            report.notice(
                "", "limit", "Some Claude project memory was omitted at the memory record limit."
            )
    if report.omitted:
        report.notice(
            "",
            "omitted",
            f"Some Claude project memory was omitted: {report.omitted} note file(s) "
            "or passage(s) could not be read or stored safely.",
        )
    return report
