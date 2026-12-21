"""Canonical import model shared by every source adapter and the mapper.

WHY a separate model instead of mapping each harness directly to ``Message``:
the source stores disagree about roles, block shapes, tool pairing, compaction
and branch semantics. Normalising ONCE here keeps ``mapping.py`` the single
place that knows lop's target row format, so a future adapter (or a fix to one
source) cannot fork the target contract.

These are plain dataclasses, not pydantic: they are internal, never serialised
to a provider, and a large source session holds hundreds of thousands of them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from local_operator.harness_import.titles import fallback_title, usable_title
from local_operator.i18n import resolve
from local_operator.i18n.keys import wire_harness_import_detail as _detail_keys
from local_operator.i18n.messages import Msg, render, render_resolved

if TYPE_CHECKING:
    from local_operator.harness.types import ImageContent, TextContent

SourceKind = Literal[
    "claude", "codex", "omp", "opencode", "pi", "antigravity", "chatgpt", "grokbot"
]

#: Stable order used by listings, previews and result summaries.
SOURCES: tuple[SourceKind, ...] = (
    "claude",
    "codex",
    "omp",
    "opencode",
    "pi",
    "antigravity",
    "chatgpt",
    "grokbot",
)

#: An omitted attachment may still be missing from an already committed row.
IMAGE_BLOB_MISSING = "image_blob_missing"

Availability = Literal["full", "metadata_only", "unsupported"]
SessionKind = Literal["conversation", "subagent"]
# Private approval state, not part of any tool or desktop request schema.
SnapshotIdentity = tuple[Availability, str]
SessionKey = tuple[str, str]
# Desktop and tool previews use the same bounded, process-local lifetime.
PREVIEW_TTL_SECONDS = 15 * 60
PREVIEW_TOKENS_MAX = 64
EventKind = Literal[
    "user",
    "assistant",
    "tool_result",
    "compaction",
    "model_change",
    "title",
    "reset",
    "branch_summary",
    "source_provenance",
    "unknown",
]


class ImportDiagnostic(str):
    """English diagnostic retaining its display key until the human boundary.

    The string stays English for the model and manifest. Hold a bound key
    factory, not a wire envelope: only in-process callers construct the Msg,
    at the English fallback or the human's late render boundary.
    """

    key: Callable[[], Msg]

    def __new__(cls, text: str, key: Callable[[], Msg]) -> ImportDiagnostic:
        value = super().__new__(cls, text)
        value.key = key
        return value

    @classmethod
    def from_message(cls, key: Callable[[], Msg]) -> ImportDiagnostic:
        display = key()
        return cls(render(display.code, display.params, locale="en"), key)


def _t(message: Msg, locale: str | None) -> str:
    if locale is not None:
        return render(message.code, message.params, locale=locale)
    return render_resolved(message)


def display_warning(warning: str, *, locale: str | None = None) -> str:
    if isinstance(warning, ImportDiagnostic):
        return _t(warning.key(), locale)
    return warning


def _localized_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # The resolver can read config or ask the OS. Resolve once per response,
    # not once per branch diagnostic in a multi-thousand-conversation export.
    locale = None
    result = []
    for row in rows:
        if row.get("warnings"):
            locale = locale or resolve.resolve_language()
            row = {**row, "warnings": [display_warning(w, locale=locale) for w in row["warnings"]]}
        result.append(row)
    return result


@dataclass(slots=True)
class SourceInfo:
    """One detected harness. ``detected`` means a known root exists."""

    source: SourceKind
    label: str
    root: Path | None
    detected: bool
    session_count: int = 0
    #: Worst availability across the sessions found (``full`` when any body is
    #: readable). A source with only index metadata is still listed honestly.
    availability: Availability = "full"
    #: The ENGLISH diagnostic. It is the model-facing text (the import tool
    #: hands it to the agent) and the fallback for a detail that has no key, so
    #: it never changes with the user's language.
    detail: str = ""
    #: Which ``wire.harness_import_detail`` sentence ``detail`` is, set only where
    #: a source reports "nothing found", with the ``{path}`` it names. A closed
    #: key (not a held ``Msg``) because the deferred namespace is rendered
    #: in-process only: DISPLAY surfaces (the desktop route, the terminal Import
    #: screen) go through :meth:`display_detail`; no code crosses the wire and
    #: nothing branches on either string.
    detail_key: Literal["omp_missing", "claude_missing", "codex_missing", ""] = ""
    detail_path: str = ""

    def display_detail(self, *, locale: str | None = None) -> str:
        """``detail`` for a human, in the user's language (English when unkeyed)."""
        if not self.detail:
            return self.detail
        if self.detail_key == "omp_missing":
            return _t(_detail_keys.omp_missing(), locale)
        if self.detail_key == "claude_missing":
            return _t(_detail_keys.claude_missing(path=self.detail_path), locale)
        if self.detail_key == "codex_missing":
            return _t(_detail_keys.codex_missing(path=self.detail_path), locale)
        return self.detail

    def to_dict(self, *, localized: bool = False) -> dict[str, Any]:
        """The wire shape. ``localized`` swaps ``detail`` for its display rendering.

        Default stays English because the preview shared with the agent tool is
        built from this; the desktop route opts in.
        """
        return {
            "source": self.source,
            "label": self.label,
            "root": str(self.root) if self.root else "",
            "detected": self.detected,
            "session_count": self.session_count,
            "availability": self.availability,
            "detail": self.display_detail() if localized else self.detail,
        }


def display_sources(sources: list[SourceInfo], *, presence_only: bool) -> list[dict[str, Any]]:
    # The selector needs presence, not invented counts for unscanned stores.
    locale = resolve.resolve_language() if any(info.detail_key for info in sources) else None
    rows = []
    for info in sources:
        row = info.to_dict()
        row["detail"] = info.display_detail(locale=locale)
        if info.source in {"antigravity", "claude", "codex", "omp", "opencode", "pi"}:
            row["supports_subagent_expansion"] = True
        if presence_only:
            row.update(session_count=None, availability=None)
        rows.append(row)
    return rows


@dataclass(slots=True)
class SourceSession:
    """A source conversation, before any body is parsed into events."""

    source: SourceKind
    source_id: str
    path: Path
    alternate_paths: list[Path] = field(default_factory=list)
    fork_parent_source_id: str | None = None
    title: str | None = None
    cwd: str | None = None
    created_ts: float = 0.0
    updated_ts: float = 0.0
    message_count: int | None = None
    compaction_count: int = 0
    parent_source_id: str | None = None
    kind: SessionKind = "conversation"
    availability: Availability = "full"
    warnings: list[str] = field(default_factory=list)
    model: str | None = None
    #: Private content identity for staged archives; appendable journals leave
    #: this unset. Do not serialize it in listings, previews, or results.
    snapshot_digest: str | None = field(default=None, repr=False)
    # A derived heading is display-only. In particular the raw ChatGPT title
    # participates in the snapshot hash; never overwrite it with a suggestion.
    topic: str = ""
    # Optional native sidebar metadata is independent of the approved transcript.
    # Adapters leave this unset when the transcript has an explicit user rename.
    sidebar_title: str | None = field(default=None, repr=False, compare=False, kw_only=True)
    sidebar_title_user_set: bool = field(default=False, repr=False, compare=False, kw_only=True)

    @property
    def display_title(self) -> str:
        return (
            usable_title(self.sidebar_title, self.source_id)
            or usable_title(self.title, self.source_id)
            or self.topic
            or fallback_title(self.source, self.source_id, self.updated_ts or self.created_ts)
        )

    def to_dict(self, *, localized: bool = False) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_id": self.source_id,
            "path": str(self.path),
            "alternate_paths": [str(p) for p in self.alternate_paths],
            "fork_parent_source_id": self.fork_parent_source_id,
            "title": self.display_title,
            "cwd": self.cwd,
            "created_ts": self.created_ts,
            "updated_ts": self.updated_ts,
            "message_count": self.message_count,
            "compaction_count": self.compaction_count,
            "parent_source_id": self.parent_source_id,
            "kind": self.kind,
            "availability": self.availability,
            "warnings": [display_warning(w) if localized else w for w in self.warnings],
            "model": self.model,
        }


def display_sessions(sessions: list[SourceSession]) -> list[dict[str, Any]]:
    return _localized_rows([session.to_dict() for session in sessions])


@dataclass(slots=True)
class SessionPage:
    """One paginated slice of browse sessions for a single source."""

    sessions: list[SourceSession]
    complete: bool = True
    has_more: bool = False
    next_cursor: str | None = None
    total_count: int | None = None


@dataclass(slots=True)
class CompactionInfo:
    """Source compaction, mapped to lop's compaction payload by ``mapping``.

    ``first_kept_source_id`` is the SOURCE event id the mapper must resolve to a
    target row id. A source that only knows the summarized span (Claude) leaves
    it ``None`` and gives ``summary_source_id`` so the mapper can anchor at the
    first message after the summary row in emitted order.
    """

    summary: str
    first_kept_source_id: str | None = None
    tokens_before: int = 0
    details: dict[str, Any] = field(default_factory=dict)
    preserve_data: dict[str, Any] = field(default_factory=dict)
    preserved_user_turns: list[dict[str, str]] = field(default_factory=list)
    #: Source id of the summary/boundary row itself; becomes the target
    #: compaction row id and is never used as the kept-window anchor.
    summary_source_id: str | None = None
    #: An explicit retain-none boundary is not an unknown anchor. Its archived
    #: user turns also must not be re-injected into the resumed context.
    retain_none: bool = False


@dataclass(slots=True)
class SourceEvent:
    """One canonical event streamed out of an adapter."""

    source_event_id: str
    kind: EventKind
    parent_source_event_id: str | None = None
    ts: float = 0.0
    text: list[str] = field(default_factory=list)
    images: list[Any] = field(default_factory=list)  # ImageContent
    thinking: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_result: dict[str, Any] | None = None
    compaction: CompactionInfo | None = None
    model: str | None = None
    raw_flags: dict[str, Any] = field(default_factory=dict)
    #: Codex replacement history rows are emitted AFTER the compaction marker
    #: but must never be anchor candidates before it.
    synthetic: str | None = None
    #: The persisted leaf can be metadata-only. Do not infer it from the last
    #: successfully converted conversation row when an adapter knows the leaf.
    active_leaf: bool = False
    warnings: list[str] = field(default_factory=list)
    #: Ordered user/tool-result blocks when separate text and image lists would
    #: lose source order. None leaves existing adapters on their original path.
    ordered_content: list[TextContent | ImageContent] | None = None


@dataclass(slots=True)
class MemoryRecord:
    """One curated foreign memory fact, before scope classification."""

    source_id: str
    title: str
    body: str
    tags: list[str] = field(default_factory=list)
    created_ts: float = 0.0
    source_time: float | None = None
    uri: str = ""
    status: Literal["candidate", "active"] = "active"
    #: Adapter hint consumed by ``harness_import.memory``:
    #: ``personal`` = durable user-level fact, ``work`` = session/work state,
    #: ``instruction`` = CLAUDE.md/AGENTS.md-like text.
    scope_hint: Literal["personal", "work", "instruction"] = "work"
    cwd: str | None = None
    source_kind: str = "reported"
    #: Source session id this fact was mined from, when it is thread-bound.
    thread_source_id: str | None = None


@dataclass(frozen=True, slots=True, repr=False)
class ClaudeProjectPin:
    """Private identity of a confined Claude project, not its transcript revision."""

    component: str
    device: int
    inode: int


@dataclass(frozen=True, slots=True, repr=False)
class ApprovedSession:
    """The authority for an ID: explicitly selected, or via a verified parent."""

    explicit: bool
    kind: SessionKind
    parent: str | None
    availability: Availability
    # Claude sidecar IDs are only unique within their canonical project tree.
    claude_path: str | None

    def matches(self, row: SourceSession) -> bool:
        return (
            self.kind == row.kind
            and self.parent == row.parent_source_id
            and self.availability == row.availability
            and (self.claude_path is None or self.claude_path == str(row.path))
        )


@dataclass(slots=True)
class ImportRequest:
    """What to import. There is deliberately no arbitrary filesystem path."""

    sources: list[str] | None = None
    #: ``{source: [source_session_id, ...]}``; empty selects nothing unless `all` is true.
    session_ids: dict[str, list[str]] = field(default_factory=dict)
    all: bool = False
    include_subagents: bool = False
    include_cleared_segments: bool = False
    include_memory: bool = True
    include_instructions: bool = True
    #: ``candidate`` only for explicit instruction-derived session facts.
    memory_status: Literal["active", "candidate"] = "active"
    max_sessions: int | None = None
    #: Workers receive the *expanded* preview IDs. Never traverse a live child
    #: graph from those IDs; that could import newly arrived, unapproved data.
    exact_session_ids: bool = False
    #: An empty pin set still forbids admitting newly discovered project memory.
    #: Worker-only fields: never accepted from or returned to the client.
    claude_project_pins: dict[str, ClaudeProjectPin] | None = field(default=None, repr=False)
    snapshot_identities: tuple[tuple[SessionKey, SnapshotIdentity], ...] = field(
        default=(), repr=False
    )
    approved_sessions: dict[SessionKey, ApprovedSession] | None = field(default=None, repr=False)


@dataclass(slots=True)
class ImportWarning:
    source: str
    session_id: str
    code: str
    message: str

    def to_dict(self, *, localized: bool = False) -> dict[str, str]:
        return {
            "source": self.source,
            "session_id": self.session_id,
            "code": self.code,
            "message": display_warning(self.message) if localized else self.message,
        }


@dataclass(slots=True)
class ImportPreview:
    """Counts and projected targets; constructing one writes nothing."""

    sessions: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    total_sessions: int = 0
    total_messages: int = 0
    #: Source metadata cannot know which branch the importer will select, so
    #: preview counts are estimates unless a future adapter proves otherwise.
    message_counts_estimated: bool = False
    total_compactions: int = 0
    total_memory_records: int = 0
    projected_memory_tokens: int = 0
    projected_global_tokens: int = 0
    warnings: list[ImportWarning] = field(default_factory=list)
    instruction_review_paths: list[str] = field(default_factory=list)
    claude_project_pins: dict[str, ClaudeProjectPin] = field(default_factory=dict, repr=False)
    snapshot_identities: dict[SessionKey, SnapshotIdentity] = field(
        default_factory=dict, repr=False
    )

    def worker_request(self, request: ImportRequest) -> ImportRequest:
        """Freeze the selected closure, not the ability to discover another one."""
        ids: dict[str, list[str]] = {}
        for row in self.sessions:
            ids.setdefault(row["source"], []).append(row["source_id"])
        approved = None
        if request.include_subagents:
            approved = {}
            selected = {source: set(values) for source, values in ids.items()}
            explicit = {source: set(values) for source, values in request.session_ids.items()}
            for row in self.sessions:
                source, sid = row["source"], row["source_id"]
                parent = row["parent_source_id"]
                # Selecting just a child must not require importing its ancestors.
                # For an all-preview only standalone rows are independent roots.
                root = parent not in selected[source] if request.all else sid in explicit[source]
                approved[source, sid] = ApprovedSession(
                    root,
                    row["kind"],
                    parent,
                    row["availability"],
                    row["path"] if source == "claude" else None,
                )
        return replace(
            request,
            sources=request.sources or list(ids if request.all else request.session_ids),
            all=False,
            session_ids=ids,
            exact_session_ids=True,
            claude_project_pins=dict(self.claude_project_pins),
            snapshot_identities=tuple(self.snapshot_identities.items()),
            approved_sessions=approved,
        )

    def to_dict(self, *, localized: bool = False) -> dict[str, Any]:
        return {
            "sessions": _localized_rows(self.sessions) if localized else self.sessions,
            "sources": self.sources,
            "total_sessions": self.total_sessions,
            "total_messages": self.total_messages,
            "message_counts_estimated": self.message_counts_estimated,
            "total_compactions": self.total_compactions,
            "total_memory_records": self.total_memory_records,
            "projected_memory_tokens": self.projected_memory_tokens,
            "projected_global_tokens": self.projected_global_tokens,
            "warnings": [warning.to_dict(localized=localized) for warning in self.warnings],
            "instruction_review_paths": self.instruction_review_paths,
        }


@dataclass(slots=True)
class ImportProgress:
    """Bounded in-memory job state; polled by the desktop route."""

    job_id: str
    state: Literal["queued", "running", "done", "failed", "cancelled"] = "queued"
    phase: str = "queued"
    source: str = ""
    session_id: str = ""
    completed: int = 0
    total: int = 0
    results: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, str]] = field(default_factory=list)
    error: str = ""
    started_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self, *, localized: bool = False) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "state": self.state,
            "phase": self.phase,
            "source": self.source,
            "session_id": self.session_id,
            "completed": self.completed,
            "total": self.total,
            "results": _localized_rows(self.results) if localized else self.results,
            "warnings": self.warnings,
            "error": self.error,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
        }


@dataclass(slots=True)
class SessionResult:
    source: str
    source_id: str
    target_session_id: str = ""
    outcome: Literal[
        "imported", "resumed", "skipped_already_imported", "metadata_only", "failed"
    ] = "imported"
    messages: int = 0
    tool_calls: int = 0
    tool_results: int = 0
    compactions: int = 0
    redactions: int = 0
    skipped: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self, *, localized: bool = False) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_id": self.source_id,
            "target_session_id": self.target_session_id,
            "outcome": self.outcome,
            "messages": self.messages,
            "tool_calls": self.tool_calls,
            "tool_results": self.tool_results,
            "compactions": self.compactions,
            "redactions": self.redactions,
            "skipped": self.skipped,
            "warnings": [display_warning(w) if localized else w for w in self.warnings],
        }


@dataclass(slots=True)
class ImportResult:
    job_id: str
    state: Literal["done", "cancelled", "failed"] = "done"
    sessions: list[SessionResult] = field(default_factory=list)
    messages: int = 0
    compactions: int = 0
    memory_imported: int = 0
    memory_skipped: int = 0
    memory_review_path: str = ""
    instruction_review_path: str = ""
    #: Keep the singular fields for existing clients; a bulk result can name
    #: every artifact without choosing one source's file over another's.
    memory_review_paths: dict[str, str] = field(default_factory=dict)
    instruction_review_paths: dict[str, str] = field(default_factory=dict)
    redactions: int = 0
    warnings: list[ImportWarning] = field(default_factory=list)
    error: str = ""

    def to_dict(self, *, localized: bool = False) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "state": self.state,
            "sessions": [row.to_dict(localized=localized) for row in self.sessions],
            "messages": self.messages,
            "compactions": self.compactions,
            "memory_imported": self.memory_imported,
            "memory_skipped": self.memory_skipped,
            "memory_review_path": self.memory_review_path,
            "instruction_review_path": self.instruction_review_path,
            "memory_review_paths": dict(self.memory_review_paths),
            "instruction_review_paths": dict(self.instruction_review_paths),
            "redactions": self.redactions,
            "warnings": [warning.to_dict(localized=localized) for warning in self.warnings],
            "error": self.error,
        }
