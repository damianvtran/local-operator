"""The ``harness_import`` agent tool.

One read-only discovery surface plus an explicitly confirmed import. Every
action is backed by :class:`HarnessImportService`; this module parses shapes,
enforces the preview-first contract and strips foreign filesystem locations
from results. It never parses a foreign store, writes a transcript or opens a
network connection itself.

WHY PREVIEW-FIRST IS ENFORCED HERE, not merely documented: an agent that can
import on a bare call will eventually do it while "just looking". `preview`
mints a short-lived token bound to this agent session, the exact request
(selection + options), and the IDs actually seen. `import` requires that token,
`confirm=true`, and an explicit selection (`session_ids` or `all`). The WRITE
approval belongs to the agent loop; `confirm=true` is not that approval.
"""

from __future__ import annotations

import json
import re
import secrets
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    ToolContext,
    ToolResult,
)
from local_operator.harness_import.jobs import JOBS, ImportJob, ImportJobBusy
from local_operator.harness_import.service import HarnessImportService, normalise_title
from local_operator.harness_import.types import (
    ClaudeProjectPin,
    ImportPreview,
    ImportRequest,
    SnapshotIdentity,
    SourceInfo,
    SourceSession,
)
from local_operator.i18n.keys import tui_import as _import_copy
from local_operator.i18n.messages import render_resolved
from local_operator.paths import config_dir
from local_operator.tools.builtin import _error, _guard, _text, _validation_error

TOOL_NAME = "harness_import"
PREVIEW_TTL_SECONDS = 15 * 60
PREVIEW_TOKENS_MAX = 64

#: Foreign source paths are never part of the tool's contract. These keys are
#: stripped recursively from anything a service object hands back.
_BLOCKED_KEYS = frozenset(
    {"path", "alternate_paths", "cwd", "root", "target_session_dir", "source_path"}
)
# Diagnostics can contain repr(path), including quoted paths with spaces, and
# roots outside the common macOS/Linux home directories.
_PATH_START = r"(?:file://)?(?:(?:~[\w.-]*|[A-Za-z]:)?/|[A-Za-z]:\\|\\\\)"
_ABS_PATH = re.compile(
    # The shared display heading may have clipped off a closing quote. Treat
    # that path as extending to the end, not just to its first space.
    rf"(?P<quote>[\"']){_PATH_START}[^\r\n]*?(?:(?P=quote)|$)"
    rf"|(?<![\w./\\]){_PATH_START}[^\s\"'<>]+"
)
_PAGEABLE_OPS = frozenset({"sessions", "preview", "status"})


class HarnessImportParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["sources", "sessions", "preview", "import", "status", "cancel"]
    source: str | None = None
    sources: list[str] | None = None
    session_ids: dict[str, list[str]] | None = None
    all: bool = False
    include_subagents: bool = False
    include_memory: bool = True
    include_instructions: bool = True
    confirm: bool = False
    preview_token: str | None = None
    job_id: str | None = None
    # Match the native sessions tool's read limit; never use it to select an
    # import cohort. Keep offset local to a listing or an existing report.
    limit: int = Field(default=20, ge=1, le=100, description="Read page size.")
    offset: int = Field(default=0, ge=0, description="Next read offset.")


@dataclass(frozen=True, slots=True)
class _PreparedImport:
    expires_at: float
    owner: str
    request: ImportRequest
    #: Only these identities were visible to the approver. Never rediscover the
    #: scope of an `all` request once the preview has been shown.
    cohort: tuple[tuple[str, str], ...]
    source_labels: tuple[str, ...]
    summary: str
    warnings: tuple[str, ...]
    claude_project_pins: dict[str, ClaudeProjectPin]
    snapshot_identities: tuple[tuple[tuple[str, str], SnapshotIdentity], ...]

    def worker_request(self) -> ImportRequest:
        ids_by_source: dict[str, list[str]] = {}
        for source, sid in self.cohort:
            ids_by_source.setdefault(source, []).append(sid)
        # Keep every option, but drop the ability to enumerate *new* IDs. Even
        # if the whole cohort disappears, an explicit request cannot widen.
        return replace(
            self.request,
            all=False,
            session_ids=ids_by_source,
            exact_session_ids=True,
            claude_project_pins=self.claude_project_pins,
            snapshot_identities=self.snapshot_identities,
        )


# Process-local and bounded; a restart simply requires another preview.
_PREVIEWS: OrderedDict[str, _PreparedImport] = OrderedDict()


def _session_key(context: ToolContext | None) -> str:
    return str(getattr(context, "session_id", "") or "")


def _service() -> HarnessImportService:
    return HarnessImportService(config_dir())


def _remember_preview(
    key: str, request: ImportRequest, preview: ImportPreview, public: dict[str, Any]
) -> str:
    token = f"prev-{secrets.token_hex(8)}"
    cohort = tuple((row["source"], row["source_id"]) for row in preview.sessions)
    # Keep registry brands but omit explanatory aliases like “(oh-my-pi)” in
    # the space-constrained approval question.
    labels = {row["source"]: row["label"].partition(" (")[0] for row in public["sources"]}
    missing = sum(warning.code == "session_not_found" for warning in preview.warnings)
    without_body = sum(row["availability"] != "full" for row in preview.sessions)
    estimated = " (estimated)" if preview.message_counts_estimated else ""
    summary = (
        f"Preview: {preview.total_sessions} matched session(s), "
        f"{preview.total_messages} message(s){estimated}, "
        f"{preview.total_compactions} compaction(s). Nothing has been imported.\n"
        f"Unavailable: {missing + without_body} ({missing} missing requested ID(s), "
        f"{without_body} matched without an importable transcript)."
    )
    if paths := preview.instruction_review_paths:
        summary += "\nInstructions will be saved for review at " + ", ".join(paths) + "."
    _PREVIEWS[token] = _PreparedImport(
        time.monotonic() + PREVIEW_TTL_SECONDS,
        key,
        request,
        cohort,
        tuple(
            labels.get(source, source) for source in dict.fromkeys(source for source, _ in cohort)
        ),
        summary,
        tuple(_warning_line(row) for row in _report_warnings(public)),
        dict(preview.claude_project_pins),
        tuple(preview.snapshot_identities.items()),
    )
    while len(_PREVIEWS) > PREVIEW_TOKENS_MAX:
        _PREVIEWS.popitem(last=False)
    return token


def _preview_for(token: str | None, key: str) -> _PreparedImport | None:
    entry = _PREVIEWS.get(token) if token else None
    if entry is None or entry.owner != key or entry.expires_at <= time.monotonic():
        return None
    return entry


def _strip_paths(text: str) -> str:
    return _ABS_PATH.sub("<path>", text)


def _public(value: Any, *, key: str = "") -> Any:
    """Strip foreign paths and keep the one path the contract allows."""
    if key in {
        "instruction_review_path",
        "instruction_review_paths",
        "memory_review_path",
        "memory_review_paths",
    }:
        return value
    if isinstance(value, dict):
        return {
            str(item_key): (
                _public_title(item)
                if item_key == "title" and isinstance(item, str)
                else _public(item, key=str(item_key))
            )
            for item_key, item in value.items()
            if item_key not in _BLOCKED_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_public(item, key=key) for item in value]
    if isinstance(value, str):
        if key in {"message", "warnings", "error", "detail"}:
            return _public_title(value)
        return _strip_paths(value)
    return value


def _public_title(value: Any) -> str:
    # Use the same bounded, one-line credential/glyph scrub for titles and
    # foreign diagnostics. Strip quoted paths before truncation, then strip
    # again in case normalization joined a path broken up by control glyphs.
    return _strip_paths(normalise_title(_strip_paths(str(value)))) if value else ""


def _public_source(info: SourceInfo) -> dict[str, Any]:
    return {
        "source": info.source,
        "label": info.label,
        "detected": info.detected,
        "session_count": info.session_count,
        "availability": info.availability,
        "detail": _public_title(info.detail),
    }


def _public_session(session: SourceSession) -> dict[str, Any]:
    return {
        "source": session.source,
        "source_id": _strip_paths(session.source_id),
        "title": _public_title(session.display_title),
        "created_ts": session.created_ts,
        "updated_ts": session.updated_ts,
        "message_count": session.message_count,
        "compaction_count": session.compaction_count,
        "availability": session.availability,
        "kind": session.kind,
        "warnings": [_public_title(warning) for warning in session.warnings],
    }


def _page_lines(
    label: str,
    total: int,
    params: HarnessImportParams,
    next_args: dict[str, Any],
    *,
    continuation_note: str = "",
) -> list[str]:
    count = min(params.limit, max(0, total - params.offset))
    end = params.offset + count
    shown = f"{params.offset + 1}–{end}" if count else "0"
    lines = [f"{label}: showing {shown} of {total}."]
    if end < total:
        args = {**next_args, "offset": end, "limit": params.limit}
        lines.append(f"Next page: {TOOL_NAME}({json.dumps(args)}){continuation_note}.")
    return lines


def _session_line(row: dict[str, Any]) -> str:
    # Quote the opaque ID instead of interpolating it into markup or changing
    # it: callers need the exact ID to round-trip into session_ids.
    messages = row["message_count"] if row["message_count"] is not None else "unknown"
    return (
        f"- {json.dumps(row['source_id'])}: {row['title'] or '(untitled)'} · "
        f"{row['availability']}, {row['kind']}, updated_ts={row['updated_ts']}, "
        f"messages={messages}, compactions={row['compaction_count']}"
    )


def _report_warnings(public: dict[str, Any]) -> list[dict[str, str]]:
    # The service can report the same exception globally (with a code) and on
    # its session row. Show it once, but keep otherwise row-only diagnostics.
    warnings: list[dict[str, str]] = list(public["warnings"])
    seen = {(row["source"], row["session_id"], row["message"]) for row in warnings}
    for row in public["sessions"]:
        for message in row["warnings"]:
            identity = (row["source"], row["source_id"], message)
            if identity not in seen:
                seen.add(identity)
                warnings.append(
                    dict(
                        source=identity[0],
                        session_id=identity[1],
                        code="session_warning",
                        message=message,
                    )
                )
    return warnings


def _warning_line(warning: dict[str, str]) -> str:
    address = warning["source"]
    if sid := warning["session_id"]:
        address += f" {json.dumps(sid)}"
    scope = f" ({address})" if address else ""
    return f"- Warning {warning['code']}{scope}: {warning['message']}"


def _preview_text(token: str, stored: _PreparedImport, params: HarnessImportParams) -> str:
    # ToolResult.details stays host-side. This handle authorizes no write on
    # its own: the import still needs exact scope, ownership and write approval.
    lines = [stored.summary, f"Preview handle: {token}"]
    if stored.cohort:
        lines.append(
            "To import, pass this handle as preview_token with confirm=true, the same scope "
            "and options, and all=true for an all-sessions import."
        )
    warnings = stored.warnings
    lines.extend(
        _page_lines(
            "Preview warnings",
            len(warnings),
            params,
            {"op": "preview"},
            continuation_note=" with preview_token set to the preview handle above",
        )
    )
    lines.extend(warnings[params.offset : params.offset + params.limit])
    return "\n".join(lines)


def _status_text(job: ImportJob, public: dict[str, Any], params: HarnessImportParams) -> str:
    progress = job.progress
    result = job.result
    if result is None:
        return (
            f"Import job {job.job_id}: {progress.state} ({progress.phase}, "
            f"{progress.completed}/{progress.total})."
        )

    lines = [f"Import job {job.job_id}: {result.state}."]
    outcomes = Counter(row.outcome for row in result.sessions)
    approved = sum(len(ids) for ids in job.request.session_ids.values()) if job.request else 0
    missing = sum(warning.code == "session_not_found" for warning in result.warnings)
    without_body = outcomes["metadata_only"]
    # The worker denominator is rediscovery, not approval: a missing approved
    # ID has no outcome row and does not advance its progress counter.
    lines.append(
        f"Approved: {approved}; imported: {outcomes['imported']}; resumed: {outcomes['resumed']}; "
        f"skipped (already imported): {outcomes['skipped_already_imported']}; "
        f"failed: {outcomes['failed']}; unavailable: {missing + without_body} "
        f"({missing} missing, {without_body} without an importable transcript); "
        f"not processed: {approved - missing - len(result.sessions)}."
    )
    report = public["result"]
    if error := report["error"]:
        lines.append(f"Job error: {error}")
    if paths := report["instruction_review_paths"]:
        lines.append("Instructions saved for review at " + ", ".join(paths.values()) + ".")
    if paths := report["memory_review_paths"]:
        lines.append("Untethered memory saved for review at " + ", ".join(paths.values()) + ".")
    warnings = _report_warnings(report)
    rows: list[dict[str, Any]] = report["sessions"]
    end = params.offset + params.limit
    lines.extend(
        _page_lines(
            f"Result details ({len(warnings)} warning(s), {len(rows)} session outcome(s))",
            len(warnings) + len(rows),
            params,
            {"op": "status", "job_id": job.job_id},
        )
    )
    lines.extend(_warning_line(row) for row in warnings[params.offset : end])
    for row in rows[max(0, params.offset - len(warnings)) : max(0, end - len(warnings))]:
        target = row["target_session_id"]
        destination = f" → {target}" if target and row["outcome"] != "failed" else ""
        lines.append(
            f"- {row['outcome']}: {row['source']} {json.dumps(row['source_id'])}{destination}"
        )
    return "\n".join(lines)


def _request_from_params(params: HarnessImportParams) -> ImportRequest:
    """Normalize one unambiguous selector; the same rules bind both operations."""
    if params.source is not None and params.sources is not None:
        raise ValueError("pass source or sources, never both.")
    if params.session_ids is not None:
        if params.all:
            raise ValueError("pass all=true or session_ids, never both.")
        if params.sources is not None:
            raise ValueError("session_ids names its sources; do not also pass sources.")
        if not params.session_ids or any(
            not ids or any(not sid.strip() for sid in ids) for ids in params.session_ids.values()
        ):
            raise ValueError("session_ids needs a non-empty list of IDs for each source.")
        if params.source is not None and set(params.session_ids) != {params.source}:
            raise ValueError("when source is set, session_ids must name only that source.")
        sources = sorted(params.session_ids)
        all_sessions = False
    else:
        sources = [params.source] if params.source is not None else params.sources
        if not sources or len(sources) != len(set(sources)):
            raise ValueError("all=true needs a source or a non-empty list of distinct sources.")
        # Keep the read-only singular source shorthand; starting an import
        # still requires all=true. The new plural selector is always explicit.
        if not params.all and not (params.op == "preview" and params.source is not None):
            raise ValueError("pass session_ids or all=true; there is no default-all import.")
        sources = sorted(sources)
        all_sessions = True
    return ImportRequest(
        sources=sources,
        session_ids=params.session_ids or {},
        all=all_sessions,
        include_subagents=params.include_subagents,
        include_memory=params.include_memory,
        include_instructions=params.include_instructions,
    )


def _unknown_source(service: HarnessImportService, names: list[str]) -> str | None:
    unknown = next((name for name in names if name not in service.adapters), None)
    if unknown is not None:
        return f"unknown source {unknown!r}; choose {', '.join(service.adapters)}."
    return None


async def execute_harness_import(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None = None,
    on_update: Callable[[AgentToolUpdate], None] | None = None,
    context: ToolContext | None = None,
) -> ToolResult:
    del signal, on_update
    try:
        params = HarnessImportParams(**args)
    except ValidationError as exc:
        return _validation_error(tool_call_id, TOOL_NAME, exc)
    if params.op not in _PAGEABLE_OPS and {"offset", "limit"} & params.model_fields_set:
        return _error(
            tool_call_id, TOOL_NAME, "offset and limit only page sessions, preview and status."
        )
    service = _service()
    key = _session_key(context)

    if params.op == "sources":
        sources = await service.sources()
        public = [_public_source(info) for info in sources]
        lines = [
            f"- {row['source']}: {row['session_count']} sessions, {row['availability']}"
            for row in public
        ]
        return _text(
            tool_call_id,
            TOOL_NAME,
            "Import sources:\n" + ("\n".join(lines) or "- none detected"),
            details={"sources": public},
        )

    if params.op == "sessions":
        if params.source is None or params.sources is not None or params.session_ids is not None:
            return _error(tool_call_id, TOOL_NAME, "sessions needs a single source.")
        if unknown := _unknown_source(service, [params.source]):
            return _error(tool_call_id, TOOL_NAME, unknown)
        sessions = await service.list_sessions(
            params.source, include_subagents=params.include_subagents, browse=True
        )
        # Tie-break equal source timestamps so a static inventory pages in a
        # stable order, including when an adapter walks the filesystem anew.
        sessions.sort(key=lambda row: (-row.updated_ts, row.source_id))
        end = params.offset + params.limit
        public = [_public_session(session) for session in sessions[params.offset : end]]
        lines = _page_lines(
            f"{params.source} sessions",
            len(sessions),
            params,
            {
                "op": "sessions",
                "source": params.source,
                "include_subagents": params.include_subagents,
            },
        )
        lines.extend(_session_line(row) for row in public)
        return _text(
            tool_call_id,
            TOOL_NAME,
            "\n".join(lines),
            details={
                "source": params.source,
                "sessions": public,
                "total": len(sessions),
                "next_offset": end if end < len(sessions) else None,
            },
        )

    if not key:
        return _error(tool_call_id, TOOL_NAME, f"{params.op} needs a calling session.")

    if params.op == "preview" and params.preview_token is not None:
        token = params.preview_token
        stored = _preview_for(token, key)
        if stored is None:
            return _error(
                tool_call_id, TOOL_NAME, "no current preview for that token; preview again."
            )
        if params.model_fields_set - {"op", "preview_token", "offset", "limit"}:
            return _error(
                tool_call_id, TOOL_NAME, "page a preview with only preview_token, offset and limit."
            )
        # Paging the same snapshot cannot rediscover or mint another cohort.
        return _text(
            tool_call_id,
            TOOL_NAME,
            _preview_text(token, stored, params),
        )

    if params.op in ("preview", "import"):
        if params.op == "preview" and params.offset:
            return _error(
                tool_call_id, TOOL_NAME, "preview first, then page its warnings with preview_token."
            )
        if params.op == "import" and not params.confirm:
            return _error(
                tool_call_id,
                TOOL_NAME,
                "import refused: pass confirm=true after previewing the exact selection.",
            )
        try:
            request = _request_from_params(params)
        except ValueError as exc:
            return _error(tool_call_id, TOOL_NAME, f"{params.op} refused: {exc}")
        if unknown := _unknown_source(service, request.sources or []):
            return _error(tool_call_id, TOOL_NAME, f"{params.op} refused: {unknown}")
        if params.op == "import":
            return _start_previewed_import(
                tool_call_id, service, params.preview_token, key, request
            )

        preview = await service.preview(request)
        public = _public(preview.to_dict())
        token = _remember_preview(key, request, preview, public)
        public["preview_token"] = token
        return _text(
            tool_call_id, TOOL_NAME, _preview_text(token, _PREVIEWS[token], params), details=public
        )

    if params.op == "status":
        job = (
            JOBS.get(params.job_id, session_key=key)
            if params.job_id
            else JOBS.latest(session_key=key)
        )
        if job is None:
            return _error(tool_call_id, TOOL_NAME, "no import job found.")
        payload = _public(JOBS.payload(job))
        return _text(tool_call_id, TOOL_NAME, _status_text(job, payload, params), details=payload)

    if params.op == "cancel":
        try:
            cancelled = _public(JOBS.cancel(params.job_id, session_key=key))
        except KeyError:
            return _error(tool_call_id, TOOL_NAME, "no running import job found to cancel.")
        return _text(
            tool_call_id,
            TOOL_NAME,
            (
                "Import cancellation requested."
                if cancelled.get("cancelled")
                else "Import job already settled."
            ),
            details=cancelled,
        )

    return _error(tool_call_id, TOOL_NAME, f"unknown op {params.op!r}.")


def _start_previewed_import(
    tool_call_id: str,
    service: HarnessImportService,
    token: str | None,
    key: str,
    request: ImportRequest,
) -> ToolResult:
    # Approval can wait; re-check ownership, TTL and the exact request after it
    # returns. Admission and consuming the token don't yield to another call.
    stored = _preview_for(token, key)
    if token is None or stored is None:
        return _error(
            tool_call_id,
            TOOL_NAME,
            "import refused: preview first and pass the preview_token from that preview.",
        )
    if stored.request != request:
        return _error(
            tool_call_id,
            TOOL_NAME,
            "import refused: the selection/options differ from the previewed request; "
            "preview again.",
        )
    if not stored.cohort:
        return _error(tool_call_id, TOOL_NAME, "import refused: the preview matched no sessions.")
    try:
        job = JOBS.start(service, stored.worker_request(), session_key=key)
    except ImportJobBusy as exc:
        return _error(tool_call_id, TOOL_NAME, f"import refused: {exc}")
    del _PREVIEWS[token]
    return _text(
        tool_call_id,
        TOOL_NAME,
        f"Import started (job {job.job_id}). Poll status with that job_id.",
        details={"job_id": job.job_id, "state": job.progress.state},
    )


def _approval_tier(args: dict[str, Any]) -> Literal["read", "write", "exec"]:
    return "write" if args.get("op") == "import" else "read"


def _describe_approval(
    args: dict[str, Any], _cwd: str, *, context: ToolContext | None = None
) -> str:
    try:
        params = HarnessImportParams(**args)
        request = _request_from_params(params)
    except ValueError:
        return render_resolved(_import_copy.preview_narrow_metadata(count=0))
    stored = _preview_for(params.preview_token, _session_key(context))
    if not params.confirm or stored is None or not stored.cohort or stored.request != request:
        return render_resolved(_import_copy.preview_narrow_metadata(count=0))

    # The native card has two question lines at narrow widths. Spend the space
    # on what Allow authorizes, not on message/compaction estimates from preview.
    count = render_resolved(_import_copy.selected_count(count=str(len(stored.cohort))))
    memory = stored.request.include_memory
    instructions = memory and stored.request.include_instructions
    options = (
        f"include_memory={str(memory).lower()} include_instructions={str(instructions).lower()}"
    )
    return f"{count}: {', '.join(stored.source_labels)} · {options}"


def build_harness_import_tool(context: ToolContext | None = None) -> AgentTool:
    del context
    return AgentTool(
        name=TOOL_NAME,
        label="Import conversations",
        description=(
            "Import conversations and memory from supported harnesses, read-only on the source; "
            "preview first. Use session_ids keyed by source, or all=true with source/sources. "
            "Repeat the scope and options with preview_token and confirm=true for one bulk job. "
            "Page sessions, preview warnings and status with limit/offset."
        ),
        parameters=HarnessImportParams.model_json_schema(),
        approval_tier="write",
        call_approval_tier=_approval_tier,
        concurrency="shared",
        execute=_guard(TOOL_NAME)(execute_harness_import),
        describe_approval=_describe_approval,
    )
