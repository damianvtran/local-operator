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

import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    ToolContext,
    ToolResult,
)
from local_operator.harness_import.jobs import JOBS, ImportJobBusy
from local_operator.harness_import.service import HarnessImportService, normalise_title
from local_operator.harness_import.types import ImportPreview, ImportRequest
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
_ABS_PATH = re.compile(
    r"(?<![\w.:/])(?:~|/Users|/home|/private|/tmp|/var|/Volumes|/opt|/etc|/mnt)/[^\s\"'<>]+"
    r"|(?<![\w])[A-Za-z]:\\[^\s\"'<>]+"
)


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


@dataclass(frozen=True, slots=True)
class _PreparedImport:
    expires_at: float
    owner: str
    request: ImportRequest
    #: Only these identities were visible to the approver. Never rediscover the
    #: scope of an `all` request once the preview has been shown.
    cohort: tuple[tuple[str, str], ...]
    messages: int
    compactions: int

    def worker_request(self) -> ImportRequest:
        ids_by_source: dict[str, list[str]] = {}
        for source, sid in self.cohort:
            ids_by_source.setdefault(source, []).append(sid)
        # Keep every option, but drop the ability to enumerate *new* IDs. Even
        # if the whole cohort disappears, an explicit request cannot widen.
        return replace(self.request, all=False, session_ids=ids_by_source)


# Process-local and bounded; a restart simply requires another preview.
_PREVIEWS: OrderedDict[str, _PreparedImport] = OrderedDict()


def _session_key(context: ToolContext | None) -> str:
    return str(getattr(context, "session_id", "") or "")


def _service() -> HarnessImportService:
    return HarnessImportService(config_dir())


def _remember_preview(key: str, request: ImportRequest, preview: ImportPreview) -> str:
    token = f"prev-{secrets.token_hex(8)}"
    _PREVIEWS[token] = _PreparedImport(
        time.monotonic() + PREVIEW_TTL_SECONDS,
        key,
        request,
        tuple((row["source"], row["source_id"]) for row in preview.sessions),
        preview.total_messages,
        preview.total_compactions,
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
    if isinstance(value, list):
        return [_public(item) for item in value]
    if isinstance(value, tuple):
        return [_public(item) for item in value]
    if isinstance(value, str):
        return _strip_paths(value)
    return value


def _public_title(value: Any) -> str:
    # Titles are a public result field like any other: strip absolute source
    # paths after the shared redaction/glyph pass. A path-shaped title is not
    # a title a caller can act on, and source roots must not leak.
    return _strip_paths(normalise_title(str(value))) if value else ""


def _public_source(info: Any) -> dict[str, Any]:
    return {
        "source": info.source,
        "label": info.label,
        "detected": info.detected,
        "session_count": info.session_count,
        "availability": info.availability,
        "detail": _strip_paths(info.detail),
    }


def _public_session(session: Any) -> dict[str, Any]:
    return {
        "source": session.source,
        "source_id": session.source_id,
        "title": _public_title(session.title),
        "created_ts": session.created_ts,
        "updated_ts": session.updated_ts,
        "message_count": session.message_count,
        "compaction_count": session.compaction_count,
        "availability": session.availability,
        "kind": session.kind,
        "warnings": [_strip_paths(warning) for warning in session.warnings],
    }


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
            params.source, include_subagents=params.include_subagents
        )
        public = [_public_session(session) for session in sessions]
        return _text(
            tool_call_id,
            TOOL_NAME,
            f"{len(public)} {params.source} session(s).",
            details={"source": params.source, "sessions": public},
        )

    if not key:
        return _error(tool_call_id, TOOL_NAME, f"{params.op} needs a calling session.")

    if params.op in ("preview", "import"):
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
        public["preview_token"] = _remember_preview(key, request, preview)
        estimated = " (estimated)" if preview.message_counts_estimated else ""
        text = (
            f"Preview: {preview.total_sessions} session(s), "
            f"{preview.total_messages} message(s){estimated}, "
            f"{preview.total_compactions} compaction(s). Nothing has been "
            "imported."
        )
        if preview.total_sessions:
            text += (
                " To import, repeat the scope and options with preview_token and confirm=true; "
                "an all-sessions import must set all=true explicitly."
            )
        if preview.instruction_review_paths:
            text += " Instructions will be saved for review at " + ", ".join(
                preview.instruction_review_paths
            )
        return _text(tool_call_id, TOOL_NAME, text, details=public)

    if params.op == "status":
        job = (
            JOBS.get(params.job_id, session_key=key)
            if params.job_id
            else JOBS.latest(session_key=key)
        )
        if job is None:
            return _error(tool_call_id, TOOL_NAME, "no import job found.")
        payload = _public(JOBS.payload(job))
        text = (
            f"Import job {job.job_id}: {job.progress.state} ({job.progress.phase}, "
            f"{job.progress.completed}/{job.progress.total})."
        )
        if job.result is not None:
            if paths := job.result.instruction_review_paths:
                text += " Instructions saved for review at " + ", ".join(paths.values()) + "."
            if paths := job.result.memory_review_paths:
                text += " Untethered memory saved for review at " + ", ".join(paths.values()) + "."
        return _text(tool_call_id, TOOL_NAME, text, details=payload)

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

    # Reuse the localized native import copy; the source names and option flags
    # are technical IDs from the validated preview, not model or foreign text.
    title = render_resolved(_import_copy.title())
    counts = render_resolved(
        _import_copy.preview_summary(s=len(stored.cohort), m=stored.messages, c=stored.compactions)
    )
    sources = ", ".join(stored.request.sources or [])
    options = f"include_memory={str(stored.request.include_memory).lower()}"
    if stored.request.include_memory:
        options += f" · include_instructions={str(stored.request.include_instructions).lower()}"
    return f"{title}: {sources} · {counts} · {options}"


def build_harness_import_tool(context: ToolContext | None = None) -> AgentTool:
    del context
    return AgentTool(
        name=TOOL_NAME,
        label="Import conversations",
        description=(
            "Import conversations and memory from supported harnesses, read-only on the source; "
            "preview first. Use session_ids keyed by source, or all=true with source/sources. "
            "Repeat the scope and options with preview_token and confirm=true for one bulk job."
        ),
        parameters=HarnessImportParams.model_json_schema(),
        approval_tier="write",
        call_approval_tier=_approval_tier,
        concurrency="shared",
        execute=_guard(TOOL_NAME)(execute_harness_import),
        describe_approval=_describe_approval,
    )
