"""Desktop import surface: sources, sessions, preview and bounded import jobs.

Thin routes over :class:`local_operator.harness_import.service.HarnessImportService`.
They parse a request, call the service, and report progress — no foreign-store
parsing and no transcript writing lives here, so the TUI/agent/CLI surfaces
cannot drift from this one.

Jobs are in-memory and bounded to the newest 20. They survive no restart, and
that is safe because the manifest makes a re-run a no-op or a resume. Only one
import may run per process; the service's file lock refuses a second job rather
than interleaving two writers.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from local_operator.harness_import.jobs import JOBS, ImportJob, ImportJobBusy
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources.base import InvalidCursorError
from local_operator.harness_import.types import (
    ImportRequest,
    display_sessions,
    display_sources,
)
from local_operator.server.dependencies import get_config_manager
from local_operator.server.desktop import require_desktop
from local_operator.server.models.schemas import CRUDResponse

router = APIRouter(
    prefix="/v1/desktop/imports",
    tags=["Desktop imports"],
    dependencies=[Depends(require_desktop)],
)

#: Kept as a module alias because tests and older callers clear the map.
_JOBS = JOBS.jobs


class ImportBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: list[str] | None = None
    session_ids: dict[str, list[str]] = Field(default_factory=dict)
    all: bool = False
    include_subagents: bool = False
    include_cleared_segments: bool = False
    include_memory: bool = True
    include_instructions: bool = True
    memory_status: str = "active"
    max_sessions: int | None = Field(default=None, ge=1, le=5000)
    # A wire-only guard: older backends reject this unknown field instead of
    # silently importing a multi-source batch without source-scoped routing.
    require_source_scoped_batches: Literal[True] | None = None

    @field_validator("require_source_scoped_batches", mode="before")
    @classmethod
    def _require_true(cls, value: object) -> Literal[True] | None:
        # Literal matching can treat 1 as True; require the JSON boolean itself.
        if value is True or value is None:
            return value
        raise ValueError("require_source_scoped_batches must be true or null")

    def request(self) -> ImportRequest:
        status = self.memory_status if self.memory_status in ("active", "candidate") else "active"
        return ImportRequest(
            sources=self.sources,
            session_ids=self.session_ids,
            all=self.all,
            include_subagents=self.include_subagents,
            include_cleared_segments=self.include_cleared_segments,
            include_memory=self.include_memory,
            include_instructions=self.include_instructions,
            memory_status=status,  # type: ignore[arg-type]
            max_sessions=self.max_sessions,
        )


class StartImportBody(ImportBody):
    preview_token: str | None = None


class CheckSessionsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1, max_length=16)
    session_ids: list[str] = Field(min_length=1, max_length=5000)
    include_subagents: bool = False

    @field_validator("session_ids")
    @classmethod
    def _validate_session_ids(cls, value: list[str]) -> list[str]:
        for item in value:
            if not isinstance(item, str) or not item.strip() or len(item) > 512:
                raise ValueError("each session_id must be a non-empty string up to 512 characters")
        return value


def _job_or_404(job_id: str) -> ImportJob:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="import job not found")
    return job


def _job_payload(job: ImportJob) -> dict[str, Any]:
    return JOBS.payload(job, localized=True)


def service_for_app(app: FastAPI, config: Path) -> HarnessImportService:
    # Both the boot coordinator and routes run this on the event loop. Install
    # exactly one index before dispatching blocking work to a worker thread.
    existing = getattr(app.state, "harness_import_service", None)
    if existing is not None and existing.config == config:
        return existing
    service = HarnessImportService(config)
    app.state.harness_import_service = service
    return service


def service_for(request: Request) -> HarnessImportService:
    return service_for_app(request.app, get_config_manager(request).config_dir)


@router.get("/sources")
async def import_sources(request: Request, presence_only: bool = False) -> CRUDResponse[Any]:
    service = service_for(request)
    sources = await service.sources(presence_only=presence_only)
    return CRUDResponse(
        status=200,
        message="Import sources.",
        result={
            "sources": await asyncio.to_thread(
                display_sources, sources, presence_only=presence_only
            ),
            "supports_source_scoped_batches": True,
            "supports_session_pagination": True,
        },
    )


@router.get("/sessions")
async def import_sessions(
    request: Request,
    source: str = Query(min_length=1, max_length=16),
    include_subagents: bool = False,
    limit: int | None = Query(default=None, ge=1, le=200),
    cursor: str | None = Query(default=None, max_length=512),
    query: str | None = Query(default=None, max_length=256),
) -> CRUDResponse[Any]:
    service = service_for(request)
    if source not in service.adapters:
        raise HTTPException(status_code=404, detail=f"unknown import source: {source}")
    cleaned_query = query.strip() if query is not None else ""
    try:
        page = await service.browse_page(
            source,
            include_subagents=include_subagents,
            limit=limit,
            cursor=cursor,
            query=cleaned_query or None,
        )
    except InvalidCursorError as exc:
        raise HTTPException(status_code=422, detail="invalid pagination cursor") from exc
    return CRUDResponse(
        status=200,
        message="Import sessions.",
        result={
            "sessions": await asyncio.to_thread(display_sessions, page.sessions),
            "complete": page.complete,
            "has_more": page.has_more,
            "next_cursor": page.next_cursor,
            "total_count": page.total_count,
        },
    )


@router.post("/sessions/check")
async def import_sessions_check(body: CheckSessionsBody, request: Request) -> CRUDResponse[Any]:
    service = service_for(request)
    if body.source not in service.adapters:
        raise HTTPException(status_code=404, detail=f"unknown import source: {body.source}")
    sessions, complete = await service.resolve_sessions(
        body.source,
        body.session_ids,
        include_subagents=body.include_subagents,
        full_validation=False,
    )
    return CRUDResponse(
        status=200,
        message="Import sessions.",
        result={
            "sessions": await asyncio.to_thread(display_sessions, sessions),
            "complete": complete,
        },
    )


@router.post("/preview")
async def import_preview(body: ImportBody, request: Request) -> CRUDResponse[Any]:
    service = service_for(request)
    selection = body.request()
    preview = await service.preview(selection)
    result = preview.to_dict(localized=True)
    if selection.include_subagents:
        result["preview_token"] = service.remember_preview(selection, preview)
    return CRUDResponse(status=200, message="Import preview.", result=result)


@router.post("/jobs")
async def import_start(body: StartImportBody, request: Request) -> CRUDResponse[Any]:
    service = service_for(request)
    selection = body.request()
    # An ID alone cannot distinguish reordered Pi slots. Admit only the
    # server-held closure and pins, never live expansion or client identities.
    if selection.include_subagents or body.preview_token is not None:
        prepared = service.prepared_import(body.preview_token or "", selection)
        if prepared is None:
            raise HTTPException(status_code=422, detail="import preview mismatch; preview again")
        selection = prepared
    else:
        selection.exact_session_ids = True
    try:
        job = JOBS.start(service, selection)
    except ImportJobBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if body.preview_token is not None:
        service.consume_preview(body.preview_token)
    return CRUDResponse(
        status=200,
        message="Import job accepted.",
        result={"job_id": job.job_id},
    )


@router.get("/jobs/{job_id}")
async def import_status(job_id: str) -> CRUDResponse[Any]:
    return CRUDResponse(status=200, message="Import job.", result=_job_payload(_job_or_404(job_id)))


@router.delete("/jobs/{job_id}")
async def import_cancel(job_id: str, request: Request) -> CRUDResponse[Any]:
    _job_or_404(job_id)
    cancelled = JOBS.cancel(job_id)
    if cancelled.get("settled"):
        return CRUDResponse(
            status=200,
            message="Import job already settled.",
            result=_job_payload(_job_or_404(job_id)),
        )
    return CRUDResponse(
        status=200,
        message="Import cancellation requested.",
        result={**cancelled, "state": _job_or_404(job_id).progress.state},
    )
