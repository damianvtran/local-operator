"""Authenticated Desktop API routes for Local Operator Computer (``proto: 1``).

Endpoints (all gated by ``Depends(require_desktop)``):
* ``GET  /v1/desktop/computer/status`` — strictly read-only companion liveness,
  staged bundle verification, and live ``/status`` snapshot (never launches or
  prompts).
* ``GET  /v1/desktop/computer/approvals`` — list verified signed per-app grants.
* ``POST /v1/desktop/computer/approvals`` — record an operator-authorized
  per-app grant (``authority="operator_ui"``; V7 voice authority refused).
* ``DELETE /v1/desktop/computer/approvals/{app_id}`` — revoke per-app grant(s).
* ``GET  /v1/desktop/computer/workers`` — list live workers across active
  sessions for Desktop UI peering.
* ``GET  /v1/desktop/computer/workers/{worker_id}`` — inspect one worker and
  query its redacted JSONL trajectory (``from_step``, ``to_step``, ``tail``,
  ``after_seq``).
* ``POST /v1/desktop/computer/workers/{worker_id}/steer`` — mid-flight
  ``instruct`` / ``pause`` / ``resume`` / ``cancel`` steer.
* ``POST /v1/desktop/computer/workers/{worker_id}/stop`` — cancel worker and
  release its desktop lease.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from local_operator.computer_use import state as state_store
from local_operator.computer_use.backend import (
    ComputerHostClient,
    ComputerHostError,
    ComputerHostUnreachable,
    default_staged_companion_path,
    verify_staged_companion,
)
from local_operator.computer_use.policy import (
    ApprovalScope,
    ComputerPolicyStore,
    PolicyError,
    VoiceApprovalForbiddenError,
)
from local_operator.computer_use.protocol import ErrorCode
from local_operator.computer_use.worker import (
    SteerCommand,
    find_live_worker,
    list_live_controllers,
)
from local_operator.paths import config_dir
from local_operator.server.desktop import require_desktop
from local_operator.server.models.schemas import CRUDResponse

logger = logging.getLogger("local_operator.server.routes.desktop_computer")

router = APIRouter(
    tags=["Computer"],
    dependencies=[Depends(require_desktop)],
)


def _config_root(request: Request) -> Path:
    cfg = getattr(request.app.state, "config_dir", None)
    if cfg is not None:
        return Path(cfg)
    manager = getattr(request.app.state, "config_manager", None)
    if manager is not None and getattr(manager, "config_dir", None) is not None:
        return Path(manager.config_dir)
    return config_dir()


class GrantApprovalBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: str = Field(min_length=1, max_length=256)
    scope: ApprovalScope = "persistent"
    session_id: str | None = None
    authority: str = "operator_ui"
    note: str = Field(default="", max_length=512)
    expires_at: float | None = None


class WorkerSteerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: SteerCommand
    instruction: str | None = Field(default=None, max_length=4096)


@router.get("/v1/desktop/computer/status", response_model=CRUDResponse[dict[str, Any]])
async def get_computer_status(request: Request) -> CRUDResponse[dict[str, Any]]:
    """Strictly read-only status of the native Local Operator Computer host."""
    root = _config_root(request)
    liv, record = state_store.liveness(root)
    staged_path = default_staged_companion_path()
    staged_exists = await asyncio.to_thread(staged_path.exists)
    probe = await asyncio.to_thread(verify_staged_companion, staged_path) if staged_exists else None
    host_dict = record.model_dump(mode="json") if record is not None else None
    if isinstance(host_dict, dict):
        # Never leak the loopback bearer secret over Desktop API status.
        host_dict.pop("session_key", None)

    live_status: dict[str, Any] | None = None
    live_error: str | None = None
    if liv is not state_store.Liveness.ABSENT:
        async with ComputerHostClient(root) as client:
            try:
                live = await client.status(session_id="desktop-api-status", timeout_s=3.0)
                live_status = live.model_dump(mode="json")
            except (ComputerHostUnreachable, ComputerHostError) as exc:
                live_error = str(exc)

    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer status retrieved",
        result={
            "liveness": liv.value,
            "host": host_dict,
            "staged": {
                "path": str(staged_path),
                "exists": staged_exists,
                "verified": probe.ok if probe is not None else False,
                "version": probe.version if probe is not None else "",
                "bundle_id": probe.bundle_id if probe is not None else "",
                "cdhash": probe.cdhash if probe is not None else None,
                "error": probe.error if (probe is not None and not probe.ok) else "",
            },
            "live_status": live_status,
            "live_error": live_error,
        },
    )


@router.get("/v1/desktop/computer/approvals", response_model=CRUDResponse[dict[str, Any]])
async def list_computer_approvals(
    request: Request,
    session_id: str | None = Query(default=None),
) -> CRUDResponse[dict[str, Any]]:
    """List verified per-app computer-use approvals."""
    store = ComputerPolicyStore(_config_root(request))
    grants = store.list_grants(session_id=session_id)
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer approvals retrieved",
        result={
            "approvals": [g.model_dump(mode="json") for g in grants],
            "count": len(grants),
        },
    )


@router.post("/v1/desktop/computer/approvals", response_model=CRUDResponse[dict[str, Any]])
async def grant_computer_approval(
    request: Request,
    body: GrantApprovalBody,
) -> CRUDResponse[dict[str, Any]]:
    """Grant a signed per-app computer-use approval via operator UI authority."""
    store = ComputerPolicyStore(_config_root(request))
    try:
        # Preserve explicit V7 403 for voice attempts; enforce operator_ui on
        # this Desktop UI route so callers cannot spoof CLI/signed authorities.
        normalized_authority = body.authority.strip().lower()
        if normalized_authority == "voice" or normalized_authority.startswith("voice"):
            raise VoiceApprovalForbiddenError()
        if body.authority != "operator_ui":
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                "desktop approvals route only accepts authority='operator_ui', "
                f"got {body.authority!r}",
            )
        grant = store.grant(
            body.app_id,
            scope=body.scope,
            session_id=body.session_id,
            authority="operator_ui",
            note=body.note,
            expires_at=body.expires_at,
        )
    except VoiceApprovalForbiddenError as exc:
        raise HTTPException(
            status_code=403,
            detail={"code": "voice_approval_forbidden", "message": str(exc)},
        ) from exc
    except PolicyError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": exc.code.value, "message": str(exc)},
        ) from exc

    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer app approval granted",
        result={"approval": grant.model_dump(mode="json")},
    )


@router.delete(
    "/v1/desktop/computer/approvals/{app_id:path}", response_model=CRUDResponse[dict[str, Any]]
)
async def revoke_computer_approval(
    request: Request,
    app_id: str,
    scope: ApprovalScope | None = Query(default=None),
    session_id: str | None = Query(default=None),
) -> CRUDResponse[dict[str, Any]]:
    """Revoke matching per-app computer-use approval grant(s)."""
    store = ComputerPolicyStore(_config_root(request))
    removed = store.revoke(app_id, scope=scope, session_id=session_id)
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer app approval revoked",
        result={"app_id": app_id, "removed": removed},
    )


@router.get("/v1/desktop/computer/workers", response_model=CRUDResponse[dict[str, Any]])
async def list_computer_workers(
    session_id: str | None = Query(default=None),
) -> CRUDResponse[dict[str, Any]]:
    """List live computer-use workers across active sessions."""
    workers: list[dict[str, Any]] = []
    for controller in list_live_controllers():
        if session_id is not None and controller.session_id != session_id:
            continue
        workers.extend(controller.list_workers())
    workers.sort(key=lambda row: float(row.get("started_at") or 0.0), reverse=True)
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer workers retrieved",
        result={"workers": workers, "count": len(workers)},
    )


@router.get("/v1/desktop/computer/workers/{worker_id}", response_model=CRUDResponse[dict[str, Any]])
async def get_computer_worker(
    worker_id: str,
    from_step: int | None = Query(default=None, ge=0),
    to_step: int | None = Query(default=None, ge=0),
    tail: int | None = Query(default=None, ge=0, le=500),
    after_seq: int | None = Query(default=None, ge=0),
) -> CRUDResponse[dict[str, Any]]:
    """Inspect a live computer-use worker and query its redacted trajectory."""
    found = find_live_worker(worker_id)
    if found is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_worker", "message": f"Unknown computer worker: {worker_id!r}"},
        )
    controller, _record = found
    snap = controller.status(
        worker_id,
        from_step=from_step,
        to_step=to_step,
        tail=tail,
        after_seq=after_seq,
    )
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer worker retrieved",
        result=snap,
    )


@router.post(
    "/v1/desktop/computer/workers/{worker_id}/steer",
    response_model=CRUDResponse[dict[str, Any]],
)
async def steer_computer_worker(
    worker_id: str,
    body: WorkerSteerBody,
) -> CRUDResponse[dict[str, Any]]:
    """Steer a running computer-use worker mid-flight."""
    found = find_live_worker(worker_id)
    if found is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_worker", "message": f"Unknown computer worker: {worker_id!r}"},
        )
    controller, _record = found
    try:
        snap = await controller.steer(
            worker_id,
            command=body.command,
            instruction=body.instruction,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "invalid_steer", "message": str(exc)},
        ) from exc
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer worker steered",
        result=snap,
    )


@router.post(
    "/v1/desktop/computer/workers/{worker_id}/stop",
    response_model=CRUDResponse[dict[str, Any]],
)
async def stop_computer_worker(worker_id: str) -> CRUDResponse[dict[str, Any]]:
    """Cancel a computer-use worker and immediately release its desktop lease."""
    found = find_live_worker(worker_id)
    if found is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_worker", "message": f"Unknown computer worker: {worker_id!r}"},
        )
    controller, _record = found
    snap = await controller.stop(worker_id)
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer worker stopped",
        result=snap,
    )


__all__ = ["router"]
