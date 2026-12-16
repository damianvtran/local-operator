"""Authenticated Desktop API routes for Local Operator Computer (``proto: 1``).

Endpoints (all gated by ``Depends(require_desktop)``):
* ``GET  /v1/desktop/computer/status`` — strictly read-only companion liveness,
  staged bundle verification, and live ``/status`` snapshot (never launches or
  prompts).
* ``GET  /v1/desktop/computer/approvals`` — list verified signed per-app grants.
* ``POST /v1/desktop/computer/approvals`` — record an operator-authorized
  per-app grant (``authority="operator_ui"``; V7 voice authority refused).
* ``DELETE /v1/desktop/computer/approvals/{app_id}`` — revoke per-app grant(s).
* ``POST /v1/desktop/computer/permissions/approve-and-guide`` — atomic
  Approval Card follow-through: approves an app (enforcing the hard deny-list),
  inspects live OS permissions, and immediately opens the native Drag-to-Settings
  guide when any required OS permission is missing.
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
import os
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
from local_operator.computer_use.protocol import ErrorCode, PermissionName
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


class ApproveAndGuideBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: str | None = Field(default=None, min_length=1, max_length=256)
    session_id: str | None = None
    scope: ApprovalScope = "persistent"
    required_permissions: list[PermissionName] = Field(default_factory=lambda: ["accessibility"])


def _resolve_companion_control_key(request: Request, root: Path) -> str | None:
    """Resolve the private companion direct-UI control key without logging it.

    Checks app state (injected by Desktop UI launcher/tests), the ``0600``
    ``run/computer-use/control.key`` file under ``config_dir``, and finally
    ``LOCAL_OPERATOR_COMPUTER_CONTROL_KEY``. Never exposed to ``agent_tool``.
    """
    state_key = getattr(request.app.state, "computer_control_key", None)
    if isinstance(state_key, str) and state_key.strip():
        return state_key.strip()
    key_path = root / "run" / "computer-use" / "control.key"
    if key_path.exists() and not key_path.is_symlink() and key_path.is_file():
        try:
            raw = key_path.read_text(encoding="utf-8").strip()
            if raw:
                return raw
        except OSError:
            pass
    env_key = os.environ.get("LOCAL_OPERATOR_COMPUTER_CONTROL_KEY", "").strip()
    return env_key or None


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


@router.post(
    "/v1/desktop/computer/permissions/approve-and-guide",
    response_model=CRUDResponse[dict[str, Any]],
)
async def approve_and_guide_computer_permissions(
    request: Request,
    body: ApproveAndGuideBody,
) -> CRUDResponse[dict[str, Any]]:
    """Approval Card follow-through: grant per-app approval + open Drag-to-Settings guide.

    1. If ``app_id`` is provided, records an ``operator_ui`` grant while strictly
       enforcing the non-overridable hard deny-list (credential managers,
       System Settings, Keychain, SecurityAgent stay refused with HTTP 403).
    2. Queries companion ``/status`` for live OS permissions.
    3. Computes ``missing_permissions`` against ``required_permissions`` and,
       when non-empty and the companion is running, immediately calls
       ``POST /permissions/guide`` for the first missing permission to open
       System Settings + the docked Drag-to-Settings accessory panel.
    """
    root = _config_root(request)
    store = ComputerPolicyStore(root)

    approved = False
    resolved_app_id: str | None = None
    if body.app_id is not None:
        try:
            grant = store.grant_app(
                app_id=body.app_id,
                authority="operator_ui",
                scope=body.scope,
                session_id=body.session_id,
            )
        except VoiceApprovalForbiddenError as exc:
            raise HTTPException(
                status_code=403,
                detail={"code": "voice_approval_forbidden", "message": str(exc)},
            ) from exc
        except PolicyError as exc:
            status_code = (
                403
                if exc.code
                in (
                    ErrorCode.HARD_DENIED_SURFACE,
                    ErrorCode.POLICY_DENIED,
                    ErrorCode.UNAUTHORIZED,
                )
                else 400
            )
            raise HTTPException(
                status_code=status_code,
                detail={"code": exc.code.value, "message": str(exc)},
            ) from exc
        approved = True
        resolved_app_id = grant.app_id

    requested_permissions: list[PermissionName] = list(
        dict.fromkeys(body.required_permissions or ["accessibility"])
    )
    permissions: dict[str, str] = {}
    liv, _record = state_store.liveness(root)
    companion_live = False
    guide_opened = False
    guide_permission: str | None = None
    call_session_id = (body.session_id or "").strip() or "desktop-api-permissions"

    if liv is not state_store.Liveness.ABSENT:
        async with ComputerHostClient(root) as client:
            try:
                live = await client.status(session_id=call_session_id, timeout_s=3.0)
                permissions = dict(live.permissions.model_dump(mode="json"))
                companion_live = True
            except (ComputerHostUnreachable, ComputerHostError) as exc:
                logger.warning("approve-and-guide: companion /status failed: %s", exc)

            missing_permissions: list[PermissionName] = [
                perm for perm in requested_permissions if permissions.get(perm) != "granted"
            ]

            if companion_live and missing_permissions:
                first_missing = missing_permissions[0]
                control_key = _resolve_companion_control_key(request, root)
                try:
                    guide_res = await client.open_permissions_guide_direct(
                        permission=first_missing,
                        session_id=call_session_id,
                        control_key=control_key,
                        timeout_s=5.0,
                    )
                    guide_opened = bool(guide_res.get("opened", True))
                    guide_permission = first_missing if guide_opened else None
                except (ComputerHostUnreachable, ComputerHostError) as exc:
                    logger.warning(
                        "approve-and-guide: companion /permissions/guide(%s) failed: %s",
                        first_missing,
                        exc,
                    )
    else:
        missing_permissions = list(requested_permissions)

    ready = companion_live and len(missing_permissions) == 0
    return CRUDResponse[dict[str, Any]](
        status=200,
        message=(
            "Computer permissions ready"
            if ready
            else "Computer approval processed; OS permission onboarding required"
        ),
        result={
            "approved": approved,
            "app_id": resolved_app_id,
            "missing_permissions": missing_permissions,
            "permissions": permissions,
            "guide_opened": guide_opened,
            "guide_permission": guide_permission,
            "ready": ready,
        },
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
