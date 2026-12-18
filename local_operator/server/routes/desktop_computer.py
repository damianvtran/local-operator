"""Authenticated Desktop API routes for Local Operator Computer (``proto: 1``).

Endpoints (all gated by ``Depends(require_desktop)``):
* ``GET  /v1/desktop/computer/status`` — strictly read-only companion liveness,
  staged bundle verification, and live ``/status`` snapshot (never launches or
  prompts).
* ``GET  /v1/desktop/computer/blocklist`` — list user-blocked app IDs alongside
  the built-in non-overridable security deny-list.
* ``POST /v1/desktop/computer/blocklist`` — add an app ID to the user block
  list (``authority="operator_ui"``; V7 voice authority refused).
* ``DELETE /v1/desktop/computer/blocklist/{app_id}`` — remove an app ID from
  the user block list (hard-denied apps refused with HTTP 403).
* ``GET  /v1/desktop/computer/apps`` — strictly read-only query of live
  companion ``/apps`` (never launches the companion).
* ``POST /v1/desktop/computer/permissions/guide`` — inspects live OS
  permissions and immediately opens the native Drag-to-Settings guide for the
  first missing permission.
* ``POST /v1/desktop/computer/permissions/approve-and-guide`` — compatibility
  alias for OS permission guidance only (never grants or stores per-app
  approvals; hard-denied ``app_id`` refused with HTTP 403).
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
    HARD_DENIED_APP_IDS,
    HARD_DENIED_APP_PREFIXES,
    ComputerPolicyStore,
    PolicyError,
    VoicePolicyForbiddenError,
    is_hard_denied_app,
    normalize_app_id,
    validate_app_id,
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


class BlockAppBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: str = Field(min_length=1, max_length=256)
    authority: str = "operator_ui"


class WorkerSteerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: SteerCommand
    instruction: str | None = Field(default=None, max_length=4096)


class PermissionGuideBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_permissions: list[PermissionName] = Field(default_factory=lambda: ["accessibility"])
    session_id: str | None = None


class ApproveAndGuideBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: str | None = Field(default=None, min_length=1, max_length=256)
    session_id: str | None = None
    # Ignored legacy field retained for wire compatibility with older clients.
    scope: str | None = None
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


@router.get("/v1/desktop/computer/blocklist", response_model=CRUDResponse[dict[str, Any]])
async def list_computer_blocklist(request: Request) -> CRUDResponse[dict[str, Any]]:
    """List user-blocked app IDs and built-in non-overridable security restrictions."""
    store = ComputerPolicyStore(_config_root(request))
    try:
        blocked = store.list_blocked_apps()
    except PolicyError as exc:
        raise HTTPException(
            status_code=500,
            detail={"code": exc.code.value, "message": str(exc)},
        ) from exc
    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Computer block list retrieved",
        result={
            "blocked_apps": blocked,
            "count": len(blocked),
            "hard_denied_apps": sorted(HARD_DENIED_APP_IDS),
            "hard_denied_prefixes": list(HARD_DENIED_APP_PREFIXES),
        },
    )


@router.post("/v1/desktop/computer/blocklist", response_model=CRUDResponse[dict[str, Any]])
async def add_computer_blocklist_app(
    request: Request,
    body: BlockAppBody,
) -> CRUDResponse[dict[str, Any]]:
    """Add an app ID to the user-configured Computer block list via operator UI."""
    store = ComputerPolicyStore(_config_root(request))
    try:
        # Preserve explicit V7 403 for voice attempts; enforce operator_ui on
        # this Desktop UI route so callers cannot spoof CLI/other authorities.
        normalized_authority = body.authority.strip().lower()
        if normalized_authority == "voice" or normalized_authority.startswith("voice"):
            raise VoicePolicyForbiddenError()
        if body.authority != "operator_ui":
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                "desktop blocklist route only accepts authority='operator_ui', "
                f"got {body.authority!r}",
            )
        blocked = store.block_app(body.app_id, authority="operator_ui")
        norm = normalize_app_id(body.app_id)
    except VoicePolicyForbiddenError as exc:
        raise HTTPException(
            status_code=403,
            detail={"code": "voice_policy_forbidden", "message": str(exc)},
        ) from exc
    except PolicyError as exc:
        status_code = 403 if exc.code == ErrorCode.HARD_DENIED_SURFACE else 400
        raise HTTPException(
            status_code=status_code,
            detail={"code": exc.code.value, "message": str(exc)},
        ) from exc

    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Application added to Computer block list",
        result={
            "app_id": norm,
            "blocked_apps": blocked,
            "count": len(blocked),
        },
    )


@router.delete(
    "/v1/desktop/computer/blocklist/{app_id:path}",
    response_model=CRUDResponse[dict[str, Any]],
)
async def remove_computer_blocklist_app(
    request: Request,
    app_id: str,
    authority: str = Query(default="operator_ui"),
) -> CRUDResponse[dict[str, Any]]:
    """Remove an app ID from the user-configured Computer block list."""
    store = ComputerPolicyStore(_config_root(request))
    try:
        # Preserve V7 403 parity with POST /v1/desktop/computer/blocklist.
        normalized_authority = authority.strip().lower()
        if normalized_authority == "voice" or normalized_authority.startswith("voice"):
            raise VoicePolicyForbiddenError()
        if authority != "operator_ui":
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                "desktop blocklist route only accepts authority='operator_ui', "
                f"got {authority!r}",
            )
        removed = store.unblock_app(app_id, authority="operator_ui")
        blocked = store.list_blocked_apps()
        norm = normalize_app_id(app_id)
    except VoicePolicyForbiddenError as exc:
        raise HTTPException(
            status_code=403,
            detail={"code": "voice_policy_forbidden", "message": str(exc)},
        ) from exc
    except PolicyError as exc:
        status_code = 403 if exc.code == ErrorCode.HARD_DENIED_SURFACE else 400
        raise HTTPException(
            status_code=status_code,
            detail={"code": exc.code.value, "message": str(exc)},
        ) from exc

    return CRUDResponse[dict[str, Any]](
        status=200,
        message="Application removed from Computer block list",
        result={
            "app_id": norm,
            "removed": removed,
            "blocked_apps": blocked,
            "count": len(blocked),
        },
    )


@router.get("/v1/desktop/computer/apps", response_model=CRUDResponse[dict[str, Any]])
async def list_computer_apps(request: Request) -> CRUDResponse[dict[str, Any]]:
    """Strictly read-only query of live companion ``/apps`` (never launches)."""
    root = _config_root(request)
    liv, _record = state_store.liveness(root)
    if liv is state_store.Liveness.ABSENT:
        return CRUDResponse[dict[str, Any]](
            status=200,
            message="Computer companion is not running",
            result={"running": False, "apps": [], "error": None},
        )

    async with ComputerHostClient(root) as client:
        try:
            res = await client.apps(
                operation="list",
                session_id="desktop-api-apps",
                auto_start=False,
                timeout_s=3.0,
            )
            raw_apps = res.get("apps")
            apps = list(raw_apps) if isinstance(raw_apps, list) else []
            return CRUDResponse[dict[str, Any]](
                status=200,
                message="Computer apps retrieved",
                result={"running": True, "apps": apps, "error": None},
            )
        except ComputerHostUnreachable as exc:
            return CRUDResponse[dict[str, Any]](
                status=200,
                message="Computer companion unreachable",
                result={"running": False, "apps": [], "error": str(exc)},
            )
        except ComputerHostError as exc:
            return CRUDResponse[dict[str, Any]](
                status=200,
                message="Computer apps query failed",
                result={"running": True, "apps": [], "error": str(exc)},
            )


async def _run_os_permissions_guide(
    request: Request,
    root: Path,
    *,
    required_permissions: list[PermissionName] | None,
    session_id: str | None,
) -> dict[str, Any]:
    """Query live companion OS permissions and open Drag-to-Settings guide if missing."""
    requested_permissions: list[PermissionName] = list(
        dict.fromkeys(required_permissions or ["accessibility"])
    )
    permissions: dict[str, str] = {}
    liv, _record = state_store.liveness(root)
    companion_live = False
    guide_opened = False
    guide_permission: str | None = None
    call_session_id = (session_id or "").strip() or "desktop-api-permissions"

    if liv is not state_store.Liveness.ABSENT:
        async with ComputerHostClient(root) as client:
            try:
                live = await client.status(session_id=call_session_id, timeout_s=3.0)
                permissions = dict(live.permissions.model_dump(mode="json"))
                companion_live = True
            except (ComputerHostUnreachable, ComputerHostError) as exc:
                logger.warning("permissions/guide: companion /status failed: %s", exc)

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
                        "permissions/guide: companion /permissions/guide(%s) failed: %s",
                        first_missing,
                        exc,
                    )
    else:
        missing_permissions = list(requested_permissions)

    ready = companion_live and len(missing_permissions) == 0
    return {
        "missing_permissions": missing_permissions,
        "permissions": permissions,
        "guide_opened": guide_opened,
        "guide_permission": guide_permission,
        "ready": ready,
    }


@router.post(
    "/v1/desktop/computer/permissions/guide",
    response_model=CRUDResponse[dict[str, Any]],
)
async def guide_computer_permissions(
    request: Request,
    body: PermissionGuideBody,
) -> CRUDResponse[dict[str, Any]]:
    """Inspect live OS permissions and open the native Drag-to-Settings guide if missing."""
    root = _config_root(request)
    guide_result = await _run_os_permissions_guide(
        request,
        root,
        required_permissions=body.required_permissions,
        session_id=body.session_id,
    )
    ready = bool(guide_result["ready"])
    return CRUDResponse[dict[str, Any]](
        status=200,
        message=("Computer permissions ready" if ready else "OS permission onboarding required"),
        result=guide_result,
    )


@router.post(
    "/v1/desktop/computer/permissions/approve-and-guide",
    response_model=CRUDResponse[dict[str, Any]],
)
async def approve_and_guide_computer_permissions(
    request: Request,
    body: ApproveAndGuideBody,
) -> CRUDResponse[dict[str, Any]]:
    """Compatibility alias for OS permissions guidance only (no per-app approvals).

    Never stores or grants per-app approvals. If an optional ``app_id`` is
    supplied and is on the built-in hard security deny-list, refuses with HTTP
    403 ``hard_denied_surface``. Otherwise checks live OS permissions and opens
    the native Drag-to-Settings guide for the first missing permission.
    """
    root = _config_root(request)
    resolved_app_id: str | None = None
    if body.app_id is not None:
        try:
            norm_app = validate_app_id(body.app_id)
        except PolicyError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": exc.code.value, "message": str(exc)},
            ) from exc
        if is_hard_denied_app(norm_app):
            raise HTTPException(
                status_code=403,
                detail={
                    "code": ErrorCode.HARD_DENIED_SURFACE.value,
                    "message": (
                        f"application {body.app_id!r} is on the hard non-overridable "
                        "security deny-list"
                    ),
                },
            )
        resolved_app_id = norm_app

    guide_result = await _run_os_permissions_guide(
        request,
        root,
        required_permissions=body.required_permissions,
        session_id=body.session_id,
    )
    ready = bool(guide_result["ready"])
    return CRUDResponse[dict[str, Any]](
        status=200,
        message=("Computer permissions ready" if ready else "OS permission onboarding required"),
        result={
            "approved": True,
            "app_id": resolved_app_id,
            **guide_result,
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
