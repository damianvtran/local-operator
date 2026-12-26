"""Desktop ``serve`` routes for location consent, fix submission and Maps proxy.

Every route carries ``Depends(require_desktop)`` (Bearer token + exact Origin
allowlist + Sec-Fetch-Site checks in ``server/desktop.py``). Radient bearer tokens
stay server-side; no route returns coordinates in consent summaries or logs bodies.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Body, Depends, Request
from fastapi import HTTPException
from starlette.responses import JSONResponse, Response

from local_operator.places.consent import local_host_device_id
from local_operator.places.http_api import (
    fix_result_response,
    full_redacted_summary,
    proxy_maps_details,
    proxy_maps_staticmap,
    serve_post_consent,
    serve_post_revoke,
    validate_fix_submission_body,
)
from local_operator.server.desktop import require_desktop

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Location"], dependencies=[Depends(require_desktop)])

# Test seam for injecting an httpx.MockTransport-backed MapsClient factory.
_maps_client_factory: Callable[..., Any] | None = None

_DIGEST_RE = re.compile(r"^[0-9a-f]{32}$")
_MAX_BODY_BYTES = 32 * 1024


def _cfg_dir(request: Request) -> Path:
    cm = getattr(request.app.state, "config_manager", None)
    cfg = getattr(cm, "config_dir", None)
    if cfg is not None:
        return Path(cfg)
    from local_operator.paths import config_dir

    return Path(config_dir())


def _oversized(request: Request) -> bool:
    raw = request.headers.get("content-length")
    if raw is None:
        return False
    try:
        return int(raw) > _MAX_BODY_BYTES
    except ValueError:
        return False


def _live_inprocess_prompt(session_id: str | None) -> dict[str, Any] | None:
    if not session_id:
        return None
    try:
        from local_operator.session.session import find_live_session

        sess = find_live_session(session_id)
        broker = getattr(sess, "_places_broker", None) if sess is not None else None
        if broker is not None:
            return broker.current_prompt
    except Exception:  # noqa: BLE001 — summary still returns with active_prompt null
        pass
    return None


@router.get("/v1/desktop/location-consent")
async def get_location_consent(request: Request, session_id: str | None = None) -> Response:
    cd = _cfg_dir(request)
    return JSONResponse(
        full_redacted_summary(
            cd,
            this_device_id=local_host_device_id(cd),
            active_prompt=_live_inprocess_prompt(session_id),
        )
    )


@router.post("/v1/desktop/location-consent")
async def post_location_consent(request: Request, body: Any = Body(default=None)) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    cd = _cfg_dir(request)
    return serve_post_consent(
        cd, body, this_device_id=local_host_device_id(cd), active_prompt=None
    )


@router.post("/v1/desktop/location-consent/revoke")
async def post_location_consent_revoke(request: Request, body: Any = Body(default=None)) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    cd = _cfg_dir(request)
    return serve_post_revoke(
        cd, body, this_device_id=local_host_device_id(cd), active_prompt=None
    )


@router.post("/v1/desktop/maps/details")
async def post_maps_details(request: Request, body: Any = Body(default=None)) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    return await proxy_maps_details(_cfg_dir(request), body, maps_client_factory=_maps_client_factory)


@router.post("/v1/desktop/maps/staticmap")
async def post_maps_staticmap(request: Request, body: Any = Body(default=None)) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    return await proxy_maps_staticmap(_cfg_dir(request), body, maps_client_factory=_maps_client_factory)


@router.get("/v1/desktop/maps/attachments/{attachment_id}")
async def get_maps_attachment(attachment_id: str) -> Response:
    """Serve stored map PNG bytes by 32-hex content digest only (no path join).

    Session-scoped attachment URLs from ``desktop_sessions.py`` also work when a
    session id is known; this digest-scoped route is for cards holding only
    ``details.map_image.digest``/``attachment_id``.
    """
    if not _DIGEST_RE.fullmatch(str(attachment_id or "")):
        raise HTTPException(status_code=422, detail="invalid attachment id")
    from local_operator.session.attachments import AttachmentStore

    found = await asyncio.to_thread(AttachmentStore().get_bytes, attachment_id)
    if not found:
        return JSONResponse({"error": "attachment_not_found"}, status_code=404)
    data, mime = found
    return Response(
        content=data,
        media_type="image/png" if str(mime).startswith("image/png") else mime,
        headers={"Cache-Control": "private, no-store"},
    )


async def _submit_via_remote(rem: Any, frame: dict[str, Any]) -> dict[str, Any]:
    for meth_name in ("submit_location_fix_local", "submit_location_fix"):
        meth = getattr(rem, meth_name, None)
        if callable(meth):
            out = await meth(dict(frame))
            return out if isinstance(out, dict) else {"ok": True, "detail": out}
    client = getattr(rem, "_client", None)
    if client is not None and hasattr(client, "location_provide_local"):
        return await client.location_provide_local(frame)
    raw = getattr(client or rem, "_request_frame", None)
    if callable(raw):
        reply = await raw("location_provide_local", **dict(frame))
        if isinstance(reply, dict) and reply.get("op") == "error":
            return {
                "ok": False,
                "http_status": 422,
                "error": str(reply.get("code") or reply.get("error_code") or "location_error"),
            }
        return reply if isinstance(reply, dict) else {"ok": False, "http_status": 503}
    return {"ok": False, "http_status": 503, "error": "location_unavailable"}


async def _cancel_via_remote(rem: Any, request_id: str, reason: str) -> dict[str, Any]:
    for meth_name in ("cancel_location_request_local", "cancel_location_request"):
        meth = getattr(rem, meth_name, None)
        if callable(meth):
            try:
                out = await meth(request_id, reason)
            except TypeError:
                out = await meth(request_id)
            return out if isinstance(out, dict) else {"ok": True}
    client = getattr(rem, "_client", None)
    if client is not None and hasattr(client, "location_cancel_local"):
        return await client.location_cancel_local(request_id, reason)
    raw = getattr(client or rem, "_request_frame", None)
    if callable(raw):
        reply = await raw("location_cancel_local", request_id=request_id, reason=reason)
        if isinstance(reply, dict) and reply.get("op") == "error":
            return {"ok": True, "status": "cancelled"}
        return reply if isinstance(reply, dict) else {"ok": True}
    return {"ok": True, "status": "cancelled"}


async def _deliver_local_fix(
    request: Request, session_id: str, clean: dict[str, Any]
) -> Response:
    from local_operator.session.session import find_live_session

    sess = find_live_session(session_id)
    if sess is not None:
        out = await sess.submit_location_fix(dict(clean), local_authority=True)
        return fix_result_response(out)

    from local_operator.server.routes.desktop_sessions import host

    try:
        async with host(request).session(session_id, control_only=True) as bridge:
            out = await _submit_via_remote(bridge.remote, dict(clean))
    except HTTPException as exc:
        status = exc.status_code if 400 <= int(exc.status_code) < 600 else 503
        return JSONResponse({"error": "session_not_connected"}, status_code=status)
    except KeyError:
        return JSONResponse({"error": "unknown_or_closed_request"}, status_code=404)
    except (ConnectionError, OSError, TimeoutError):
        return JSONResponse({"error": "session_not_connected"}, status_code=503)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)[:120] or "location_unavailable"}, status_code=503)
    except ValueError:
        return JSONResponse({"error": "invalid_fix"}, status_code=422)
    return fix_result_response(out)


@router.post("/v1/desktop/sessions/{session_id}/location")
async def post_session_location(
    session_id: str, request: Request, body: Any = Body(default=None)
) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    clean, err = validate_fix_submission_body(body, path_session_id=session_id)
    if err is not None:
        return err
    assert clean is not None
    return await _deliver_local_fix(request, session_id, clean)


@router.post("/v1/desktop/location-provide")
async def post_location_provide(request: Request, body: Any = Body(default=None)) -> Response:
    """P6 §15.6 alias delegating to the exact same session fix handler."""
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    if not isinstance(body, dict) or not isinstance(body.get("session_id"), str) or not body["session_id"].strip():
        return JSONResponse({"error": "invalid_session_id"}, status_code=422)
    sid = body["session_id"]
    clean, err = validate_fix_submission_body(body, path_session_id=sid)
    if err is not None:
        return err
    assert clean is not None
    return await _deliver_local_fix(request, sid, clean)


@router.post("/v1/desktop/location-cancel")
async def post_location_cancel(request: Request, body: Any = Body(default=None)) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    if not isinstance(body, dict) or not set(body) <= {"session_id", "request_id", "reason"}:
        return JSONResponse({"error": "invalid_fields"}, status_code=422)
    sid = body.get("session_id")
    rid = body.get("request_id")
    reason = body.get("reason", "cancelled")
    if not isinstance(sid, str) or not sid or not isinstance(rid, str) or not rid:
        return JSONResponse({"error": "invalid_input"}, status_code=422)
    if not isinstance(reason, str) or not reason:
        return JSONResponse({"error": "invalid_input"}, status_code=422)

    from local_operator.session.session import find_live_session

    sess = find_live_session(sid)
    if sess is not None:
        out = await sess.cancel_location_request(rid, reason=reason)
        return JSONResponse(out if isinstance(out, dict) else {"ok": True, "status": "cancelled"})

    from local_operator.server.routes.desktop_sessions import host

    try:
        async with host(request).session(sid, control_only=True) as bridge:
            out = await _cancel_via_remote(bridge.remote, rid, reason)
    except Exception:  # noqa: BLE001 — cancel is idempotent even if session already closed
        return JSONResponse({"ok": True, "status": "cancelled"})
    return JSONResponse(out if isinstance(out, dict) else {"ok": True, "status": "cancelled"})

