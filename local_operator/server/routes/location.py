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

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from starlette.responses import JSONResponse, Response

from local_operator.places.consent import local_host_device_id
from local_operator.places.http_api import (
    fix_result_response,
    full_redacted_summary,
    proxy_maps_details,
    proxy_maps_staticmap,
    serve_post_consent,
    serve_post_revoke,
    validate_cancel_body,
    validate_fix_submission_body,
)
from local_operator.server.desktop import require_desktop
from local_operator.server.utils.lazy_import import import_off_loop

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


async def _find_live_session(session_id: str, target: Any = None) -> Any | None:
    """The live in-process session for ``session_id``, engine imported off-loop.

    ``session.session`` is the heaviest module the server can pull (the whole
    engine, 64 first-party modules; 22 s cold under fleet load) and a serve
    process that has only served cold views has not imported it yet. Resolving
    it on a worker thread keeps one location request from importing it on the
    event loop.
    """
    session_session = await import_off_loop("local_operator.session.session", target)
    return session_session.find_live_session(session_id)


async def _live_inprocess_prompt(
    session_id: str | None, target: Any = None
) -> dict[str, Any] | None:
    if not session_id:
        return None
    try:
        sess = await _find_live_session(session_id, target)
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
            active_prompt=await _live_inprocess_prompt(session_id, request),
        )
    )


@router.post("/v1/desktop/location-consent")
async def post_location_consent(request: Request, body: Any = Body(default=None)) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    cd = _cfg_dir(request)
    return serve_post_consent(cd, body, this_device_id=local_host_device_id(cd), active_prompt=None)


@router.post("/v1/desktop/location-consent/revoke")
async def post_location_consent_revoke(
    request: Request, body: Any = Body(default=None)
) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    cd = _cfg_dir(request)
    return serve_post_revoke(cd, body, this_device_id=local_host_device_id(cd), active_prompt=None)


@router.post("/v1/desktop/maps/details")
async def post_maps_details(request: Request, body: Any = Body(default=None)) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    return await proxy_maps_details(
        _cfg_dir(request), body, maps_client_factory=_maps_client_factory
    )


@router.post("/v1/desktop/maps/staticmap")
async def post_maps_staticmap(request: Request, body: Any = Body(default=None)) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    return await proxy_maps_staticmap(
        _cfg_dir(request), body, maps_client_factory=_maps_client_factory
    )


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


async def _deliver_local_fix(request: Request, session_id: str, clean: dict[str, Any]) -> Response:
    """Deliver a browser/web fix to an in-process session bound to X-Lop-Browser-Id.

    Web prompts carry ``target_device_id = browserId``; the caller proves that
    browser identity via ``X-Lop-Browser-Id`` (``^[A-Za-z0-9_-]{8,64}$``), which
    becomes ``auth_device_id`` for broker target matching. Missing/invalid
    headers pass ``auth_device_id=None`` so ``submit_fix`` refuses 403
    ``target_mismatch`` without consuming the prompt; mobile prompts therefore
    also fail closed here. Device ids in JSON bodies are never read. Non-local
    sessions refuse ``409 session_not_local`` (never ``local_authority``).
    """
    sess = await _find_live_session(session_id, request)
    if sess is None:
        return JSONResponse(
            {"error": "session_not_local", "code": "session_not_local"}, status_code=409
        )
    raw_bid = request.headers.get("x-lop-browser-id")
    browser_id: str | None = None
    if isinstance(raw_bid, str):
        cand = raw_bid.strip()
        if re.fullmatch(r"[A-Za-z0-9_-]{8,64}", cand):
            browser_id = cand
    out = await sess.submit_location_fix(
        dict(clean), auth_device_id=browser_id, transport_verified=browser_id is not None
    )
    return fix_result_response(out)


@router.post("/v1/desktop/sessions/{session_id}/location")
async def post_session_location(
    session_id: str, request: Request, body: Any = Body(default=None)
) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    clean, err = validate_fix_submission_body(
        body, path_session_id=session_id, default_source="browser_geolocation"
    )
    if err is not None:
        return err
    assert clean is not None
    return await _deliver_local_fix(request, session_id, clean)


@router.post("/v1/desktop/location-provide")
async def post_location_provide(request: Request, body: Any = Body(default=None)) -> Response:
    """P6 §15.6 alias delegating to the exact same session fix handler."""
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    clean, err = validate_fix_submission_body(
        body, path_session_id=None, default_source="browser_geolocation"
    )
    if err is not None:
        return err
    assert clean is not None
    return await _deliver_local_fix(request, clean["session_id"], clean)


async def _run_cancel(
    session_id: str, request_id: str, reason: str, target: Any = None
) -> Response:
    sess = await _find_live_session(session_id, target)
    if sess is not None:
        try:
            await sess.cancel_location_request(request_id, reason=reason, by_local_operator=True)
        except Exception:  # noqa: BLE001 — cancel is idempotent and never fails caller
            pass
    return JSONResponse({"ok": True, "status": "cancelled"})


@router.post("/v1/desktop/location-cancel")
async def post_location_cancel(request: Request, body: Any = Body(default=None)) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    clean, err = validate_cancel_body(body)
    if err is not None:
        return err
    assert clean is not None
    return await _run_cancel(clean["session_id"], clean["request_id"], clean["reason"], request)


@router.post("/v1/desktop/sessions/{session_id}/location-cancel")
async def post_session_location_cancel(
    session_id: str, request: Request, body: Any = Body(default=None)
) -> Response:
    if _oversized(request):
        return JSONResponse({"error": "body_too_large"}, status_code=413)
    clean, err = validate_cancel_body(body, path_session_id=session_id)
    if err is not None:
        return err
    assert clean is not None
    return await _run_cancel(clean["session_id"], clean["request_id"], clean["reason"], request)
