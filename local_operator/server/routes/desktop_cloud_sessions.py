"""Desktop BFF routes for Radient Cloud sessions (`/v1/desktop/cloud-sessions*`).

WHY ITS OWN MODULE. Added beside `desktop_remote_compute.py` (legacy one-shot
`Run once…` surface) rather than inside it so `desktop_remote_compute.py` stays
byte-identical where legacy keys/semantics are audited.

AUTH & SECRETS. Mounted with the desktop plane's `Depends(require_desktop)`
gate. The daemon holds the Radient OAuth token and mints `aud=lop` access tokens
inside `CloudComputeClient`; no bearer, cookie or run token ever reaches a
response body. Responses set `Cache-Control: no-store` (and `Retry-After` where
the server sent one).

NO `remote_compute.enabled` FLAG GATE (RFC §7.1 binding). Cloud availability is
decided by Radient sign-in plus server `GET /cloud/capacity` (`enabled`,
`eligible`, `reason_code`), never by the legacy one-shot preview config flag.

REFUSALS. Shaped `{"error": {"code", "message", "refusal_key", "remedy_key",
"retry_after"?}}` mirroring `desktop_remote_compute.py`'s refusal contract, with
`refusal_key`/`remedy_key` giving the locked `ui.chat.cloud_session.*` i18n keys
and `message` carrying only locked safe copy — never raw server error prose.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from local_operator.remote_compute.cloud_client import (
    CloudComputeClient,
    CloudSessionSummary,
)
from local_operator.remote_compute.cloud_tiers import (
    CLOUD_COPY_EN,
    cloud_refusal_mapping,
)
from local_operator.remote_compute.errors import RemoteComputeError
from local_operator.server.desktop import require_desktop
from local_operator.server.utils.cloud_facade import (
    bare_cloud_session_id,
    cloud_summary_to_desktop_row,
)
from local_operator.tunnels.errors import LoginRequired

logger = logging.getLogger("local_operator.server.routes.desktop_cloud_sessions")

#: `require_desktop` on every route; literal prefixes `/cloud-sessions` and
#: `/cloud-capacity` never collide with `/sessions/{session_id}`.
router = APIRouter(tags=["Desktop cloud sessions"], dependencies=[Depends(require_desktop)])

_NO_STORE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
}


def _client_factory() -> CloudComputeClient:
    """Overridable per-test factory hook (default constructs `CloudComputeClient`)."""
    return CloudComputeClient()


def _ok(payload: Any, *, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=payload,
        headers=dict(_NO_STORE_HEADERS),
    )


def _refusal(
    exc: BaseException, *, operation: str | None = None, limit: Any = None
) -> JSONResponse:
    if isinstance(exc, LoginRequired):
        return _ok(
            {"error": {"code": "login_required", "message": "Sign in with Radient"}},
            status_code=401,
        )
    status = int(getattr(exc, "status", None) or 502)
    if status < 400 or status > 599:
        status = 502
    code = getattr(exc, "code", None) or None
    if code is None:
        if status == 401:
            return _refusal(LoginRequired("Radient login required"), operation=operation)
        if status == 404:
            code = "not_found"
        elif status == 402:
            code = "insufficient_credits"
        elif status == 409:
            code = "conflict"
        elif status == 503:
            code = "capacity_unavailable"
        else:
            code = "cloud_request_failed"
    mapping = cloud_refusal_mapping(code, status=status, operation=operation)
    if mapping.silent:
        return _ok({"ok": True, "silent": True, "code": str(code)})
    refusal_key = f"ui.chat.cloud_session.{mapping.refusal_key}"
    copy_key = mapping.refusal_key
    message = CLOUD_COPY_EN.get(copy_key, CLOUD_COPY_EN["refusal.generic"])
    if "{limit}" in message:
        if isinstance(limit, int) and limit > 0:
            message = message.replace("{limit}", str(limit))
        else:
            refusal_key = "ui.chat.cloud_session.refusal.generic"
            message = CLOUD_COPY_EN["refusal.generic"]
    err: dict[str, Any] = {
        "code": str(code),
        "message": message,
        "refusal_key": refusal_key,
    }
    if mapping.remedy_key:
        err["remedy_key"] = f"ui.chat.cloud_session.{mapping.remedy_key}"
    retry_after = getattr(exc, "retry_after", None)
    headers = dict(_NO_STORE_HEADERS)
    if isinstance(retry_after, (int, float)) and retry_after >= 0:
        err["retry_after"] = retry_after
        headers["Retry-After"] = str(int(retry_after))
    return JSONResponse(status_code=status, content={"error": err}, headers=headers)


async def _with_client(fn):
    client = _client_factory()
    try:
        return await fn(client)
    finally:
        try:
            await client.aclose()
        except Exception:  # noqa: BLE001 — best-effort close
            pass


class CreateCloudSessionBody(BaseModel):
    model: str = Field(default="default")
    compute_mode: str = Field(default="cheap")
    prompt: str | None = None
    images: list[Any] | None = None
    repo_url: str | None = None
    repo_sha: str | None = None
    budget_usd: float | None = None
    client_request_id: str | None = None
    idempotency_key: str | None = None


class SteerCloudSessionBody(BaseModel):
    text: str
    request_id: str | None = None
    images: list[Any] | None = None


class StopCloudSessionBody(BaseModel):
    mode: str = Field(default="interrupt")


class PatchCloudSessionBody(BaseModel):
    pinned: bool | None = None
    title: str | None = None
    compute_mode: str | None = None
    idle_timeout_seconds: int | None = None


class DownloadUrlBody(BaseModel):
    path: str


class PrepareCloudSessionBody(BaseModel):
    compute_mode: str = "fast"
    client_request_id: str | None = None


def _row_dict(summary: CloudSessionSummary | dict[str, Any]) -> dict[str, Any]:
    raw = summary.to_dict() if isinstance(summary, CloudSessionSummary) else dict(summary)
    row = cloud_summary_to_desktop_row(raw)
    # Carry the untouched summary fields alongside canonical row fields so both
    # cloud-aware clients and generic sidebar consumers read what they expect.
    row.setdefault("cloud", raw)
    return row


@router.get("/v1/desktop/cloud-capacity")
async def cloud_capacity() -> JSONResponse:
    async def _do(client: CloudComputeClient) -> JSONResponse:
        cap = await client.capacity()
        import dataclasses

        data: dict[str, Any] = dict(cap.raw) if cap.raw else dataclasses.asdict(cap)
        return _ok(data)

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="capacity")


@router.get("/v1/desktop/cloud-sessions")
async def list_cloud_sessions(
    cursor: str | None = Query(default=None, max_length=512),
    limit: int = Query(default=100, ge=1, le=100),
    include_archived: bool = Query(default=False),
    q: str | None = Query(default=None, max_length=200),
) -> JSONResponse:
    async def _do(client: CloudComputeClient) -> JSONResponse:
        page = await client.list_sessions(
            cursor=cursor, limit=limit, include_archived=include_archived
        )
        summaries = list(page.sessions)
        next_cursor = page.next_cursor
        if q and q.strip():
            needle = q.strip().casefold()
            summaries = [
                s
                for s in summaries
                if needle in str(s.title or "").casefold()
                or needle in str(s.repo_label or "").casefold()
                or needle in str(s.session_id).casefold()
            ]
        return _ok(
            {
                "sessions": [_row_dict(s) for s in summaries],
                "summaries": [
                    s.to_dict() if isinstance(s, CloudSessionSummary) else dict(s)
                    for s in summaries
                ],
                "next_cursor": next_cursor,
            }
        )

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="list")


@router.post("/v1/desktop/cloud-sessions")
async def create_cloud_session(body: CreateCloudSessionBody) -> JSONResponse:
    if body.images:
        return _refusal(
            RemoteComputeError(
                "cloud_images_unsupported", code="cloud_images_unsupported", status=400
            ),
            operation="create",
        )

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.create_session(
            model=body.model,
            compute_mode=body.compute_mode,
            prompt=body.prompt,
            client_request_id=body.client_request_id,
            idempotency_key=body.idempotency_key or body.client_request_id,
            images=None,
            repo_url=body.repo_url,
            repo_sha=body.repo_sha,
            budget_usd=body.budget_usd,
        )
        out: dict[str, Any] = dict(res) if isinstance(res, dict) else {"result": res}
        if isinstance(out.get("session_id"), str):
            out["id"] = f"cloud:{out['session_id']}"
            out["locality"] = "cloud"
            out["host_kind"] = "radient_cloud"
            out["owner_device_name"] = "Radient Cloud"
        return _ok(out, status_code=202)

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="create")


@router.post("/v1/desktop/cloud-prepare")
async def prepare_cloud_session(body: PrepareCloudSessionBody) -> JSONResponse:
    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.prepare(
            compute_mode=body.compute_mode,
            client_request_id=body.client_request_id,
        )
        out = dict(res) if isinstance(res, dict) else {}
        if isinstance(out.get("session_id"), str):
            out["id"] = f"cloud:{out['session_id']}"
        return _ok(out, status_code=202)

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="create")


@router.get("/v1/desktop/cloud-sessions/{session_id}")
async def get_cloud_session(session_id: str) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        detail = await client.get_session(bare)
        out = dict(detail) if isinstance(detail, dict) else {}
        if "session_id" in out and "title" in out:
            out["canonical_row"] = _row_dict(out)
        return _ok(out)

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="get")


@router.get("/v1/desktop/cloud-sessions/{session_id}/history")
async def cloud_session_history(
    session_id: str,
    cursor: str | None = Query(default=None, max_length=512),
    limit: int = Query(default=100, ge=1, le=500),
) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        payload = await client.history(bare, cursor=cursor, limit=limit)
        return _ok(dict(payload) if isinstance(payload, dict) else {"messages": []})

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="history")


@router.get("/v1/desktop/cloud-sessions/{session_id}/stream")
async def cloud_session_stream(session_id: str) -> Any:
    bare = bare_cloud_session_id(session_id)

    async def _gen():
        client = _client_factory()
        try:
            async for ev in client.stream(bare):
                ev_name = (
                    getattr(ev, "event", None)
                    or (ev.get("event") if isinstance(ev, dict) else None)
                    or "message"
                )
                ev_id = getattr(ev, "event_id", None) if not isinstance(ev, dict) else ev.get("id")
                ev_data = getattr(ev, "data", None) if not isinstance(ev, dict) else ev.get("data")
                lines = []
                if ev_id:
                    lines.append(f"id: {ev_id}")
                lines.append(f"event: {ev_name}")
                data_s = json.dumps(ev_data if ev_data is not None else {}, ensure_ascii=False)
                lines.append(f"data: {data_s}")
                lines.append("\n")
                yield "\n".join(lines)
        except Exception:  # noqa: BLE001 — never leak bearer or raw upstream error on SSE stream
            err = json.dumps({"code": "stream_interrupted"}, sort_keys=True)
            yield f"event: error\ndata: {err}\n\n"
        finally:
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001
                pass

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/v1/desktop/cloud-sessions/{session_id}/steer")
async def steer_cloud_session(session_id: str, body: SteerCloudSessionBody) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)
    if body.images:
        return _refusal(
            RemoteComputeError(
                "cloud_images_unsupported", code="cloud_images_unsupported", status=400
            ),
            operation="steer",
        )
    if not (body.text or "").strip():
        return _refusal(
            RemoteComputeError("text required", code="invalid_request", status=400),
            operation="steer",
        )

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.steer(bare, body.text, request_id=body.request_id, images=None)
        return _ok(dict(res) if isinstance(res, dict) else {}, status_code=202)

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="steer")


@router.post("/v1/desktop/cloud-sessions/{session_id}/wake")
async def wake_cloud_session(session_id: str) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.wake(bare)
        return _ok(dict(res) if isinstance(res, dict) else {}, status_code=202)

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="wake")


@router.post("/v1/desktop/cloud-sessions/{session_id}/stop")
async def stop_cloud_session(
    session_id: str, body: StopCloudSessionBody | None = None
) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)
    mode = (body.mode if body is not None else "interrupt") or "interrupt"

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.stop(bare, mode=mode)
        return _ok(dict(res) if isinstance(res, dict) else {})

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="stop")


@router.patch("/v1/desktop/cloud-sessions/{session_id}")
async def patch_cloud_session(session_id: str, body: PatchCloudSessionBody) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.patch_session(
            bare,
            pinned=body.pinned,
            title=body.title,
            compute_mode=body.compute_mode,
            idle_timeout_seconds=body.idle_timeout_seconds,
        )
        out = dict(res) if isinstance(res, dict) else {}
        if "session_id" in out and "title" in out:
            out = _row_dict(out)
        return _ok(out)

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="patch")


@router.delete("/v1/desktop/cloud-sessions/{session_id}")
async def delete_cloud_session(session_id: str) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.delete_session(bare)
        return _ok(dict(res) if isinstance(res, dict) else {"deleted": True})

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="delete")


@router.get("/v1/desktop/cloud-sessions/{session_id}/files")
async def list_cloud_session_files(session_id: str) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.list_files(bare)
        return _ok(res if isinstance(res, (dict, list)) else {"files": []})

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="files")


@router.post("/v1/desktop/cloud-sessions/{session_id}/files/download-url")
async def cloud_session_download_url(session_id: str, body: DownloadUrlBody) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.file_download_url(bare, body.path)
        return _ok(dict(res) if isinstance(res, dict) else {"url": res})

    try:
        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="files")


def _crud_json(payload: Any, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"status": status_code, "message": "ok", "result": payload},
        headers=dict(_NO_STORE_HEADERS),
    )


async def proxy_cloud_snapshot(session_id: str) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)
    try:

        async def _do(client: CloudComputeClient) -> Any:
            from local_operator.server.utils.cloud_facade import (
                cloud_history_to_messages,
                cloud_summary_to_desktop_row,
            )

            detail = await client.get_session(bare)
            row = (
                cloud_summary_to_desktop_row(detail)
                if "title" in detail or "status" in detail
                else {"id": session_id, "name": "Radient Cloud", "locality": "cloud"}
            )
            hist = await client.history(bare, limit=200)
            msgs = cloud_history_to_messages(hist)
            entries = [
                {
                    "id": f"cloud-msg-{i}",
                    "role": m.role,
                    "text": _msg_text(m),
                    "content": m.model_dump(mode="json")["content"],
                }
                for i, m in enumerate(msgs)
            ]
            return {
                "session_id": session_id,
                "cloud_session_id": bare,
                "host_kind": "radient_cloud",
                "locality": "cloud",
                "row": row,
                "entries": entries,
                "history": entries,
                "has_more": False,
                "epoch": 1,
                "seq": len(entries),
                "payload": {"entries": entries, "session": row},
            }

        return _crud_json(await _with_client(_do))
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="snapshot")


async def proxy_cloud_history(
    session_id: str, *, before_id: str | None = None, limit: int | None = None
) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)
    try:

        async def _do(client: CloudComputeClient) -> Any:
            from local_operator.server.utils.cloud_facade import (
                cloud_history_to_messages,
            )

            hist = await client.history(bare, limit=limit or 200)
            msgs = cloud_history_to_messages(hist)
            entries = [
                {
                    "id": f"cloud-msg-{i}",
                    "role": m.role,
                    "text": _msg_text(m),
                    "content": m.model_dump(mode="json")["content"],
                }
                for i, m in enumerate(msgs)
            ]
            return {
                "entries": entries,
                "messages": entries,
                "has_more": False,
                "cursor_missing": False,
            }

        return _crud_json(await _with_client(_do))
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="history")


async def proxy_cloud_prompt(session_id: str, text: str) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)
    if not text.strip():
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "invalid_request", "message": "Message text is required"}},
            headers=dict(_NO_STORE_HEADERS),
        )
    try:

        async def _do(client: CloudComputeClient) -> JSONResponse:
            res = await client.steer(bare, text.strip(), request_id=None)
            out = dict(res) if isinstance(res, dict) else {"status": "queued"}
            return _crud_json(
                {"status": "accepted", "receipt": str(out.get("command_id") or ""), **out},
                status_code=202,
            )

        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="steer")


async def proxy_cloud_interrupt(session_id: str) -> JSONResponse:
    bare = bare_cloud_session_id(session_id)
    try:

        async def _do(client: CloudComputeClient) -> JSONResponse:
            res = await client.stop(bare, mode="interrupt")
            out = dict(res) if isinstance(res, dict) else {}
            return _crud_json({"status": "idle", "receipt": "", **out})

        return await _with_client(_do)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="interrupt")


def _msg_text(m: Any) -> str:
    if hasattr(m, "text"):
        try:
            return m.text
        except Exception:
            pass
    parts = []
    for b in getattr(m, "content", []) or []:
        t = getattr(b, "text", None)
        if isinstance(t, str):
            parts.append(t)
    return "".join(parts)
