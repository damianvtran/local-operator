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
The versioned paid draft endpoints return only a fixed error code; an ambiguous
write must not inherit the generic retry advice for an ordinary session.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Mapping
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, Literal

from anyio import CancelScope, to_thread
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from local_operator.remote_compute import cloud_request_wire as wire
from local_operator.remote_compute.cloud_tiers import (
    CLOUD_COPY_EN,
    cloud_refusal_mapping,
)
from local_operator.remote_compute.cloud_timestamps import conversation_activity
from local_operator.remote_compute.errors import InvalidRequest, RemoteComputeError
from local_operator.server.desktop import require_desktop
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.utils.cloud_facade import (
    CloudLogin,
    bare_cloud_session_id,
    cloud_listing_cache,
    cloud_login,
    cloud_summary_to_desktop_row,
)
from local_operator.server.utils.cloud_request_offers import DisplayedRequests
from local_operator.tunnels.errors import LoginRequired

if TYPE_CHECKING:
    # Type-only: keep `cloud_client` (and its top-level `httpx` import) off server boot.
    from local_operator.remote_compute.cloud_client import (
        CloudComputeClient,
        CloudSessionSummary,
    )
    from local_operator.server.shutdown import LoopSafeShutdownEvent

logger = logging.getLogger("local_operator.server.routes.desktop_cloud_sessions")

#: `require_desktop` on every route; literal prefixes `/cloud-sessions` and
#: `/cloud-capacity` never collide with `/sessions/{session_id}`.
router = APIRouter(tags=["Desktop cloud sessions"], dependencies=[Depends(require_desktop)])

_NO_STORE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
}


def _ok(payload: Any, *, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=payload,
        headers=dict(_NO_STORE_HEADERS),
    )


# Local input-validation copy: never paired with `refusal.generic` (session start)
# or `remedy.try_again` so a client localizing by `refusal_key` never shows session-
# start prose for an empty message or a rejected upload. `refusal_key`/`remedy_key`
# are omitted so desktop falls back to `code: invalid_request` + `message`.
_MESSAGE_REQUIRED_COPY = "Message text is required."
_FILE_TOO_LARGE_COPY = "File exceeds the 25\u00a0MB limit. Choose a smaller file and try again."
_UPLOAD_INVALID_COPY = (
    "We could not upload that file. Check the file path and file contents, then try again."
)


def _local_input_refusal(
    message: str, *, code: str = "invalid_request", status: int = 400
) -> JSONResponse:
    return _ok(
        {"error": {"code": code, "message": message, "silent": False}},
        status_code=status,
    )


def _refusal(
    exc: BaseException, *, operation: str | None = None, limit: Any = None
) -> JSONResponse:
    """Build safe cross-lane refusal JSON (`refusal_contract_addendum.md` §2).

    NEVER returns HTTP 200 for a refusal — silent-mapped codes (e.g. `session_running`,
    `session_deleting`) keep their non-2xx HTTP status and carry `silent: True` inside
    `error` so P7 can treat them quietly without mistaking a refusal for success.
    """
    if isinstance(exc, LoginRequired):
        return _ok(
            {
                "error": {
                    "code": "login_required",
                    "message": "Sign in with Radient",
                    "refusal_key": "ui.chat.cloud_session.row.sign_in",
                    "silent": False,
                }
            },
            status_code=401,
        )
    raw_status = getattr(exc, "status", None)
    status = (
        int(raw_status) if isinstance(raw_status, int) and not isinstance(raw_status, bool) else 502
    )
    if status < 400 or status > 599:
        status = 502
    code = getattr(exc, "code", None) or None
    if code == "cloud_images_unsupported":
        err = {
            "code": "cloud_images_unsupported",
            "message": CLOUD_COPY_EN["images.unsupported"],
            "refusal_key": "ui.chat.cloud_session.images.unsupported",
            "silent": False,
        }
        return JSONResponse(
            status_code=status if 400 <= status <= 499 else 400,
            content={"error": err},
            headers=dict(_NO_STORE_HEADERS),
        )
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
        elif status == 413:
            code = "file_too_large"
        else:
            code = "cloud_request_failed"
    if code == "file_too_large":
        return _local_input_refusal(_FILE_TOO_LARGE_COPY, code="file_too_large", status=413)
    if operation == "upload_file" and code == "invalid_request":
        return _local_input_refusal(
            _UPLOAD_INVALID_COPY,
            code="invalid_request",
            status=status if 400 <= status < 500 else 400,
        )
    mapping = cloud_refusal_mapping(code, status=status, operation=operation)
    refusal_key = f"ui.chat.cloud_session.{mapping.refusal_key}"
    copy_key = mapping.refusal_key
    message = CLOUD_COPY_EN.get(copy_key, CLOUD_COPY_EN["refusal.generic"])
    if code == "run_limit" or mapping.refusal_key == "refusal.run_limit":
        from local_operator.remote_compute.cloud_tiers import run_limit_message

        lim_val = (
            limit
            if isinstance(limit, int) and not isinstance(limit, bool)
            else getattr(exc, "limit", None)
        )
        message = run_limit_message(lim_val)
        refusal_key = "ui.chat.cloud_session.refusal.run_limit"
    elif "{limit}" in message:
        msg_limit = (
            limit
            if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0
            else getattr(exc, "limit", None)
        )
        if isinstance(msg_limit, int) and not isinstance(msg_limit, bool) and msg_limit > 0:
            message = message.replace("{limit}", str(msg_limit))
        else:
            message = message.replace("{limit}", "5")
    err: dict[str, Any] = {
        "code": str(code),
        "message": message,
        "refusal_key": refusal_key,
        "silent": bool(mapping.silent),
    }
    lim_for_out = (
        limit
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0
        else getattr(exc, "limit", None)
    )
    if isinstance(lim_for_out, int) and not isinstance(lim_for_out, bool) and lim_for_out > 0:
        err["limit"] = lim_for_out
    if mapping.remedy_key and mapping.remedy_key in CLOUD_COPY_EN:
        err["remedy_key"] = f"ui.chat.cloud_session.{mapping.remedy_key}"
    retry_after = getattr(exc, "retry_after", None)
    headers = dict(_NO_STORE_HEADERS)
    if (
        isinstance(retry_after, (int, float))
        and not isinstance(retry_after, bool)
        and retry_after >= 0
    ):
        err["retry_after"] = retry_after
        headers["Retry-After"] = str(max(0, int(retry_after)))
    # Keep real client 4xx status when server gave a sane 4xx; map 5xx/502 faithfully.
    out_status = status
    return JSONResponse(status_code=out_status, content={"error": err}, headers=headers)


def _camel_body_aliases(data: Any) -> Any:
    """Accept both snake_case and P7 camelCase wire keys on create/patch bodies."""
    if not isinstance(data, dict):
        return data
    out = dict(data)
    for camel, snake in (
        ("computeMode", "compute_mode"),
        ("clientRequestId", "client_request_id"),
        ("idempotencyKey", "idempotency_key"),
        ("repoUrl", "repo_url"),
        ("repoSha", "repo_sha"),
        ("budgetUsd", "budget_usd"),
        ("idleTimeoutSeconds", "idle_timeout_seconds"),
        ("allowOnDemandFallback", "allow_on_demand_fallback"),
        ("requestId", "request_id"),
    ):
        if snake not in out and camel in out:
            out[snake] = out[camel]
    return out


def _require_login(expected: CloudLogin | None = None) -> CloudLogin:
    login = cloud_login()
    if login is None or (expected is not None and login != expected):
        raise LoginRequired("radient_identity_changed")
    return login


async def _require_login_offloop(expected: CloudLogin | None = None) -> CloudLogin:
    """Run ``_require_login`` on QoS-promoted ``lop-io-default`` so SQLite never blocks the loop."""
    return await asyncio.to_thread(_require_login, expected)


async def _with_client(
    fn, *, sid: str = "", write: bool = False, expected: CloudLogin | None = None
):
    # Capture before any preparation. The client checks again after bearer
    # refresh; the final check also covers local work and closing the client.
    login = await _require_login_offloop(expected)
    cache = cloud_listing_cache()
    unknown = sid and cache.needs_owner_read(login, sid)
    cancelled = False
    try:
        # Construct ``CloudComputeClient`` off-loop on QoS-promoted
        # ``lop-io-default`` so cold/custom-CA TLS setup never stalls MainThread.
        client = await asyncio.to_thread(login.client)
        async with aclosing(client):
            if unknown and write:
                # After a daemon restart no renderer id is evidence of ownership.
                # Detail is an owner-authorized mirror read and never wakes a VM.
                detail = await client.get_session(sid)
                await _require_login_offloop(login)
                session = detail.get("session", detail)
                if not isinstance(session, Mapping) or session.get("session_id") != sid:
                    raise LoginRequired("radient_identity_changed")
                cache.observe(login, [sid])
            result = await fn(client)
    except asyncio.CancelledError:
        cancelled = True
        raise
    except (RemoteComputeError, LoginRequired) as exc:
        if isinstance(exc, LoginRequired) or getattr(exc, "status", None) in (401, 403):
            cache.invalidate(login)
        raise
    finally:
        if not cancelled:
            await _require_login_offloop(login)
    if sid and not write:
        cache.observe(login, [sid])
    return result


class CreateCloudSessionBody(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    model: str | None = Field(default="default")
    effort: str | None = None
    compute_mode: str = Field(default="cheap")
    prompt: str | None = None
    images: list[Any] | None = None
    repo_url: str | None = None
    repo_sha: str | None = None
    budget_usd: float | None = None
    client_request_id: str | None = None
    idempotency_key: str | None = None
    idle_timeout_seconds: int | None = None
    allow_on_demand_fallback: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def _camel_aliases(cls, v: Any) -> Any:
        return _camel_body_aliases(v)


class SteerCloudSessionBody(BaseModel):
    text: str
    request_id: str | None = None
    images: list[Any] | None = None


class StopCloudSessionBody(BaseModel):
    mode: str = Field(default="interrupt")


class CloudSettingsBody(BaseModel):
    """An explicit set of settings, never an arbitrary runner control frame."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    provider: str | None = None
    model_id: str | None = Field(default=None, alias="modelId")
    effort: str | None = None
    team: str | None = None
    team_source: Literal["local"] | None = Field(default=None, alias="teamSource")
    request_id: str | None = Field(default=None, alias="requestId")


class PatchCloudSessionBody(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    pinned: bool | None = None
    title: str | None = None
    compute_mode: str | None = None
    idle_timeout_seconds: int | None = None
    allow_on_demand_fallback: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def _camel_aliases(cls, v: Any) -> Any:
        return _camel_body_aliases(v)


class DownloadUrlBody(BaseModel):
    path: str


class PrepareCloudSessionBody(BaseModel):
    compute_mode: str = "fast"
    client_request_id: str | None = None


def _session_clocks(data: dict[str, Any]) -> dict[str, Any]:
    """Validate the raw paths that bypass CloudSessionSummary, without mutating frames."""
    value = data.get("conversation_activity_at")
    if value is None or conversation_activity(value) is not None:
        return data
    return {**data, "conversation_activity_at": None}


def _stream_clocks(data: dict[str, Any]) -> dict[str, Any]:
    # Snapshot and projection frames can carry a session, or just a sparse
    # patch. Never fabricate a clock on an unrelated delta or inspect messages.
    out = _session_clocks(data)
    session = data.get("session")
    if isinstance(session, dict) and (checked := _session_clocks(session)) is not session:
        out = {**out, "session": checked}
    return out


def _row_dict(summary: CloudSessionSummary | dict[str, Any]) -> dict[str, Any]:
    if isinstance(summary, Mapping):
        raw = _session_clocks(dict(summary))
    else:
        from local_operator.remote_compute.cloud_client import CloudSessionSummary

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
    # The renderer owns this cursor, never the shared sidebar walk. Pin the
    # request before fetching and drop a late page even on same-row re-login.
    login = await asyncio.to_thread(cloud_login)
    if login is None:
        return _refusal(LoginRequired("radient_identity_changed"), operation="list")
    try:
        from local_operator.remote_compute.cloud_client import CloudSessionSummary

        client = await asyncio.to_thread(login.client)
        async with aclosing(client):
            page = await client.list_sessions(
                cursor=cursor, limit=limit, include_archived=include_archived
            )
        if await asyncio.to_thread(cloud_login) != login:
            raise LoginRequired("radient_identity_changed")
        summaries = list(page.sessions)
        cloud_listing_cache().observe(login, [s.session_id for s in summaries])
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

    except (RemoteComputeError, LoginRequired) as exc:
        if isinstance(exc, LoginRequired) or getattr(exc, "status", None) in (401, 403):
            cloud_listing_cache().invalidate(login)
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
            model=body.model or "default",
            effort=body.effort,
            compute_mode=body.compute_mode,
            prompt=body.prompt,
            client_request_id=body.client_request_id,
            idempotency_key=body.idempotency_key or body.client_request_id,
            images=None,
            repo_url=body.repo_url,
            repo_sha=body.repo_sha,
            budget_usd=body.budget_usd,
            idle_timeout_seconds=body.idle_timeout_seconds,
            allow_on_demand_fallback=body.allow_on_demand_fallback,
        )
        out: dict[str, Any] = dict(res) if isinstance(res, dict) else {"result": res}
        if isinstance(out.get("session_id"), str):
            await _require_login_offloop(login)
            cloud_listing_cache().observe(login, [out["session_id"]])
            out["id"] = f"cloud:{out['session_id']}"
            out["locality"] = "cloud"
            out["host_kind"] = "radient_cloud"
            out["owner_device_name"] = "Radient Cloud"
        return _ok(out, status_code=202)

    try:
        login = await _require_login_offloop()
        return await _with_client(_do, expected=login)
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
            await _require_login_offloop(login)
            cloud_listing_cache().observe(login, [out["session_id"]])
            out["id"] = f"cloud:{out['session_id']}"
        return _ok(out, status_code=202)

    try:
        login = await _require_login_offloop()
        return await _with_client(_do, expected=login)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="create")


# Never extend the legacy prepare/steer bodies for a paid operation. Older cores
# silently discard extra fields, which would lose the price or allow a paid wake.
_PREPARE = "/v1/desktop/cloud-prepare/v1"


class PrepareSelection(BaseModel, strict=True, extra="forbid"):
    # The account currently displayed by the renderer, never a credential or
    # a selector: a stale account view must not quote a newly selected login.
    account_id: str = Field(min_length=1, max_length=128)
    compute_mode: Literal["fast", "cheap"]
    model: str = Field(min_length=1, max_length=200)


class PaidQuote(PrepareSelection):
    version: int = Field(ge=1, le=1)
    price_usd_per_hour: str
    idle_timeout_seconds: int
    prepare_policy: dict[str, int]
    approval: str


class ReserveDraft(BaseModel, strict=True, extra="forbid"):
    quote: PaidQuote
    confirmed: bool


class PreparedDraft(PrepareSelection):
    version: int = Field(ge=1, le=1)
    session_id: str = Field(pattern="^[0-9a-f]{32}$")
    status: Literal["provisioning", "running"]
    receipt: str


class SendPrepared(BaseModel, strict=True, extra="forbid"):
    draft: PreparedDraft
    text: str


@router.get(_PREPARE)
async def cloud_prepare_version() -> JSONResponse:
    # Pure support probe: it must work without a login or reaching the hub.
    return _ok({"version": 1})


@router.post(_PREPARE + "/quote")
async def quote_cloud_draft(request: Request) -> JSONResponse:
    return await _paid_prepare(request, PrepareSelection)


@router.post(_PREPARE + "/reserve")
async def reserve_cloud_draft(request: Request) -> JSONResponse:
    return await _paid_prepare(request, ReserveDraft)


@router.post(_PREPARE + "/send")
async def send_cloud_draft(request: Request) -> JSONResponse:
    return await _paid_prepare(request, SendPrepared)


def _prepare_error(status: int) -> JSONResponse:
    code = {
        400: "invalid_request",
        401: "login_required",
        402: "payment_required",
        403: "forbidden",
        409: "prepare_conflict",
        429: "rate_limited",
    }.get(status, "prepare_unconfirmed")
    return _ok({"error": {"code": code}}, status_code=status)


async def _paid_prepare(
    request: Request, schema: type[PrepareSelection | ReserveDraft | SendPrepared]
) -> JSONResponse:
    from local_operator.remote_compute import cloud_prepare as paid

    # Decode before Pydantic: duplicate keys (notably confirmed and price) are
    # ambiguous, and neither a rejected prompt nor a receipt belongs in a 422.
    if request.query_params or (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
        != "application/json"
    ):
        return _prepare_error(400)
    try:
        body = schema.model_validate(wire.decode(await request.body()))
    except (RemoteComputeError, ValidationError):
        return _prepare_error(400)

    def receipt(prefix: str, fields: dict[str, Any]) -> str:
        # As in the CLI, this checksum is not a bearer. Bind retries to the
        # exact login incarnation as well as account and environment, without
        # persisting drafts, prompts or a map of in-flight renderer requests.
        return paid.prepare_receipt(
            prefix,
            _PREPARE,
            login.api_url,
            login.owner,
            login.credential_id,
            login.incarnation,
            fields,
        )

    async def exchange(client: CloudComputeClient) -> JSONResponse:
        if isinstance(body, SendPrepared):
            draft = body.draft
            prefix = draft.receipt.rpartition(".")[0]
            rid, _, generation = prefix.partition(".")
            if (
                not paid.valid_prepare_id(rid)
                or not paid.valid_prepare_generation(generation)
                or draft.receipt != receipt(prefix, draft.model_dump(exclude={"receipt"}))
            ):
                return _prepare_error(409)
            # No lookup before steer: only the atomic upstream check can fence
            # expiry/adoption and still recover a lost ACK after the VM sleeps.
            ack = await paid.send_prepared(
                client,
                sid=draft.session_id,
                request=rid,
                generation=int(generation),
                mode=draft.compute_mode,
                model=draft.model,
                text=body.text,
            )
            if ack is None:
                return _prepare_error(502)
            return _ok({"version": 1, "session_id": draft.session_id, **ack})

        if isinstance(body, ReserveDraft):
            selection = body.quote
            rid = selection.approval.partition(".")[0]
            if not body.confirmed:
                return _prepare_error(400)
            if not paid.valid_prepare_id(rid) or selection.approval != receipt(
                rid, selection.model_dump(exclude={"approval"})
            ):
                return _prepare_error(409)
        else:
            selection = body
            rid = str(uuid.uuid4())
        if paid.prepare_model(selection.model) != selection.model:
            return _prepare_error(400)
        offer, offered = await paid.prepare_offer(client, selection.compute_mode, selection.model)
        if not offer or not offered:
            return _prepare_error(409)
        fields = {
            "version": 1,
            "account_id": login.owner,
            "compute_mode": offer.mode,
            "model": offer.model,
            "price_usd_per_hour": offer.rate,
            "idle_timeout_seconds": offer.idle,
            "prepare_policy": offer.policy,
        }
        if not isinstance(body, ReserveDraft):
            return _ok({**fields, "approval": receipt(rid, fields)})
        if fields != body.quote.model_dump(exclude={"approval"}):
            return _prepare_error(409)
        result = await offer.reserve(client, rid)
        if result is None:
            return _prepare_error(502)
        sid, status, generation_id = result
        await _require_login_offloop(login)
        cloud_listing_cache().observe(login, [sid])
        reserved = {
            "version": 1,
            "account_id": login.owner,
            "compute_mode": offer.mode,
            "model": offer.model,
            "session_id": sid,
            "status": status,
        }
        return _ok(
            {**reserved, "receipt": receipt(f"{rid}.{generation_id}", reserved)}, status_code=202
        )

    try:
        login = await _require_login_offloop()
        expected = (
            body.draft
            if isinstance(body, SendPrepared)
            else (body.quote if isinstance(body, ReserveDraft) else body)
        )
        if login.owner != expected.account_id:
            return _prepare_error(409)
        return await _with_client(exchange, expected=login)
    except LoginRequired:
        return _prepare_error(401)
    except RemoteComputeError as exc:
        return _prepare_error(exc.status if exc.status in (400, 401, 402, 403, 409, 429) else 502)
    except Exception:  # A malformed reply or lost ACK is never permission to try an ordinary Send.
        return _prepare_error(502)


@router.get("/v1/desktop/cloud-sessions/{session_id}")
async def get_cloud_session(session_id: str) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        detail = await client.get_session(bare)
        out = _session_clocks(dict(detail)) if isinstance(detail, dict) else {}
        if "session_id" in out and "title" in out:
            out["canonical_row"] = _row_dict(out)
        return _ok(out)

    try:
        return await _with_client(_do, sid=bare)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="get")


@router.get("/v1/desktop/cloud-sessions/{session_id}/history")
async def cloud_session_history(
    session_id: str,
    cursor: str | None = Query(default=None, max_length=512),
    limit: int = Query(default=100, ge=1, le=500),
) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        payload = await client.history(bare, cursor=cursor, limit=limit)
        from local_operator.server.utils.cloud_facade import (
            cloud_entries_to_history_entries,
            cloud_history_entries,
            cloud_history_page_meta,
        )

        raw_entries = cloud_history_entries(payload)
        next_cursor, has_more = cloud_history_page_meta(payload)
        base = dict(payload) if isinstance(payload, dict) else {}
        typed = cloud_entries_to_history_entries(raw_entries)
        return _ok(
            {
                **base,
                "messages": raw_entries,
                "entries": typed,
                "next_cursor": next_cursor,
                "has_more": has_more,
            }
        )

    try:
        return await _with_client(_do, sid=bare)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="history")


_displayed = DisplayedRequests()


def _request_refusal(exc: RemoteComputeError | LoginRequired) -> JSONResponse:
    if isinstance(exc, LoginRequired) or exc.status == 401:
        return _refusal(LoginRequired("radient_identity_changed"))
    status = exc.status if exc.status in wire.REFUSALS else 502
    safe = wire.refusal(status, exc.code)
    return _local_input_refusal(
        CLOUD_COPY_EN["refusal.generic"], code=safe.code or "cloud_request_failed", status=status
    )


def _request_path(request: Request, session_id: str, request_id: str | None = None) -> None:
    # Accept canonical plain segments only, never encoded path aliases or
    # `cloud:` viewer IDs. The daemon destination only exists on the server.
    if b"%" in request.scope.get("raw_path", b""):
        raise wire.refusal(400)
    wire.segment(session_id)
    if request_id is not None:
        wire.segment(request_id)


@router.get("/v1/desktop/cloud-sessions/{session_id}/requests")
@router.get("/v1/desktop/cloud-sessions/{session_id}/requests/{request_id}")
async def cloud_requests(
    request: Request, session_id: str, request_id: str | None = None
) -> JSONResponse:
    try:
        _request_path(request, session_id, request_id)
        param = "attempt_id" if request_id else "cursor"
        query = request.query_params.multi_items()
        value = request.query_params.get(param)
        if query and (len(query) != 1 or not value or not value.strip()):
            raise wire.refusal(400)
        login = await _require_login_offloop()
        previous = _displayed.view(login, session_id)

        async def read(client: CloudComputeClient) -> dict[str, Any]:
            if request_id:
                return await client.get_request(session_id, request_id, attempt_id=value)
            return await client.list_requests(session_id, cursor=value)

        page = await _with_client(read, sid=session_id, expected=login)
        current = _displayed.view(login, session_id)
        if previous is not current and (
            not current
            or current.revision
            != (page["generation"], page["set_revision"], page["trust_revision"])
        ):
            raise wire.refusal(409)
        return _ok(_displayed.display(login, page, continuation=bool(value and not request_id)))
    except (RemoteComputeError, LoginRequired) as exc:
        return _request_refusal(exc)


async def _request_action(request: Request, sid: str, rid: str, *, challenge: bool) -> JSONResponse:
    try:
        _request_path(request, sid, rid)
        if (
            request.query_params
            or request.headers.get("content-type", "").partition(";")[0].strip().lower()
            != "application/json"
        ):
            raise wire.refusal(400)
        login = await _require_login_offloop()
        # FastAPI's normal JSON path collapses duplicate keys before validation
        # and can include the rejected input in its 422 response.
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > wire.MAX_WRITE:
                raise wire.refusal(413)
            raw.extend(chunk)
        body = wire.decode(bytes(raw))
        wire.check_body(body, challenge=challenge)

        async def submit(client: CloudComputeClient) -> dict[str, Any]:
            offer = _displayed.lookup(login, sid, rid, body)
            if challenge:
                return await client.request_challenge(sid, rid, body, offer=offer)
            # A second click, including after a lost acknowledgement, requires
            # another owner read. Never cache or replay the attempted input.
            offer.check(body, challenge=False)
            _displayed.withdraw(login, sid, rid, body)
            return await client.answer_request(sid, rid, body, offer=offer)

        reply = await _with_client(submit, sid=sid, write=True, expected=login)
        return _ok(reply, status_code=202 if reply.get("status") == "accepted" else 200)
    except (RemoteComputeError, LoginRequired) as exc:
        return _request_refusal(exc)


@router.post("/v1/desktop/cloud-sessions/{session_id}/requests/{request_id}/challenge")
async def cloud_request_challenge(
    request: Request, session_id: str, request_id: str
) -> JSONResponse:
    return await _request_action(request, session_id, request_id, challenge=True)


@router.post("/v1/desktop/cloud-sessions/{session_id}/requests/{request_id}/answer")
async def cloud_request_answer(request: Request, session_id: str, request_id: str) -> JSONResponse:
    return await _request_action(request, session_id, request_id, challenge=False)


@router.get("/v1/desktop/cloud-sessions/{session_id}/stream")
async def cloud_session_stream(
    session_id: str,
    request: Request = None,  # type: ignore[assignment]
) -> Any:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)

    try:
        login = await _require_login_offloop()
        cloud_listing_cache().needs_owner_read(login, bare)
    except LoginRequired as exc:
        return _refusal(exc)

    shutdown_event: LoopSafeShutdownEvent | None = None
    if request is not None:
        from local_operator.server.shutdown import shutdown_event_for

        shutdown_event = shutdown_event_for(getattr(request, "app", None))

    async def _gen():
        if shutdown_event is not None and shutdown_event.is_set():
            return
        from local_operator.remote_compute.cloud_client import (
            CloudStreamEvent,
            StreamEpochTracker,
        )

        tracker = StreamEpochTracker()
        last_view = None
        client = await asyncio.to_thread(login.client)
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=2)
        _DONE = object()

        async def _produce() -> None:
            try:
                await _require_login_offloop(login)
                async for ev in client.stream(bare):
                    await _require_login_offloop(login)
                    await queue.put(ev)
            except Exception as exc:  # noqa: BLE001
                await queue.put(exc)
            # A cancelled producer has no consumer. Enqueueing the sentinel in a
            # finally block could deadlock forever on a full queue during teardown.
            await queue.put(_DONE)

        task = asyncio.create_task(_produce())
        shutdown_task: asyncio.Task[bool] | None = (
            asyncio.create_task(shutdown_event.wait()) if shutdown_event is not None else None
        )
        try:
            if shutdown_event is not None and shutdown_event.is_set():
                return
            # Flush headers immediately so SSE clients connect without waiting on first frame.
            await _require_login_offloop(login)
            yield ": connected\n\n"
            while True:
                if shutdown_event is not None and shutdown_event.is_set():
                    break
                if shutdown_task is None:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        await _require_login_offloop(login)
                        yield ": heartbeat\n\n"
                        continue
                else:
                    get_task = asyncio.create_task(queue.get())
                    try:
                        done, _ = await asyncio.wait(
                            {get_task, shutdown_task},
                            timeout=15.0,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    except BaseException:
                        if not get_task.done():
                            get_task.cancel()
                        with CancelScope(shield=True):
                            await asyncio.gather(get_task, return_exceptions=True)
                        raise
                    if shutdown_task in done:
                        if not get_task.done():
                            get_task.cancel()
                        await asyncio.gather(get_task, return_exceptions=True)
                        break
                    if get_task not in done:
                        get_task.cancel()
                        await asyncio.gather(get_task, return_exceptions=True)
                        await _require_login_offloop(login)
                        yield ": heartbeat\n\n"
                        continue
                    item = get_task.result()
                # Already queued frames can outlive their account too.
                await _require_login_offloop(login)
                if item is _DONE:
                    break
                if isinstance(item, Exception):
                    err = json.dumps({"code": "stream_interrupted"}, sort_keys=True)
                    yield f"event: error\ndata: {err}\n\n"
                    break
                ev_name = (
                    getattr(item, "event", None)
                    or (item.get("event") if isinstance(item, dict) else None)
                    or "message"
                )
                ev_id = (
                    getattr(item, "event_id", None)
                    if not isinstance(item, dict)
                    else item.get("id")
                )
                ev_data = (
                    getattr(item, "data", None) if not isinstance(item, dict) else item.get("data")
                )
                if isinstance(ev_data, dict):
                    projection = ev_data.get("projection")
                    nested = projection.get("session") if isinstance(projection, dict) else None
                    if any(
                        isinstance(part, Mapping) and part.get("session_id", bare) != bare
                        for part in (ev_data, projection, ev_data.get("session"), nested)
                    ):
                        continue
                    if tracker.accept(CloudStreamEvent(ev_name, ev_data)) == "stale":
                        continue
                    ev_data = _stream_clocks(ev_data)
                    if isinstance(projection, dict):
                        checked = _stream_clocks(projection)
                        if checked is not projection:
                            ev_data = {**ev_data, "projection": checked}
                if isinstance(ev_data, dict) and "requests_v1" in ev_data:
                    page = ev_data["requests_v1"]
                    if not isinstance(page, dict):
                        raise wire.refusal(502)
                    wire.check_page(page, bare)
                    ev_data = {**ev_data, "requests_v1": _displayed.display(login, page)}
                    last_view = _displayed.view(login, bare)
                    cloud_listing_cache().observe(login, [bare])
                lines: list[str] = []
                if ev_id:
                    lines.append(f"id: {ev_id}")
                lines.append(f"event: {ev_name}")
                data_s = json.dumps(ev_data if ev_data is not None else {}, ensure_ascii=False)
                lines.append(f"data: {data_s}")
                lines.append("\n")
                yield "\n".join(lines)
        except LoginRequired:
            _displayed.forget(login, bare)
            cloud_listing_cache().invalidate(login)
            yield 'event: error\ndata: {"code": "login_required"}\n\n'
        except Exception:  # noqa: BLE001 — never leak bearer or raw upstream error on SSE stream
            err = json.dumps({"code": "stream_interrupted"}, sort_keys=True)
            yield f"event: error\ndata: {err}\n\n"
        finally:
            # A closed stream cannot keep old actions live. A newer owner read
            # or another viewer's projection supersedes this subscription.
            if last_view is not None and _displayed.view(login, bare) is last_view:
                _displayed.forget(login, bare)
            # Starlette cancels the response's task group on disconnect. Finish
            # closing the upstream even inside that cancelled scope, so reopening
            # or reattaching cannot keep one stream per previous view alive.
            with CancelScope(shield=True):
                if shutdown_task is not None and not shutdown_task.done():
                    shutdown_task.cancel()
                if not task.done():
                    task.cancel()
                cleanup_tasks: list[asyncio.Task[Any]] = [task]
                if shutdown_task is not None:
                    cleanup_tasks.append(shutdown_task)
                await asyncio.gather(*cleanup_tasks, return_exceptions=True)
                try:
                    await client.aclose()
                except Exception:  # noqa: BLE001
                    pass

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/v1/desktop/cloud-sessions/{session_id}/steer")
async def steer_cloud_session(session_id: str, body: SteerCloudSessionBody) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)
    if body.images:
        return _refusal(
            RemoteComputeError(
                "cloud_images_unsupported", code="cloud_images_unsupported", status=400
            ),
            operation="steer",
        )
    if not (body.text or "").strip():
        return _local_input_refusal(_MESSAGE_REQUIRED_COPY)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.steer(bare, body.text, request_id=body.request_id, images=None)
        return _ok(dict(res) if isinstance(res, dict) else {}, status_code=202)

    try:
        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="steer")


@router.post("/v1/desktop/cloud-sessions/{session_id}/wake")
async def wake_cloud_session(session_id: str) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.wake(bare)
        return _ok(dict(res) if isinstance(res, dict) else {}, status_code=202)

    try:
        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="wake")


@router.post("/v1/desktop/cloud-sessions/{session_id}/stop")
async def stop_cloud_session(
    session_id: str, body: StopCloudSessionBody | None = None
) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)
    mode = (body.mode if body is not None else "interrupt") or "interrupt"

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.stop(bare, mode=mode)
        return _ok(dict(res) if isinstance(res, dict) else {})

    try:
        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="stop")


@router.get("/v1/desktop/cloud-sessions/{session_id}/settings")
async def cloud_session_settings(session_id: str) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        settings = await client.session_settings(bare)
        # Only this process can mark a definition as local. A runner cannot
        # select a local team by claiming that provenance on a remote row.
        remote = settings.get("teams")
        if isinstance(remote, list):
            names: set[str] = set()
            for row in remote:
                if isinstance(row, dict):
                    row.pop("source", None)
                    names.add(str(row.get("name")).casefold())
            if settings.get("cloud_team_import") is True:
                from local_operator.paths import config_dir
                from local_operator.remote_compute.cloud_teams import cloud_team_choices

                try:
                    local = await to_thread.run_sync(cloud_team_choices, config_dir())
                except (OSError, ValueError):
                    settings["degraded"] = True
                else:
                    remote.extend(
                        {**row, "source": "local"}
                        for row in local
                        if row["name"].casefold() not in names
                    )
        return _ok(settings)

    try:
        return await _with_client(_do, sid=bare)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="settings")


@router.patch("/v1/desktop/cloud-sessions/{session_id}/settings")
async def change_cloud_session_settings(session_id: str, body: CloudSettingsBody) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        fields = body.model_dump(exclude_none=True, exclude={"team_source"})
        if body.team_source == "local":
            from local_operator.paths import config_dir
            from local_operator.remote_compute.cloud_teams import cloud_team_bundle

            # Never accept a bundle from the renderer. Only an explicit selection
            # builds the exact named roster, using the credential-safe mesh codec.
            if not body.team or set(fields) - {"team", "request_id"}:
                raise InvalidRequest("invalid_request", code="invalid_request", status=400)
            try:
                fields["team_bundle"] = await to_thread.run_sync(
                    cloud_team_bundle, config_dir(), body.team
                )
            except (ValueError, OSError):
                raise InvalidRequest(
                    "invalid_request", code="invalid_request", status=400
                ) from None
        result = await client.change_session_settings(bare, **fields)
        return _ok(result)

    try:
        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="settings")


@router.patch("/v1/desktop/cloud-sessions/{session_id}")
async def patch_cloud_session(session_id: str, body: PatchCloudSessionBody) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.patch_session(
            bare,
            pinned=body.pinned,
            title=body.title,
            compute_mode=body.compute_mode,
            idle_timeout_seconds=body.idle_timeout_seconds,
            allow_on_demand_fallback=body.allow_on_demand_fallback,
        )
        out = dict(res) if isinstance(res, dict) else {}
        if "session_id" in out and "title" in out:
            out = _row_dict(out)
        return _ok(out)

    try:
        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        op = "patch_compute_mode" if body.compute_mode is not None else "patch"
        return _refusal(exc, operation=op)


@router.delete("/v1/desktop/cloud-sessions/{session_id}")
async def delete_cloud_session(session_id: str) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.delete_session(bare)
        return _ok(dict(res) if isinstance(res, dict) else {"deleted": True})

    try:
        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="delete")


@router.get("/v1/desktop/cloud-sessions/{session_id}/files")
async def list_cloud_session_files(session_id: str) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.list_files(bare)
        return _ok(res if isinstance(res, (dict, list)) else {"files": []})

    try:
        return await _with_client(_do, sid=bare)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="files")


@router.post("/v1/desktop/cloud-sessions/{session_id}/files/download-url")
async def cloud_session_download_url(session_id: str, body: DownloadUrlBody) -> JSONResponse:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.file_download_url(bare, body.path)
        return _ok(dict(res) if isinstance(res, dict) else {"url": res})

    try:
        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="files")


def _crud_json(payload: Any, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"status": status_code, "message": "ok", "result": payload},
        headers=dict(_NO_STORE_HEADERS),
    )


def _crud_reply(payload: Any) -> CRUDResponse[Any]:
    return CRUDResponse(status=200, message="Desktop session result.", result=payload)


async def proxy_cloud_snapshot(session_id: str) -> Any:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)
    try:

        async def _do(client: CloudComputeClient) -> Any:
            from local_operator.server.utils.cloud_facade import (
                cloud_entries_to_history_entries,
                cloud_history_entries,
                cloud_history_page_meta,
                cloud_summary_to_desktop_row,
            )

            detail = await client.get_session(bare)
            sdata = detail.get("session") if isinstance(detail.get("session"), Mapping) else detail
            row = cloud_summary_to_desktop_row(sdata if isinstance(sdata, Mapping) else {})
            hist = await client.history(bare, limit=200)
            raw_entries = cloud_history_entries(hist)
            _, has_more = cloud_history_page_meta(hist)
            typed = cloud_entries_to_history_entries(raw_entries)
            row_id = session_id if session_id.startswith("cloud:") else f"cloud:{bare}"
            title = str(row.get("name") or "Radient Cloud")
            epoch_s = "1"
            seq = len(typed)
            frontend = {
                "epoch": epoch_s,
                "sequence": seq,
                "snapshot": {
                    "session_id": row_id,
                    "epoch": epoch_s,
                    "sequence": seq,
                    "conversation_title": title,
                    "streaming": bool(detail.get("busy") or detail.get("turn_running") or False),
                },
                "live_cursor": None,
                "display_history": None,
            }
            history_page = {
                "entries": typed,
                "has_more": has_more,
                "cursor_missing": False,
                "next_before_id": str(typed[0]["id"]) if (has_more and typed) else None,
            }
            return {
                "session_id": row_id,
                "epoch": epoch_s,
                "seq": seq,
                "type": "snapshot",
                "payload": {
                    "frontend": frontend,
                    "history": history_page,
                    "cold": False,
                },
            }

        return _crud_reply(await _with_client(_do, sid=bare))
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="snapshot")


async def proxy_cloud_history(
    session_id: str, *, before_id: str | None = None, limit: int | None = None
) -> Any:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)
    safe_limit = min(max(int(limit) if isinstance(limit, int) else 100, 1), 500)
    try:

        async def _do(client: CloudComputeClient) -> Any:
            from local_operator.server.utils.cloud_facade import (
                cloud_entries_to_history_entries,
                cloud_history_entries,
                cloud_history_page_meta,
            )

            hist = await client.history(bare, limit=min(500, max(safe_limit * 2, 200)))
            raw_entries = cloud_history_entries(hist)
            _, server_more = cloud_history_page_meta(hist)
            page_items = raw_entries[-safe_limit:]
            has_more = server_more or len(raw_entries) > len(page_items)
            if before_id:
                ids = [str(e["id"]) for e in raw_entries]
                if before_id in ids:
                    idx = ids.index(before_id)
                    window = raw_entries[:idx]
                    page_items = window[-safe_limit:]
                    has_more = len(window) > len(page_items)
            typed = cloud_entries_to_history_entries(page_items)
            next_before = str(typed[0]["id"]) if (has_more and typed) else None
            return {
                "entries": typed,
                "has_more": has_more,
                "cursor_missing": False,
                "next_before_id": next_before,
            }

        return _crud_reply(await _with_client(_do, sid=bare))
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="history")


async def proxy_cloud_prompt(session_id: str, text: str) -> Any:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)
    if not text or not text.strip():
        return _local_input_refusal(_MESSAGE_REQUIRED_COPY)
    try:

        async def _do(client: CloudComputeClient) -> Any:
            res = await client.steer(bare, text.strip(), request_id=None)
            out = dict(res) if isinstance(res, dict) else {}
            cid = str(out.get("command_id") or out.get("id") or "")
            raw_st = str(out.get("status") or "queued").lower()
            status = "admitted" if raw_st in ("admitted", "started", "running") else "queued"
            result = {
                "status": status,
                "duplicate": bool(out.get("duplicate", False)),
                "detail": "Accepted by Radient Cloud.",
                "command_id": cid or f"cloud-{bare}",
                "replayed": bool(out.get("replayed", False)),
            }
            return _crud_reply(result)

        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="steer")


async def proxy_cloud_interrupt(session_id: str) -> Any:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)
    try:

        async def _do(client: CloudComputeClient) -> Any:
            res = await client.stop(bare, mode="interrupt")
            out = dict(res) if isinstance(res, dict) else {}
            st = out.get("status")
            status = st if st in ("interrupted", "idle") else "interrupted"
            return _crud_reply(
                {
                    "status": status,
                    "receipt": str(out.get("command_id") or out.get("receipt") or ""),
                    "children_running": 0,
                    "background_jobs": 0,
                    "replayed": False,
                }
            )

        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="interrupt")


async def proxy_cloud_pin(session_id: str, pinned: bool) -> Any:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)
    try:

        async def _do(client: CloudComputeClient) -> Any:
            res = await client.patch_session(bare, pinned=bool(pinned))
            out = dict(res) if isinstance(res, dict) else {}
            row_id = f"cloud:{bare}"
            return _crud_reply({"session_id": row_id, "pinned": bool(out.get("pinned", pinned))})

        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="patch")


async def proxy_cloud_delete(session_id: str) -> Any:
    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc)
    try:

        async def _do(client: CloudComputeClient) -> Any:
            res = await client.delete_session(bare)
            out = dict(res) if isinstance(res, dict) else {}
            row_id = f"cloud:{bare}"
            return _crud_reply({"session_id": row_id, "deleted": bool(out.get("deleted", True))})

        return await _with_client(_do, sid=bare, write=True)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="delete")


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


@router.post("/v1/desktop/cloud-sessions/{session_id}/files/upload")
async def cloud_session_upload_file(session_id: str, request: Request) -> JSONResponse:
    """Upload a workspace file to a cloud session via P3 JSON `{path, content_base64}`.

    Accepts JSON `{path?, content_base64}` (or camelCase `contentBase64`) and
    `multipart/form-data` (`file` field plus optional `path`). Bounds size at 25 MiB
    decoded, rejects traversal/absolute paths, forwards only to `client.upload_file`
    (never to daemon directly, never to S3 with bearer).
    """
    import base64 as _b64
    import binascii
    import hashlib

    from local_operator.remote_compute.upload import (
        MAX_UPLOAD_BYTES,
        UploadValidationError,
        sanitize_upload_rel,
    )

    try:
        bare = bare_cloud_session_id(session_id)
    except RemoteComputeError as exc:
        return _refusal(exc, operation="upload_file")

    try:
        login = await _require_login_offloop()
    except LoginRequired as exc:
        return _refusal(exc, operation="upload_file")
    raw: bytes | None = None
    path: str | None = None
    filename: str | None = None
    content_base64: str | None = None
    ctype = request.headers.get("content-type", "").lower()
    try:
        if ctype.startswith("multipart/form-data"):
            form = await request.form()
            fpath = form.get("path")
            path = fpath if isinstance(fpath, str) and fpath.strip() else None
            fobj: Any = form.get("file")
            if fobj is None or not hasattr(fobj, "read"):
                for val in form.values():
                    if hasattr(val, "read"):
                        fobj = val
                        break
            if fobj is None or not hasattr(fobj, "read"):
                raise InvalidRequest(
                    "multipart file part is required.", code="invalid_request", status=400
                )
            filename = getattr(fobj, "filename", None)
            buf = bytearray()
            while True:
                chunk = await fobj.read(1024 * 1024)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > MAX_UPLOAD_BYTES:
                    raise InvalidRequest(
                        "File exceeds 25 MB limit.", code="file_too_large", status=413
                    )
            raw = bytes(buf)
        else:
            try:
                body = await request.json()
            except ValueError:
                raise InvalidRequest(
                    "JSON body required.", code="invalid_request", status=400
                ) from None
            if not isinstance(body, dict):
                raise InvalidRequest(
                    "JSON object body required.", code="invalid_request", status=400
                )
            b64_val = body.get("content_base64", body.get("contentBase64"))
            if not isinstance(b64_val, str) or not b64_val.strip():
                raise InvalidRequest(
                    "content_base64 must be a non-empty string.", code="invalid_request", status=400
                )
            content_base64 = b64_val.strip()
            if len(content_base64) > (MAX_UPLOAD_BYTES * 4 // 3) + 16:
                raise InvalidRequest("File exceeds 25 MB limit.", code="file_too_large", status=413)
            try:
                raw = _b64.b64decode(content_base64, validate=True)
            except (binascii.Error, ValueError, TypeError):
                raise InvalidRequest(
                    "content_base64 is not valid base64.", code="invalid_request", status=400
                ) from None
            pval = body.get("path")
            path = pval if isinstance(pval, str) and pval.strip() else None
        assert raw is not None
        if len(raw) > MAX_UPLOAD_BYTES:
            raise InvalidRequest("File exceeds 25 MB limit.", code="file_too_large", status=413)
        rel_path = sanitize_upload_rel(path, filename) if (path or filename) else None
    except UploadValidationError as exc:
        return _refusal(
            RemoteComputeError(str(exc), code=exc.code, status=exc.status), operation="upload_file"
        )
    except (RemoteComputeError, ValueError) as exc:
        if isinstance(exc, RemoteComputeError):
            return _refusal(exc, operation="upload_file")
        return _refusal(
            InvalidRequest("Invalid upload body.", code="invalid_request", status=400),
            operation="upload_file",
        )

    sha = hashlib.sha256(raw).hexdigest()

    async def _do(client: CloudComputeClient) -> JSONResponse:
        res = await client.upload_file(
            bare, path=rel_path, content_base64=content_base64, data=raw, filename=filename
        )
        out = dict(res) if isinstance(res, dict) else {}
        return _ok(
            {
                **out,
                "ok": bool(out.get("ok", True)),
                "path": str(out.get("path") or rel_path or ""),
                "size": (
                    out["size"]
                    if isinstance(out.get("size"), int) and not isinstance(out.get("size"), bool)
                    else len(raw)
                ),
                "sha256": str(out.get("sha256") or sha),
            }
        )

    try:
        return await _with_client(_do, sid=bare, write=True, expected=login)
    except (RemoteComputeError, LoginRequired) as exc:
        return _refusal(exc, operation="upload_file")
