"""The desktop's Radient Guard routes (``features.guard``): the TUI ``/guard`` screen, over HTTP.

THIN SKINS, ONE ENGINE. Every handler hands a blocking call to
``server.utils.desktop_guard`` -- which calls the same ``guard.surface`` /
``guard.consent`` / ``guard.reports`` functions the TUI does -- and maps the
engine's refusal onto the plane's ``{code, text}`` envelope. The contract
(routes, enums, refusal table) is ``docs/design/guard-desktop-routes.md``; the
wire models are ``server/models/desktop_guard.py``.

THE AUTHORISATION RULE. ``require_desktop`` (the app-wide desktop bearer plus
the Origin allowlist, the same dependency ``desktop_approvals`` uses) gates the
whole router. A first base grant or widening requires the ``guard_consent``
card under ``GET /v1/desktop/approvals``; no existing draft can be confirmed
here. The separate ``guard_work_false_positive`` feature exposes only member
settings, never an incident action. The TUI and desktop share one host gate.

ADDITIVE, AND THE FEATURE KEY IS THE GATE. Every route is new, so a renderer
that predates them never calls one; ``features.guard`` is how a renderer learns
they exist. It says the ROUTES exist, not that Guard applies to this account:
that is ``GET /v1/desktop/guard``'s ``mode``.

NON-TEAM ACCOUNTS MAKE ZERO ``/v1/guard/*`` CALLS. ``GET /v1/desktop/guard`` is
local facts only; the one read that leaves the machine is
``GET /v1/desktop/guard/non-team-card``'s ``GET /v1/team-trial/eligibility``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi import Path as PathParam
from fastapi import Query, Request

from local_operator.guard import surface
from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.server.desktop import require_desktop
from local_operator.server.models.desktop_guard import (
    GuardFalsePositive,
    GuardFalsePositiveAccept,
    GuardNonTeamCard,
    GuardNoticeDue,
    GuardNoticeDueRequest,
    GuardNoticeShownResult,
    GuardReportDiscardResult,
    GuardReportSendRequest,
    GuardReportSendResult,
    GuardRevokeResult,
    GuardSafetyWithdrawResult,
    GuardSessionBindRequest,
    GuardSessionScope,
    GuardShareAgainResult,
    GuardStatus,
    GuardTenantRequest,
    GuardWorkScope,
    GuardWorkScopeUpdateRequest,
)
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes.desktop_sessions import errors, reply
from local_operator.server.utils import desktop_guard as guard

router = APIRouter(tags=["Desktop Guard"], dependencies=[Depends(require_desktop)])

#: An org id from a path. Bounded and shaped like the ids Radient issues, so a path
#: segment cannot be a multi-kilobyte string or carry a separator into a log line.
_TENANT = PathParam(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
_ID = PathParam(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")


def _root(request: Request) -> Path:
    """This backend's config root, from the app's config manager (as ``desktop_approvals``).

    The Guard stores live under the config root the daemon was started against, not the
    process default: a relocated root must read THAT machine's Guard records.
    """
    return request.app.state.config_manager.config_dir


def _can_answer(request: Request) -> bool:
    """Whether this daemon was started by a person, as captured at ``lop serve`` start.

    ``app.state.guard_host_can_answer`` is set by the lifespan from the capture taken BEFORE
    ``lop serve`` dropped its agent-shell markers; reading ``os.environ`` here would always
    say yes on a served daemon (security review S-1). An app that never went through the
    lifespan falls back to the same helper, which then reads the live environment.
    """
    value = getattr(request.app.state, "guard_host_can_answer", None)
    return value if isinstance(value, bool) else surface.served_host_can_answer()


def _listed(request: Request) -> set[int]:
    """The receipt ids this daemon has listed (``notices/{id}/shown``'s allow-list).

    The lifespan creates the set; the fallback is only for an app that never ran it (a test
    host), where there is no worker-thread race to guard against.
    """
    state = request.app.state
    if not isinstance(getattr(state, "guard_notices_listed", None), set):
        state.guard_notices_listed = set()
    return state.guard_notices_listed


async def _local(request: Request, work: Any) -> Any:
    """Run one blocking Guard call off the event loop and translate its refusals.

    ``revoke`` and ``share-again`` can wait on a network request to Radient; neither may
    run on the loop that is streaming a turn.
    """
    async with errors(request):
        try:
            from local_operator.hub_org.team_catalogue import desktop_login

            # Follow the daemon's selected OAuth row, not an anonymous rotation.
            auth = getattr(request.app.state, "desktop_auth", None)
            with desktop_login(getattr(auth, "store", None), refresh=False):
                return await asyncio.to_thread(work)
        except guard.GuardRefusal as refusal:
            raise HTTPException(
                refusal.status,
                _wd.desktop_refusal(error=refusal.message).envelope(code=refusal.code),
            ) from None


@router.get("/v1/desktop/guard", response_model=CRUDResponse[GuardStatus])
async def guard_status(request: Request):
    """The overview and the badge: states, drafts, receipts, the non-Team card. No network."""
    return reply(
        await _local(
            request,
            lambda: guard.status(
                _root(request), can_answer=_can_answer(request), listed=_listed(request)
            ),
        )
    )


@router.get("/v1/desktop/guard/non-team-card", response_model=CRUDResponse[GuardNonTeamCard])
async def guard_non_team_card(request: Request):
    """The §14' card with its trial length (``/v1/team-trial/eligibility``, never ``/v1/guard``)."""
    return reply(await _local(request, lambda: guard.non_team_card(_root(request))))


@router.post(
    "/v1/desktop/guard/orgs/{tenant}/revoke", response_model=CRUDResponse[GuardRevokeResult]
)
async def guard_revoke(request: Request, tenant: str = _TENANT):
    """ "Stop sharing" with one org: the local stop is committed before Radient is told."""
    return reply(
        await _local(
            request, lambda: guard.revoke(_root(request), tenant, can_answer=_can_answer(request))
        )
    )


@router.post(
    "/v1/desktop/guard/orgs/{tenant}/withdraw-safety",
    response_model=CRUDResponse[GuardSafetyWithdrawResult],
)
async def guard_withdraw_safety(request: Request, tenant: str = _TENANT):
    """Standalone remove-only stop for work-safety signals, preserving other Guard settings."""
    return reply(
        await _local(
            request,
            lambda: guard.withdraw_work_safety(
                _root(request), tenant, can_answer=_can_answer(request)
            ),
        )
    )


@router.post(
    "/v1/desktop/guard/orgs/{tenant}/share-again",
    response_model=CRUDResponse[GuardShareAgainResult],
)
async def guard_share_again(request: Request, tenant: str = _TENANT):
    """Lift a sticky "no"; grants nothing (the prompt still needs the signed card)."""
    return reply(
        await _local(
            request,
            lambda: guard.share_again(_root(request), tenant, can_answer=_can_answer(request)),
        )
    )


@router.post(
    "/v1/desktop/guard/reports/{draft_id}/discard",
    response_model=CRUDResponse[GuardReportDiscardResult],
)
async def guard_discard_report(request: Request, draft_id: str = _ID):
    """Discard an agent-drafted report. The safe direction; there is no confirm route."""
    return reply(await _local(request, lambda: guard.discard_report(_root(request), draft_id)))


@router.post(
    "/v1/desktop/guard/notices/{notice_id}/shown",
    response_model=CRUDResponse[GuardNoticeShownResult],
)
async def guard_notice_shown(request: Request, notice_id: int):
    """Mark a grant/widen receipt shown (once, on any surface)."""
    return reply(
        await _local(
            request, lambda: guard.notice_shown(_root(request), notice_id, listed=_listed(request))
        )
    )


@router.post("/v1/desktop/guard/notice-due", response_model=CRUDResponse[GuardNoticeDue])
async def guard_notice_due(request: Request, body: GuardNoticeDueRequest):
    """The once-a-local-day C6 notice cadence for one surface. Asking consumes the day."""
    return reply(await _local(request, lambda: guard.notice_due(_root(request), body.surface)))


# ---------------------------------------------------------------------------
# C4 work-only scope, session controls, and deliberate one-shot reports
# ---------------------------------------------------------------------------

_TENANT_QUERY = Query(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
_SESSION_ID = PathParam(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")


_FP = "/v1/desktop/guard/work-false-positive"


async def _purpose(request: Request, tenant_id: str, action: str, **fields: str):
    return reply(
        await _local(
            request,
            lambda: guard.false_positive_settings(
                _root(request),
                tenant_id,
                action=action,
                can_answer=_can_answer(request),
                **fields,
            ),
        )
    )


@router.get(_FP, response_model=CRUDResponse[GuardFalsePositive])
async def guard_false_positive(request: Request, tenant_id: str = _TENANT_QUERY):
    return await _purpose(request, tenant_id, "get")


@router.post(_FP + "/offer", response_model=CRUDResponse[GuardFalsePositive])
async def guard_false_positive_offer(request: Request, body: GuardTenantRequest):
    return await _purpose(request, body.tenant_id, "offer")


@router.post(_FP + "/accept", response_model=CRUDResponse[GuardFalsePositive])
async def guard_false_positive_accept(request: Request, body: GuardFalsePositiveAccept):
    return await _purpose(
        request,
        body.tenant_id,
        "accept",
        offer_id=body.offer_id,
        disclosure_digest=body.disclosure_digest,
    )


@router.post(_FP + "/withdraw", response_model=CRUDResponse[GuardFalsePositive])
async def guard_false_positive_withdraw(request: Request, body: GuardTenantRequest):
    return await _purpose(request, body.tenant_id, "withdraw")


@router.get("/v1/desktop/guard/work-scope", response_model=CRUDResponse[GuardWorkScope])
async def guard_get_work_scope(request: Request, tenant_id: str = _TENANT_QUERY):
    """Per-org C4 work-only team selection, pause state, and local checker status."""
    return reply(await _local(request, lambda: guard.work_scope(_root(request), tenant_id)))


@router.put("/v1/desktop/guard/work-scope", response_model=CRUDResponse[GuardWorkScope])
async def guard_put_work_scope(request: Request, body: GuardWorkScopeUpdateRequest):
    """Update selected work teams for one org (enforces single-destination local-team rule)."""
    return reply(
        await _local(
            request,
            lambda: guard.update_work_scope(
                _root(request), body.tenant_id, body.team_ids, can_answer=_can_answer(request)
            ),
        )
    )


@router.post("/v1/desktop/guard/work-scope/pause", response_model=CRUDResponse[GuardWorkScope])
async def guard_pause_work_scope(request: Request, body: GuardTenantRequest):
    """Pause work-session sharing for one org (serialized cutoff; discards pending queue)."""
    return reply(
        await _local(request, lambda: guard.pause_work_scope(_root(request), body.tenant_id))
    )


@router.post("/v1/desktop/guard/work-scope/resume", response_model=CRUDResponse[GuardWorkScope])
async def guard_resume_work_scope(request: Request, body: GuardTenantRequest):
    """Resume work-session sharing for one org (applies to future sessions only)."""
    return reply(
        await _local(
            request,
            lambda: guard.resume_work_scope(
                _root(request), body.tenant_id, can_answer=_can_answer(request)
            ),
        )
    )


@router.post("/v1/desktop/guard/reports/send", response_model=CRUDResponse[GuardReportSendResult])
async def guard_send_report(request: Request, body: GuardReportSendRequest):
    """Deliberate settings-only one-shot signed report (works during Pause; blocked by Stop)."""
    return reply(
        await _local(
            request,
            lambda: guard.send_report(
                _root(request),
                body.tenant_id,
                body.kind,
                can_answer=_can_answer(request),
                surface_name=guard.SURFACE,
                friction_kind=body.friction_kind,
                team_label=body.team_label,
                model_id=body.model_id,
                session_id=body.session_id,
            ),
        )
    )


@router.get(
    "/v1/desktop/guard/sessions/{session_id}",
    response_model=CRUDResponse[GuardSessionScope],
)
async def guard_get_session_scope(request: Request, session_id: str = _SESSION_ID):
    """Per-session Guard binding, privacy/temporary markers, durable seal, and share_state."""
    return reply(await _local(request, lambda: guard.session_scope(_root(request), session_id)))


@router.post(
    "/v1/desktop/guard/sessions/{session_id}/bind",
    response_model=CRUDResponse[GuardSessionScope],
)
async def guard_bind_session(
    request: Request, body: GuardSessionBindRequest, session_id: str = _SESSION_ID
):
    """Bind a fresh, unstarted session to one (tenant_id, team_id) work scope."""
    return reply(
        await _local(
            request,
            lambda: guard.bind_session(
                _root(request),
                session_id,
                body.tenant_id,
                body.team_id,
                can_answer=_can_answer(request),
            ),
        )
    )


@router.post(
    "/v1/desktop/guard/sessions/{session_id}/private",
    response_model=CRUDResponse[GuardSessionScope],
)
async def guard_mark_session_private(request: Request, session_id: str = _SESSION_ID):
    """Irreversibly mark ``.guard-private`` and immediately discard buffered/queued candidates."""
    return reply(
        await _local(request, lambda: guard.mark_session_private(_root(request), session_id))
    )


@router.post(
    "/v1/desktop/guard/sessions/{session_id}/finish",
    response_model=CRUDResponse[GuardSessionScope],
)
async def guard_finish_session(request: Request, session_id: str = _SESSION_ID):
    """Durably seal ``.guard-sealed``, run local checker, promote & upload if ``work_only``."""
    return reply(
        await _local(
            request,
            lambda: guard.finish_session(
                _root(request), session_id, can_answer=_can_answer(request)
            ),
        )
    )
