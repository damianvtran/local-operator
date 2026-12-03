"""The ``guard`` agent tool: Radient Guard discovery, status, scope proposals, reports, insights.

Guard RFC v0.9 §5.2.4 / §9.2' / §5.6 + granular C4 sharing-scope proposals.

GATE (rung 3, createIf; AGENTS.md "tool-surface footprint ladder"). Built for
Radient Team members (:func:`guard.surface.team_member` or
:func:`guard.surface.guard_available`), using only the cached, zero-network
membership record so an agent can help a Team member check whether an org admin
enabled Guard and guide them through consent + scope configuration. Non-Team
and signed-out accounts STILL get ``None``: no schema, no description, zero
``/v1/guard/*`` calls, zero Guard files. DEFERRED (``tools/deferral.py``): even
for Team members, the schema costs only the inventory phrase until
``read tool://guard`` or a first call.

WHAT THE MODEL CAN DO, AND WHAT IT CANNOT.

* ``check`` -- refresh Guard offers from Radient on demand (zero-network for
  non-Team) and return the updated per-org Guard status, sharing scope, and
  available teams/agents.
* ``status`` -- local-only inspection of per-org Guard status ("sharing",
  "waiting for your choice", "paused", or off), current work-scope settings
  (team scope mode, selected teams, agent scope mode, selected agents, Chief of
  Staff toggle), and available team/agent IDs. No figures exist on this computer.
* ``propose_settings`` -- file a signed-approval ``guard_work_scope`` proposal
  card for the user to approve or deny in Desktop Approvals / Guard settings.
  Never silently widens sharing or enables Guard: if consent is not yet active,
  runs ``check_point`` once and instructs the user to approve Guard consent
  first.
* ``report_draft`` -- DRAFT a one-shot report of a closed ``kind``
  (``credential_exposure``, ``excessive_guardrail``, ``other``). The schema has
  no free-text field at all, so a secret cannot ride a report even by mistake.
* ``open_insights`` -- ONLY in the schema of an owner/admin of a Guard-enabled
  Team org, and re-checked at call time. Returns a short-lived first-party
  Console URL, never figures.

There is NO consent-grant verb: answering Guard consent is always the user's
action on a host surface (§5.2.4).
"""

from __future__ import annotations

import json
import logging
import unicodedata
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.harness.types import AbortSignal, AgentTool, ToolContext, ToolResult

logger = logging.getLogger(__name__)

TOOL_NAME = "guard"

ADMIN_ACTIONS = ("open_insights",)


class GuardParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["status", "check", "propose_settings", "report_draft", "open_insights"] = Field(
        description=(
            "status | check (refresh org offers) | propose_settings (files approval card) | "
            "report_draft (person sends in /guard) | open_insights"
        )
    )
    kind: Literal["credential_exposure", "excessive_guardrail", "other"] | None = Field(
        default=None, description="report_draft: observed kind only; never details."
    )
    tenant: str | None = Field(
        default=None, description="Org tenant id; omit when only one org applies."
    )
    team_scope_mode: Literal["none", "selected", "all_org_teams", "all_teams"] | None = Field(
        default=None, description="propose_settings: team sharing mode."
    )
    selected_team_ids: list[str] | None = Field(
        default=None, description="propose_settings: team ids for selected mode."
    )
    agent_scope_mode: Literal["none", "selected", "all"] | None = Field(
        default=None, description="propose_settings: standalone agent sharing mode."
    )
    selected_agent_ids: list[str] | None = Field(
        default=None, description="propose_settings: agent ids for selected mode."
    )
    include_chief_of_staff: bool | None = Field(
        default=None, description="propose_settings: include Chief of Staff (Aida)."
    )
    paused: bool | None = Field(
        default=None, description="propose_settings: pause (true) or resume (false) sharing."
    )


_DESCRIPTION = (
    "Radient Guard for Radient Team orgs. Use check to refresh org Guard offers, "
    "status to inspect sharing state and available teams/agents, and propose_settings "
    "to file a human-approval card for sharing-scope changes (never changes settings "
    "silently). When you notice an exposed credential or an over-blocking guardrail, "
    "draft a report with report_draft (kind only, never values or details; a person "
    "sends it in /guard). See guide://guard."
)

_ADMIN_CLAUSE = (
    " open_insights: your org's Guard insights are in Console; this returns the "
    "link to give the user. It returns no figures; never invent any."
)

#: Cap on org- or user-supplied labels in model-facing text (security round 1, S-3).
_NAME_CAP = 80


def _inert_text(value: str) -> str:
    flat = "".join(" " if unicodedata.category(ch)[0] == "C" else ch for ch in str(value or ""))
    flat = " ".join(flat.split())
    if len(flat) > _NAME_CAP:
        flat = flat[: _NAME_CAP - 1] + "…"
    return json.dumps(flat, ensure_ascii=False)


def _org_label(name: str) -> str:
    """An org-SUPPLIED name, made inert for model context (security round 1, S-3)."""

    return f"org-supplied name {_inert_text(name)}"


def _tenant_label(tenant: str) -> str:
    """A tenant id, server-issued but still org-adjacent: quoted and capped too."""

    flat = "".join(ch for ch in str(tenant or "") if unicodedata.category(ch)[0] != "C")
    return json.dumps(flat[:128], ensure_ascii=False)


def _config_dir() -> Path | None:
    try:
        from local_operator.paths import config_dir

        return Path(config_dir())
    except Exception:  # noqa: BLE001 - no config root, no tool
        return None


def _schema(admin: bool) -> dict[str, Any]:
    schema = GuardParams.model_json_schema()
    if not admin:
        action = (schema.get("properties") or {}).get("action") or {}
        if isinstance(action.get("enum"), list):
            action["enum"] = [a for a in action["enum"] if a not in ADMIN_ACTIONS]
        action["description"] = (
            "status | check (refresh org offers) | propose_settings (files approval card) | "
            "report_draft (person sends in /guard)"
        )
    return schema


def _gate() -> tuple[bool, bool]:
    """``(team or guard available, owner/admin on a Guard-raised Team org)``. Never raises."""

    from local_operator.guard import surface

    root = _config_dir()
    if not (surface.team_member(root) or surface.guard_available(root)):
        return False, False
    return True, bool(surface.guard_insights_tenants(root))


def build_guard_tool(context: ToolContext) -> AgentTool | None:
    """createIf: Radient Team member (zero cost/files for non-Team or signed-out accounts)."""

    del context  # the gate is the machine's cached Team membership record, not session state
    available, admin = _gate()
    if not available:
        return None
    return AgentTool(
        name=TOOL_NAME,
        label="Guard",
        description=_DESCRIPTION + (_ADMIN_CLAUSE if admin else ""),
        parameters=_schema(admin),
        # read tier: status/check/open_insights read status or refresh offers;
        # report_draft writes one inert local row; propose_settings files a
        # typed approval card that a person must still explicitly sign.
        approval_tier="read",
        concurrency="exclusive",
        interruptible=False,
        execute=execute_guard,
    )


def _pick_tenant(requested: str | None, candidates: list[tuple[str, str]]) -> tuple[str, str] | str:
    """The (tenant, name) to act on, or a refusal sentence."""

    if requested:
        for tenant, name in candidates:
            if tenant == requested:
                return tenant, name
        return f"tenant {_tenant_label(requested)} is not one of this member's Guard orgs."
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return "no Team org has turned on Radient Guard for this member."
    names = ", ".join(
        f"{_tenant_label(tenant)} ({_org_label(name)})" for tenant, name in candidates
    )
    return f"several Guard orgs; pass tenant= one of: {names}."


async def execute_guard(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None = None,
    on_update: Any = None,
    context: ToolContext | None = None,
) -> ToolResult:
    from local_operator.tools.builtin import _error, _validation_error

    del signal, on_update, context
    try:
        params = GuardParams(**args)
    except ValidationError as exc:
        return _validation_error(tool_call_id, TOOL_NAME, exc)

    from local_operator.guard import surface

    root = _config_dir()
    # Re-checked per call: a member who left Radient Team loses access immediately.
    if root is None or not (surface.team_member(root) or surface.guard_available(root)):
        return _error(tool_call_id, TOOL_NAME, "Radient Guard is not available for this account.")

    from local_operator.guard._sqlite import GuardStoreRefused
    from local_operator.guard.consent import GuardConsentRefused
    from local_operator.guard.reports import GuardReportRefused
    from local_operator.network.types import MeshRefusal

    try:
        return _execute(tool_call_id, params, root)
    except (GuardConsentRefused, GuardReportRefused, GuardStoreRefused) as exc:
        code = getattr(exc, "code", "") or "guard_store_damaged"
        damaged = code.endswith("_damaged")
        return _error(
            tool_call_id,
            TOOL_NAME,
            (
                "Radient Guard's local store on this computer can't be read right now; "
                "nothing was changed, drafted, or sent."
                if damaged
                else str(exc)
            ),
            details={"action": params.action, "code": code},
        )
    except MeshRefusal as exc:
        return _error(
            tool_call_id,
            TOOL_NAME,
            str(exc),
            details={"action": params.action, "code": exc.code},
        )


def _render_status_response(tool_call_id: str, root: Path, *, action: str) -> ToolResult:
    from local_operator.guard import consent, surface
    from local_operator.server.utils import desktop_guard as _dg
    from local_operator.tools.builtin import _text

    states = surface.org_states(root)
    team_orgs = consent.team_tenants(root)
    if not states:
        if team_orgs:
            org_list = ", ".join(
                f"{_org_label(name)} (tenant {_tenant_label(tid)})" for tid, name in team_orgs
            )
            msg = (
                f"No Radient Team org has enabled Radient Guard for this member yet "
                f"(Team orgs: {org_list}). "
                'If an org admin just enabled Guard in Radient Console, run guard(action="check") '
                "to refresh immediately; once enabled, the user approves sharing in the Desktop "
                "Guard popup, Settings -> Radient Guard, or /guard in TUI."
            )
        else:
            msg = "No Guard org has asked this member to share."
        return _text(
            tool_call_id,
            TOOL_NAME,
            msg,
            details={
                "action": action,
                "orgs": [],
                "team_orgs": [{"tenant": tid} for tid, _ in team_orgs],
            },
        )

    lines: list[str] = []
    details_orgs: list[dict[str, Any]] = []
    for state in states:
        lines.append(_status_line(state))
        scope = _dg.work_scope(root, state.tenant)
        teams = list(scope.get("teams") or [])
        agents = list(scope.get("agents") or [])
        team_mode = str(scope.get("team_scope_mode") or "selected")
        sel_teams = list(scope.get("selected_team_ids") or [])
        agent_mode = str(scope.get("agent_scope_mode") or "none")
        sel_agents = list(scope.get("selected_agent_ids") or [])
        cos = bool(scope.get("include_chief_of_staff"))
        paused = bool(scope.get("paused"))
        paused_clause = ", work_sharing=paused" if paused else ""
        lines.append(
            f"  work_scope: team_scope_mode={team_mode} "
            f"(selected_team_ids={json.dumps(sel_teams)}), "
            f"agent_scope_mode={agent_mode} "
            f"(selected_agent_ids={json.dumps(sel_agents)}), "
            f"include_chief_of_staff={cos}{paused_clause}"
        )
        if teams:
            team_items = ", ".join(
                f"{_tenant_label(str(t['id']))}={_inert_text(str(t['name']))}[{t['source']}]"
                for t in teams
            )
            lines.append(f"  available_teams: {team_items}")
        else:
            lines.append("  available_teams: none")
        if agents:
            agent_items = ", ".join(
                f"{_tenant_label(str(a['id']))}={_inert_text(str(a['name']))}[{a['source']}]"
                for a in agents
            )
            lines.append(f"  available_agents: {agent_items}")
        else:
            lines.append("  available_agents: none")
        if state.state == surface.STATE_WAITING:
            approval_id = getattr(state.prompt, "approval_id", None) if state.prompt else None
            lines.append(
                "  next_step: Guard consent is pending. Tell the user to approve or decline in "
                "the Desktop Guard approval popup/Settings -> Radient Guard, or /guard in TUI."
                + (f" (consent approval_id={approval_id})" if approval_id else "")
            )
        elif surface.is_sharing(state):
            lines.append(
                '  next_step: Use guard(action="propose_settings", ...) to propose scope changes '
                "for human approval, or direct the user to Desktop Settings -> Radient Guard, "
                "/guard work, or `lop guard settings`."
            )
        details_orgs.append(
            {
                "tenant": state.tenant,
                "state": state.state,
                "reason": state.reason,
                "consent_approval_id": (
                    getattr(state.prompt, "approval_id", None) if state.prompt else None
                ),
                "work_scope": {
                    "available": bool(scope.get("available")),
                    "paused": paused,
                    "team_scope_mode": team_mode,
                    "selected_team_ids": sel_teams,
                    "agent_scope_mode": agent_mode,
                    "selected_agent_ids": sel_agents,
                    "include_chief_of_staff": cos,
                    "team_ids": [str(t["id"]) for t in teams],
                    "agent_ids": [str(a["id"]) for a in agents],
                },
            }
        )
    return _text(
        tool_call_id,
        TOOL_NAME,
        "\n".join(lines),
        details={"action": action, "orgs": details_orgs},
    )


def _execute(tool_call_id: str, params: GuardParams, root: Path) -> ToolResult:
    from local_operator.guard import consent, surface, work_scope_op
    from local_operator.server.utils import desktop_guard as _dg
    from local_operator.tools.builtin import _error, _text

    if params.action == "open_insights":
        admins = surface.guard_insights_tenants(root)
        if not admins:
            return _error(
                tool_call_id,
                TOOL_NAME,
                "open_insights is for org owners and admins on Radient Team.",
                details={"action": "open_insights", "code": "guard_insights_role"},
            )
        picked = _pick_tenant(params.tenant, admins)
        if isinstance(picked, str):
            return _error(tool_call_id, TOOL_NAME, picked)
        tenant, name = picked
        try:
            receipt = surface.request_insights_receipt(root, tenant)
        except surface.GuardInsightsRefused as exc:
            # S-7: never interpolate raw exception text; exc.message is closed.
            return _error(
                tool_call_id,
                TOOL_NAME,
                f"Could not open Guard insights for {_org_label(name)} right now ({exc.code}).",
                details={"action": "open_insights", "tenant": tenant, "code": exc.code},
            )
        url = receipt["url"]
        return _text(
            tool_call_id,
            TOOL_NAME,
            f"Guard insights for {_org_label(name)} are in Console: {url}\n"
            "Give the user this short-lived handoff link. "
            "Figures are shown there only, after sign-in.",
            details={
                "action": "open_insights",
                "tenant": tenant,
                "url": url,
                "receipt_id": receipt["receipt_id"],
                "expires_at": receipt["expires_at"],
            },
        )

    if params.action == "check":
        if consent.team_tenants(root):
            consent.check_point(root, boundary="guard_tool_check")
        return _render_status_response(tool_call_id, root, action="check")

    if params.action == "status":
        return _render_status_response(tool_call_id, root, action="status")

    if params.action == "propose_settings":
        states = surface.org_states(root)
        if not states and consent.team_tenants(root):
            consent.check_point(root, boundary="guard_tool_propose")
            states = surface.org_states(root)
        if not states:
            return _error(
                tool_call_id,
                TOOL_NAME,
                "No Radient Team org has enabled Radient Guard for this member yet. "
                "Ask an org admin to enable Guard in Radient Console, then run "
                'guard(action="check").',
                details={"action": "propose_settings", "code": "guard_not_enabled"},
            )
        picked = _pick_tenant(params.tenant, [(s.tenant, s.org) for s in states])
        if isinstance(picked, str):
            return _error(tool_call_id, TOOL_NAME, picked)
        tenant, name = picked
        target_state = next(s for s in states if s.tenant == tenant)
        if not surface.is_sharing(target_state):
            if consent.team_tenants(root):
                consent.check_point(root, boundary="guard_tool_propose")
                refreshed = surface.org_states(root)
                target_state = next((s for s in refreshed if s.tenant == tenant), target_state)
        if not surface.is_sharing(target_state):
            consent_aid = (
                getattr(target_state.prompt, "approval_id", None) if target_state.prompt else None
            )
            note = (
                f" A Guard consent prompt (approval_id={consent_aid}) is already waiting."
                if consent_aid
                else ""
            )
            return _error(
                tool_call_id,
                TOOL_NAME,
                f"Radient Guard sharing is not active yet for {_org_label(name)} "
                f"(current state: {target_state.state}).{note} "
                "The user must approve Guard sharing consent first in the Desktop Guard popup, "
                "Settings -> Radient Guard, or /guard in TUI. Agents cannot approve Guard consent.",
                details={
                    "action": "propose_settings",
                    "code": "guard_consent_required",
                    "tenant": tenant,
                    "state": target_state.state,
                    "consent_approval_id": consent_aid,
                },
            )

        scope = _dg.work_scope(root, tenant)
        valid_teams = {str(t["id"]): str(t["name"]) for t in (scope.get("teams") or [])}
        valid_agents = {str(a["id"]): str(a["name"]) for a in (scope.get("agents") or [])}
        if params.selected_team_ids is not None:
            unknown_teams = [tid for tid in params.selected_team_ids if tid not in valid_teams]
            if unknown_teams:
                return _error(
                    tool_call_id,
                    TOOL_NAME,
                    f"Unknown team id(s): {json.dumps(unknown_teams)}. "
                    f'Run guard(action="status") to inspect valid team ids '
                    f"(known: {json.dumps(sorted(valid_teams))}).",
                    details={"action": "propose_settings", "code": "guard_unknown_team"},
                )
        if params.selected_agent_ids is not None:
            unknown_agents = [aid for aid in params.selected_agent_ids if aid not in valid_agents]
            if unknown_agents:
                return _error(
                    tool_call_id,
                    TOOL_NAME,
                    f"Unknown agent id(s): {json.dumps(unknown_agents)}. "
                    f'Run guard(action="status") to inspect valid agent ids '
                    f"(known: {json.dumps(sorted(valid_agents))}).",
                    details={"action": "propose_settings", "code": "guard_unknown_agent"},
                )

        approval_id, summary = work_scope_op.file_proposal(
            root,
            tenant=tenant,
            org_display_name=name,
            team_scope_mode=params.team_scope_mode,
            selected_team_ids=params.selected_team_ids,
            team_names=valid_teams,
            agent_scope_mode=params.agent_scope_mode,
            selected_agent_ids=params.selected_agent_ids,
            agent_names=valid_agents,
            include_chief_of_staff=params.include_chief_of_staff,
            paused=params.paused,
        )
        return _text(
            tool_call_id,
            TOOL_NAME,
            f"Filed Radient Guard settings approval card {approval_id} for {_org_label(name)}.\n"
            f"Proposed change: {summary}\n"
            "Nothing was changed yet. Tell the user to review and approve or decline this "
            "request in Desktop Approvals / Guard settings (or update directly via `/guard work` "
            "or `lop guard settings`).",
            details={
                "action": "propose_settings",
                "tenant": tenant,
                "approval_id": approval_id,
                "summary": summary,
                "applied": False,
            },
        )

    # report_draft
    # MAJOR-6: block agent-created report drafts from unshared, private, or
    # temporary sessions. (Deliberate settings-only reports in `/guard work`
    # remain independently available to the user.)
    states = surface.org_states(root)
    from local_operator.guard import session_scope as _ss
    from local_operator.guard import work_runtime as _wr

    active_session = _wr.current_work_session()
    if active_session is not None:
        try:
            sess_status = _ss.get_session_guard_status(active_session[0], active_session[1])
        except _ss.SessionScopeError:
            sess_status = None
        if (
            sess_status is None
            or not sess_status.get("bound")
            or sess_status.get("private")
            or sess_status.get("temporary")
        ):
            return _error(
                tool_call_id,
                TOOL_NAME,
                "Cannot draft a Guard report inside an unshared or private session. "
                "The user can still send a deliberate one-shot report directly from /guard work.",
                details={"action": "report_draft", "code": "guard_report_unshared_session"},
            )
    if params.kind is None:
        return _error(
            tool_call_id,
            TOOL_NAME,
            "report_draft needs kind: credential_exposure, excessive_guardrail or other.",
        )
    picked = _pick_tenant(params.tenant, [(s.tenant, s.org) for s in states])
    if isinstance(picked, str):
        return _error(tool_call_id, TOOL_NAME, picked)
    tenant, name = picked
    from local_operator.guard.reports import GuardReports

    draft, created = GuardReports(root).draft(tenant, params.kind)
    lead = "Drafted" if created else "Already drafted"
    return _text(
        tool_call_id,
        TOOL_NAME,
        f"{lead} a {params.kind} report for {_org_label(name)}. NOT sent: the user sends or "
        "discards it in /guard. Tell them so; do not include the credential or any "
        "detail anywhere.",
        details={
            "action": "report_draft",
            "tenant": tenant,
            "kind": params.kind,
            "draft_id": draft.id,
            "sent": False,
        },
    )


#: Plain reasons for a paused state (copy round 1, C7): §15.4' C9 says never
#: the enum, and the agent repeats this text to the user.
_PAUSED_PLAIN = {
    "entitlement_lapsed": "the Team plan is inactive",
    "org_off": "the org turned Guard off",
    "membership_ended": "the user is no longer in the org",
    "scope_revoked": "the user stopped sharing",
    "console_revoked": "the user stopped sharing from Console",
    "revoke_pending": "stopping; waiting for Radient to confirm",
}


def _status_line(state: Any) -> str:
    from local_operator.guard import surface

    text = {
        surface.STATE_SHARING: "sharing Guard stats from this computer",
        surface.STATE_SHARING_PENDING: (
            "sharing; the org asked for more and the user has not chosen yet (/guard)"
        ),
        surface.STATE_WAITING: "waiting for the user's choice in /guard; nothing shared yet",
        surface.STATE_NOT_SHARING: "the user chose not to share",
        surface.STATE_WILL_ASK: (
            "not sharing; the user asked to be asked again, and the org's next prompt "
            "will appear in /guard"
        ),
        surface.STATE_PAUSED: f"paused ({_PAUSED_PLAIN.get(state.reason, 'no reason given')})",
    }.get(state.state, "unknown")
    return f"{_org_label(state.org)} (tenant {_tenant_label(state.tenant)}): {text}"


__all__ = ["GuardParams", "build_guard_tool", "execute_guard"]
