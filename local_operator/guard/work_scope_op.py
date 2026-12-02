"""The ``guard_work_scope`` typed approval op: human-confirmed Guard sharing-scope updates.

WHY A TYPED OP. An agent using ``tool://guard(action="propose_settings", ...)``
must NEVER silently widen sharing scope, switch teams/agents, or unpause
Radient Guard. Instead, it files a signed-approval proposal card here. Only a
person reviewing the exact structured disclosure via
``POST /v1/desktop/approvals/{id}/approve-operation`` (carrying both
``request_digest`` and ``disclosure_digest``) can sign and apply it; denying
the card leaves Guard settings completely untouched.

WHO MAY SIGN. ``file_only_signing = True`` matches ``guard_consent`` under the
2026-11-27 CTO decision ("no hardware requirements"), so members with a
file-backed operator key can review and approve Guard scope changes on Desktop.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from local_operator.network import approval_ops
from local_operator.network.types import MeshRefusal

from . import surface
from .work_scope import (
    AGENT_SCOPE_MODES,
    TEAM_SCOPE_MODES,
    WorkScopeRefused,
    WorkScopeStore,
    account_id_for_config,
)

OP: Final = "guard_work_scope"
_REQUESTED_BY: Final[dict[str, str]] = {"surface": "guard-tool"}
PROPOSAL_WINDOW_S: Final[float] = 60 * 60.0

_EXPECTED_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "version",
        "tenant",
        "org_display_name",
        "team_scope_mode",
        "selected_team_ids",
        "team_names",
        "agent_scope_mode",
        "selected_agent_ids",
        "agent_names",
        "include_chief_of_staff",
        "paused",
        "summary",
    }
)


def _refuse(code: str, message: str) -> MeshRefusal:
    return MeshRefusal(code, message)


def _clean_id_list(values: Sequence[str] | None) -> list[str] | None:
    if values is None:
        return None
    cleaned = sorted({str(v).strip() for v in values if isinstance(v, str) and str(v).strip()})
    return cleaned


def _clean_name_map(ids: Sequence[str] | None, names: Mapping[str, str] | None) -> dict[str, str]:
    if not ids or not names:
        return {}
    out: dict[str, str] = {}
    for item_id in ids:
        raw = names.get(item_id)
        if isinstance(raw, str) and raw.strip():
            out[item_id] = surface.one_line(raw)
    return out


def _build_summary(
    *,
    org_display_name: str,
    team_scope_mode: str | None,
    selected_team_ids: list[str] | None,
    team_names: Mapping[str, str],
    agent_scope_mode: str | None,
    selected_agent_ids: list[str] | None,
    agent_names: Mapping[str, str],
    include_chief_of_staff: bool | None,
    paused: bool | None,
) -> str:
    """Build a deterministic, factual summary strictly from validated enum/ID values."""

    parts: list[str] = []
    if team_scope_mode is not None:
        if team_scope_mode == "selected" and selected_team_ids is not None:
            labels = [team_names.get(tid, tid) for tid in selected_team_ids]
            if labels:
                parts.append(f"teams: selected ({', '.join(labels)})")
            else:
                parts.append("teams: selected (none)")
        else:
            parts.append(f"teams: {team_scope_mode}")
    elif selected_team_ids is not None:
        labels = [team_names.get(tid, tid) for tid in selected_team_ids]
        parts.append(f"teams: {', '.join(labels)}" if labels else "teams: none")

    if agent_scope_mode is not None:
        if agent_scope_mode == "selected" and selected_agent_ids is not None:
            labels = [agent_names.get(aid, aid) for aid in selected_agent_ids]
            if labels:
                parts.append(f"agents: selected ({', '.join(labels)})")
            else:
                parts.append("agents: selected (none)")
        else:
            parts.append(f"agents: {agent_scope_mode}")
    elif selected_agent_ids is not None:
        labels = [agent_names.get(aid, aid) for aid in selected_agent_ids]
        parts.append(f"agents: {', '.join(labels)}" if labels else "agents: none")

    if include_chief_of_staff is not None:
        parts.append(f"Chief of Staff: {'on' if include_chief_of_staff else 'off'}")

    if paused is True:
        parts.append("sharing: pause")
    elif paused is False:
        parts.append("sharing: resume")

    detail = "; ".join(parts) if parts else "no changes"
    org_label = surface.one_line(org_display_name) or "organization"
    raw = f"Update Radient Guard sharing scope for {org_label}: {detail}"
    flat = " ".join(
        "".join(ch if ord(ch) >= 0x20 and ord(ch) != 0x7F else " " for ch in raw).split()
    )
    return flat[:239] + "…" if len(flat) > 240 else flat


def _payload_digest(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


def file_proposal(
    root: Path,
    *,
    tenant: str,
    org_display_name: str,
    team_scope_mode: str | None = None,
    selected_team_ids: Sequence[str] | None = None,
    team_names: Mapping[str, str] | None = None,
    agent_scope_mode: str | None = None,
    selected_agent_ids: Sequence[str] | None = None,
    agent_names: Mapping[str, str] | None = None,
    include_chief_of_staff: bool | None = None,
    paused: bool | None = None,
    now: float | None = None,
) -> tuple[str, str]:
    """File a typed ``guard_work_scope`` approval card; returns ``(approval_id, summary)``."""

    from local_operator.network import approvals as A
    from local_operator.network.wire import crockford

    clean_tenant = (tenant or "").strip()
    if not clean_tenant:
        raise _refuse("guard_org_unknown", "An organization tenant id is required.")
    if team_scope_mode is not None and team_scope_mode not in TEAM_SCOPE_MODES:
        raise _refuse(
            "guard_invalid_team_scope_mode", f"Invalid team scope mode: {team_scope_mode}"
        )
    if agent_scope_mode is not None and agent_scope_mode not in AGENT_SCOPE_MODES:
        raise _refuse(
            "guard_invalid_agent_scope_mode", f"Invalid agent scope mode: {agent_scope_mode}"
        )

    clean_teams = _clean_id_list(selected_team_ids)
    clean_agents = _clean_id_list(selected_agent_ids)
    if (
        team_scope_mode is None
        and clean_teams is None
        and agent_scope_mode is None
        and clean_agents is None
        and include_chief_of_staff is None
        and paused is None
    ):
        raise _refuse(
            "guard_empty_proposal",
            "Specify at least one Guard setting to change.",
        )

    trio = A.local_anchor_trio(root)
    if trio is None:
        raise _refuse(
            "guard_no_operator_anchor",
            "This computer has no operator approval key set up yet. Update Guard settings "
            "directly in the desktop app, `/guard work`, or `lop guard settings`.",
        )

    t_names = _clean_name_map(clean_teams, team_names)
    a_names = _clean_name_map(clean_agents, agent_names)
    org_clean = surface.one_line(org_display_name) or clean_tenant
    summary = _build_summary(
        org_display_name=org_clean,
        team_scope_mode=team_scope_mode,
        selected_team_ids=clean_teams,
        team_names=t_names,
        agent_scope_mode=agent_scope_mode,
        selected_agent_ids=clean_agents,
        agent_names=a_names,
        include_chief_of_staff=include_chief_of_staff,
        paused=paused,
    )
    payload: dict[str, Any] = {
        "version": 1,
        "tenant": clean_tenant,
        "org_display_name": org_clean,
        "team_scope_mode": team_scope_mode,
        "selected_team_ids": clean_teams,
        "team_names": t_names,
        "agent_scope_mode": agent_scope_mode,
        "selected_agent_ids": clean_agents,
        "agent_names": a_names,
        "include_chief_of_staff": (
            bool(include_chief_of_staff) if include_chief_of_staff is not None else None
        ),
        "paused": bool(paused) if paused is not None else None,
        "summary": summary,
    }
    anchor = {key: trio[key] for key in ("key_id", "spki_fp", "statement_digest")}
    ts = time.time() if now is None else float(now)
    record = A.create_request(
        kind=A.KIND_GUARD_WORK_SCOPE,
        request_id="req_" + crockford(secrets.token_bytes(8)),
        requested_by=dict(_REQUESTED_BY),
        machine={"key_id": anchor["key_id"], "spki_fp": anchor["spki_fp"]},
        what={"anchor": anchor, OP: payload},
        credential_ref=None,
        created_at=ts,
        expires_at=ts + PROPOSAL_WINDOW_S,
        root=root,
    )
    return str(record["approval_id"]), summary


def _intent(record: Mapping[str, Any]) -> dict[str, Any]:
    try:
        what = record["what"]
        if record["kind"] != OP or set(what) != {"anchor", OP}:
            raise ValueError("not a guard work-scope envelope")
        if record.get("credential_ref") is not None:
            raise ValueError("guard work-scope carries no credential")
        payload = what[OP]
        anchor = what["anchor"]
        if record.get("machine") != {"key_id": anchor["key_id"], "spki_fp": anchor["spki_fp"]}:
            raise ValueError("guard work-scope subject mismatch")
        if record.get("requested_by") != _REQUESTED_BY:
            raise ValueError("guard work-scope filed by another surface")
        if not isinstance(payload, dict) or set(payload) != _EXPECTED_PAYLOAD_KEYS:
            raise ValueError("guard work-scope payload keys are not exact")
        if payload["version"] != 1:
            raise ValueError("unknown guard work-scope version")
        if not isinstance(payload["tenant"], str) or not payload["tenant"].strip():
            raise ValueError("missing tenant")
        if not isinstance(payload["org_display_name"], str):
            raise ValueError("invalid org_display_name")
        if not isinstance(payload["summary"], str) or not payload["summary"].strip():
            raise ValueError("missing summary")
        tsm = payload["team_scope_mode"]
        if tsm is not None and tsm not in TEAM_SCOPE_MODES:
            raise ValueError("invalid team_scope_mode")
        asm = payload["agent_scope_mode"]
        if asm is not None and asm not in AGENT_SCOPE_MODES:
            raise ValueError("invalid agent_scope_mode")
        for list_key in ("selected_team_ids", "selected_agent_ids"):
            val = payload[list_key]
            if val is not None:
                if not isinstance(val, list) or not all(
                    isinstance(x, str) and bool(x.strip()) for x in val
                ):
                    raise ValueError(f"invalid {list_key}")
        for map_key in ("team_names", "agent_names"):
            val = payload[map_key]
            if not isinstance(val, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in val.items()
            ):
                raise ValueError(f"invalid {map_key}")
        for bool_key in ("include_chief_of_staff", "paused"):
            val = payload[bool_key]
            if val is not None and not isinstance(val, bool):
                raise ValueError(f"invalid {bool_key}")
        return dict(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise _refuse(
            "guard_work_scope_payload_invalid",
            "this Radient Guard settings proposal card is malformed",
        ) from exc


def disclosure(record: dict[str, Any]) -> dict[str, Any]:
    """Every proposed Guard setting the member is approving, as structured data."""

    payload = _intent(record)
    return {
        "version": 1,
        "operation": OP,
        "approval_id": str(record.get("approval_id") or ""),
        "tenant": payload["tenant"],
        "org_display_name": payload["org_display_name"],
        "team_scope_mode": payload["team_scope_mode"],
        "selected_team_ids": payload["selected_team_ids"],
        "team_names": payload["team_names"],
        "agent_scope_mode": payload["agent_scope_mode"],
        "selected_agent_ids": payload["selected_agent_ids"],
        "agent_names": payload["agent_names"],
        "include_chief_of_staff": payload["include_chief_of_staff"],
        "paused": payload["paused"],
        "summary": payload["summary"],
        "expires_at": record.get("expires_at"),
        "signing_principal": (record.get("what") or {}).get("anchor", {}).get("key_id"),
    }


def expected(record: Mapping[str, Any]) -> dict[str, Any]:
    from local_operator.network import approvals as A

    payload = _intent(record)
    return {
        "request_digest": A.request_digest(record),
        "tenant": payload["tenant"],
        "payload_digest": _payload_digest(payload),
    }


def _resolved_account_id(root: Path, host: Any) -> str:
    account = account_id_for_config(root)
    if account:
        return account
    inst = host.install_id()
    return f"install:{inst}" if inst else "default"


def apply(approval_id: str, expected_block: dict[str, Any], root: Path) -> dict[str, Any]:
    """Verify the signed approval card and apply the exact proposed Guard work-scope update."""

    from local_operator.guard._sqlite import GuardStoreRefused
    from local_operator.guard.consent import GuardConsentHost, GuardConsentRefused
    from local_operator.network import approvals as A

    verified = A.verify_for_run(approval_id, root=root)
    if expected_block != expected(verified):
        raise _refuse(
            "guard_work_scope_expected_mismatch",
            "this is not the reviewed Radient Guard settings card",
        )
    payload = _intent(verified)
    tenant = str(payload["tenant"])

    try:
        host = GuardConsentHost(root, transport=None, mirror=False)
        live = next((c for c in host.live_consents() if c["tenant"] == tenant), None)
        if live is None or host.namespace_reset_pending():
            raise _refuse(
                "guard_not_sharing",
                "Radient Guard sharing is not active for this organization yet. "
                "Approve Guard sharing consent first.",
            )
        account_id = _resolved_account_id(root, host)
        store = WorkScopeStore(root)

        has_scope_change = any(
            payload[k] is not None
            for k in (
                "team_scope_mode",
                "selected_team_ids",
                "agent_scope_mode",
                "selected_agent_ids",
                "include_chief_of_staff",
            )
        )
        if has_scope_change:
            policy = store.set_work_scope(
                account_id,
                tenant,
                team_scope_mode=payload["team_scope_mode"],
                team_ids=payload["selected_team_ids"],
                agent_scope_mode=payload["agent_scope_mode"],
                agent_ids=payload["selected_agent_ids"],
                include_chief_of_staff=payload["include_chief_of_staff"],
            )
        else:
            policy = store.policy(account_id, tenant)

        if payload["paused"] is True:
            policy = store.pause_sharing(account_id, tenant)
        elif payload["paused"] is False:
            policy = store.resume_sharing(account_id, tenant)
    except (GuardConsentRefused, GuardStoreRefused, WorkScopeRefused) as exc:
        raise _refuse(getattr(exc, "code", "") or "guard_work_scope_failed", str(exc)) from exc

    return {
        "state": "applied",
        "approval_id": approval_id,
        "tenant": tenant,
        "policy_gen": policy.policy_gen,
        "paused": policy.paused,
        "team_scope_mode": policy.team_scope_mode,
        "selected_team_ids": list(policy.selected_team_ids),
        "agent_scope_mode": policy.agent_scope_mode,
        "selected_agent_ids": list(policy.selected_agent_ids),
        "include_chief_of_staff": bool(policy.include_chief_of_staff),
    }


class _GuardWorkScopeOp:
    op = OP
    kind = OP
    file_only_signing = True  # CTO decision 2026-11-27 ("no hardware requirements").
    cli_approvable = False

    def intent(self, record: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return _intent(record)
        except MeshRefusal:
            return None

    disclosure = staticmethod(disclosure)
    expected = staticmethod(expected)

    def apply(self, approval_id: str, expected: dict[str, Any], root: Path) -> dict[str, Any]:
        return apply(approval_id, expected, root)

    def generic_refusal(self, record: Mapping[str, Any], approval_id: str) -> MeshRefusal:
        return _refuse(
            "guard_work_scope_typed_approval_required",
            "Review this Radient Guard settings proposal in full and approve it there; "
            "it cannot be approved blindly from a list. Nothing was changed.",
        )


approval_ops.register(_GuardWorkScopeOp())


__all__ = [
    "OP",
    "PROPOSAL_WINDOW_S",
    "apply",
    "disclosure",
    "expected",
    "file_proposal",
]
