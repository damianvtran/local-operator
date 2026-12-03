"""``lop guard`` — Radient Guard status, on-demand discovery check, and work-scope settings CLI.

Parser registration is stdlib-only so ``lop --version`` and ordinary CLI commands
never import SQLite, HTTP clients, or Guard stores. Mutating ``lop guard settings``
enforces :func:`local_operator.guard.surface.host_can_answer` so an agent running
in a shell cannot bypass human approval.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

TEAM_SCOPE_CHOICES = ("none", "selected", "all_org_teams", "all_teams")
AGENT_SCOPE_CHOICES = ("none", "selected", "all")


def add_parser(subparsers: Any, *, help_locale: str | None = None) -> None:
    """Register ``lop guard`` and its verbs. Stdlib-only."""

    del help_locale
    parser = subparsers.add_parser(
        "guard",
        help="Inspect Radient Guard status, check for org offers, and configure sharing scope",
    )
    actions = parser.add_subparsers(dest="guard_command")

    status_p = actions.add_parser(
        "status",
        help="Show local Radient Guard status and work-scope settings (no network)",
    )
    status_p.add_argument("--json", dest="json_mode", action="store_true", help="Output JSON")

    check_p = actions.add_parser(
        "check",
        help="Check Radient for Guard updates on Team orgs and print refreshed status",
    )
    check_p.add_argument("--json", dest="json_mode", action="store_true", help="Output JSON")

    settings_p = actions.add_parser(
        "settings",
        help="Update Guard work-session sharing scope for an organization",
    )
    settings_p.add_argument(
        "--tenant",
        default="",
        help="Organization tenant id (optional when only one Guard org exists)",
    )
    settings_p.add_argument(
        "--team-scope",
        dest="team_scope_mode",
        choices=TEAM_SCOPE_CHOICES,
        default=None,
        help="Team sharing mode: none | selected | all_org_teams | all_teams",
    )
    settings_p.add_argument(
        "--teams",
        default=None,
        help="Comma-separated team IDs (or empty string to clear) for selected mode",
    )
    settings_p.add_argument(
        "--agent-scope",
        dest="agent_scope_mode",
        choices=AGENT_SCOPE_CHOICES,
        default=None,
        help="Standalone agent sharing mode: none | selected | all",
    )
    settings_p.add_argument(
        "--agents",
        default=None,
        help="Comma-separated agent IDs (or empty string to clear) for selected mode",
    )
    settings_p.add_argument(
        "--chief-of-staff",
        dest="chief_of_staff",
        choices=("on", "off"),
        default=None,
        help="Include Chief of Staff (Aida) sessions: on | off",
    )
    pause_group = settings_p.add_mutually_exclusive_group()
    pause_group.add_argument(
        "--pause",
        action="store_true",
        help="Pause Guard work-session sharing for this organization",
    )
    pause_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume Guard work-session sharing for future sessions",
    )
    settings_p.add_argument("--json", dest="json_mode", action="store_true", help="Output JSON")


def _emit_error(message: str, *, code: str, json_mode: bool) -> int:
    if json_mode:
        print(json.dumps({"error": message, "code": code}, sort_keys=True))
    else:
        print(f"Error ({code}): {message}", file=sys.stderr)
    return 1


def _parse_csv_ids(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _build_status_payload(root: Path, *, refresh: bool) -> dict[str, Any]:
    from local_operator.guard import surface
    from local_operator.server.utils import desktop_guard as _dg

    can_answer = surface.host_can_answer()
    if refresh:
        st = _dg.check(root, can_answer=can_answer, listed=set())
    else:
        st = _dg.status(root, can_answer=can_answer, listed=set())
    scopes: dict[str, dict[str, Any]] = {}
    for org in st.get("orgs") or []:
        tid = str(org.get("tenant") or "")
        if tid:
            scopes[tid] = _dg.work_scope(root, tid)
    return {"status": st, "work_scopes": scopes}


def _print_status_human(payload: dict[str, Any]) -> None:
    st = payload["status"]
    scopes = payload["work_scopes"]
    mode = st.get("mode")
    if mode == "non_team":
        print("Radient Guard: not available (account is not on Radient Team).")
        return
    if mode == "none":
        print("Radient Guard: off for your Team organization(s).")
        print("Ask an org admin to enable Guard in Radient Console, then run `lop guard check`.")
        return
    if mode == "unavailable":
        print("Radient Guard: unavailable (local store could not be read).")
        return

    print(f"Radient Guard ({st.get('this_computer') or 'this computer'}):")
    for org in st.get("orgs") or []:
        tid = str(org["tenant"])
        name = str(org.get("org") or tid)
        state = str(org.get("state") or "unknown")
        reason = str(org.get("reason") or "")
        suffix = f" ({reason})" if reason else ""
        print(f"\n- {name} [{tid}]: {state}{suffix}")
        ws = scopes.get(tid)
        if ws:
            paused_txt = "paused" if ws.get("paused") else "active"
            print(
                f"  Work scope ({paused_txt}): "
                f"teams={ws.get('team_scope_mode')} "
                f"({len(ws.get('selected_team_ids') or [])} selected), "
                f"agents={ws.get('agent_scope_mode')} "
                f"({len(ws.get('selected_agent_ids') or [])} selected), "
                f"chief_of_staff={'on' if ws.get('include_chief_of_staff') else 'off'}"
            )
            teams = ws.get("teams") or []
            if teams:
                sel = set(ws.get("selected_team_ids") or [])
                print("  Teams:")
                for t in teams:
                    mark = "*" if t["id"] in sel else " "
                    print(f"    [{mark}] {t['name']} (id={t['id']}, {t['source']})")
            agents = ws.get("agents") or []
            if agents:
                sel_a = set(ws.get("selected_agent_ids") or [])
                print("  Standalone agents:")
                for a in agents:
                    mark = "*" if a["id"] in sel_a else " "
                    print(f"    [{mark}] {a['name']} (id={a['id']}, {a['source']})")


def _run_settings(root: Path, args: argparse.Namespace) -> int:
    from local_operator.guard import surface
    from local_operator.server.utils import desktop_guard as _dg

    json_mode = bool(getattr(args, "json_mode", False))
    can_answer = surface.host_can_answer()

    team_scope_mode = getattr(args, "team_scope_mode", None)
    team_ids = _parse_csv_ids(getattr(args, "teams", None))
    agent_scope_mode = getattr(args, "agent_scope_mode", None)
    agent_ids = _parse_csv_ids(getattr(args, "agents", None))
    cos_raw = getattr(args, "chief_of_staff", None)
    include_cos = None if cos_raw is None else (cos_raw == "on")
    pause_flag = bool(getattr(args, "pause", False))
    resume_flag = bool(getattr(args, "resume", False))

    has_scope_mutation = any(
        v is not None for v in (team_scope_mode, team_ids, agent_scope_mode, agent_ids, include_cos)
    )
    if not has_scope_mutation and not pause_flag and not resume_flag:
        return _emit_error(
            "Specify at least one setting flag (--team-scope, --teams, --agent-scope, "
            "--agents, --chief-of-staff, --pause, or --resume).",
            code="guard_empty_update",
            json_mode=json_mode,
        )

    # Person-only gate: refuse authority-increasing mutations from agent shells.
    if (has_scope_mutation or resume_flag) and not can_answer:
        return _emit_error(
            "Guard settings changes must be run directly by a person, not from an agent shell.",
            code="guard_answer_not_admitted",
            json_mode=json_mode,
        )

    if not surface.guard_available(root):
        return _emit_error(
            "Radient Guard is not available on this account.",
            code="guard_unavailable",
            json_mode=json_mode,
        )

    tenant_id = str(getattr(args, "tenant", "") or "").strip()
    if not tenant_id:
        orgs = surface.org_states(root)
        if len(orgs) == 1:
            tenant_id = orgs[0].tenant
        elif not orgs:
            return _emit_error(
                "No Radient Guard organization is active on this computer.",
                code="guard_org_unknown",
                json_mode=json_mode,
            )
        else:
            choices = ", ".join(o.tenant for o in orgs)
            return _emit_error(
                f"Multiple Guard organizations exist; pass --tenant ({choices}).",
                code="guard_tenant_required",
                json_mode=json_mode,
            )

    try:
        result: dict[str, Any]
        if has_scope_mutation:
            result = _dg.update_work_scope(
                root,
                tenant_id,
                team_ids,
                team_scope_mode=team_scope_mode,
                agent_scope_mode=agent_scope_mode,
                agent_ids=agent_ids,
                include_chief_of_staff=include_cos,
                can_answer=can_answer,
            )
        else:
            result = _dg.work_scope(root, tenant_id)
        if pause_flag:
            result = _dg.pause_work_scope(root, tenant_id)
        elif resume_flag:
            result = _dg.resume_work_scope(root, tenant_id, can_answer=can_answer)
    except _dg.GuardRefusal as exc:
        return _emit_error(exc.message, code=exc.code, json_mode=json_mode)

    if json_mode:
        print(json.dumps(result, sort_keys=True))
    else:
        paused_txt = "paused" if result.get("paused") else "active"
        print(
            f"Updated Radient Guard settings for {tenant_id} ({paused_txt}): "
            f"teams={result.get('team_scope_mode')} "
            f"({len(result.get('selected_team_ids') or [])} selected), "
            f"agents={result.get('agent_scope_mode')} "
            f"({len(result.get('selected_agent_ids') or [])} selected), "
            f"chief_of_staff={'on' if result.get('include_chief_of_staff') else 'off'}"
        )
    return 0


def main(args: argparse.Namespace, *, config_dir: Path | None = None) -> int:
    """Dispatch ``lop guard <status|check|settings>``."""

    from local_operator.paths import config_dir as resolve_config_dir

    root = Path(config_dir) if config_dir is not None else Path(resolve_config_dir())
    sub = getattr(args, "guard_command", None) or "status"
    json_mode = bool(getattr(args, "json_mode", False))

    if sub in ("status", "check"):
        payload = _build_status_payload(root, refresh=(sub == "check"))
        if json_mode:
            print(json.dumps(payload, sort_keys=True))
        else:
            _print_status_human(payload)
        return 0
    if sub == "settings":
        return _run_settings(root, args)
    return _emit_error(
        f"Unknown guard command: {sub}", code="guard_unknown_command", json_mode=json_mode
    )


__all__ = ["AGENT_SCOPE_CHOICES", "TEAM_SCOPE_CHOICES", "add_parser", "main"]
