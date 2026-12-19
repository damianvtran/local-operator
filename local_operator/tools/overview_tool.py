"""The deferred read-only ``overview`` tool: cross-session status in one call.

Provides a fast, strictly local, strictly read-only "lay of the land" across
open asks, pending approvals/gates, unread inbox notices, live projects (with
honest drift flags that never mislabel wake-armed streams as stale), live and
recently ended sessions, todos, wakes, monitors and cached PRs/MRs.

Deferred off the provider tools array by default (``tools/deferral.py``) so
sessions that never ask for a cross-session survey pay zero upfront schema
tokens, while remaining directly callable by name and discoverable through
``tool://overview``, deterministic per-turn ``<resource_recommendations>`` and
Aida's cadence check-in.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    ToolContext,
    ToolResult,
)
from local_operator.projects import ProjectStatus
from local_operator.tools.builtin import (
    _error,
    _guard,
    _text,
    _validation_error,
    identifier_text,
    spill_truncate,
)

logger = logging.getLogger(__name__)

_TOOL = "overview"

#: Soft character budget for the default ``focus="all"`` render so normal calls
#: fit comfortably under ``TOOL_OUTPUT_LIMIT_CHARS`` (8192) with zero spill.
_DEFAULT_ALL_BUDGET_CHARS = 7600

#: Hard cap on project rows shown in default ``focus="all"`` before pointing at
#: ``overview(focus='projects')``.
_DEFAULT_ALL_PROJECT_CAP = 16

#: Focus modes accepted by :class:`OverviewParams`.
OverviewFocus = Literal[
    "all",
    "needs",
    "projects",
    "sessions",
    "asks",
    "automation",
    "code_requests",
]


class OverviewParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    focus: OverviewFocus = Field(
        default="all",
        description=(
            "Section to inspect: 'all' (compact survey), 'needs', 'projects', "
            "'sessions', 'asks', 'automation', or 'code_requests'."
        ),
    )
    session: str | None = Field(
        default=None,
        description="Drill into one session id for its full verification card.",
    )
    status: ProjectStatus | None = Field(
        default=None,
        description="Filter projects to one exact status (with focus='all' or 'projects').",
    )
    include_paused: bool = Field(
        default=False,
        description="Include paused projects alongside live statuses (focus='all'/'projects').",
    )
    since_hours: int = Field(
        default=24,
        ge=1,
        le=720,
        description="Lookback window in hours for recently ended sessions and user requests.",
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Maximum rows per focused list (1-100).",
    )


_DESCRIPTION = (
    "Single-pass, read-only local status survey across open asks, pending gates, "
    "unread notices, live projects, running/stalled/wake-armed sessions, todos, "
    "monitors and cached PRs/MRs. Call overview() first for 'status of everything' "
    "or 'what needs attention', then drill into one focus or session='<id>'. "
    "Local stores only; verify cached PR/MR states live before claiming shipped."
)


def overview_available(_context: ToolContext) -> bool:
    """Whether a local config root can be resolved for read-only aggregation.

    Named capability predicate (``code_requests_available`` shape) so registry
    tests can control or verify it deterministically without requiring a
    per-session directory — ``overview`` aggregates across the whole store root.
    """
    try:
        from local_operator.paths import config_dir

        config_dir()
    except Exception:  # noqa: BLE001 — an unresolvable root means no local store
        return False
    return True


def build_overview_tool(context: ToolContext) -> AgentTool | None:
    """createIf: available whenever the local config root is resolvable."""
    if not overview_available(context):
        return None
    return AgentTool(
        name=_TOOL,
        label="Overview",
        description=_DESCRIPTION,
        parameters=OverviewParams.model_json_schema(),
        approval_tier="read",
        concurrency="shared",
        interruptible=True,
        execute=execute_overview,
    )


# ---------------------------------------------------------------------------
# Compact formatting helpers
# ---------------------------------------------------------------------------


def _clip(text: Any, max_chars: int) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max(1, max_chars - 1)].rstrip() + "…"


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    sec = int(abs(seconds))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m"
    if sec < 86400:
        hours = sec // 3600
        mins = (sec % 3600) // 60
        return f"{hours}h{mins:02d}m" if mins and hours < 10 else f"{hours}h"
    days = sec // 86400
    hours = (sec % 86400) // 3600
    return f"{days}d{hours}h" if hours and days < 7 else f"{days}d"


def _fmt_countdown(delta_s: float | None) -> str:
    if delta_s is None:
        return "no deadline"
    if delta_s < 0:
        return f"overdue {_fmt_duration(-delta_s)}"
    return f"in {_fmt_duration(delta_s)}"


def _id(context: ToolContext | None, value: str) -> str:
    return identifier_text(context, value) if value else ""


def _proj_tag(context: ToolContext | None, keys: list[str]) -> str:
    if not keys:
        return "UNLINKED"
    shown = [_id(context, k) for k in keys[:2]]
    extra = f" +{len(keys) - 2}" if len(keys) > 2 else ""
    return ",".join(shown) + extra


def _render_header(snapshot: dict[str, Any], context: ToolContext | None) -> list[str]:
    counts = snapshot["counts"]
    by_status = counts["projects_by_status"]
    live_breakdown = "/".join(
        f"{by_status.get(s, 0)} {s}"
        for s in ("planning", "active", "qa", "validation")
        if by_status.get(s, 0)
    )
    live_part = f"{counts['projects_live']} live" + (
        f" ({live_breakdown})" if live_breakdown else ""
    )
    page = counts.get("projects_page")
    page_suffix = ""
    if isinstance(page, dict) and page.get("beyond_page", 0) > 0:
        page_suffix = f" [page {page['loaded']}/{page['total_rows']}; {page['beyond_page']} older]"

    proj_line = (
        f"Projects: {live_part} · {counts['projects_paused']} paused · "
        f"{counts['projects_done']} done · {counts['projects_archived']} archived"
        f"{page_suffix}"
    )

    sess_bits = [f"{counts['sessions_live']} live"]
    live_detail: list[str] = []
    if counts["sessions_running"]:
        live_detail.append(f"{counts['sessions_running']} running")
    if counts["sessions_unlinked_live"]:
        live_detail.append(f"{counts['sessions_unlinked_live']} unlinked")
    if live_detail:
        sess_bits[0] += f" ({', '.join(live_detail)})"
    if counts["sessions_wedged"]:
        sess_bits.append(f"{counts['sessions_wedged']} wedged")
    sess_bits.append(f"{counts['sessions_ended_recent']} ended/{snapshot['since_hours']}h")

    auto_bits = [f"{counts['wake_sessions_armed']} wake"]
    mon_part = f"{counts['monitor_sessions_armed']} monitor"
    mon_warns: list[str] = []
    if counts["monitors_failing"]:
        mon_warns.append(f"{counts['monitors_failing']} failing")
    if counts["monitors_blind"]:
        mon_warns.append(f"{counts['monitors_blind']} blind")
    if counts["monitors_deferred"]:
        mon_warns.append(f"{counts['monitors_deferred']} deferred")
    if mon_warns:
        mon_part += f" ({', '.join(mon_warns)})"
    auto_bits.append(mon_part)

    needs_bits = [f"{counts['needs_total']} needs-you"]
    if counts["open_asks"]:
        needs_bits.append(f"{counts['open_asks']} asks")
    if counts["pending_approvals"]:
        needs_bits.append(f"{counts['pending_approvals']} gates")
    if counts["sessions_wedged"]:
        needs_bits.append(f"{counts['sessions_wedged']} wedged")
    if counts["errored_stalled"]:
        needs_bits.append(f"{counts['errored_stalled']} errored")
    if counts["unread_notices"]:
        needs_bits.append(f"{counts['unread_notices']} unread")

    summary_line = (
        f"Sessions: {', '.join(sess_bits)} | "
        f"Automation: {', '.join(auto_bits)} | "
        f"Attention: {', '.join(needs_bits)}"
    )

    lines = [
        f"## Overview — {snapshot['generated_utc']} · local store only",
        proj_line,
        summary_line,
        (
            "Scope: local stores only (remote peers: sessions(op='list', scope='remote')); "
            "PR/MR states are cached — verify live with code_requests(op='show', ref=...) "
            "before claiming merged/shipped; Team Bridge/Slack/email are not scanned here."
        ),
    ]
    errors = snapshot.get("errors") or {}
    if errors:
        err_bits = [f"{k}: {_clip(v, 60)}" for k, v in sorted(errors.items())]
        lines.append("Degraded: " + "; ".join(err_bits))
    return lines


def _format_ask_line(ask: dict[str, Any], context: ToolContext | None, *, q_len: int = 110) -> str:
    ask_id = _id(context, str(ask.get("ask_id") or ""))
    sid = _id(context, str(ask.get("session_id") or ""))
    title = _id(context, _clip(ask.get("session_title") or sid, 36))
    proj = _proj_tag(context, ask.get("projects") or [])
    age = _fmt_duration(ask.get("age_s")) + " ago" if ask.get("age_s") is not None else "age ?"
    deadline = _fmt_countdown(ask.get("remaining_s"))
    urgent = " URGENT" if ask.get("urgent") else ""
    qcount = int(ask.get("question_count") or 0)
    more_q = f" (+{qcount - 1}q)" if qcount > 1 else ""
    question = _clip(ask.get("question") or "(no question text)", q_len)
    return (
        f"- ASK{urgent} [{ask_id}] {age} ({deadline}) · {title} ({sid}) [{proj}]: "
        f'"{question}"{more_q}'
    )


def _render_needs_section(
    snapshot: dict[str, Any],
    context: ToolContext | None,
    *,
    notice_cap: int = 5,
    item_cap: int | None = None,
) -> list[str]:
    needs = snapshot["needs"]
    counts = snapshot["counts"]
    lines = [f"## Needs you now ({counts['needs_total']})"]

    asks = needs["asks"]
    approvals = needs["approvals"]
    wedged = needs["wedged"]
    errored = needs["errored_stalled"]
    notices = needs["notices"]
    low_unread = int(needs.get("low_unread_notices") or 0)

    if not (asks or approvals or wedged or errored or notices):
        if low_unread:
            lines.append(
                f"Nothing needs your attention right now (+{low_unread} low-priority unread)."
            )
        else:
            lines.append("Nothing needs your attention right now.")
        return lines

    in_needs_focus = snapshot.get("focus") == "needs"
    overflow_hint = "(raise limit up to 100)" if in_needs_focus else "— overview(focus='needs')"

    # Open asks
    ask_slice = asks[:item_cap] if item_cap is not None else asks
    for ask in ask_slice:
        lines.append(_format_ask_line(ask, context))
    if item_cap is not None and len(asks) > item_cap:
        lines.append(f"  … +{len(asks) - item_cap} more open asks — overview(focus='asks')")

    # Pending approvals / gates
    approval_slice = approvals[:item_cap] if item_cap is not None else approvals
    for gate in approval_slice:
        sid = _id(context, gate["session_id"])
        title = _id(context, _clip(gate.get("session_title") or sid, 36))
        proj = _proj_tag(context, gate.get("projects") or [])
        lines.append(f"- GATE [approval:{gate['claim']}] · {title} ({sid}) [{proj}]")
    if item_cap is not None and len(approvals) > item_cap:
        lines.append(f"  … +{len(approvals) - item_cap} more pending gates {overflow_hint}")

    # Wedged runtimes
    wedged_slice = wedged[:item_cap] if item_cap is not None else wedged
    for row in wedged_slice:
        sid = _id(context, row["session_id"])
        title = _id(context, _clip(row["title"], 36))
        proj = _proj_tag(context, row.get("unclosed_projects") or row.get("working_projects") or [])
        hb = _fmt_duration((row.get("runtime") or {}).get("heartbeat_age_s"))
        lines.append(f"- WEDGED (hb {hb} ago) · {title} ({sid}) [{proj}]")
    if item_cap is not None and len(wedged) > item_cap:
        lines.append(f"  … +{len(wedged) - item_cap} more wedged {overflow_hint}")

    # Errored-stalled runs
    err_slice = errored[:item_cap] if item_cap is not None else errored
    for row in err_slice:
        sid = _id(context, row["session_id"])
        title = _id(context, _clip(row["title"], 36))
        proj = _proj_tag(context, row.get("unclosed_projects") or row.get("working_projects") or [])
        age = _fmt_duration(row.get("age_s")) + " ago" if row.get("age_s") is not None else "recent"
        reason = _clip(row.get("reason") or "error", 90)
        todos = row.get("todos")
        todo_bit = ""
        if isinstance(todos, dict) and todos.get("total", 0) > 0:
            todo_bit = f" · todos {todos['open']}/{todos['total']}"
            if todos.get("blocked"):
                todo_bit += f" ({todos['blocked']} blocked)"
        lines.append(
            f'- ERRORED_STALLED ({age}, no wake) · {title} ({sid}) [{proj}] · "{reason}"{todo_bit}'
        )
    if item_cap is not None and len(errored) > item_cap:
        lines.append(f"  … +{len(errored) - item_cap} more errored {overflow_hint}")

    # Actionable unread inbox notices
    if notices:
        shown_notices = notices[:notice_cap]
        for notice in shown_notices:
            sid = _id(context, str(notice.get("session_id") or ""))
            prio = str(notice.get("priority") or "normal")
            ntitle = _clip(notice.get("title") or "(untitled)", 60)
            nexcerpt = _clip(notice.get("excerpt") or "", 80)
            age = (
                _fmt_duration(notice.get("age_s")) + " ago"
                if notice.get("age_s") is not None
                else ""
            )
            sid_part = f" ({sid})" if sid else ""
            exc_part = f': "{nexcerpt}"' if nexcerpt else ""
            age_part = f" {age}" if age else ""
            lines.append(f"- NOTICE [{prio}]{age_part}{sid_part} {ntitle}{exc_part}")
        remaining_actionable = max(0, int(counts["unread_notices"]) - len(shown_notices))
        if in_needs_focus:
            if remaining_actionable:
                low_part = f", +{low_unread} low" if low_unread else ""
                lines.append(
                    f"  … +{remaining_actionable} more unread (raise limit up to 100){low_part}"
                )
            elif low_unread:
                lines.append(f"  (+{low_unread} low-priority unread notices)")
        else:
            tail_bits: list[str] = []
            if remaining_actionable:
                tail_bits.append(f"+{remaining_actionable} more unread")
            if low_unread:
                tail_bits.append(f"+{low_unread} low")
            if tail_bits:
                lines.append(f"  ({', '.join(tail_bits)} — overview(focus='needs'))")
    elif low_unread:
        lines.append(f"  (+{low_unread} low-priority unread notices)")

    return lines


def _format_project_line(
    proj: dict[str, Any],
    context: ToolContext | None,
    *,
    progress_len: int = 85,
) -> str:
    # NEVER truncate the addressing key (`name`); only the display title may ellipsize.
    key = _id(context, str(proj["name"]))
    raw_title = str(proj.get("title") or "")
    if raw_title and raw_title != proj["name"]:
        identity = f"{_id(context, _clip(raw_title, 34))} ({key})"
    else:
        identity = key

    flags = proj.get("flags") or []
    badges: list[str] = [f"[{proj['status']}]"]
    if "errored_session" in flags:
        badges.append("ERRORED")
    if "unattended_stale" in flags:
        badges.append("STALE")
    elif "stale_while_running" in flags:
        running_n = int(proj.get("running_sessions") or 0)
        if running_n > 0:
            badges.append(f"STALE · {running_n} running")
        else:
            badges.append(f"STALE · {proj['live_sessions']} live")
    if "close_candidate" in flags:
        badges.append("CLOSE?")
    if "no_sessions" in flags:
        badges.append("NO SESSIONS")
    elif "no_live_session" in flags:
        badges.append("NO LIVE")

    parts = [f"- {identity} {' '.join(badges)}"]

    # Session & wake facts (crucial: wake-armed shows age + N wake, NEVER STALE).
    live_n = int(proj.get("live_sessions") or 0)
    wake_n = int(proj.get("wake_armed_sessions") or 0)
    work_n = len(proj.get("working_sessions") or ())
    sess_bits: list[str] = []
    if live_n:
        sess_bits.append(f"{live_n} live")
    if wake_n:
        sess_bits.append(f"{wake_n} wake")
    if not sess_bits:
        sess_bits.append(f"{work_n}s" if work_n else "0s")
    parts.append("/".join(sess_bits))

    ms_total = int(proj.get("milestones_total") or 0)
    if ms_total:
        parts.append(f"{proj.get('milestones_done', 0)}/{ms_total} ms")

    age = proj.get("progress_age_s")
    if age is not None:
        parts.append(_fmt_duration(age))
    elif proj.get("progress"):
        parts.append("age ?")
    else:
        parts.append("no progress")

    prog = _clip(proj.get("progress") or "", progress_len)
    if prog:
        parts.append(f'"{prog}"')
    return " · ".join(parts)


def _format_session_line(
    srec: dict[str, Any],
    context: ToolContext | None,
    *,
    since_hours: int,
    compact: bool = True,
) -> str:
    sid = _id(context, str(srec["session_id"]))
    title = _id(context, _clip(srec.get("title") or sid, 32 if compact else 48))
    disp = str(srec.get("disposition") or "idle_clean")
    proj = _proj_tag(context, srec.get("unclosed_projects") or srec.get("working_projects") or [])

    bits: list[str] = [f"- [{disp}] {title} ({sid})", proj]

    # Wake/monitor tag when waiting_wake or dormant
    wake_kind = srec.get("wake_kind")
    next_due_s = srec.get("next_wake_in_s")
    if disp == "waiting_wake" and wake_kind:
        due_str = f" {_fmt_countdown(next_due_s)}" if next_due_s is not None else ""
        bits.append(f"{wake_kind}{due_str}")

    # Active subagents/jobs for running rows
    if disp == "running":
        rt = srec.get("runtime") or {}
        run_bits: list[str] = []
        if rt.get("busy"):
            run_bits.append("busy")
        if (rt.get("subagents_running") or 0) > 0:
            run_bits.append(f"{rt['subagents_running']} sub")
        if (rt.get("jobs_running") or 0) > 0:
            run_bits.append(f"{rt['jobs_running']} jobs")
        if (rt.get("waiting_on") or 0) > 0:
            run_bits.append(f"wait {rt['waiting_on']}")
        if run_bits:
            bits.append("+".join(run_bits))

    # Last user request (excerpt if within since_hours, else age only)
    user_age = srec.get("last_user_age_s")
    user_text = _clip(srec.get("last_user_text") or "", 55 if compact else 100)
    if user_age is not None:
        if user_age <= since_hours * 3600 and user_text:
            bits.append(f'req {_fmt_duration(user_age)}: "{user_text}"')
        else:
            bits.append(f"last user {_fmt_duration(user_age)} ago")
    elif user_text:
        bits.append(f'req: "{user_text}"')

    # Todos + blocked reasons
    todos = srec.get("todos")
    if isinstance(todos, dict) and todos.get("total", 0) > 0:
        open_n = todos.get("open", 0)
        blocked_n = todos.get("blocked", 0)
        total_n = todos["total"]
        t_str = f"todos {open_n}/{total_n}"
        if blocked_n:
            reasons = todos.get("blocked_reasons") or []
            reason_bit = f": {_clip(reasons[0], 40)}" if reasons else ""
            t_str += f" ({blocked_n} blocked{reason_bit})"
        bits.append(t_str)

    # Cached PR/MR badge (first owned PR/MR)
    prs = srec.get("code_requests") or []
    if prs:
        pr = prs[0]
        ref = _id(context, str(pr.get("ref") or ""))
        st = str(pr.get("state") or "uncached")
        total_prs = max(len(prs), int(srec.get("code_requests_total") or 0))
        extra_pr = f" (+{total_prs - 1})" if total_prs > 1 else ""
        if pr.get("fetched_age_s") is not None:
            c_age = f"cached {_fmt_duration(pr['fetched_age_s'])}"
            ci_bit = f" CI:{pr['ci']}" if pr.get("ci") else ""
            bits.append(f"PR {ref} {st}{ci_bit} ({c_age}){extra_pr}")
        elif st == "uncached":
            bits.append(f"PR {ref} (uncached){extra_pr}")
        else:
            bits.append(f"PR {ref} {st} (uncached){extra_pr}")

    # Last outcome / completion excerpt (kept brief in compact mode)
    outcome_text = _clip(
        srec.get("failure_summary") or srec.get("last_completion_text") or "",
        60 if compact else 120,
    )
    if outcome_text:
        bits.append(f'last: "{outcome_text}"')

    return " · ".join(bits)


def _render_automation_rollup(snapshot: dict[str, Any], context: ToolContext | None) -> list[str]:
    counts = snapshot["counts"]
    auto = snapshot["automation"]
    lines = [
        f"## Automation ({counts['wake_sessions_armed']}/{counts['wake_sessions_total']} wake · "
        f"{counts['monitor_sessions_armed']}/{counts['monitor_sessions_total']} monitor sessions)"
    ]
    bits: list[str] = []
    nxt = auto.get("next_wake")
    if isinstance(nxt, dict):
        sid = _id(context, str(nxt["session_id"]))
        bits.append(f"next wake {_fmt_countdown(nxt.get('due_in_s'))} ({sid})")
    elif counts["wake_sessions_total"] == 0:
        bits.append("no wakes")
    if counts["wake_dormant_rows"]:
        bits.append(f"{counts['wake_dormant_rows']} dormant wake(s)")

    mon_bits: list[str] = []
    if counts["monitors_failing"]:
        mon_bits.append(f"{counts['monitors_failing']} failing")
    if counts["monitors_blind"]:
        mon_bits.append(f"{counts['monitors_blind']} blind")
    if counts["monitors_deferred"]:
        mon_bits.append(f"{counts['monitors_deferred']} deferred")
    if counts["monitors_dormant"]:
        mon_bits.append(f"{counts['monitors_dormant']} dormant")
    if mon_bits:
        bits.append("monitors: " + ", ".join(mon_bits))
    elif counts["monitor_sessions_total"] == 0:
        bits.append("no monitors")

    line = "; ".join(bits) + " — overview(focus='automation') for detail."
    lines.append(line)
    sample = auto.get("sample_monitor_failure")
    if isinstance(sample, dict) and sample.get("detail"):
        sid = _id(context, str(sample["session_id"]))
        lines.append(f"Sample monitor issue ({sid}): {_clip(sample['detail'], 120)}")
    return lines


def _is_visible_session(srec: dict[str, Any]) -> bool:
    """Exclude deleted/orphan sessions unless they hold a live operator ask or gate."""
    return bool(srec.get("exists") or srec.get("disposition") == "needs_attention")


def _render_next_section(snapshot: dict[str, Any], context: ToolContext | None) -> list[str]:
    sample_sid = "<id>"
    sample_proj = "<key>"
    sample_ref = "<ref>"
    needs = snapshot["needs"]
    if needs["asks"]:
        sample_sid = _id(context, str(needs["asks"][0]["session_id"]))
    elif snapshot["sessions"]["by_id"]:
        visible_sids = [
            sid for sid, srec in snapshot["sessions"]["by_id"].items() if _is_visible_session(srec)
        ]
        chosen_sid = visible_sids[0] if visible_sids else next(iter(snapshot["sessions"]["by_id"]))
        sample_sid = _id(context, chosen_sid)
    projs = snapshot["projects"]["needs_look"] or snapshot["projects"]["moving"]
    if projs:
        sample_proj = _id(context, str(projs[0]["name"]))
    crs = snapshot.get("code_requests") or []
    if crs:
        sample_ref = _id(context, str(crs[0]["ref"]))
    return [
        "## Next",
        (
            f"Drill down: overview(session='{sample_sid}') · "
            "overview(focus='needs'|'projects'|'sessions'|'asks'|'automation'|'code_requests') · "
            f"sessions(op='peek', session='{sample_sid}', digest=true) · "
            f"project(op='show', name='{sample_proj}') · "
            f"code_requests(op='show', ref='{sample_ref}')"
        ),
        (
            "Claim check: Opened/handed off ≠ merged/shipped/sent. Verify cached PR/MR "
            "live with code_requests(op='show', ref=...) and external sends in their "
            "channel before claiming done."
        ),
    ]


def _render_ended_summary_line(snapshot: dict[str, Any]) -> str:
    ended = snapshot["sessions"]["ended_recent"]
    hours = snapshot["since_hours"]
    if not ended:
        return f"Ended in {hours}h: none."
    by_kind: dict[str, int] = {}
    for row in ended:
        kind = str(row.get("outcome_kind") or "unknown")
        by_kind[kind] = by_kind.get(kind, 0) + 1
    parts = [f"{v} {k}" for k, v in sorted(by_kind.items(), key=lambda kv: (-kv[1], kv[0]))]
    return (
        f"Ended in {hours}h: {len(ended)} ({', '.join(parts)}); "
        "overview(focus='sessions') lists rows."
    )


def _render_all(snapshot: dict[str, Any], context: ToolContext | None) -> str:
    """Budget-aware default survey guaranteed to stay strictly under 8 KiB."""
    limit = int(snapshot["limit"])
    counts = snapshot["counts"]
    since_hours = int(snapshot["since_hours"])

    header_lines = _render_header(snapshot, context)
    auto_lines = _render_automation_rollup(snapshot, context)
    next_lines = _render_next_section(snapshot, context)

    # Measure fixed sections and progressively tighten needs caps when all five
    # attention streams are simultaneously heavy so focus="all" stays strictly
    # under TOOL_OUTPUT_LIMIT_CHARS (8192) with zero spill.
    cap_schedule = (
        (min(limit, 8), min(limit, 5)),
        (min(limit, 4), min(limit, 3)),
        (min(limit, 2), min(limit, 2)),
        (1, 1),
    )
    needs_lines: list[str] = []
    fixed_chars = 0
    for item_cap, notice_cap in cap_schedule:
        needs_lines = _render_needs_section(
            snapshot, context, notice_cap=notice_cap, item_cap=item_cap
        )
        fixed_blocks = [
            "\n".join(header_lines),
            "\n".join(needs_lines),
            "\n".join(auto_lines),
            "\n".join(next_lines),
        ]
        fixed_chars = sum(len(b) for b in fixed_blocks) + 12  # blank-line separators
        if _DEFAULT_ALL_BUDGET_CHARS - fixed_chars >= 1200:
            break
    remaining = max(0, _DEFAULT_ALL_BUDGET_CHARS - fixed_chars)

    # Candidate project rows (Needs a look first, then Moving)
    needs_look = snapshot["projects"]["needs_look"]
    moving = snapshot["projects"]["moving"]
    total_selected = int(snapshot["projects"]["total_selected"])
    proj_cap = min(limit, _DEFAULT_ALL_PROJECT_CAP)

    # Candidate session rows in priority groups with per-group caps so dozens of
    # cold drift subtasks never crowd out live Running or Waiting-wake sessions.
    # Exclude deleted/orphan sessions unless they carry a live ask/gate so
    # "Sessions & recent requests" never contradicts "Needs you now".
    visible_sessions = [s for s in snapshot["sessions"]["by_id"].values() if _is_visible_session(s)]
    sess_groups: list[tuple[str, list[dict[str, Any]], int]] = [
        (
            "Needs attention / errored",
            [
                s
                for s in visible_sessions
                if s["disposition"] in {"needs_attention", "errored_stalled"}
            ],
            5,
        ),
        ("Running", [s for s in visible_sessions if s["disposition"] == "running"], 8),
        (
            "Waiting wake",
            [s for s in visible_sessions if s["disposition"] == "waiting_wake"],
            5,
        ),
        (
            "Stalled / drift",
            [
                s
                for s in visible_sessions
                if s["disposition"] in {"stalled_idle", "drift"}
                or (s["disposition"] == "wake_dormant" and s.get("unclosed_projects"))
            ],
            5,
        ),
        (
            "Idle live, unarmed",
            [s for s in visible_sessions if s["disposition"] == "idle_live"],
            4,
        ),
    ]
    # Sort within each group deterministically: Waiting wake by soonest due,
    # others by freshest activity/user request.
    for gname, grows, _gcap in sess_groups:
        if gname == "Waiting wake":
            grows.sort(
                key=lambda s: (
                    not bool(s.get("runtime") and s["runtime"].get("state") == "live"),
                    s.get("next_due_at_ms") is None,
                    s.get("next_due_at_ms") if s.get("next_due_at_ms") is not None else 10**18,
                    s["session_id"],
                )
            )
        else:
            grows.sort(
                key=lambda s: (
                    s.get("last_user_age_s") is None,
                    s.get("last_user_age_s") if s.get("last_user_age_s") is not None else 1e12,
                    s.get("age_s") if s.get("age_s") is not None else 1e12,
                    s["session_id"],
                )
            )
    total_sess_candidates = sum(len(rows) for _, rows, _ in sess_groups)

    # Allocate budget dynamically between projects and sessions so whichever
    # section is lighter gives headroom to the other.
    proj_budget = int(remaining * (0.50 if total_sess_candidates > 0 else 0.85))
    sess_budget = remaining - proj_budget

    # Pack Projects section
    proj_lines: list[str] = []
    shown_proj = 0
    proj_used = 180  # heading + potential subheading + footer reserve
    needs_look_lines: list[str] = []
    moving_lines: list[str] = []

    for row in needs_look:
        if shown_proj >= proj_cap:
            break
        line = _format_project_line(row, context, progress_len=80)
        if proj_used + len(line) + 1 > proj_budget:
            break
        needs_look_lines.append(line)
        proj_used += len(line) + 1
        shown_proj += 1

    for row in moving:
        if shown_proj >= proj_cap:
            break
        line = _format_project_line(row, context, progress_len=75)
        if proj_used + len(line) + 1 > proj_budget:
            break
        moving_lines.append(line)
        proj_used += len(line) + 1
        shown_proj += 1

    # Give any unused project budget back to sessions
    sess_budget += max(0, proj_budget - proj_used)

    hidden_settled = counts["projects_done"] + counts["projects_archived"]
    status_label = snapshot.get("status_filter")
    if status_label:
        proj_heading = (
            f"## Projects [{status_label}] ({total_selected} matched · showing {shown_proj})"
        )
    else:
        paused_note = (
            f"{counts['projects_paused']} paused included"
            if snapshot.get("include_paused")
            else f"{counts['projects_paused']} paused"
        )
        proj_heading = (
            f"## In-flight projects ({counts['projects_live']} live · showing {shown_proj} · "
            f"{paused_note} · {hidden_settled} done/archived hidden)"
        )
    proj_lines.append(proj_heading)
    if not (needs_look_lines or moving_lines):
        if total_selected == 0:
            proj_lines.append("No matching projects.")
    else:
        if needs_look_lines:
            proj_lines.append(f"### Needs a look ({len(needs_look)})")
            proj_lines.extend(needs_look_lines)
        if moving_lines:
            proj_lines.append(f"### Moving ({len(moving)})")
            proj_lines.extend(moving_lines)
    more_proj = total_selected - shown_proj
    if more_proj > 0:
        next_limit = min(100, total_selected)
        if status_label:
            kind_label = f"{status_label} projects"
            cmd = f"overview(focus='projects', status='{status_label}', limit={next_limit})"
        elif snapshot.get("include_paused"):
            kind_label = "live/paused projects"
            cmd = f"overview(focus='projects', include_paused=True, limit={next_limit})"
        else:
            kind_label = "live projects"
            cmd = f"overview(focus='projects', limit={next_limit})"
        scope_tail = (
            f"lists all {total_selected}"
            if total_selected <= 100
            else f"lists up to 100 of {total_selected}"
        )
        proj_lines.append(f"… {more_proj} more {kind_label} — {cmd} {scope_tail}.")

    # Pack Sessions section
    ended_summary = _render_ended_summary_line(snapshot)
    sess_heading = (
        f"## Sessions & recent requests ({counts['sessions_live']} live · "
        f"{counts['sessions_unlinked_live']} unlinked · "
        f"{counts['sessions_ended_recent']} ended in {since_hours}h)"
    )
    sess_lines: list[str] = [sess_heading]
    sess_used = len(sess_heading) + len(ended_summary) + 120
    shown_sess = 0
    sess_cap = min(limit, 24)
    for gname, grows, gcap in sess_groups:
        if not grows or shown_sess >= sess_cap:
            continue
        group_heading = f"### {gname} ({len(grows)})"
        group_added: list[str] = []
        for srec in grows[:gcap]:
            if shown_sess >= sess_cap:
                break
            line = _format_session_line(srec, context, since_hours=since_hours, compact=True)
            extra = (len(group_heading) + 1) if not group_added else 0
            if sess_used + extra + len(line) + 1 > sess_budget:
                break
            group_added.append(line)
            sess_used += extra + len(line) + 1
            shown_sess += 1
        if group_added:
            sess_lines.append(group_heading)
            sess_lines.extend(group_added)

    if shown_sess == 0 and total_sess_candidates == 0:
        sess_lines.append("No active or stalled sessions.")
    more_sess = total_sess_candidates - shown_sess
    if more_sess > 0:
        sess_lines.append(
            f"… +{more_sess} more sessions — overview(focus='sessions', limit=50) lists all."
        )
    sess_lines.append(ended_summary)

    blocks = [
        "\n".join(header_lines),
        "\n".join(needs_lines),
        "\n".join(proj_lines),
        "\n".join(sess_lines),
        "\n".join(auto_lines),
        "\n".join(next_lines),
    ]
    return "\n\n".join(blocks)


def _render_focus_needs(snapshot: dict[str, Any], context: ToolContext | None) -> str:
    limit = int(snapshot["limit"])
    blocks = [
        "\n".join(_render_header(snapshot, context)),
        "\n".join(_render_needs_section(snapshot, context, notice_cap=limit, item_cap=limit)),
        "\n".join(_render_next_section(snapshot, context)),
    ]
    return "\n\n".join(blocks)


def _render_focus_asks(snapshot: dict[str, Any], context: ToolContext | None) -> str:
    limit = int(snapshot["limit"])
    asks = snapshot["needs"]["asks"]
    lines = [f"## Open asks ({len(asks)})"]
    if not asks:
        lines.append("No open asks.")
    else:
        for ask in asks[:limit]:
            lines.append(_format_ask_line(ask, context, q_len=240))
        if len(asks) > limit:
            lines.append(f"… +{len(asks) - limit} more open asks (raise limit up to 100).")
    return "\n\n".join(["\n".join(_render_header(snapshot, context)), "\n".join(lines)])


def _render_focus_projects(snapshot: dict[str, Any], context: ToolContext | None) -> str:
    limit = int(snapshot["limit"])
    needs_look = snapshot["projects"]["needs_look"]
    moving = snapshot["projects"]["moving"]
    total = int(snapshot["projects"]["total_selected"])
    counts = snapshot["counts"]
    status_filter = snapshot.get("status_filter")

    if status_filter:
        heading = f"## Projects [{status_filter}] ({total} matched · limit {limit})"
    else:
        heading = (
            f"## Projects ({counts['projects_live']} live · {counts['projects_paused']} paused · "
            f"{counts['projects_done']} done · {counts['projects_archived']} archived · "
            f"showing up to {limit} of {total})"
        )
    lines = [heading]
    shown = 0
    if needs_look:
        sub = needs_look[: max(0, limit - shown)]
        if sub:
            lines.append(f"### Needs a look ({len(needs_look)})")
            for p in sub:
                lines.append(_format_project_line(p, context, progress_len=120))
            shown += len(sub)
    if moving and shown < limit:
        sub = moving[: max(0, limit - shown)]
        if sub:
            lines.append(f"### Moving ({len(moving)})")
            for p in sub:
                lines.append(_format_project_line(p, context, progress_len=120))
            shown += len(sub)
    if shown == 0:
        lines.append("No projects match this filter.")
    elif total > shown:
        lines.append(
            f"… {total - shown} more projects — pass limit={min(100, total)} or status='...'."
        )
    return "\n\n".join(["\n".join(_render_header(snapshot, context)), "\n".join(lines)])


def _render_focus_sessions(snapshot: dict[str, Any], context: ToolContext | None) -> str:
    limit = int(snapshot["limit"])
    since_hours = int(snapshot["since_hours"])
    by_id = snapshot["sessions"]["by_id"]
    ended = snapshot["sessions"]["ended_recent"]

    order = {
        "needs_attention": 0,
        "errored_stalled": 1,
        "running": 2,
        "stalled_idle": 3,
        "drift": 4,
        "waiting_wake": 5,
        "wake_dormant": 6,
        "idle_live": 7,
        "idle_clean": 8,
    }
    active_rows = sorted(
        (s for s in by_id.values() if _is_visible_session(s) and s["disposition"] != "idle_clean"),
        key=lambda s: (
            order.get(s["disposition"], 9),
            s.get("last_user_age_s") is None,
            s.get("last_user_age_s") if s.get("last_user_age_s") is not None else 1e12,
            s["session_id"],
        ),
    )

    lines = [f"## Active & notable sessions ({len(active_rows)})"]
    if not active_rows:
        lines.append("No live, wake-armed, stalled, or drifting sessions.")
    else:
        for srec in active_rows[:limit]:
            lines.append(
                _format_session_line(srec, context, since_hours=since_hours, compact=False)
            )
        if len(active_rows) > limit:
            lines.append(f"… +{len(active_rows) - limit} more (raise limit up to 100).")

    end_lines = [f"## Ended in last {since_hours}h ({len(ended)})"]
    if not ended:
        end_lines.append("None.")
    else:
        for row in ended[:limit]:
            sid = _id(context, str(row["session_id"]))
            title = _id(context, _clip(row.get("title") or sid, 42))
            proj = _proj_tag(
                context, row.get("unclosed_projects") or row.get("working_projects") or []
            )
            age = _fmt_duration(row.get("age_s")) + " ago" if row.get("age_s") is not None else "?"
            kind = row.get("outcome_kind") or "unknown"
            disp = row.get("disposition") or "idle_clean"
            exc = _clip(row.get("last_completion_text") or "", 90)
            exc_part = f' · "{exc}"' if exc else ""
            end_lines.append(f"- [{kind}/{disp}] {age} · {title} ({sid}) [{proj}]{exc_part}")
        if len(ended) > limit:
            end_lines.append(f"… +{len(ended) - limit} more ended sessions.")

    return "\n\n".join(
        ["\n".join(_render_header(snapshot, context)), "\n".join(lines), "\n".join(end_lines)]
    )


def _render_focus_automation(snapshot: dict[str, Any], context: ToolContext | None) -> str:
    limit = int(snapshot["limit"])
    auto = snapshot["automation"]
    by_id = snapshot["sessions"]["by_id"]
    now_ms = int(snapshot["generated_at"] * 1000)

    wake_lines = [f"## Wakes ({len(auto['wakes'])} sessions)"]
    if not auto["wakes"]:
        wake_lines.append("No scheduled wakes.")
    else:
        items = sorted(
            auto["wakes"].items(),
            key=lambda kv: (kv[1]["armed_count"] == 0, kv[1]["next_due_at_ms"] or 10**18, kv[0]),
        )
        for sid, info in items[:limit]:
            title = _id(context, _clip((by_id.get(sid) or {}).get("title") or sid, 36))
            due_s = (
                (info["next_due_at_ms"] - now_ms) / 1000.0
                if info.get("next_due_at_ms") is not None
                else None
            )
            state = "HELD" if info.get("held") else f"{info['armed_count']} armed"
            if info.get("dormant_count"):
                state += f", {info['dormant_count']} dormant"
            due_part = f" · next {_fmt_countdown(due_s)}" if due_s is not None else ""
            sample_msg = ""
            if info.get("rows"):
                sample_msg = f' · "{_clip(info["rows"][0].get("message") or "", 70)}"'
            wake_lines.append(f"- {title} ({_id(context, sid)}) · {state}{due_part}{sample_msg}")
        if len(items) > limit:
            wake_lines.append(f"… +{len(items) - limit} more wake sessions.")

    mon_lines = [f"## Monitors ({len(auto['monitors'])} sessions)"]
    if not auto["monitors"]:
        mon_lines.append("No configured monitors.")
    else:
        items = sorted(
            auto["monitors"].items(),
            key=lambda kv: (
                kv[1]["failing_count"] == 0 and kv[1]["blind_count"] == 0,
                kv[1]["armed_count"] == 0,
                kv[1]["next_due_at_ms"] or 10**18,
                kv[0],
            ),
        )
        for sid, info in items[:limit]:
            title = _id(context, _clip((by_id.get(sid) or {}).get("title") or sid, 36))
            bits = [f"{info['armed_count']} armed"]
            if info.get("failing_count"):
                bits.append(f"{info['failing_count']} FAILING")
            if info.get("blind_count"):
                bits.append(f"{info['blind_count']} BLIND")
            if info.get("deferred_count"):
                bits.append(f"{info['deferred_count']} deferred")
            if info.get("dormant_count"):
                bits.append(f"{info['dormant_count']} dormant")
            fail = f" · {_clip(info['first_failure'], 90)}" if info.get("first_failure") else ""
            mon_lines.append(f"- {title} ({_id(context, sid)}) · {', '.join(bits)}{fail}")
        if len(items) > limit:
            mon_lines.append(f"… +{len(items) - limit} more monitor sessions.")

    return "\n\n".join(
        ["\n".join(_render_header(snapshot, context)), "\n".join(wake_lines), "\n".join(mon_lines)]
    )


def _render_focus_code_requests(snapshot: dict[str, Any], context: ToolContext | None) -> str:
    limit = int(snapshot["limit"])
    rows = snapshot.get("code_requests") or []
    lines = [
        f"## Cached PRs / MRs ({len(rows)} rows · cache-only — "
        "verify live with code_requests(op='show', ref=...))"
    ]
    if not rows:
        lines.append("No owned/acted PRs or MRs found in local session ledgers.")
    else:
        for row in rows[:limit]:
            ref = _id(context, str(row.get("ref") or ""))
            sid = _id(context, str(row.get("session_id") or ""))
            st = str(row.get("state") or "uncached")
            rel = str(row.get("relation") or "")
            ci = f" · CI {row['ci']}" if row.get("ci") else ""
            stale = " · STALE" if row.get("stale") else ""
            age = (
                f"cached {_fmt_duration(row['fetched_age_s'])} ago"
                if row.get("fetched_age_s") is not None
                else "uncached"
            )
            title = f' · "{_clip(row["title"], 60)}"' if row.get("title") else ""
            url = f" · {row['url']}" if row.get("url") else ""
            lines.append(f"- {ref} [{st}/{rel}]{ci}{stale} ({age}) · session {sid}{title}{url}")
        if len(rows) > limit:
            lines.append(f"… +{len(rows) - limit} more cached PR/MR rows.")
    return "\n\n".join(["\n".join(_render_header(snapshot, context)), "\n".join(lines)])


def _render_session_detail(snapshot: dict[str, Any], context: ToolContext | None) -> str:
    detail = snapshot["session_detail"]
    sid = _id(context, str(detail["session_id"]))
    title = _id(context, str(detail.get("title") or sid))
    disp = str(detail.get("disposition") or "idle_clean")
    lines = [
        f"## Session overview — {title} ({sid})",
        f"Generated: {snapshot['generated_utc']} · local store only",
        f"Disposition: {disp}"
        + (
            f" ({', '.join(detail['attention_reasons'])})"
            if detail.get("attention_reasons")
            else ""
        ),
    ]

    rt = detail.get("runtime")
    if isinstance(rt, dict):
        rt_bits = [
            f"state={rt['state']}",
            f"pid={rt['pid']}",
            f"busy={rt['busy']}",
            f"hb {_fmt_duration(rt.get('heartbeat_age_s'))} ago",
        ]
        if rt.get("model_label"):
            rt_bits.append(f"model={rt['model_label']}")
        if (rt.get("subagents_running") or 0) > 0:
            rt_bits.append(f"subagents={rt['subagents_running']}")
        if (rt.get("jobs_running") or 0) > 0:
            rt_bits.append(f"jobs={rt['jobs_running']}")
        if (rt.get("waiting_on") or 0) > 0:
            rt_bits.append(f"waiting_on={rt['waiting_on']}")
        if rt.get("pending_claim"):
            rt_bits.append(f"pending={rt['pending_claim']}")
        lines.append("Runtime: " + " · ".join(rt_bits))
        if rt.get("cwd"):
            lines.append(f"CWD: {rt['cwd']}")
    else:
        lines.append("Runtime: cold (no live process)")

    att = detail.get("attention")
    if isinstance(att, dict) and att.get("kind"):
        att_bits = [f"outcome={att['kind']}"]
        if att.get("cause"):
            att_bits.append(f"cause={att['cause']}")
        if att.get("reason"):
            att_bits.append(f'reason="{_clip(att["reason"], 140)}"')
        lines.append("Attention: " + " · ".join(att_bits))

    # Linked projects
    linked = detail.get("linked_projects") or []
    lines.append(f"\n### Linked projects ({len(linked)})")
    if not linked:
        lines.append("UNLINKED (no project row links this session).")
    else:
        for proj in linked:
            key = _id(context, str(proj["name"]))
            ptitle = _id(context, str(proj.get("title") or ""))
            ident = f"{ptitle} ({key})" if ptitle and ptitle != proj["name"] else key
            ms = proj.get("milestones") or []
            ms_done = sum(1 for m in ms if m.get("completed_at"))
            ms_bit = f" · milestones {ms_done}/{len(ms)}" if ms else ""
            age_bit = (
                f" ({_fmt_duration(proj['progress_age_s'])} ago)"
                if proj.get("progress_age_s") is not None
                else ""
            )
            prog = _clip(proj.get("progress") or "—", 160)
            lines.append(
                f"- {ident} [{proj['status']}/{proj['role']}]{ms_bit} · progress{age_bit}: {prog}"
            )

    # Open asks & unread notices
    asks = detail.get("asks") or []
    if asks:
        lines.append(f"\n### Open asks ({len(asks)})")
        for ask in asks:
            lines.append(_format_ask_line(ask, context, q_len=240))
    notices = detail.get("notices") or []
    if notices:
        lines.append(f"\n### Unread notices ({len(notices)})")
        for n in notices:
            lines.append(
                f'- [{n["priority"]}] {_clip(n["title"], 80)}: "{_clip(n["excerpt"], 120)}"'
            )

    # Wakes & monitors
    wake = detail.get("wakes")
    mon = detail.get("monitors")
    if wake or mon:
        lines.append("\n### Automation")
        if wake:
            state = "HELD" if wake.get("held") else f"{wake['armed_count']} armed"
            lines.append(f"- Wakes: {state}, {wake['dormant_count']} dormant")
            for r in (wake.get("rows") or [])[:8]:
                w_state = "armed" if r.get("armed") else "dormant"
                wid = _id(context, str(r.get("id") or ""))
                lines.append(f'  - [{wid}] {w_state}: "{_clip(r.get("message") or "", 100)}"')
        if mon:
            lines.append(
                f"- Monitors: {mon['armed_count']} armed, {mon['failing_count']} failing, "
                f"{mon['blind_count']} blind, {mon['deferred_count']} deferred, "
                f"{mon['dormant_count']} dormant"
            )
            for r in (mon.get("rows") or [])[:8]:
                m_state = str(r.get("state") or "unknown")
                note = f" — {_clip(r['health'], 100)}" if r.get("health") else ""
                mid = _id(context, str(r.get("id") or ""))
                mname = _id(context, str(r.get("name") or r.get("tool") or ""))
                lines.append(f"  - [{mid}] {mname} ({m_state}){note}")

    # Todos (up to 15 open/blocked with reasons)
    todos = detail.get("todos")
    if isinstance(todos, dict):
        lines.append(
            f"\n### Todos ({todos['open']} open · {todos['blocked']} blocked · "
            f"{todos['done']} done · {todos['dropped']} dropped · {todos['total']} total)"
        )
        open_items = todos.get("open_items") or []
        if open_items:
            for item in open_items:
                phase = f"[{item['phase']}] " if item.get("phase") else ""
                reason = f" — blocked: {_clip(item['reason'], 120)}" if item.get("reason") else ""
                lines.append(f"- ({item['status']}) {phase}{_clip(item['text'], 120)}{reason}")
        else:
            lines.append("No open or blocked todos.")

    # Subagents
    sub = detail.get("subagents")
    if isinstance(sub, dict):
        names = ", ".join(str(n) for n in (sub.get("names") or [])[:5])
        lines.append(
            f"\n### Subagents ({sub.get('running', 0)} running · {sub.get('settled', 0)} settled)"
            + (f": {names}" if names else "")
        )

    # Cached PRs / MRs
    crs = detail.get("code_requests") or []
    if crs:
        lines.append(
            f"\n### Cached PRs / MRs ({len(crs)} · "
            "verify live with code_requests(op='show', ref=...))"
        )
        for pr in crs:
            ref = _id(context, str(pr["ref"]))
            age = (
                f"cached {_fmt_duration(pr['fetched_age_s'])} ago"
                if pr.get("fetched_age_s") is not None
                else "uncached"
            )
            ci = f" · CI {pr['ci']}" if pr.get("ci") else ""
            stale = " · STALE" if pr.get("stale") else ""
            url = f" · {pr['url']}" if pr.get("url") else ""
            lines.append(f"- {ref} [{pr['state']}/{pr['relation']}]{ci}{stale} ({age}){url}")

    # Last user request & assistant answer
    lines.append("\n### Latest exchange")
    if detail.get("last_user_text") or detail.get("last_user_age_s") is not None:
        uage = (
            f"{_fmt_duration(detail['last_user_age_s'])} ago"
            if detail.get("last_user_age_s") is not None
            else "time ?"
        )
        lines.append(f'User ({uage}): "{_clip(detail.get("last_user_text") or "(no text)", 240)}"')
    else:
        lines.append("User: (not indexed / unavailable)")
    if detail.get("last_completion_text"):
        lines.append(f'Assistant: "{_clip(detail["last_completion_text"], 280)}"')
    if detail.get("failure_summary"):
        lines.append(f'Failure summary: "{_clip(detail["failure_summary"], 280)}"')

    lines.append(
        f"\nNext: sessions(op='peek', session='{sid}', digest=true) for full transcript context; "
        "verify cached PR/MR states live with code_requests(op='show', ref=...)."
    )
    return "\n".join(lines)


def render_overview(snapshot: dict[str, Any], context: ToolContext | None = None) -> str:
    """Render a :func:`collect_overview` snapshot to compact scannable markdown."""
    if snapshot.get("session_filter"):
        return _render_session_detail(snapshot, context)
    focus = snapshot.get("focus") or "all"
    if focus == "needs":
        return _render_focus_needs(snapshot, context)
    if focus == "asks":
        return _render_focus_asks(snapshot, context)
    if focus == "projects":
        return _render_focus_projects(snapshot, context)
    if focus == "sessions":
        return _render_focus_sessions(snapshot, context)
    if focus == "automation":
        return _render_focus_automation(snapshot, context)
    if focus == "code_requests":
        return _render_focus_code_requests(snapshot, context)
    return _render_all(snapshot, context)


def _config_dir() -> Any:
    from local_operator.paths import config_dir

    return config_dir()


@_guard(_TOOL)
async def execute_overview(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None = None,
    on_update: Callable[[AgentToolUpdate], None] | None = None,
    context: ToolContext | None = None,
) -> ToolResult:
    """Run the read-only local overview aggregator and render a compact report."""
    try:
        params = OverviewParams(**args)
    except ValidationError as exc:
        return _validation_error(tool_call_id, _TOOL, exc)

    session_id = (params.session or "").strip() or None
    if session_id is not None:
        if params.focus != "all" or params.status is not None or params.include_paused:
            return _error(
                tool_call_id,
                _TOOL,
                "session drill-down cannot be combined with focus, status, or "
                "include_paused — pass session='<id>' alone to inspect one session.",
            )
    else:
        if params.status is not None and params.focus not in {"all", "projects"}:
            return _error(
                tool_call_id,
                _TOOL,
                "status filters projects and only applies when focus is 'all' or 'projects'.",
            )
        if params.include_paused and params.focus not in {"all", "projects"}:
            return _error(
                tool_call_id,
                _TOOL,
                "include_paused filters projects and only applies when focus is "
                "'all' or 'projects'.",
            )

    # Lazy import keeps overview.py (and every store it touches) off the
    # startup/import-graph path until a session actually invokes the tool.
    from local_operator.overview import collect_overview

    root = _config_dir()
    project_registry = getattr(context, "project_registry", None) if context else None
    snapshot = await asyncio.to_thread(
        collect_overview,
        root,
        focus=params.focus,
        session=session_id,
        status=params.status,
        include_paused=params.include_paused,
        since_hours=params.since_hours,
        limit=params.limit,
        project_registry=project_registry,
    )

    if session_id is not None and snapshot.get("session_detail") is None:
        return _error(
            tool_call_id,
            _TOOL,
            f"session {_id(context, session_id)!r} was not found in local stores "
            "(try overview(focus='sessions') or sessions(op='list', scope='all')).",
        )

    body = render_overview(snapshot, context)
    rendered, spill = spill_truncate(body, _TOOL, context)
    details: dict[str, Any] = {
        "focus": snapshot["focus"],
        "session": snapshot["session_filter"],
        "generated_at": snapshot["generated_at"],
        "counts": snapshot["counts"],
        "errors": snapshot["errors"],
    }
    if spill:
        details.update(spill)
    return _text(tool_call_id, _TOOL, rendered, details=details)


__all__ = [
    "OverviewFocus",
    "OverviewParams",
    "build_overview_tool",
    "execute_overview",
    "overview_available",
    "render_overview",
]
