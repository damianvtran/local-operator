"""Conversation door for proposals; authority is always the host callback.

Deferred by default: filing receipts name this tool, so its schema need not tax
sessions that never edit profiles. It never accepts an authority flag on wire.
"""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from local_operator.harness.types import AgentTool, ToolContext
from local_operator.tools.builtin import _error, _text, _validation_error

_ProposalId = Annotated[str, Field(pattern=r"^pp_[0-9a-f]{16}$")]


class ProfileProposalParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["list", "show", "apply", "reject", "withdraw"]
    id: str | None = None
    ids: list[_ProposalId] | None = Field(default=None, min_length=1, max_length=50)
    name: str | None = None

    @model_validator(mode="after")
    def _exactly_one_selector(self) -> "ProfileProposalParams":
        if self.op == "list":
            if self.id is not None or self.ids is not None:
                raise ValueError("op=list takes neither id nor ids")
        elif (self.id is None) == (self.ids is None):
            raise ValueError("exactly one of id or ids is required")
        if self.ids is not None:
            # Dedupe preserving order (a repeated id is one proposal to decide).
            self.ids = list(dict.fromkeys(self.ids))
        return self


async def _schedule_reconcile(context: ToolContext) -> None:
    """Ask the host runtime to settle sibling gates/asks now (non-blocking)."""
    hook = context.reconcile_profile_proposals
    if hook is None:
        return
    try:
        await hook()
    except Exception:  # noqa: BLE001 — reconciliation is best-effort after commit
        return


def _applied_line(record: dict[str, Any], result: dict[str, Any]) -> str:
    fields = ", ".join(record.get("fields") or [])
    text = f"Applied {record['id']} to {record['kind']} {record['name']!r} ({fields})."
    backup = result.get("backup_id")
    if backup:
        text += f" Backup {backup}; revert with {record['kind']} op=revert backup_id={backup}."
    elif record["kind"] == "skill":
        # Skills have no op=revert: the skill storage keeps the previous
        # bytes in hub/backups, as a direct ``skill`` tool edit does.
        text += " The previous version is kept in the profile's hub/backups folder."
    return text


def _already_applied_line(record: dict[str, Any]) -> str:
    fields = ", ".join(record.get("fields") or [])
    return (
        f"Applied proposal {record['id']} to {record['kind']} {record['name']!r} "
        f"({fields}) (already approved)."
    )


async def execute_profile_proposal(tool_call_id, args, signal=None, on_update=None, context=None):
    from local_operator import profile_proposals as P
    from local_operator.tools.agent_tool import PROPOSAL_ASK_GUIDANCE

    try:
        params = ProfileProposalParams(**args)
    except ValidationError as exc:
        return _validation_error(tool_call_id, "profile_proposal", exc)
    registry = (context.agent_registry or context.team_registry) if context else None
    if context is None or registry is None:
        return _error(tool_call_id, "profile_proposal", "No profile store is attached.")
    root = Path(registry.config_dir)
    # Named in errors raised after the record is read ("Agents → marketer"):
    # apply/reject/withdraw carry only an id, so ``params.name`` is usually empty.
    target_name = params.name or "the profile"
    single = params.id is not None
    try:
        if params.op == "list":
            rows = P.list_proposals(root, name=params.name)
            return _text(
                tool_call_id,
                "profile_proposal",
                "\n".join(
                    f"{r['id']}: {r['kind']} {r['name']!r} ({', '.join(r['fields'])}); "
                    f"review in Agents → {r['name']}."
                    for r in rows
                )
                or "No pending profile proposals.",
                details={"proposals": [P.summary(r) for r in rows]},
            )
        ids = [params.id] if params.id is not None and params.id else list(params.ids or [])
        initial = {pid: P.stored_record(root, pid) for pid in ids}
        missing_ids = [pid for pid in ids if initial[pid] is None]
        missing_note = (
            f" Skipped unknown proposal id(s): {', '.join(missing_ids)}." if missing_ids else ""
        )
        if missing_ids and not any(rec is not None for rec in initial.values()):
            return _error(
                tool_call_id,
                "profile_proposal",
                f"Proposal not found: {', '.join(missing_ids)}.",
            )
        if single:
            first = initial[ids[0]] or {}
            target_name = str(first.get("name") or target_name)

        if params.op == "show":
            if single:
                proposal = P.get(root, ids[0]) or initial[ids[0]]
                assert proposal is not None
                if context.decide_profile_proposal:
                    await context.decide_profile_proposal(ids[0], "show")
                from local_operator.profile_text_edits import stats_heading

                detail = P.detail(root, proposal)
                # Long-text fields carry the canonical whole-field counts (the same
                # ``field_line_stats`` the write receipt uses) and go LAST, which is
                # how ``profile_diff_summary`` keeps their bodies out of the count.
                long_text = {"instructions", "project"}
                rows = sorted(detail["changes"], key=lambda c: c["field"] in long_text)
                diff = "\n".join(
                    (
                        stats_heading(c["field"], c["before_text"], c["after_text"])
                        if c["field"] in long_text
                        else c["label"]
                    )
                    + ":\n"
                    + "\n".join(
                        difflib.unified_diff(
                            c["before_text"].splitlines(),
                            c["after_text"].splitlines(),
                            fromfile="before",
                            tofile="after",
                            lineterm="",
                        )
                    )
                    for c in rows
                )
                summary = "\n".join(
                    P.summary_line(item) for item in P.summarize_changes(detail["changes"])
                )
                return _text(
                    tool_call_id,
                    "profile_proposal",
                    f"{ids[0]}: {proposal['state']}. Agents → {proposal['name']}\n"
                    + summary
                    + f"\n{PROPOSAL_ASK_GUIDANCE.format(pid=ids[0])}",
                    details={
                        "proposal_id": ids[0],
                        "profile_kind": proposal["kind"],
                        "profile_name": proposal["name"],
                        "state": proposal["state"],
                        "fields": proposal["fields"],
                        "diff": diff.splitlines(),
                    },
                )
            blocks: list[str] = []
            found_summaries: list[dict[str, Any]] = []
            for pid in ids:
                rec = initial.get(pid)
                if rec is None:
                    blocks.append(f"{pid}: not found.")
                    continue
                if context.decide_profile_proposal:
                    await context.decide_profile_proposal(pid, "show")
                rows = P.detail(root, rec)["changes"]
                summary = "\n".join(P.summary_line(item) for item in P.summarize_changes(rows))
                blocks.append(f"{pid}: {rec['state']}. Agents → {rec['name']}\n{summary}")
                found_summaries.append(P.summary(rec))
            return _text(
                tool_call_id,
                "profile_proposal",
                "\n\n".join(blocks) + f"\n{PROPOSAL_ASK_GUIDANCE.format(pid=', '.join(ids))}",
                details={"proposals": found_summaries},
            )

        if missing_ids:
            # MINOR-1: unknown ids never abort valid siblings; the card and
            # mutation target only existing ids and skipped ones are named.
            ids = [pid for pid in ids if initial.get(pid) is not None]

        decide_one = context.decide_profile_proposal
        decide_many = context.decide_profile_proposals
        sid = context.session_id or "hostless"
        dismissing = params.op in {"reject", "withdraw"}

        async def _decide(action: str) -> str:
            if single:
                return (
                    await decide_one(ids[0], action)
                    if decide_one
                    else ("autonomous" if dismissing else "refused")
                )
            if decide_many is not None:
                return await decide_many(ids, action)
            if decide_one:
                verdicts = [await decide_one(pid, action) for pid in ids]
                if len(set(verdicts)) == 1:
                    return verdicts[0]
                return (
                    "granted"
                    if all(v in {"granted", "card", "autonomous"} for v in verdicts)
                    else "refused"
                )
            return "autonomous" if dismissing else "refused"

        decision = await _decide(params.op)

        def _summaries_for(pids: list[str]) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for pid in pids:
                rec = P.stored_record(root, pid)
                if rec is not None:
                    rows.append(P.summary(rec))
            return rows

        if decision not in {"granted", "card", "autonomous"}:
            if dismissing:
                verb = "withdrawn" if params.op == "withdraw" else "rejected"
                where = (
                    f"Agents → {target_name}" if single else "Agents → Waiting for your approval"
                )
                return _error(
                    tool_call_id,
                    "profile_proposal",
                    f"Not {verb}: the host declined to dismiss this proposal. "
                    f"The user can still review it in {where}." + missing_note,
                )
            if decision == "denied":
                # EXPLICIT human card Deny ONLY: reject still-pending proposals
                # in the store so Agents and chat converge. Timeouts/aborts
                # never reach here (they return "refused" below).
                current = {pid: P.stored_record(root, pid) for pid in ids}
                still_pending = []
                for pid in ids:
                    rec = current.get(pid)
                    if rec is not None and rec.get("state") == P.STATE_PENDING:
                        still_pending.append(pid)
                rejected_ids: list[str] = []
                notes: list[str] = []
                if still_pending:
                    rejected = P.mutate_many(
                        root,
                        [
                            {
                                "proposal_id": pid,
                                "action": "reject",
                                "note": "Denied in conversation",
                            }
                            for pid in still_pending
                        ],
                        actor=f"conversation:{sid}",
                    )
                    for item in rejected:
                        if item["ok"]:
                            rejected_ids.append(item["proposal_id"])
                        else:
                            err = item.get("error") or {}
                            notes.append(
                                f"{item['proposal_id']} not rejected ({err.get('code', 'error')})."
                            )
                for pid in ids:
                    rec = current.get(pid)
                    if (
                        rec is not None
                        and rec.get("state") == P.STATE_ACCEPTED
                        and pid not in rejected_ids
                    ):
                        notes.append(f"{pid} was already applied before this denial.")
                await _schedule_reconcile(context)
                if rejected_ids:
                    text = (
                        f"Denied proposal(s) {', '.join(rejected_ids)}; rejected and "
                        "profiles unchanged."
                    )
                else:
                    text = "Not applied: no pending proposals were denied; profiles unchanged."
                if notes:
                    text += " " + " ".join(notes)
                text += missing_note
                return _text(
                    tool_call_id,
                    "profile_proposal",
                    text,
                    details={"rejected": rejected_ids, "proposals": _summaries_for(ids)},
                )
            # "refused" (timeout/abort/unavailable/child): never a human denial,
            # so NEVER reject in store — leave still-pending proposals pending.
            # If another surface decided them meanwhile, report stored truth.
            current = {pid: P.stored_record(root, pid) for pid in ids}
            undecided = []
            for pid in ids:
                rec = current.get(pid)
                if rec is None or rec.get("state") == P.STATE_PENDING:
                    undecided.append(pid)
            if not undecided:
                lines: list[str] = []
                for pid in ids:
                    rec = current[pid]
                    if rec is not None and rec.get("state") == P.STATE_ACCEPTED:
                        lines.append(_already_applied_line(rec))
                    elif rec is not None:
                        lines.append(
                            f"Not applied {pid}: already {rec.get('state')}; "
                            "nothing applied by this call."
                        )
                    else:
                        lines.append(f"Not applied {pid}: proposal not found.")
                return _text(
                    tool_call_id,
                    "profile_proposal",
                    "\n".join(lines) + missing_note,
                    details={"proposals": _summaries_for(ids)},
                )
            target_desc = (
                f"Agents → {target_name}"
                if single
                else f"Agents → Waiting for your approval ({', '.join(undecided)})"
            )
            return _error(
                tool_call_id,
                "profile_proposal",
                "Not applied: owner confirmation is required. "
                f"The user can review it in {target_desc}." + missing_note,
            )

        # Audit actor says who decided: ``agent:`` when an agent applied a
        # trusted proposal or withdrew on its own, ``conversation:`` when clean
        # explicit owner words granted it or a person approved the card.
        prefix = "agent" if decision == "autonomous" else "conversation"
        actor = f"{prefix}:{sid}"

        if dismissing:
            verb = "Withdrew" if params.op == "withdraw" else "Rejected"
            if single:
                # Both ``reject`` and ``withdraw`` use the store's terminal
                # ``rejected`` state; an already-decided id raises ProposalError
                # caught below, keeping its clean "Not withdrawn/rejected" error.
                result = P.reject(root, ids[0], actor=actor)
                await _schedule_reconcile(context)
                return _text(
                    tool_call_id,
                    "profile_proposal",
                    f"{verb} {ids[0]}; profile unchanged.",
                    details={"proposal": P.summary(result)},
                )
            batch_rows = P.mutate_many(
                root,
                [{"proposal_id": pid, "action": "reject"} for pid in ids],
                actor=actor,
            )
            await _schedule_reconcile(context)
            lines = []
            ok_count = 0
            for item in batch_rows:
                if item["ok"]:
                    ok_count += 1
                    lines.append(f"{verb} {item['proposal_id']}; profile unchanged.")
                else:
                    msg = str((item.get("error") or {}).get("message") or "refused").rstrip(". ")
                    lines.append(f"Not {params.op} {item['proposal_id']}: {msg}.")
            details = {"proposals": _summaries_for(ids)}
            if ok_count == 0:
                return _error(tool_call_id, "profile_proposal", "\n".join(lines) + missing_note)
            return _text(
                tool_call_id,
                "profile_proposal",
                "\n".join(lines) + missing_note,
                details=details,
            )

        # apply: converge idempotently against CURRENT stored state BEFORE writing.
        current = {pid: P.stored_record(root, pid) for pid in ids}
        already: dict[str, dict[str, Any]] = {}
        skipped: dict[str, str] = {}
        to_apply: list[str] = []
        for pid in ids:
            rec = current[pid]
            state = str(rec.get("state")) if rec is not None else "not_found"
            if state == P.STATE_ACCEPTED:
                already[pid] = rec or {}
            elif state != P.STATE_PENDING:
                skipped[pid] = state
            else:
                to_apply.append(pid)

        applied_results = (
            P.mutate_many(
                root,
                [{"proposal_id": pid, "action": "accept"} for pid in to_apply],
                actor=actor,
            )
            if to_apply
            else []
        )
        if to_apply:
            await _schedule_reconcile(context)

        if single:
            pid = ids[0]
            for item in applied_results:
                if item["proposal_id"] != pid:
                    continue
                if item["ok"]:
                    return _text(
                        tool_call_id,
                        "profile_proposal",
                        _applied_line(item["proposal"], item),
                        details={
                            "proposal": P.summary(item["proposal"]),
                            "backup_id": item.get("backup_id"),
                            "backup_path": item.get("backup_path"),
                        },
                    )
                # Lost a race to another surface between read and lock?
                now_rec = P.stored_record(root, pid)
                if now_rec is not None and now_rec.get("state") == P.STATE_ACCEPTED:
                    return _text(
                        tool_call_id,
                        "profile_proposal",
                        _already_applied_line(now_rec),
                        details={"proposal": P.summary(now_rec), "already_approved": True},
                    )
                msg = str((item.get("error") or {}).get("message") or "refused").rstrip(". ")
                return _error(
                    tool_call_id,
                    "profile_proposal",
                    f"Not applied: {msg}. Review in Agents → {target_name}.",
                )
            if pid in already:
                rec = P.stored_record(root, pid) or already[pid]
                return _text(
                    tool_call_id,
                    "profile_proposal",
                    _already_applied_line(rec),
                    details={"proposal": P.summary(rec), "already_approved": True},
                )
            state = skipped.get(pid, "unknown")
            return _error(
                tool_call_id,
                "profile_proposal",
                f"Not applied: {pid} is {state}; nothing was applied. "
                f"Review in Agents → {target_name}.",
            )

        lines = []
        applied_count = 0
        for pid in ids:
            if pid in already:
                lines.append(_already_applied_line(current[pid] or already[pid]))
                applied_count += 1
                continue
            match = next((item for item in applied_results if item["proposal_id"] == pid), None)
            if match is not None and match["ok"]:
                lines.append(_applied_line(match["proposal"], match))
                applied_count += 1
            elif match is not None:
                now_rec = P.stored_record(root, pid)
                if now_rec is not None and now_rec.get("state") == P.STATE_ACCEPTED:
                    lines.append(_already_applied_line(now_rec))
                    applied_count += 1
                else:
                    err = match.get("error") or {}
                    msg = str(err.get("message") or "refused").rstrip(". ")
                    code = err.get("code", "")
                    lead = (
                        f"Not applied {pid} (stale)"
                        if code == "profile_proposal_stale"
                        else f"Not applied {pid}"
                    )
                    lines.append(f"{lead}: {msg}.")
            else:
                state_name = skipped.get(pid, "not_found")
                lines.append(f"Not applied {pid}: already {state_name}; profile unchanged.")
        details = {
            "proposals": _summaries_for(ids),
            "applied_count": applied_count,
            "requested_count": len(ids),
        }
        if applied_count == 0:
            return _error(tool_call_id, "profile_proposal", "\n".join(lines) + missing_note)
        return _text(
            tool_call_id,
            "profile_proposal",
            "\n".join(lines) + missing_note,
            details=details,
        )
    except P.ProposalError as exc:
        lead = {"withdraw": "Not withdrawn", "reject": "Not rejected"}.get(params.op, "Not applied")
        return _error(
            tool_call_id,
            "profile_proposal",
            f"{lead}: {str(exc).rstrip('. ')}. Review in Agents → {target_name}.",
        )


def build_profile_proposal_tool(context: ToolContext) -> AgentTool | None:
    """Only hosts with profile registries can inspect or decide proposals."""
    if context.agent_registry is None and context.team_registry is None:
        return None
    return AgentTool(
        name="profile_proposal",
        label="Profile proposals",
        description=(
            "List/show proposed agent, team or skill changes in Agents. Apply one with id or "
            "several with ids (up to 50) in one batched review card after the user agrees "
            "(host verifies consent; child sessions cannot apply). Decisions made in Agents "
            "or chat sync automatically: never re-apply a decided proposal and never use the "
            "ask tool to ask permission (ask answers never apply profiles). Reject or "
            "withdraw dismisses without changing the profile and never needs owner approval; "
            "withdraw unwanted proposals, including your own."
        ),
        parameters=ProfileProposalParams.model_json_schema(),
        approval_tier="read",
        concurrency="shared",
        interruptible=False,
        execute=execute_profile_proposal,
    )
