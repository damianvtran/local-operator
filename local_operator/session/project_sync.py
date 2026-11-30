"""Warm-prefix forked silent project-sync check (Pillar 3).

Runs read-only on the turn's warm prompt-cache prefix at the yield boundary
when a work-linked in-flight project is NOT stale yet (Tier 1 deterministic
staleness handles >= 4 h stale rows with 0 LLM calls) and a high-signal turn
event occurred:

1. Todo items were completed without a subsequent project write.
2. Substantive mutating work ran without a subsequent project write.
3. All milestones are complete (``M N/N``) while the project stays in-flight,
   or a milestone was completed bare after capturing artifacts.
4. A 0-tool-call operator wrap-up / scope-closure turn settled the work.

Writes NOTHING to transcript, context, or events. Fail-open on timeout, error,
or unparseable output so the check can never block a turn. Controlled by the
``LOP_PROJECT_SYNC_CHECK`` environment switch (default ON; set ``0``/``false``/
``no``/``off`` to disable).
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from local_operator.projects import Project, reported_age

#: Kill switch read at import time (and live-checked by :func:`sync_check_enabled`).
PROJECT_SYNC_CHECK: bool = os.environ.get("LOP_PROJECT_SYNC_CHECK", "").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}

#: Hard timeout on the forked sync check before failing open.
PROJECT_SYNC_TIMEOUT_S = 20.0

#: Prompt and verdict bounds so the fork stays compact and bounded.
MAX_PROJECTS_IN_PROMPT = 4
MAX_ACTIONS = 4
ACTION_MAX_CHARS = 300
MAX_ARTIFACTS_IN_PROMPT = 8
MAX_COMPLETED_TODOS_IN_PROMPT = 6
MAX_OPEN_MILESTONES_IN_PROMPT = 8

#: Tools whose outputs are explicit visual/delivered evidence artifacts.
_PRIORITY_ARTIFACT_TOOLS = frozenset({"browser", "generate_image", "bash"})

#: Visual, media, data, and log suffixes treated as priority evidence artifacts.
_EVIDENCE_SUFFIXES = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".svg",
        ".pdf",
        ".mp4",
        ".mov",
        ".webm",
        ".csv",
        ".tsv",
        ".html",
        ".json",
        ".log",
    }
)

#: Sensitive/secret filename patterns never collected for ``project attach=[...]``.
_SENSITIVE_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"})
_SENSITIVE_EXACT_NAMES = frozenset(
    {".env", ".netrc", ".npmrc", ".pypirc", "credentials", "secret", "secrets"}
)
_SENSITIVE_PREFIXES = (".env.", "id_rsa", "id_ed25519", "id_dsa", "id_ecdsa")
_SENSITIVE_SUBSTRINGS = ("credentials", "secret")
_SENSITIVE_DIR_PARTS = frozenset({".ssh", ".aws", ".gnupg"})

#: Pure read-only / non-work tools that never signal project state movement.
_READ_ONLY_TOOLS = frozenset(
    {
        "read",
        "glob",
        "grep",
        "list_variables",
        "read_variable",
        "no_reply",
        "web_search",
        "web_fetch",
        "web_read",
        "ask",
    }
)

#: Per-tool read-only ``op`` values for multi-verb tools.
_READ_ONLY_OPS: Mapping[str, frozenset[str]] = {
    "project": frozenset({"list", "show"}),
    "todo": frozenset({"view"}),
    "sessions": frozenset({"list", "show", "peek", "transcript", "help"}),
    "agent": frozenset({"list", "show", "search"}),
    "team": frozenset({"list", "show", "search"}),
    "jobs": frozenset({"list", "status"}),
}

#: Focused detector for 0-tool-call operator wrap-up, approval-to-stop, scope
#: cuts, or pauses. Deliberately does NOT fire on casual check-ins ("just
#: chatting", "carry on", "check the project").
_OPERATOR_WRAPUP_RE = re.compile(
    r"\b(?:"
    r"(?:we(?:'|’)?re|i(?:'|’)?m|all)\s+done"
    r"|done|finished|complete(?:d)?|wrapped\s+up|all\s+set"
    r"|looks\s+good|lgtm|good\s+to\s+go|ship\s+it"
    r"|close\s+(?:it|this|the\s+project)"
    r"|mark\s+(?:it|this|the\s+project)\s+done"
    r"|stop\s+here"
    r"|that(?:'|’)?s\s+(?:all|enough|it)"
    r"|don(?:'|’)?t\s+(?:do|add|need|bother|build|expand)"
    r"|out\s+of\s+scope"
    r"|skip\s+(?:the\s+rest|phase\s+\w+)"
    r"|leave\s+(?:it|the\s+rest)"
    r"|pause\s+(?:it|this|the\s+project)"
    r"|on\s+hold|shelve|abandon"
    r"|merged|shipped|deployed|released"
    r")\b",
    re.IGNORECASE,
)

#: Stricter closure-phrase detector for the assistant's 0-tool-call reply.
#: Deliberately excludes bare "Done." / "All good." so casual replies stay silent.
_ASSISTANT_CLOSURE_RE = re.compile(
    r"\b(?:"
    r"wrapped\s+up|all\s+set|closing\s+out|stopping\s+here"
    r"|project\s+is\s+(?:done|complete|completed|paused)"
    r"|nothing\s+(?:else|further)\s+(?:left|needed|owed)"
    r")\b",
    re.IGNORECASE,
)

#: Full-line verdict regex (decoration tolerated; last match wins for reasoning
#: models, matching ``session/clearance.py``).
_VERDICT_LINE = re.compile(
    r"[*_>#\s]*VERDICT:[*_`\s]*(ok|update)[*_`\s]*",
    re.IGNORECASE,
)
_ACTIONS_HEADER = re.compile(r"[*_>#\s]*ACTIONS:[*_`\s]*(.*)", re.IGNORECASE)
_BULLET_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")

#: Retry refusal when the forked model attempts a bare tool call instead of text.
PROJECT_SYNC_TOOL_CALL_REFUSAL = (
    "This was an off-the-record project-sync check: tool calls are not available "
    "here, so this call was rejected and nothing ran. This request needs TEXT ONLY. "
    "Answer ONLY with:\n"
    "VERDICT: ok\n"
    "or:\n"
    "VERDICT: update\n"
    "ACTIONS:\n"
    "- <concrete action, <=300 chars>"
)


@dataclass(frozen=True, slots=True)
class SyncVerdict:
    """Parsed verdict from one warm-prefix project-sync check."""

    verdict: Literal["ok", "update"]
    actions: tuple[str, ...] = ()


def sync_check_enabled() -> bool:
    """Return whether the warm-prefix project-sync check is enabled.

    Respects an explicit ``LOP_PROJECT_SYNC_CHECK`` value in ``os.environ``
    first (live toggle for operators and tests), falling back to the
    module-level :data:`PROJECT_SYNC_CHECK` flag when the env var is unset.
    """
    raw = os.environ.get("LOP_PROJECT_SYNC_CHECK", "").strip().lower()
    if raw:
        return raw not in {"0", "false", "no", "off"}
    return bool(PROJECT_SYNC_CHECK)


def is_work_signal_tool(tool_name: str, args: Mapping[str, Any]) -> bool:
    """Return True when a successful tool call represents mutating/substantive work."""
    name = (tool_name or "").strip().lower()
    if not name or name in _READ_ONLY_TOOLS:
        return False
    readonly_ops = _READ_ONLY_OPS.get(name)
    if readonly_ops is not None:
        op = str(args.get("op") or "").strip().lower()
        if op in readonly_ops:
            return False
    return True


def is_sensitive_artifact_path(path: str | Path) -> bool:
    """Return True when ``path`` looks like a secret/credential file."""
    candidate = Path(path)
    name = candidate.name.lower()
    suffix = candidate.suffix.lower()
    if not name:
        return True
    if name in _SENSITIVE_EXACT_NAMES or name.endswith(".env"):
        return True
    if name.startswith(_SENSITIVE_PREFIXES):
        return True
    if suffix in _SENSITIVE_SUFFIXES:
        return True
    if any(token in name for token in _SENSITIVE_SUBSTRINGS):
        return True
    parent_parts = {part.lower() for part in candidate.parts[:-1]}
    return bool(parent_parts & _SENSITIVE_DIR_PARTS)


def classify_artifact_path(
    path: str | Path, tool_name: str
) -> Literal["priority", "secondary"] | None:
    """Classify a candidate file path for project-sync attachment hints.

    Returns ``None`` for in-place source edits (``edit``) and sensitive/secret
    files so neither pollutes the sync prompt or risks secret attachment.
    Visual/media/data/log outputs and explicit browser/image/bash deliverables
    rank ``"priority"`` ahead of generic ``write`` outputs (``"secondary"``).
    """
    tool = (tool_name or "").strip().lower()
    if tool == "edit":
        return None
    if is_sensitive_artifact_path(path):
        return None
    if tool in _PRIORITY_ARTIFACT_TOOLS or Path(path).suffix.lower() in _EVIDENCE_SUFFIXES:
        return "priority"
    return "secondary"


def is_evidence_artifact_path(path: str | Path, tool_name: str) -> bool:
    """Return True when ``path`` from ``tool_name`` is eligible as a project artifact."""
    return classify_artifact_path(path, tool_name) is not None


def prioritize_artifact_paths(
    priority_paths: Sequence[str],
    secondary_paths: Sequence[str],
    *,
    limit: int = MAX_ARTIFACTS_IN_PROMPT,
) -> list[str]:
    """Return up to ``limit`` deduplicated paths with evidence artifacts first."""
    if limit <= 0:
        return []
    out: list[str] = []
    seen: set[str] = set()
    # Keep newest entries when either bucket exceeds the prompt cap so late
    # screenshots/deliverables are never evicted by earlier writes.
    for path in list(priority_paths)[-limit:]:
        if path not in seen:
            seen.add(path)
            out.append(path)
    remaining = limit - len(out)
    if remaining > 0:
        tail_secondary = [p for p in secondary_paths if p not in seen][-remaining:]
        out.extend(tail_secondary)
    return out


def matches_operator_wrapup_cue(user_text: str) -> bool:
    """Return True when a user turn expresses wrap-up, scope-cut, approval-to-stop, or pause."""
    if not user_text:
        return False
    return _OPERATOR_WRAPUP_RE.search(user_text) is not None


def matches_assistant_closure_cue(assistant_text: str) -> bool:
    """Return True when an assistant turn states explicit stream/project closure."""
    if not assistant_text:
        return False
    return _ASSISTANT_CLOSURE_RE.search(assistant_text) is not None


def _clip(text: str, limit: int) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def build_sync_prompt(
    projects: Sequence[Project],
    *,
    completed_todos: Sequence[str] = (),
    artifact_paths: Sequence[str] = (),
    zero_tool_wrapup: bool = False,
) -> str:
    """Build the single user-role prompt appended to the warm-prefix fork."""
    lines: list[str] = [
        "<project-sync-check>",
        "Off-the-record end-of-turn check: nothing here reaches the user or the "
        "conversation. Decide whether any work-linked in-flight project below "
        "has a verifiable gap after this turn.",
        "",
        "Linked in-flight projects:",
    ]
    shown = list(projects)[:MAX_PROJECTS_IN_PROMPT]
    for project in shown:
        label = (
            f"{project.name} ({_clip(project.title, 60)})"
            if project.title and project.title.casefold() != project.name.casefold()
            else project.name
        )
        bits = [f"status={project.status}", f"updates={len(project.updates)}"]
        if project.milestones:
            done_m = sum(1 for m in project.milestones if m.completed_at)
            bits.append(f"M {done_m}/{len(project.milestones)}")
            open_m = [m.name for m in project.milestones if not m.completed_at]
            if open_m:
                listed = ", ".join(
                    repr(_clip(name, 50)) for name in open_m[:MAX_OPEN_MILESTONES_IN_PROMPT]
                )
                more_m = (
                    f" (+{len(open_m) - MAX_OPEN_MILESTONES_IN_PROMPT} more)"
                    if len(open_m) > MAX_OPEN_MILESTONES_IN_PROMPT
                    else ""
                )
                bits.append(f"open milestones: {listed}{more_m}")
            else:
                bits.append("ALL MILESTONES COMPLETE")
        age = reported_age(project)
        if project.progress:
            age_bit = f" ({age} ago)" if age is not None else ""
            bits.append(f'progress{age_bit}: "{_clip(project.progress, 90)}"')
        else:
            bits.append("progress: none")
        lines.append(f"- {label}: {'; '.join(bits)}")
    extra_projects = len(projects) - len(shown)
    if extra_projects > 0:
        lines.append(f"- (+{extra_projects} more linked in-flight project(s))")

    lines.append("")
    lines.append("Turn signals:")
    if completed_todos:
        todo_items = "; ".join(
            repr(_clip(text, 80)) for text in list(completed_todos)[:MAX_COMPLETED_TODOS_IN_PROMPT]
        )
        lines.append(f"- Todos resolved this turn: {todo_items}")
    if artifact_paths:
        art_items = ", ".join(list(artifact_paths)[:MAX_ARTIFACTS_IN_PROMPT])
        lines.append(f"- Existing artifacts/files produced this turn: {art_items}")
    if zero_tool_wrapup:
        lines.append(
            "- 0-tool-call operator wrap-up / closure turn: check whether agreed "
            "scope finished, paused, or was bounded and needs recording."
        )
    if not completed_todos and not artifact_paths and not zero_tool_wrapup:
        lines.append("- Substantive work ran this turn without a subsequent project write.")

    lines.extend(
        [
            "",
            "Rules:",
            "- Return `VERDICT: ok` if linked projects already reflect this turn's "
            "work, or if nothing materially changed on any linked project.",
            "- Return `VERDICT: update` + 1-4 concise `ACTIONS:` bullets ONLY for "
            "verifiable gaps:",
            "  1. A finished todo, phase, or milestone is not yet marked in project "
            "milestones/progress.",
            "  2. Existing screenshots, pictures, charts, plots, logs, or other "
            "artifacts produced this turn (via `attach=[...]`) or key measured "
            "results were omitted from the project update/milestone.",
            "  3. Agreed work finished, shipped, was cut/scoped down, or paused "
            "(including `M N/N` complete or operator wrap-up) yet the project stayed "
            "open in-flight or omitted the operator-agreed scope boundary.",
            "- NEVER suggest fabricating new files or expanding scope beyond what "
            "the operator agreed.",
            "",
            "Answer ONLY with:",
            "VERDICT: ok",
            "or:",
            "VERDICT: update",
            "ACTIONS:",
            "- <concrete action, <=300 chars>",
            "</project-sync-check>",
        ]
    )
    return "\n".join(lines)


def parse_sync_verdict(text: str | None) -> SyncVerdict | None:
    """Parse ``VERDICT: ok|update`` + actions, failing open (``None``) on ambiguity.

    Full-line verdict matches only, LAST match wins (handles reasoning models
    that deliberate before stating their final verdict). An ``update`` verdict
    with zero concrete action bullets fails open (returns ``None``).
    """
    if not text:
        return None
    lines = str(text).splitlines()
    last_verdict: Literal["ok", "update"] | None = None
    verdict_idx = -1
    for index, raw_line in enumerate(lines):
        match = _VERDICT_LINE.fullmatch(raw_line.strip())
        if match:
            word = match.group(1).lower()
            last_verdict = "ok" if word == "ok" else "update"
            verdict_idx = index
    if last_verdict is None:
        return None
    if last_verdict == "ok":
        return SyncVerdict(verdict="ok", actions=())

    tail = lines[verdict_idx + 1 :]
    actions_start = 0
    inline_action = ""
    for offset, raw_line in enumerate(tail):
        header = _ACTIONS_HEADER.match(raw_line.strip())
        if header:
            actions_start = offset + 1
            inline_action = header.group(1).strip().strip("*_`").strip()
    actions: list[str] = []
    if inline_action and inline_action not in {"-", "•", ":"}:
        bullet = _BULLET_LINE.match(inline_action)
        cleaned = (bullet.group(1) if bullet else inline_action).strip()
        if cleaned:
            actions.append(_clip(cleaned, ACTION_MAX_CHARS))
    for raw_line in tail[actions_start:]:
        match = _BULLET_LINE.match(raw_line)
        if not match:
            continue
        cleaned = match.group(1).strip()
        if cleaned:
            actions.append(_clip(cleaned, ACTION_MAX_CHARS))
        if len(actions) >= MAX_ACTIONS:
            break
    if not actions:
        return None
    return SyncVerdict(verdict="update", actions=tuple(actions[:MAX_ACTIONS]))


def build_sync_reminder(actions: Sequence[str]) -> str:
    """Format the ephemeral `<system-reminder>` injected at the turn boundary."""
    bullets = "\n".join(f"- {_clip(action, ACTION_MAX_CHARS)}" for action in actions[:MAX_ACTIONS])
    return (
        "<system-reminder>\n"
        "Injected by the harness at the turn boundary. Not from the user, and "
        "not shown to them.\n"
        "Before yielding, sync the linked project record(s) for what just settled:\n"
        f"{bullets}\n"
        "Use `project op='milestone' name='<name>' milestone='<m>' "
        "milestone_completed=true progress='<dated line with key results>' "
        "attach=[...]` (or `op='update'` to record `status='done'`/`'paused'` "
        "or scope limits). Attach existing screenshots, pictures, charts, or "
        "artifacts already produced this turn — never fabricate filler files. "
        "Do NOT expand scope or unravel operator-agreed bounds: close finished "
        "or scoped work cleanly rather than starting extra work. If nothing "
        "materially changed on the project record, reply briefly without making "
        "unnecessary edits.\n"
        "</system-reminder>"
    )
