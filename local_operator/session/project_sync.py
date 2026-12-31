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

from local_operator.harness.jobs import JOB_RESULT_MESSAGE_TYPE
from local_operator.harness.message_types import (
    ASK_RELAY_MESSAGE_TYPE,
    ASK_RESPONSE_MESSAGE_TYPE,
    ASK_TIMEOUT_MESSAGE_TYPE,
    HUB_MESSAGE_TYPE,
    PEER_FAMILY_INPUT_TYPES,
    PEER_MESSAGE_MESSAGE_TYPE,
    TEAM_BRIDGE_MESSAGE_TYPE,
)
from local_operator.harness.types import (
    AgentMessage,
    AttachmentContent,
    AudioContent,
    CustomMessage,
    DocumentContent,
    ImageContent,
    Message,
    TextContent,
    ToolCall,
)
from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE
from local_operator.monitors.spec import MONITOR_PROMPT_MESSAGE_TYPE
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

#: Compact isolated sync check settings used on Gemini 4+ where warm-forking
#: 150k-350k tokens causes Vertex AI implicit-cache collapse and 20 s ``xhigh``
#: thinking timeouts.
COMPACT_SYNC_MAX_TOKENS = 1024
COMPACT_SYNC_CONTEXT_MAX_CHARS = 8_000

#: Model-facing system prompt for the compact isolated project-sync check.
COMPACT_SYNC_SYSTEM_PROMPT = (  # i18n: ignore model-facing prompt
    "You are an off-the-record end-of-turn project-sync auditor. "
    "Inspect <recent-turn-context> and <project-sync-check> to decide whether "
    "any linked in-flight project has a verifiable gap after this turn. "
    "Never invent files or expand operator-agreed scope. "
    "Respond with TEXT ONLY — strictly:\n"
    "VERDICT: ok\n"
    "or:\n"
    "VERDICT: update\n"
    "ACTIONS:\n"
    "- <concrete action, <=300 chars>"
)

#: Explicit allowlist of safe, brief tool-call argument keys summarized into
#: ``<recent-turn-context>`` (never raw file bodies, shell commands, or secrets).
_COMPACT_TOOL_ARG_ALLOWLIST = (
    "op",
    "name",
    "milestone",
    "status",
    "milestone_completed",
    "path",
    "items",
    "i",
)

#: Path-like tool argument keys inspected to redact sensitive-file tool results
#: from ``<recent-turn-context>`` (e.g. ``read(path=".env")``).
_PATH_LIKE_TOOL_ARG_KEYS = frozenset(
    {
        "path",
        "paths",
        "file_path",
        "filepath",
        "file",
        "filename",
        "source",
        "src",
        "destination",
        "dst",
        "target",
        "deliver",
    }
)

#: Turn-initiating ``CustomMessage`` types rendered as ``[user]`` boundaries in
#: ``<recent-turn-context>``. Deliberately excludes continuation reminders
#: (``todo_reminder`` / ``project_reminder``), ``session_state`` deltas, and
#: bookkeeping/incident notices so trailing harness rows never cut off the
#: real operator/peer/wake ask.
_COMPACT_TURN_CUSTOM_TYPES: frozenset[str] = (
    frozenset(
        {
            PEER_MESSAGE_MESSAGE_TYPE,
            HUB_MESSAGE_TYPE,
            TEAM_BRIDGE_MESSAGE_TYPE,
            WAKE_PROMPT_MESSAGE_TYPE,
            MONITOR_PROMPT_MESSAGE_TYPE,
            JOB_RESULT_MESSAGE_TYPE,
            ASK_RESPONSE_MESSAGE_TYPE,
            ASK_TIMEOUT_MESSAGE_TYPE,
            ASK_RELAY_MESSAGE_TYPE,
        }
    )
    | PEER_FAMILY_INPUT_TYPES
)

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
    raw = str(path).strip()
    if not raw:
        return True
    candidate = Path(raw)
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
    if limit <= 0:
        return ""
    if len(collapsed) <= limit:
        return collapsed
    if limit == 1:
        return "…"
    return collapsed[: limit - 1].rstrip() + "…"


def _is_non_turn_user_message(message: Message) -> bool:
    """Return True when a user-role message is a harness reminder or state delta."""
    if message.role != "user":
        return False
    stripped = message.text.lstrip()
    return stripped.startswith("<system-reminder>") or stripped.startswith("[session-state]")


def _tool_call_targets_sensitive_path(call: ToolCall) -> bool:
    """Return True when any path-like argument on ``call`` names a sensitive file."""
    args = call.arguments if isinstance(call.arguments, Mapping) else {}
    for key, val in args.items():
        if str(key).strip().lower() not in _PATH_LIKE_TOOL_ARG_KEYS:
            continue
        if isinstance(val, str):
            cleaned = val.strip()
            if cleaned and is_sensitive_artifact_path(cleaned):
                return True
        elif isinstance(val, (list, tuple)):
            for item in val:
                if isinstance(item, str):
                    cleaned = item.strip()
                    if cleaned and is_sensitive_artifact_path(cleaned):
                        return True
    return False


def _materialize_compact_messages(messages: Sequence[AgentMessage]) -> list[Message]:
    """Convert live ``AgentMessage``s into digestable ``Message``s.

    Preserves turn-initiating ``CustomMessage`` inputs (peer/hub/bridge/wake/
    monitor/job/ask) as user-role turn boundaries while routing Team Bridge
    cards through ``model_card_text`` (fail-closed) and dropping non-turn
    bookkeeping, ``session_state`` deltas, and continuation reminders.
    """
    all_messages = list(messages)
    out: list[Message] = []
    for item in all_messages:
        if isinstance(item, Message):
            out.append(item)
            continue
        if not isinstance(item, CustomMessage):
            continue
        if item.custom_type not in _COMPACT_TURN_CUSTOM_TYPES:
            continue
        if item.custom_type == TEAM_BRIDGE_MESSAGE_TYPE:
            from local_operator.team_bridge.card_projection import model_card_text

            text = model_card_text(item, all_messages)
        else:
            details = item.details if isinstance(item.details, Mapping) else {}
            text = str(details.get("text") or "")
        chunks: list[str] = []
        cleaned_text = " ".join(text.split())
        if cleaned_text:
            chunks.append(cleaned_text)
        if item.custom_type == ASK_RESPONSE_MESSAGE_TYPE:
            raw_extra = (item.model_extra or {}).get("content")
            if isinstance(raw_extra, list):
                for block in raw_extra:
                    if isinstance(block, ImageContent) or (
                        isinstance(block, Mapping) and block.get("data")
                    ):
                        chunks.append("[image omitted]")
        combined = " ".join(chunks)
        if combined:
            out.append(Message(role="user", content=[TextContent(text=combined)], id=item.id))
    return out


def _format_compact_tool_arg_value(value: Any, limit: int = 80) -> str | None:
    """Render one allowlisted tool-call argument value briefly and safely."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        cleaned = _clip(value, limit)
        return repr(cleaned) if cleaned else None
    if isinstance(value, (list, tuple)):
        rendered_items: list[str] = []
        for item in list(value)[:6]:
            if isinstance(item, (str, int, float, bool)):
                rendered_items.append(_clip(str(item), 40))
        if not rendered_items:
            return None
        extra = (
            f", +{len(value) - len(rendered_items)} more"
            if len(value) > len(rendered_items)
            else ""
        )
        return _clip("[" + ", ".join(rendered_items) + extra + "]", limit)
    return None


def _summarize_tool_calls(tool_calls: Sequence[ToolCall]) -> str:
    """Format assistant tool calls with name + allowlisted non-sensitive metadata."""
    summaries: list[str] = []
    for call in tool_calls:
        name = (call.name or "").strip()
        if not name:
            continue
        args = call.arguments if isinstance(call.arguments, Mapping) else {}
        parts: list[str] = []
        for key in _COMPACT_TOOL_ARG_ALLOWLIST:
            if key not in args:
                continue
            val = args[key]
            if key == "path" and isinstance(val, str):
                stripped = val.strip()
                if not stripped or is_sensitive_artifact_path(stripped):
                    continue
                val = stripped
            formatted = _format_compact_tool_arg_value(val, limit=120 if key == "items" else 80)
            if formatted is not None:
                parts.append(f"{key}={formatted}")
        summaries.append(f"{name}({', '.join(parts)})" if parts else f"{name}()")
    return ", ".join(summaries)


def _extract_compact_message_text(message: Message) -> str:
    """Flatten message content to plain text, omitting binary media blocks."""
    chunks: list[str] = []
    for block in message.content:
        if isinstance(block, TextContent):
            cleaned = " ".join(block.text.split())
            if cleaned:
                chunks.append(cleaned)
        elif isinstance(block, ImageContent):
            chunks.append("[image omitted]")
        elif isinstance(block, AudioContent):
            chunks.append("[audio omitted]")
        elif isinstance(block, DocumentContent):
            chunks.append("[document omitted]")
        elif isinstance(block, AttachmentContent):
            chunks.append("[attachment omitted]")
    return " ".join(chunks)


def _format_compact_entry(
    message: Message,
    *,
    sensitive_call_ids: frozenset[str] | set[str] = frozenset(),
) -> tuple[str, str, str] | None:
    """Return ``(role, prefix, body)`` for one message in the turn digest, or None."""
    if message.role == "user":
        if _is_non_turn_user_message(message):
            return None
        body = _extract_compact_message_text(message)
        return ("user", "[user] ", body) if body else None
    if message.role == "assistant":
        text = _extract_compact_message_text(message)
        tools = _summarize_tool_calls(message.tool_calls)
        if text and tools:
            body = f"{text} | tools: {tools}"
        elif text:
            body = text
        elif tools:
            body = f"tools: {tools}"
        else:
            return None
        return ("assistant", "[assistant] ", body)
    if message.role == "tool":
        tool_name = (message.tool_name or "tool").strip() or "tool"
        if message.tool_call_id and message.tool_call_id in sensitive_call_ids:
            return ("tool", f"[tool:{tool_name}] ", "[sensitive path output omitted]")
        body = _extract_compact_message_text(message)
        if not body:
            return None
        if message.is_error:
            body = f"[error] {body}"
        return ("tool", f"[tool:{tool_name}] ", body)
    return None


def _render_compact_entries(
    entries: Sequence[tuple[str, str, str]],
    *,
    anchor_indices: set[int],
    max_context_chars: int,
) -> str:
    """Fit formatted turn entries into ``max_context_chars``, preserving anchors.

    Shrinks and drops middle steps (tool outputs first) before ever truncating
    the initiating user ask or final assistant conclusion.
    """
    if not entries or max_context_chars <= 0:
        return ""

    def _render_with_caps(
        indices: Sequence[int],
        *,
        anchor_cap: int,
        middle_tool_cap: int,
        middle_other_cap: int,
    ) -> list[str]:
        out: list[str] = []
        for idx in indices:
            role, prefix, body = entries[idx]
            if idx in anchor_indices:
                cap = anchor_cap
            elif role == "tool":
                cap = middle_tool_cap
            else:
                cap = middle_other_cap
            out.append(prefix + _clip(body, cap))
        return out

    all_indices = list(range(len(entries)))
    # Stage 1 & 2a/2b: tighten middle entries progressively while keeping all steps.
    for anchor_cap, middle_tool_cap, middle_other_cap in (
        (2_500, 600, 1_000),
        (2_500, 200, 400),
        (2_500, 100, 160),
    ):
        candidate = "\n".join(
            _render_with_caps(
                all_indices,
                anchor_cap=anchor_cap,
                middle_tool_cap=middle_tool_cap,
                middle_other_cap=middle_other_cap,
            )
        )
        if len(candidate) <= max_context_chars:
            return candidate

    # Stage 2c: keep all anchored entries intact and retain as many trailing
    # middle steps (clipped tightly) as fit in the remaining budget.
    sorted_anchors = sorted(anchor_indices)
    middle_indices = [idx for idx in all_indices if idx not in anchor_indices]
    if middle_indices:
        anchor_lines = {
            idx: entries[idx][1] + _clip(entries[idx][2], 2_500) for idx in sorted_anchors
        }
        anchor_base_len = sum(len(line) for line in anchor_lines.values()) + max(
            0, len(sorted_anchors) - 1
        )
        if anchor_base_len <= max_context_chars:
            kept_middle: list[int] = []
            kept_middle_len = 0
            # Keep a contiguous trailing suffix of middle steps closest to the
            # turn's conclusion so dropped steps form one clean leading gap.
            for idx in reversed(middle_indices):
                role, prefix, body = entries[idx]
                line = prefix + _clip(body, 100 if role == "tool" else 160)
                dropped = len(middle_indices) - (len(kept_middle) + 1)
                marker_len = (
                    len(f"[... {dropped} middle step(s) omitted ...]") + 1 if dropped > 0 else 0
                )
                trial_middle_len = kept_middle_len + len(line) + 1
                if anchor_base_len + marker_len + trial_middle_len <= max_context_chars:
                    kept_middle.append(idx)
                    kept_middle_len = trial_middle_len
                else:
                    break
            kept_middle.reverse()
            kept_set = set(kept_middle)
            dropped_count = len(middle_indices) - len(kept_middle)
            lines: list[str] = []
            marker_emitted = False
            for idx in all_indices:
                if idx in anchor_indices:
                    lines.append(anchor_lines[idx])
                elif idx in kept_set:
                    role, prefix, body = entries[idx]
                    lines.append(prefix + _clip(body, 100 if role == "tool" else 160))
                elif dropped_count > 0 and not marker_emitted:
                    marker = f"[... {dropped_count} middle step(s) omitted ...]"
                    marker_emitted = True
                    lines.append(marker)
            candidate = "\n".join(lines)
            if len(candidate) <= max_context_chars:
                return candidate
            # If the omission marker itself tipped over the exact budget, emit anchors only.
            anchors_only = "\n".join(anchor_lines[idx] for idx in sorted_anchors)
            if len(anchors_only) <= max_context_chars:
                return anchors_only

    # Stage 3: anchored entries alone exceed ``max_context_chars`` — split budget
    # cleanly across anchors so initiating ask and final answer both survive.
    anchored = [entries[idx] for idx in sorted_anchors]
    separators = max(0, len(anchored) - 1)
    prefix_total = sum(len(prefix) for _, prefix, _ in anchored)
    body_budget = max_context_chars - separators - prefix_total
    if body_budget <= 0:
        return _clip("\n".join(prefix + body for _, prefix, body in anchored), max_context_chars)

    remaining_budget = body_budget
    remaining_slots = len(anchored)
    body_limits = [0] * len(anchored)
    # Satisfy shorter anchors verbatim first so longer anchors get the surplus.
    for slot_idx, (_, _, body) in sorted(enumerate(anchored), key=lambda pair: len(pair[1][2])):
        fair_share = remaining_budget // remaining_slots
        take = min(len(body), fair_share)
        body_limits[slot_idx] = take
        remaining_budget -= take
        remaining_slots -= 1

    lines = [prefix + _clip(body, limit) for (_, prefix, body), limit in zip(anchored, body_limits)]
    digest = "\n".join(lines)
    if len(digest) > max_context_chars:
        return digest[:max_context_chars]
    return digest


def build_compact_sync_prompt(
    messages: Sequence[AgentMessage],
    sync_prompt: str,
    *,
    zero_tool_wrapup: bool = False,
    max_context_chars: int = COMPACT_SYNC_CONTEXT_MAX_CHARS,
) -> str:
    """Build a compact isolated project-sync prompt from the current turn slice.

    Extracts only the current user turn (plus the immediately preceding
    assistant message when ``zero_tool_wrapup=True``), strips non-text binary
    blocks and sensitive/raw tool arguments, and bounds the digest to
    ``max_context_chars`` while keeping the initiating user ask and final
    assistant response intact.
    """
    if max_context_chars <= 0:
        return sync_prompt

    plain_messages = _materialize_compact_messages(messages)
    if not plain_messages:
        return sync_prompt

    start_idx: int | None = None
    for idx in range(len(plain_messages) - 1, -1, -1):
        msg = plain_messages[idx]
        if msg.role == "user" and not _is_non_turn_user_message(msg):
            start_idx = idx
            break

    if start_idx is None:
        turn_slice = plain_messages[-6:]
    else:
        if zero_tool_wrapup and start_idx > 0 and plain_messages[start_idx - 1].role == "assistant":
            start_idx -= 1
        turn_slice = plain_messages[start_idx:]

    sensitive_call_ids: set[str] = {
        call.id
        for msg in plain_messages
        if msg.role == "assistant"
        for call in msg.tool_calls
        if call.id and _tool_call_targets_sensitive_path(call)
    }

    entries: list[tuple[str, str, str]] = []
    for msg in turn_slice:
        formatted = _format_compact_entry(msg, sensitive_call_ids=sensitive_call_ids)
        if formatted is not None:
            entries.append(formatted)

    if not entries:
        return sync_prompt

    first_user_idx = next((i for i, (role, _, _) in enumerate(entries) if role == "user"), None)
    last_assistant_idx = next(
        (i for i in range(len(entries) - 1, -1, -1) if entries[i][0] == "assistant"),
        None,
    )
    anchor_indices: set[int] = set()
    if first_user_idx is not None:
        anchor_indices.add(first_user_idx)
        if zero_tool_wrapup and first_user_idx == 1 and entries[0][0] == "assistant":
            anchor_indices.add(0)
    if last_assistant_idx is not None:
        anchor_indices.add(last_assistant_idx)
    if not anchor_indices:
        anchor_indices.add(0)
        anchor_indices.add(len(entries) - 1)

    digest = _render_compact_entries(
        entries,
        anchor_indices=anchor_indices,
        max_context_chars=max_context_chars,
    )
    if not digest:
        return sync_prompt
    return f"<recent-turn-context>\n{digest}\n</recent-turn-context>\n\n{sync_prompt}"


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
        update_count = (
            project._updates_count
            if getattr(project, "_updates_omitted", False)
            else len(project.updates)
        )
        bits = [f"status={project.status}", f"updates={update_count}"]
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
