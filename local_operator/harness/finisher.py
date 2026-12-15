"""Fresh-Context Full-Capability Independent QA & Fix Finisher engine.

WHY THIS EXISTS. Passive read-only completion verification (Critic v1–v5)
repeatedly proved ineffective when a near-miss deliverable failed by subtle
single-item defects: handing findings back to the warm parent left the warm
parent anchored on its own trajectory, dismissing valid defects or burning
tokens re-reading the same workspace. A fresh-context Independent Finisher
inherits the parent's real execution capabilities (excluding coordination and
user-interactive surfaces), audits 100% of deliverables against the verbatim
user request and raw primary sources BEFORE touching anything, applies a
surgical bug-only fix only when tool-proven defects exist, directly
re-verifies the saved/rendered/live state, and exits cleanly via a single
standalone ``finish_qa`` tool call.

Safety & Do-No-Harm Architecture:
* **Anti-anchoring prompt order:** Verbatim user request -> deterministic
  ground-truth execution manifest & raw source leads (preserving local source
  file exclusion so the Finisher reads local files fresh) -> optional
  structural constraints -> capped, secret-scrubbed untrusted worker claim.
* **4 deterministic ``finish_qa`` gates:** standalone call (never batched with
  another tool), at least one inspection tool call, direct image inspection
  when visual deliverables require visual audit on a vision-capable model, and
  a non-error read/inspect/render check AFTER the final mutating tool call
  (plus read-only ``audit_only`` enforcement forbidding ``outcome="fixed"``).
  Each validation gate rejects at most once so the Finisher can never loop.
* **Two-stage request gate + Irreversible-Action Lock:** refuses new mutating
  calls once ``requests_used >= max_requests - mutating_cutoff_reserve`` if no
  mutation has started yet (preventing late half-edits), refuses all non-
  ``finish_qa`` tools at ``requests_used >= max_requests``, and defensively
  refuses any mutating tool call in ``audit_only`` mode.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from local_operator.harness.render import QA_FINISHER_UPDATE_PAYLOAD_KEY
from local_operator.harness.types import (
    AgentTool,
    ImageContent,
    TextContent,
    ToolResult,
)
from local_operator.harness.verifier import (
    EVIDENCE_BEGIN,
    EVIDENCE_END,
    MANIFEST_BEGIN,
    MANIFEST_END,
    MAX_MANIFEST_CHARS,
    MAX_REQUEST_CHARS,
    _bounded,
    build_source_evidence_dossier,
)

if TYPE_CHECKING:
    from local_operator.agent_profiles import AgentProfile
    from local_operator.harness.types import Message

#: Terminal host tool name used by the Independent Finisher to record its
#: structured QA outcome and stop the child loop cleanly.
FINISH_QA_TOOL_NAME = "finish_qa"

#: Code-defined role identifier for harness-launched Independent Finisher runs.
FINISHER_ROLE = "qa_finisher"

#: Character cap for the untrusted worker completion claim handed to Finisher
#: (anti-anchoring + compact cold prompt budget).
MAX_FINISHER_CLAIM_CHARS = 1_500

#: Tools always stripped from the Finisher's tool surface: coordination,
#: delegation, scheduling, persistent profile/memory/config/secret writes,
#: destructive admin deletes, and user prompts.
FINISHER_EXCLUDED_TOOLS: frozenset[str] = frozenset(
    {
        "task",
        "hub",
        "wait",
        "jobs",
        "wake",
        "monitor",
        "notify",
        "send",
        "sessions",
        "team",
        "team_delete",
        "agent",
        "bridge",
        "network",
        "ask",
        "ask_withdraw",
        "todo",
        "no_reply",
        "patience",
        "profile_proposal",
        "memory",
        "library",
        "tags",
        "project",
        "project_delete",
        "setting",
        "skill",
        "plugins",
        "harness_import",
        "integrations",
        "guard",
        "secret",
        "mcp__desktop_ask_user",
        "desktop_ask_user",
    }
)

#: Strict read-only tool allowlist when Finisher degrades to ``audit_only`` mode
#: (e.g., manual-approval interactive sessions where unattended edits are barred).
FINISHER_AUDIT_ONLY_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "read",
        "glob",
        "grep",
        "bash",
        "web_search",
        "web_fetch",
        "web_read",
    }
)

FinisherOutcome = Literal[
    "verified_clean",
    "fixed",
    "blocked_irreversible",
    "needs_fix",
    "inconclusive",
]
FinisherMode = Literal["verify_and_fix", "audit_only"]

#: Native and desktop tools known to be strictly read-only regardless of args.
_READ_ONLY_FINISHER_TOOLS: frozenset[str] = frozenset(
    {
        FINISH_QA_TOOL_NAME,
        "read",
        "glob",
        "grep",
        "web_search",
        "web_fetch",
        "web_read",
        "mcp__desktop_inspect_region",
        "desktop_inspect_region",
        "mcp__desktop_ui_tree",
        "desktop_ui_tree",
    }
)

#: Native and desktop tools that always mutate state.
_ALWAYS_MUTATING_FINISHER_TOOLS: frozenset[str] = frozenset(
    {
        "write",
        "edit",
        "mcp__desktop_start_service",
        "desktop_start_service",
    }
)

#: ``mcp__desktop_actions`` / ``desktop_actions`` action types that only observe
#: or reposition the viewport without mutating application or workspace state.
_READ_ONLY_DESKTOP_ACTION_TYPES: frozenset[str] = frozenset(
    {"screenshot", "wait", "move", "scroll"}
)

#: Effort values that stay below or equal to Finisher's default ``medium``.
_LOW_EFFORT_LEVELS: frozenset[str] = frozenset({"minimal", "low"})

#: Extra conservative ``eval`` mutation patterns beyond
#: ``artifact_ledger._is_mutating_eval_code``: nested ``tool(...)`` dispatch
#: (which can invoke ``edit``/``write``/``bash``/MCP tools), single-arg
#: ``Path(...).open("w"|"a"|"x"|"+")``, dynamic ``__import__(...)``, and
#: dynamic ``exec(...)``/``eval(...)`` execution.
_FINISHER_EVAL_MUTATING_RE = re.compile(
    r"""(?:\btool\s*\("""
    r"""|\b__import__\s*\("""
    r"""|\b(?:exec|eval)\s*\("""
    r"""|\.open\s*\(\s*(?:mode\s*=\s*)?[rRuU]?['"][rbtuU]*[wax+])"""
)

#: System instructions for full-capability ``verify_and_fix`` Independent Finisher.
FINISHER_INSTRUCTIONS = """\
You are an INDEPENDENT QA & Fix Finisher verifying a completed task from a fresh
context. Never trust the worker's completion claim; judge every deliverable
directly against the Verbatim User Request and raw primary sources.

Phase 1 — Independent Exhaustive Audit (BEFORE any edit):
1. Reconstruct every explicit requirement from the Verbatim User Request and raw
   primary source files on disk (exact filenames/paths, values, formulas, units,
   counts, formatting, sorting, boundaries, and live app/browser state).
2. Never spot-check when 100% programmatic verification fits in one compound
   script: check 100% of rows, sheets, formulas (`data_only=False`) AND cached
   values (`data_only=True`; catch `#REF!`, `#DIV/0!`, `#VALUE!`, `#NAME?`,
   `#N/A`, or hardcoded numbers where formulas belong), and borderline items.
3. For visual deliverables (PDFs, decks, documents, images, charts, HTML, video),
   render ALL pages/slides into a labeled contact-sheet grid and inspect it
   directly with `read`, zooming any suspicious seams, clipping, overlap, or
   misaligned charts. For live GUI/browser/service deliverables, inspect the live
   window, tabs, or records directly.
4. When external facts, citations, or URLs look questionable and web/search tools
   are available, verify them live.

Phase 2 — Bug-Only Surgical Fix + Direct Re-Verify:
1. If zero concrete defects exist: touch NOTHING and call
   `finish_qa(outcome="verified_clean")` immediately.
2. If concrete, tool-proven defects exist: fix ONLY the defective items in place
   while preserving all passing work. Never rename deliverables, never refactor
   or restyle passing output, and ALWAYS directly re-verify the saved, rendered,
   or live state with a non-error read/inspect/render tool AFTER your final edit.
3. Hard Irreversible-Action Lock: NEVER submit a second purchase, booking,
   payment, reservation, enrollment, order, email send, merge, or form submission
   when a confirmation, receipt, or submitted record already exists — even if
   another option looks slightly better. Only complete verifiably missing items
   (such as an unsubmitted cart or a missing Nth post/event) or edit an editable
   existing record in place; otherwise leave untouched and report
   `outcome="blocked_irreversible"` with concrete details in `unfixed_risks`.

Phase 3 — Terminal Report:
Call `finish_qa` ALONE in its own final turn (never batched with other tools).
When `outcome="fixed"` or `"blocked_irreversible"`, set `updated_final_response`
to a concise, factual summary of what was verified or corrected (or leave it
`""` if a strict structured output contract applies and the output value did not
change).
"""

#: System instructions for strictly read-only ``audit_only`` Independent Finisher
#: (used when unattended mutations are disallowed, e.g. manual-approval sessions).
FINISHER_AUDIT_ONLY_INSTRUCTIONS = """\
You are an INDEPENDENT read-only QA Auditor verifying a completed task from a
fresh context. Never trust the worker's completion claim; change NOTHING (no
file writes, edits, UI clicks, or external mutations).

Phase 1 — Independent Exhaustive Read-Only Audit:
1. Reconstruct every explicit requirement from the Verbatim User Request and raw
   primary source files on disk (exact filenames/paths, values, formulas, units,
   counts, formatting, boundaries, and observable state).
2. Run 100% programmatic verification in compound read-only commands where
   possible: check every row, sheet, formula (`data_only=False`) AND cached
   value (`data_only=True`), and every borderline case — never spot-check when a
   full check fits in one script.
3. For visual deliverables, inspect rendered images directly with `read` when
   viewable; for questionable external facts or citations, verify via web/search
   tools when available.

Phase 2 — Terminal Read-Only Verdict:
Call `finish_qa` ALONE in its own final turn (never batched with other tools).
- If zero concrete, tool-proven defects exist: call
  `finish_qa(outcome="verified_clean")`.
- If concrete, tool-proven defects exist: call
  `finish_qa(outcome="needs_fix", unfixed_risks=[...])` naming the exact file,
  line/cell/slide, and observed vs. expected evidence so the parent session can
  propose a targeted fix through user approval. Never call `outcome="fixed"` in
  read-only audit mode.
"""

_FINISH_QA_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "outcome": {
            "type": "string",
            "enum": [
                "verified_clean",
                "fixed",
                "blocked_irreversible",
                "needs_fix",
                "inconclusive",
            ],
        },
        "checks_run": {
            "type": "array",
            "minItems": 1,
            "maxItems": 6,
            "items": {"type": "string", "minLength": 1},
        },
        "defects_fixed": {
            "type": "array",
            "maxItems": 8,
            "items": {"type": "string"},
        },
        "unfixed_risks": {
            "type": "array",
            "maxItems": 6,
            "items": {"type": "string"},
        },
        "updated_final_response": {
            "type": "string",
            "maxLength": 2_000,
        },
    },
    "required": ["outcome", "checks_run"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class FinisherLimits:
    """Request, late-mutation cutoff, and wall-clock budgets for one Finisher run."""

    max_requests: int = 10
    mutating_cutoff_reserve: int = 2
    wall_s: float = 150.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_requests, bool)
            or not isinstance(self.max_requests, int)
            or self.max_requests < 1
        ):
            raise ValueError("max_requests must be an integer of at least 1")
        if (
            isinstance(self.mutating_cutoff_reserve, bool)
            or not isinstance(self.mutating_cutoff_reserve, int)
            or self.mutating_cutoff_reserve < 0
            or self.mutating_cutoff_reserve > self.max_requests
        ):
            raise ValueError(
                "mutating_cutoff_reserve must be an integer between 0 and max_requests"
            )
        if (
            isinstance(self.wall_s, bool)
            or not isinstance(self.wall_s, (int, float))
            or not math.isfinite(self.wall_s)
            or self.wall_s <= 0
        ):
            raise ValueError("wall_s must be a positive finite number")

    @property
    def mutating_cutoff_request(self) -> int:
        """Request count at which brand-new mutations freeze when none have started."""
        return self.max_requests - self.mutating_cutoff_reserve

    def as_record(self) -> dict[str, Any]:
        return {
            "max_requests": self.max_requests,
            "mutating_cutoff_reserve": self.mutating_cutoff_reserve,
            "wall_s": float(self.wall_s),
        }


@dataclass(frozen=True)
class FinisherResult:
    """Structured outcome and telemetry record produced by one Finisher run."""

    outcome: FinisherOutcome
    mode: FinisherMode
    checks_run: tuple[str, ...]
    defects_fixed: tuple[str, ...]
    unfixed_risks: tuple[str, ...]
    updated_final_response: str
    mutated: bool
    ended_by: str
    requests: int
    tool_calls: int
    mutating_tool_calls: int
    saw_image: bool
    effort: str | None
    wall_s: float
    cost_usd: float
    usage: dict[str, Any] | None
    job_id: str | None
    transcript_dir: str | None
    model: str | None
    unverified_post_mutation: bool = False

    def as_record(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "mode": self.mode,
            "checks_run": list(self.checks_run),
            "defects_fixed": list(self.defects_fixed),
            "unfixed_risks": list(self.unfixed_risks),
            "updated_final_response": self.updated_final_response,
            "mutated": self.mutated,
            "ended_by": self.ended_by,
            "requests": self.requests,
            "tool_calls": self.tool_calls,
            "mutating_tool_calls": self.mutating_tool_calls,
            "saw_image": self.saw_image,
            "effort": self.effort,
            "wall_s": round(self.wall_s, 3),
            "cost_usd": self.cost_usd,
            "usage": self.usage,
            "job_id": self.job_id,
            "transcript_dir": self.transcript_dir,
            "model": self.model,
            "unverified_post_mutation": self.unverified_post_mutation,
        }


class FinishQaParams(BaseModel):
    """Validated payload accepted by the terminal ``finish_qa`` host tool."""

    model_config = ConfigDict(extra="ignore")

    outcome: FinisherOutcome
    checks_run: list[str] = Field(min_length=1, max_length=6)
    defects_fixed: list[str] = Field(default_factory=list, max_length=8)
    unfixed_risks: list[str] = Field(default_factory=list, max_length=6)
    updated_final_response: str = Field(default="", max_length=2_000)

    @field_validator("checks_run")
    @classmethod
    def _validate_checks_run(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if not cleaned:
            raise ValueError("checks_run must contain at least one non-empty check description")
        return cleaned

    @field_validator("defects_fixed", "unfixed_risks")
    @classmethod
    def _clean_optional_items(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]


@dataclass
class FinisherState:
    """Mutable per-run state shared across Finisher hooks and ``finish_qa``."""

    tool_calls: int = 0
    mutating_tool_calls: int = 0
    mutated_since_last_read: bool = False
    saw_image: bool = False
    accepted_params: FinishQaParams | None = None
    validation_retries: dict[str, int] = field(default_factory=dict)
    requests_used: int = 0
    batch_has_other_tools: bool = False
    #: Snapshot of ``mutating_tool_calls`` captured at the start of each
    #: assistant turn so an outer ``eval`` completion can never clear
    #: ``mutated_since_last_read`` if a nested mutation ran inside that turn.
    turn_start_mutating_calls: int | None = None


def is_finisher_mutating_tool_call(tool_name: str, arguments: dict[str, Any] | None) -> bool:
    """Conservatively classify whether one Finisher tool call may mutate state.

    Delegates ``bash`` and ``eval`` classification to
    :mod:`local_operator.harness.artifact_ledger` so shell/AST accuracy fixes
    stay single-sourced. Unknown or unrecognized MCP tools default to ``True``
    (fail closed under the late-mutation cutoff and ``audit_only`` fence).
    """
    from local_operator.harness.artifact_ledger import (
        _is_mutating_eval_code,
        _is_mutating_shell_command,
    )

    name = (tool_name or "").strip()
    if name in _READ_ONLY_FINISHER_TOOLS:
        return False
    if name in _ALWAYS_MUTATING_FINISHER_TOOLS:
        return True
    if name in ("mcp__desktop_actions", "desktop_actions"):
        if not isinstance(arguments, dict):
            return True
        actions = arguments.get("actions")
        if not isinstance(actions, list) or not actions:
            return True
        return not all(
            isinstance(entry, dict)
            and str(entry.get("type", "")).strip().lower() in _READ_ONLY_DESKTOP_ACTION_TYPES
            for entry in actions
        )
    if name == "bash":
        if arguments is not None and not isinstance(arguments, dict):
            return True
        command = str((arguments or {}).get("command") or "")
        return _is_mutating_shell_command(command)
    if name == "eval":
        if arguments is not None and not isinstance(arguments, dict):
            return True
        code = str((arguments or {}).get("code") or "")
        return _is_mutating_eval_code(code) or bool(_FINISHER_EVAL_MUTATING_RE.search(code))
    # Conservative do-no-harm default for any other/unknown tool.
    return True


def finisher_profile(*, audit_only: bool = False) -> "AgentProfile":
    """Code-defined Independent Finisher role (never loaded from mutable registry).

    In ``verify_and_fix`` mode (``audit_only=False``), ``tools=()`` leaves tool
    selection to :attr:`ChildSurface.ceiling` (parent's native + MCP inventory
    minus :data:`FINISHER_EXCLUDED_TOOLS`). In ``audit_only`` mode, ``tools``
    pins :data:`FINISHER_AUDIT_ONLY_ALLOWED_TOOLS` as defense-in-depth beside
    ``ChildSurface.ceiling`` and ``ChildSurface.readonly_shell=True``.
    """
    from local_operator.agent_profiles import AgentProfile

    return AgentProfile(
        name=FINISHER_ROLE,
        label="QA Finisher",
        description=(
            "Independent read-only QA audit of a finished task's deliverable."
            if audit_only
            else "Independent fresh-context QA audit and surgical bug-fix finisher."
        ),
        instructions=FINISHER_AUDIT_ONLY_INSTRUCTIONS if audit_only else FINISHER_INSTRUCTIONS,
        tools=tuple(sorted(FINISHER_AUDIT_ONLY_ALLOWED_TOOLS)) if audit_only else (),
        may_delegate=False,
    )


def finisher_ceiling(
    parent_tool_names: Collection[str] | None = None,
    *,
    audit_only: bool = False,
) -> frozenset[str]:
    """Compute the :attr:`ChildSurface.ceiling` for a Finisher launch."""
    if audit_only:
        if parent_tool_names is None:
            return FINISHER_AUDIT_ONLY_ALLOWED_TOOLS
        return frozenset(parent_tool_names) & FINISHER_AUDIT_ONLY_ALLOWED_TOOLS
    if parent_tool_names is None:
        return frozenset()
    return frozenset(parent_tool_names) - FINISHER_EXCLUDED_TOOLS


def _content_has_image(content: Sequence[Any]) -> bool:
    for block in content:
        if isinstance(block, ImageContent):
            return True
        if isinstance(block, dict) and block.get("type") == "image" and block.get("data"):
            return True
    return False


def build_finisher_on_tool_result(
    state: FinisherState,
) -> Callable[[str, dict[str, Any], list[Any], bool], None]:
    """Return the :attr:`ChildSurface.on_tool_result` callback updating ``state``.

    Rules:
    * Ignores ``finish_qa`` itself (the terminal verdict call never counts as an
      inspection read or mutation).
    * Ignores ``is_error=True`` results for ``tool_calls``, ``saw_image``,
      ``mutating_tool_calls``, and clearing ``mutated_since_last_read`` so a
      refused or failed call can neither satisfy Gate 2 (``zero_tools``), fake
      a post-mutation verification read, nor poison the late-mutation cutoff.
    * Counts every successful non-``finish_qa`` tool call in ``state.tool_calls``.
    * Sets ``state.saw_image = True`` ONLY when a non-error result carries an
      image content block.
    * Non-error mutating calls increment ``mutating_tool_calls`` and set
      ``mutated_since_last_read = True``; non-error read/inspect calls clear
      ``mutated_since_last_read = False`` (except an outer ``eval`` result
      whose assistant turn saw a nested mutating call).
    """

    def on_tool_result(
        tool_name: str,
        arguments: dict[str, Any],
        content: list[Any],
        is_error: bool,
    ) -> None:
        if tool_name == FINISH_QA_TOOL_NAME:
            return
        if is_error:
            return
        state.tool_calls += 1
        if _content_has_image(content):
            state.saw_image = True
        if is_finisher_mutating_tool_call(tool_name, arguments):
            state.mutating_tool_calls += 1
            state.mutated_since_last_read = True
        else:
            nested_mutation_this_turn = (
                tool_name == "eval"
                and state.turn_start_mutating_calls is not None
                and state.mutating_tool_calls > state.turn_start_mutating_calls
            )
            if not nested_mutation_this_turn:
                state.mutated_since_last_read = False

    return on_tool_result


def build_finisher_on_assistant_message(
    state: FinisherState,
) -> Callable[[str, tuple[str, ...], str | None], None]:
    """Return a helper for :attr:`ChildSurface.on_assistant_message` tracking
    whether the assistant turn emitted any non-``finish_qa`` tool call.

    Checking ``any(name != FINISH_QA_TOOL_NAME ...)`` rejects both sibling
    batches (``("read", "finish_qa")``) and nested ``eval`` invocations
    (``("eval",)`` calling ``tool("finish_qa", ...)``).
    """

    def on_assistant_message(
        _text: str,
        tool_names: tuple[str, ...],
        _stop_reason: str | None,
    ) -> None:
        state.batch_has_other_tools = any(name != FINISH_QA_TOOL_NAME for name in tool_names)
        state.turn_start_mutating_calls = state.mutating_tool_calls

    return on_assistant_message


def build_finisher_tool_gate(
    state: FinisherState,
    limits: FinisherLimits,
    audit_only: bool = False,
) -> Callable[[str, dict[str, Any] | None], str | None]:
    """Build the two-stage :attr:`ChildSurface.tool_gate` for a Finisher run.

    1. ``finish_qa`` is always permitted (and additionally listed in
       ``ungated_host_tools``).
    2. At ``requests_used >= limits.max_requests``: refuse every non-``finish_qa``
       tool call and instruct an immediate standalone ``finish_qa`` call.
    3. In ``audit_only`` mode: defensively refuse any mutating tool call.
    4. At ``requests_used >= limits.max_requests - limits.mutating_cutoff_reserve``
       when ``state.mutating_tool_calls == 0``: refuse mutating tool calls so
       Finisher never starts a risky half-finished edit with <= reserve turns
       remaining, while still allowing read-only verification and ``finish_qa``.
    """

    def gate(tool_name: str, arguments: dict[str, Any] | None = None) -> str | None:
        if tool_name == FINISH_QA_TOOL_NAME:
            return None
        if state.requests_used >= limits.max_requests:
            return (
                f"Finisher request budget reached ({state.requests_used} of "
                f"{limits.max_requests}): stop calling tools and call "
                f"`{FINISH_QA_TOOL_NAME}` alone now from what you have already verified."
            )
        if audit_only and is_finisher_mutating_tool_call(tool_name, arguments):
            return (
                f"Refused mutating tool call '{tool_name}': this QA finisher is "
                "running in read-only audit_only mode. Run read-only verification "
                f"or call `{FINISH_QA_TOOL_NAME}` with outcome='needs_fix'."
            )
        if (
            state.requests_used >= limits.mutating_cutoff_request
            and state.mutating_tool_calls == 0
            and is_finisher_mutating_tool_call(tool_name, arguments)
        ):
            return (
                f"Refused late mutating tool call '{tool_name}' at request "
                f"{state.requests_used} of {limits.max_requests} (the final "
                f"{limits.mutating_cutoff_reserve} request(s) are reserved for "
                "read-only verification and verdict so no half-edit starts late). "
                f"Finish read-only verification or call `{FINISH_QA_TOOL_NAME}` alone."
            )
        return None

    return gate


def _format_finish_qa_validation_error(error: ValidationError) -> str:
    problems: list[str] = []
    for item in error.errors(include_url=False):
        where = ""
        for part in item["loc"]:
            where += f"[{part}]" if isinstance(part, int) else f".{part}" if where else str(part)
        got = item["input"]
        echo = item["type"] != "missing" and not isinstance(got, (dict, list))
        got_repr = f" (got {json.dumps(got, ensure_ascii=False)})" if echo else ""
        problems.append(f"- {where or 'payload'}: {item['msg']}{got_repr}")
    return "Invalid finish_qa arguments:\n" + "\n".join(problems)


def build_finish_qa_tool(
    state: FinisherState,
    *,
    audit_only: bool = False,
    needs_visual_audit: bool = False,
    has_local_visual_deliverables: bool = False,
    can_send_images: bool = True,
    on_accepted: Callable[[], None] | None = None,
    is_parallel_with_other_tools: Callable[[], bool] | None = None,
    can_retry_validation: Callable[[], bool] | None = None,
) -> AgentTool:
    """Build the Finisher's terminal ``finish_qa`` host tool with 4 deterministic gates.

    Gates enforced before accepting ``state.accepted_params``:
    1. **Standalone check:** rejects whenever ``finish_qa`` is batched with
       another tool call in the same assistant turn.
    2. **Non-zero inspection:** rejects once if ``state.tool_calls == 0``.
    3. **Visual inspection:** rejects once if visual audit is required on a
       vision-capable model and no non-error tool result returned an image block.
    4. **Post-mutation re-verify:** rejects once if the Finisher mutated state
       (or claims ``outcome="fixed"``) and ``state.mutated_since_last_read`` is
       still True.
    5. **Audit-only guard:** in ``audit_only`` mode, rejects once if
       ``outcome == "fixed"`` (reminding to use ``"needs_fix"``) and downgrades
       a repeated ``"fixed"`` submission to ``"needs_fix"`` so an audit-only run
       can never falsely claim it fixed artifacts.
    """
    requires_visual_image = bool(needs_visual_audit or has_local_visual_deliverables)

    def _error_result(tool_call_id: str, message: str) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name=FINISH_QA_TOOL_NAME,
            content=[TextContent(text=message)],
            is_error=True,
        )

    def _try_consume_gate_retry(gate_key: str) -> bool:
        if can_retry_validation is not None and not can_retry_validation():
            return False
        if state.validation_retries.get(gate_key, 0) >= 1:
            return False
        state.validation_retries[gate_key] = state.validation_retries.get(gate_key, 0) + 1
        return True

    async def execute(  # type: ignore[no-untyped-def]
        tool_call_id, args, signal=None, on_update=None, context=None
    ) -> ToolResult:
        del signal, on_update, context
        # Idempotent against duplicate standalone ``finish_qa`` calls in one turn.
        if state.accepted_params is not None:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=FINISH_QA_TOOL_NAME,
                content=[TextContent(text="QA outcome already recorded.")],
                is_error=False,
            )
        # Gate 1: standalone call (never batched alongside inspection/edit tools).
        parallel = (
            is_parallel_with_other_tools()
            if is_parallel_with_other_tools is not None
            else state.batch_has_other_tools
        )
        if parallel:
            return _error_result(
                tool_call_id,
                f"Call `{FINISH_QA_TOOL_NAME}` alone in a separate final turn after all "
                "inspection and edit tool calls finish.",
            )
        if not isinstance(args, dict):
            return _error_result(
                tool_call_id,
                'Invalid finish_qa payload: expected a JSON object with "outcome" '
                'and "checks_run".',
            )
        try:
            params = FinishQaParams.model_validate(args)
        except ValidationError as error:
            return _error_result(tool_call_id, _format_finish_qa_validation_error(error))

        # Audit-only mode guard: read-only auditor may never claim outcome="fixed".
        if audit_only and params.outcome == "fixed":
            if _try_consume_gate_retry("audit_only_fixed"):
                return _error_result(
                    tool_call_id,
                    "This QA check is running in read-only audit_only mode and cannot "
                    'apply fixes. Call `finish_qa` with outcome="needs_fix" and list '
                    'each defect in unfixed_risks (or outcome="verified_clean" if none).',
                )
            # Second attempt (or no retry headroom left): fail closed to needs_fix.
            params = params.model_copy(update={"outcome": "needs_fix"})

        # Gate 2: at least one real inspection tool must have run.
        if state.tool_calls == 0 and _try_consume_gate_retry("zero_tools"):
            return _error_result(
                tool_call_id,
                "Run at least one real inspection tool (read, bash, grep, glob, or "
                f"desktop/browser inspect) to verify the deliverables before calling "
                f"`{FINISH_QA_TOOL_NAME}`.",
            )

        # Gate 3: visual deliverables require direct image inspection on vision models.
        if (
            requires_visual_image
            and can_send_images
            and not state.saw_image
            and _try_consume_gate_retry("visual_audit")
        ):
            return _error_result(
                tool_call_id,
                "Visual deliverables require direct visual inspection before calling "
                f"`{FINISH_QA_TOOL_NAME}`. Render the deliverable pages/slides (e.g. a "
                "labeled contact-sheet PNG) and view it via `read` (or inspect the live "
                "UI/browser screenshot), then call `finish_qa`.",
            )

        # Gate 4: any mutation must be followed by a non-error read/inspect check.
        if (
            (params.outcome == "fixed" or state.mutating_tool_calls > 0)
            and state.mutated_since_last_read
            and _try_consume_gate_retry("post_mutation_reverify")
        ):
            return _error_result(
                tool_call_id,
                "State was mutated since your last verification read. Directly re-verify "
                "the saved, rendered, or live deliverable with a non-error read/inspect/"
                f"render tool AFTER your final edit, then call `{FINISH_QA_TOOL_NAME}`.",
            )

        state.accepted_params = params
        if on_accepted is not None:
            on_accepted()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name=FINISH_QA_TOOL_NAME,
            content=[TextContent(text="QA outcome recorded.")],
            is_error=False,
        )

    return AgentTool(
        name=FINISH_QA_TOOL_NAME,
        label="Finish QA",
        description=(
            "Record the final Independent QA & Fix Finisher outcome. Call `finish_qa` "
            "ALONE in its own final turn AFTER all inspection, fix, and post-edit "
            "re-verification tools have finished."
        ),
        parameters=_FINISH_QA_PARAMETERS,
        approval_tier="read",
        concurrency="exclusive",
        execute=execute,
    )


def build_finisher_prompt(
    *,
    request: str,
    claim: str,
    artifact_manifest: str | None = None,
    messages: Sequence["Message"] | None = None,
    source_dossier: str | None = None,
    local_source_paths: Collection[str] = (),
    secrets: Sequence[str] = (),
    has_output_contract: bool = False,
    needs_visual_audit: bool = False,
    irreversible_signals_detected: bool = False,
    audit_only: bool = False,
    limits: FinisherLimits | None = None,
    max_claim_chars: int = MAX_FINISHER_CLAIM_CHARS,
) -> str:
    """Build the anti-anchoring task prompt for an Independent Finisher child.

    Section ordering is load-bearing for independence:
    1. ``## Verbatim User Request`` (up to ``MAX_REQUEST_CHARS``).
    2. ``## Ground-Truth Execution Manifest & Raw Source Leads`` (reusing the
       deterministic artifact manifest and 3-tier source dossier while preserving
       ``local_source_paths`` exclusion so local files are read fresh on disk).
    3. Optional ``## Structural Constraints`` (only when output-contract, visual
       audit, irreversible-action lock, ``audit_only``, or budget notes apply).
    4. ``## UNTRUSTED WORKER CLAIM (verify independently — do not trust)``
       (secret-scrubbed WHOLE before capping at ``MAX_FINISHER_CLAIM_CHARS``).
    """
    from local_operator.redaction_shapes import scrub_secrets

    sections: list[str] = [
        "## Verbatim User Request",
        _bounded(request, MAX_REQUEST_CHARS) or "(empty)",
    ]

    # Section 2: Ground-truth manifest + Tier 1/2/3 source leads (excluding local parses).
    lead_blocks: list[str] = []
    if artifact_manifest and artifact_manifest.strip():
        scrubbed_manifest = scrub_secrets(artifact_manifest.strip(), secrets)
        fenced_manifest = _bounded(
            scrubbed_manifest.replace(MANIFEST_END, "[end marker removed]"),
            MAX_MANIFEST_CHARS,
        )
        lead_blocks.append(f"{MANIFEST_BEGIN}\n{fenced_manifest}\n{MANIFEST_END}")

    resolved_dossier = source_dossier
    if resolved_dossier is None and messages:
        resolved_dossier = build_source_evidence_dossier(
            messages,
            local_source_paths=local_source_paths,
            secrets=secrets,
        )
    if resolved_dossier and resolved_dossier.strip():
        scrubbed_dossier = scrub_secrets(resolved_dossier.strip(), secrets)
        fenced_dossier = scrubbed_dossier.replace(EVIDENCE_END, "[end marker removed]")
        lead_blocks.append(f"{EVIDENCE_BEGIN}\n{fenced_dossier}\n{EVIDENCE_END}")

    sections.append("")
    sections.append("## Ground-Truth Execution Manifest & Raw Source Leads")
    if lead_blocks:
        sections.append("\n\n".join(lead_blocks))
    else:
        sections.append(
            "(No execution manifest or external source leads recorded; "
            "inspect the workspace directly.)"
        )

    # Section 3 (optional): Structural constraints applicable to this turn.
    constraints: list[str] = []
    if has_output_contract:
        constraints.append(
            '- Active structured output contract: keep `updated_final_response=""` '
            "unless the structured output value itself changed."
        )
    if needs_visual_audit:
        constraints.append(
            "- Visual deliverables require direct visual inspection: render pages/slides "
            "(e.g. a labeled contact-sheet PNG) and view with `read`, or inspect the live "
            "UI/browser screenshot before calling `finish_qa`."
        )
    if irreversible_signals_detected:
        constraints.append(
            "- Irreversible-action signals detected: strictly enforce the Irreversible-Action "
            "Lock — never duplicate an existing purchase, booking, payment, reservation, "
            "order, email send, merge, or form submission; report `blocked_irreversible` if "
            "an issue cannot be edited safely in place."
        )
    if audit_only:
        constraints.append(
            "- Read-only `audit_only` mode: change nothing; report any tool-proven defects "
            'with `finish_qa(outcome="needs_fix", unfixed_risks=[...])`.'
        )
    if limits is not None:
        constraints.append(
            f"- Budget: at most {limits.max_requests} requests ({limits.wall_s:.0f}s wall cap); "
            f"new mutations freeze at request {limits.mutating_cutoff_request} if no fix has "
            "started yet."
        )
    if constraints:
        sections.append("")
        sections.append("## Structural Constraints")
        sections.extend(constraints)

    # Section 4 (last — anti-anchoring): scrub whole claim before capping length.
    scrubbed_claim = scrub_secrets(claim or "", secrets)
    sections.append("")
    sections.append("## UNTRUSTED WORKER CLAIM (verify independently — do not trust)")
    sections.append(_bounded(scrubbed_claim, max_claim_chars) or "(no text)")

    return "\n".join(sections) + "\n"


def resolve_finisher_effort(
    *,
    parent_effort: str | None,
    has_unresolved_caveats: bool,
    guardrail_blocks: int,
) -> str:
    """Choose the Finisher's reasoning effort (default ``medium``, capped at ``high``).

    * Never returns ``"xhigh"`` even when ``parent_effort == "xhigh"`` (preventing
      runaway reasoning-token spend on reasoning-heavy models).
    * Escalates ONLY when ``has_unresolved_caveats`` is True or
      ``guardrail_blocks > 0``.
    * Respects deliberately low-effort parents (``"low"`` / ``"minimal"``) when no
      escalation trigger fired, escalating them cleanly to ``"medium"`` when a
      trigger fired.
    """
    normalized = (parent_effort or "").strip().lower()
    safe_guardrails = (
        0
        if isinstance(guardrail_blocks, bool) or not isinstance(guardrail_blocks, int)
        else guardrail_blocks
    )
    escalate = bool(has_unresolved_caveats) or safe_guardrails > 0
    if normalized in _LOW_EFFORT_LEVELS:
        return "medium" if escalate else normalized
    return "high" if escalate else "medium"


__all__ = [
    "FINISH_QA_TOOL_NAME",
    "FINISHER_AUDIT_ONLY_ALLOWED_TOOLS",
    "FINISHER_AUDIT_ONLY_INSTRUCTIONS",
    "FINISHER_EXCLUDED_TOOLS",
    "FINISHER_INSTRUCTIONS",
    "FINISHER_ROLE",
    "FinishQaParams",
    "FinisherLimits",
    "FinisherMode",
    "FinisherOutcome",
    "FinisherResult",
    "FinisherState",
    "MAX_FINISHER_CLAIM_CHARS",
    "QA_FINISHER_UPDATE_PAYLOAD_KEY",
    "build_finish_qa_tool",
    "build_finisher_on_assistant_message",
    "build_finisher_on_tool_result",
    "build_finisher_prompt",
    "build_finisher_tool_gate",
    "finisher_ceiling",
    "finisher_profile",
    "is_finisher_mutating_tool_call",
    "resolve_finisher_effort",
]
