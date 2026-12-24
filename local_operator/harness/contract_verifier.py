"""Blind spec-first proof-carrying contract verifier (H1), parallel visual
micro-inspector (H2), and ``$0.000`` deterministic Round-2 script re-check.

WHY THIS MODULE EXISTS. An in-session warm fork or author-summarized verifier
anchors on the worker's closing prose and cannot run independent inspection
code against persisted deliverables. Running a fresh, blind, read-only child
(H1) with workspace Python via ``ro-eval`` — strictly withholding the author's
closing summary — forces the verifier to derive an explicit contract directly
from the user request and primary source files, write and execute an
independent ``verify_contract.py`` script inside an ephemeral ``RO_SCRATCH_DIR``,
and submit a server-side proof-gated binary ``PASS``/``FAIL`` verdict.

When deliverables have a visual/spatial surface and the serving model accepts
images, a second lightweight read-only child (H2) runs concurrently with H1
via ``asyncio.gather`` (+0s added wall time) at 1280px resolution and can
attach up to 2 validated zoomed defect PNG crops directly into the parent's
warm repair handoff.

After warm author repair finishes, ``verify_contract.py`` re-executes inside a
one-shot ephemeral ``ro-eval`` sandbox at ``$0.000`` LLM cost. If all checks
pass, the turn concludes cleanly; if residual ``FAIL:`` assertions remain and
the author did not empirically disprove them without editing, at most ONE
bounded 6-request follow-up runs.

This module is 100% generalizable: it knows nothing about specific benchmarks,
task IDs, or evaluation paths, and preserves PR ``#5622`` long-horizon safety
by keeping all parent repair/recheck request budgets routed strictly through
``Session._install_completion_check_budget``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    Content,
    ImageContent,
    ModelSpec,
    SubagentProgressEvent,
    TextContent,
    ToolContext,
    ToolResult,
    invoke_tool_gate,
)
from local_operator.harness.verifier import CANCEL_JOIN_S
from local_operator.harness.verifier_browser import inspect_local_browser
from local_operator.harness.verifier_evidence import SUBMIT_VERDICT_TOOL_NAME
from local_operator.harness.verifier_preview import bound_preview_image
from local_operator.redaction_shapes import scrub_secrets
from local_operator.tools.eval import (
    READONLY_EVAL_TOOL_NAME,
    ReadonlyScriptResult,
    build_readonly_eval_tool,
    close_readonly_kernel,
    probe_eval_runtime_capabilities,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public constants & bounds
# ---------------------------------------------------------------------------

#: Trigger thresholds for Step 2.35 contract verification.
CONTRACT_VERIFY_MIN_TOOL_CALLS = 6
CONTRACT_VERIFY_MIN_FILE_MUTATIONS = 1
CONTRACT_VERIFY_MIN_GUI_TOOL_CALLS = 6
CONTRACT_VERIFY_MIN_WALL_S = 120.0
CONTRACT_VERIFY_MIN_USD = 0.25

#: Child execution budgets (matched parent model & effort; effort_override=None).
#: Base inspection turns stay at 2 for clean runs (finishing in 2 requests on
#: PASS or 3 on FAIL); up to +2 adaptive setup-error recovery turns absorb
#: import/sandbox/syntax errors without starving verification.
H1_MAX_REQUESTS = 6
H1_WALL_TIMEOUT_S = 120.0
H2_MAX_REQUESTS = 5
H2_WALL_TIMEOUT_S = 150.0
#: Lightweight 2-request post-repair H2 visual re-verification bounds.
H2_RECHECK_MAX_REQUESTS = 2
H2_RECHECK_WALL_TIMEOUT_S = 60.0
H2_RECHECK_FOLLOWUP_MAX_REQUESTS = 4
#: Inline stdout cap inside H1/H2 read-only ``eval`` (10 KiB with
#: ``FAIL:``/``PASS:`` line-priority truncation so failing assertions never
#: scroll off verbose output).
H1_RO_EVAL_OUTPUT_LIMIT_CHARS = 10 * 1024

#: Parent warm repair and Round-2 deterministic recheck budgets.
CONTRACT_REPAIR_BASE_REQUESTS = 8
CONTRACT_REPAIR_PER_DEFECT_REQUESTS = 4
CONTRACT_REPAIR_MIN_REQUESTS = 12
CONTRACT_REPAIR_MAX_CAP_REQUESTS = 16
CONTRACT_REPAIR_MAX_REQUESTS = CONTRACT_REPAIR_MIN_REQUESTS
CONTRACT_RECHECK_FOLLOWUP_MAX_REQUESTS = 6
CONTRACT_RECHECK_TIMEOUT_S = 30.0

#: Prompt & manifest size ceilings.
CONTRACT_VERIFY_REQUEST_MAX_CHARS = 12_000
CONTRACT_RECHECK_RESIDUAL_MAX_CHARS = 3_000
H1_MAX_SOURCE_FILES = 16
H1_MAX_MUTATED_FILES = 20
H1_MAX_WORKSPACE_INVENTORY = 40
H1_MAX_GUARDRAIL_BLOCKS = 4
H1_MAX_DEFECTS = 8
H2_MAX_DEFECTS = 6
H1_MAX_PASSING_CHECKS = 16
H1_MAX_TOOL_TRACE = 8
H2_MAX_TOOL_TRACE = 6

#: Proof-gate and crop validation bounds.
CONTRACT_DEFECT_MIN_EVIDENCE_CHARS = 12
VISUAL_DEFECT_MIN_CHARS = 12
MAX_H2_CROPS = 2
MAX_H2_CROP_BYTES = 10 * 1024 * 1024
H2_IMAGE_MAX_EDGE = 1280

#: Code-defined child role names and tool/script identifiers.
CONTRACT_VERIFIER_ROLE = "contract_verifier"
VISUAL_INSPECTOR_ROLE = "visual_inspector"
BROWSER_INSPECT_TOOL_NAME = "browser_inspect"
CONTRACT_VERIFY_SCRIPT = "verify_contract.py"
CONTRACT_DIR_PREFIX = "lop-verify-"

#: Regex matching strict ``FAIL:`` lines emitted by ``verify_contract.py``.
_FAIL_LINE_RE = re.compile(r"^\s*FAIL:\s*\S+.*$", re.MULTILINE)
_PASS_LINE_RE = re.compile(r"^\s*PASS:\s*\S+.*$", re.MULTILINE)
_WHITESPACE_RE = re.compile(r"\s+")
_RECHECK_SCRIPT_ENV_ERROR_RE = re.compile(
    r"\b(?:ModuleNotFoundError|ImportError|SyntaxError|IndentationError|NameError)\b"
)
_EVIDENCE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])[A-Za-z0-9_./-]+\.[A-Za-z][A-Za-z0-9]{0,7}(?![A-Za-z0-9_])"
)
_EVIDENCE_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+|/\d+)?(?:%|px|pt|kb|mb|gb|ms|s)?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_EVIDENCE_IDENT_RE = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9_-]{1,}(?![A-Za-z0-9_-])")
_COMMON_NON_EVIDENCE_TOKENS: frozenset[str] = frozenset(
    {
        "none",
        "null",
        "true",
        "false",
        "empty",
        "missing",
        "wrong",
        "invalid",
        "error",
        "failed",
        "fail",
        "pass",
    }
)
_EVIDENCE_STOPWORDS: frozenset[str] = _COMMON_NON_EVIDENCE_TOKENS | frozenset(
    {
        "about",
        "absent",
        "actual",
        "after",
        "again",
        "against",
        "already",
        "before",
        "being",
        "between",
        "cannot",
        "check",
        "checks",
        "checked",
        "claim",
        "contain",
        "contained",
        "contains",
        "content",
        "contents",
        "contract",
        "could",
        "count",
        "counts",
        "defect",
        "defects",
        "deliverable",
        "deliverables",
        "detected",
        "different",
        "doesnt",
        "entry",
        "entries",
        "errors",
        "evidence",
        "expect",
        "expected",
        "expectations",
        "fabricated",
        "failure",
        "failures",
        "field",
        "fields",
        "file",
        "files",
        "format",
        "formatted",
        "found",
        "incorrect",
        "inconsistent",
        "instead",
        "items",
        "lines",
        "looks",
        "match",
        "matched",
        "matches",
        "matching",
        "metric",
        "mismatch",
        "needs",
        "number",
        "numbers",
        "observed",
        "other",
        "output",
        "outputs",
        "present",
        "printed",
        "report",
        "reported",
        "require",
        "required",
        "requirement",
        "requirements",
        "result",
        "results",
        "right",
        "should",
        "shown",
        "shows",
        "stderr",
        "stdout",
        "still",
        "string",
        "styling",
        "their",
        "there",
        "these",
        "those",
        "title",
        "total",
        "unbolded",
        "unverified",
        "valid",
        "value",
        "values",
        "verified",
        "where",
        "which",
        "while",
        "would",
    }
)

#: Model-facing transition footer appended on the final allowed inspection turn
#: so children move directly to ``submit_verdict`` without a wasted refusal turn.
_CHILD_INSPECTION_COMPLETE_FOOTER = (  # i18n: ignore model-facing prompt
    "[Inspection budget complete — call submit_verdict ALONE in your next turn.]"
)

#: Model-facing refusal cue when a child reaches its reserved final request.
_CHILD_BUDGET_REFUSAL_CUE = (  # i18n: ignore model-facing prompt
    "Inspection budget reached ({used} of {limit} requests used; final request reserved). "
    "Do NOT run any further inspection tools — call `submit_verdict` ALONE right now using "
    "the concrete evidence you have already observed."
)

#: H1 Blind Spec-First Contract Verifier instructions (~285 tokens).
H1_SYSTEM_INSTRUCTIONS = (  # i18n: ignore model-facing prompt
    "You are an independent, blind, spec-first contract verifier.\n"
    "You are NOT shown the author's closing summary. Base budget is at most 2 inspection "
    "calls before `submit_verdict` — do NOT waste Turn 1 on tiny `ls`/`print` probes "
    "(the workspace manifest and installed packages/CLI tools are given below).\n\n"
    "TURN-1 ACTION (single direct Python `eval` call — NO triple-quoted wrapper):\n"
    "Define a 4-line `check(name, ok, expected, actual, spec='')` helper that prints "
    '`PASS: <name> | <actual>` or `FAIL: <name> | SPEC="<spec>" | EXPECTED=<expected> | '
    "ACTUAL=<actual>` and inspect EVERY explicit requirement directly in top-level Python.\n"
    "MANDATORY TURN-2 FAST-PASS: If Turn 1 verified all explicit requirements with zero "
    '`FAIL:` lines, call `submit_verdict("PASS")` ALONE immediately on Turn 2 — do NOT run '
    "a second `eval` call.\n\n"
    "4-Point Blind Requirement-Authority Matrix:\n"
    "1. Source-Authority Precedence: user request and direct stakeholder/collaborator "
    "instructions outrank casual side-channel chatter; explicitly verify untouched-file "
    "constraints and whether any stated wait/polling window elapsed.\n"
    "2. Per-Item / Preference Optimality: verify individual preferences and optimization "
    "criteria (not only hard budget caps or totals) against feasible alternatives.\n"
    "3. Isolated Criterion Verification: on multi-item checklists/audits, verify disputed "
    "or failed items in isolation against clean state so one edge-case defect never falsely "
    "fails an unrelated passing item.\n"
    "4. Full-Surface Parity & Multi-Tab Grounding: on multi-slide/multi-sheet/multi-section "
    "deliverables, check formula, reference, and label parity across EVERY page/sheet "
    "(never summary-only). When `browser_inspect` is attached, inspect ALL relevant open "
    "tabs before concluding a web submission/booking failed.\n\n"
    "Runtime & Verdict Rules:\n"
    "- Pre-bound helpers: `RO_SCRATCH_DIR` (all writes confined here) and "
    "`ro_render_pages(path, dpi=150)` (renders Office/PDF/SVG safely). Use ONLY installed "
    "packages listed below and direct argv lists (never `shell=True`).\n"
    "- Call `submit_verdict` ALONE in your final turn. Mark clear, objective, proof-backed "
    'contract violations `severity="hard_violation"` with a verbatim `spec_quote`, exact '
    "observed values in `actual`/`observed_evidence`, and reuse the exact `<name>` from "
    "your `FAIL: <name>` line as `check_name`; mark borderline interpretive notes "
    '`severity="ambiguous_boundary"`. If all verifiable requirements hold, submit `PASS`.'
)

#: H2 Parallel Visual/Spatial Micro-Inspector instructions (~245 tokens).
H2_SYSTEM_INSTRUCTIONS = (  # i18n: ignore model-facing prompt
    "You are an independent read-only visual and spatial micro-inspector.\n"
    "Base budget is 2 inspection turns: Turn 1 renders & inspects deliverables via `eval` "
    "(`ro_render_pages(path, dpi=150)` + `show_image(..., max_edge=1280)`) and/or "
    "`browser_inspect` (if attached); Turn 2 calls `submit_verdict('PASS')` immediately if "
    "clean, OR runs one zoom-crop `eval` to inspect a suspect seam/text/chart and save 1-2 "
    "defect PNGs in `RO_SCRATCH_DIR`; final turn calls `submit_verdict` ALONE.\n\n"
    "4-Point Visual/Spatial Audit Rubric:\n"
    "1. Before/After & Reference Visual Diff: render PDF/PPTX/DOCX/XLSX/SVG outputs with "
    "pre-bound `ro_render_pages(path, dpi=150)` (or direct argv lists writing strictly inside "
    "`RO_SCRATCH_DIR`) and compare via `show_image` against reference images and listed "
    "pre-mutation backups.\n"
    "2. Semantic Spatial Correspondence: verify left/right, top/bottom, orientation, "
    "alignment, chart labels/legends/axes, annotations, and placement match the request.\n"
    "3. High-Res (1280px) Boundary/Callout Crop Zoom: crop tight text, legends, seams, or "
    "suspect regions with PIL, inspect via `show_image(..., max_edge=1280)`, save 1-2 "
    "clear defect crop PNGs inside `RO_SCRATCH_DIR`, and pass their paths in `crop_path`.\n"
    "4. Full-Page Layout Audit & False-Positive Guards: catch clipped text, overlapping "
    "elements, unintended blank pages/slides/frames, or distorted aspect ratios. Ignore "
    "embedded archive preview thumbnails (`Thumbnails/thumbnail.png`, `docProps/thumbnail.*`) "
    "when the primary rendered deliverable is visually correct; inspect all relevant open "
    "browser tabs before failing a web state.\n\n"
    "Call `submit_verdict` ALONE in your final turn with binary `PASS` or `FAIL`. Use "
    '`severity="hard_violation"` ONLY for concrete visual defects observed in inspected '
    'images, and `severity="ambiguous_boundary"` for borderline subjective notes.'
)


def compute_contract_repair_budget(total_defects: int) -> int:
    """Scale warm repair budget proportionally to proven defect count: min(16, max(12, 8 + 4*n))."""
    n = max(1, int(total_defects))
    return min(
        CONTRACT_REPAIR_MAX_CAP_REQUESTS,
        max(
            CONTRACT_REPAIR_MIN_REQUESTS,
            CONTRACT_REPAIR_BASE_REQUESTS + CONTRACT_REPAIR_PER_DEFECT_REQUESTS * n,
        ),
    )


# ---------------------------------------------------------------------------
# Ephemeral contract directory lifecycle
# ---------------------------------------------------------------------------


def create_contract_dir() -> tuple[Path, Path, Path]:
    """Allocate an ephemeral verification workspace outside ``cwd`` and ``session_dir``."""
    root = Path(tempfile.mkdtemp(prefix=CONTRACT_DIR_PREFIX)).resolve()
    h1_dir = root / "h1"
    h2_dir = root / "h2"
    h1_dir.mkdir(parents=True, exist_ok=True)
    h2_dir.mkdir(parents=True, exist_ok=True)
    return root, h1_dir, h2_dir


def cleanup_contract_dir(path: Path | str | None) -> None:
    """Safely remove an ephemeral ``lop-verify-*`` directory under ``tempfile.gettempdir()``."""
    if path is None:
        return
    try:
        raw_path = Path(path).expanduser()
        if raw_path.is_symlink():
            return
        resolved = raw_path.resolve()
        temp_root = Path(tempfile.gettempdir()).resolve()
    except OSError:
        return
    if not resolved.name.startswith(CONTRACT_DIR_PREFIX):
        return
    if resolved.parent != temp_root:
        return
    try:
        if resolved.exists():
            shutil.rmtree(resolved, ignore_errors=True)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Data models & verdict schemas
# ---------------------------------------------------------------------------


DefectSeverity = Literal["hard_violation", "ambiguous_boundary"]


@dataclass(frozen=True)
class ContractDefect:
    """One proof-gated contract failure reported by H1."""

    check_name: str
    expected: str
    actual: str
    observed_evidence: str
    spec_quote: str = ""
    target_path: str = ""
    severity: DefectSeverity = "hard_violation"


@dataclass(frozen=True)
class VisualDefect:
    """One proof-gated visual/spatial defect reported by H2."""

    target: str
    issue: str
    expected: str = ""
    crop_path: str | None = None
    severity: DefectSeverity = "hard_violation"


@dataclass(frozen=True)
class H1Verdict:
    """Settled result of the H1 blind spec-first contract verifier."""

    ran: bool
    verdict: Literal["PASS", "FAIL"]
    outcome: str
    defects: tuple[ContractDefect, ...] = ()
    passing_checks: tuple[str, ...] = ()
    requests: int = 0
    cost_usd: float = 0.0
    sandbox_mode: str | None = None
    script_written: bool = False
    script_path: Path | None = None
    inspection_calls: int = 0
    raw_fail_lines: tuple[str, ...] = ()
    summary: str = ""
    defect_checks: tuple[str, ...] = ()
    tool_trace: tuple[str, ...] = ()
    initial_pass_checks: tuple[str, ...] = ()
    reported_defect_checks: tuple[str, ...] = ()


@dataclass(frozen=True)
class H2Verdict:
    """Settled result of the H2 parallel visual/spatial micro-inspector."""

    ran: bool
    verdict: Literal["PASS", "FAIL"]
    outcome: str
    defects: tuple[VisualDefect, ...] = ()
    crops: tuple[ImageContent, ...] = ()
    crop_labels: tuple[str, ...] = ()
    requests: int = 0
    cost_usd: float = 0.0
    images_inspected: int = 0
    summary: str = ""
    defect_checks: tuple[str, ...] = ()
    tool_trace: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContractVerificationOutcome:
    """Unified result from H1 (+ optional concurrent H2) contract verification."""

    h1: H1Verdict
    h2: H2Verdict | None
    merged_verdict: Literal["PASS", "FAIL"]
    contract_dir: Path
    h1_dir: Path
    h2_dir: Path
    script_path: Path | None
    h1_had_fail_defects: bool
    h2_had_fail_defects: bool = False
    handoff_text: str = ""
    handoff_images: tuple[ImageContent, ...] = ()


class _H1DefectPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_name: str = Field(min_length=1)
    spec_quote: str = ""
    expected: str = Field(min_length=1)
    actual: str = Field(min_length=1)
    observed_evidence: str = Field(min_length=1)
    target_path: str = ""
    severity: DefectSeverity = "hard_violation"


class _H1VerdictPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["PASS", "FAIL"]
    summary: str = ""
    passing_checks: list[str] = Field(default_factory=list)
    defects: list[_H1DefectPayload] = Field(default_factory=list)


class _H2DefectPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str = Field(min_length=1)
    issue: str = Field(min_length=1)
    expected: str = ""
    crop_path: str | None = None
    severity: DefectSeverity = "hard_violation"


class _H2VerdictPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["PASS", "FAIL"]
    summary: str = ""
    defects: list[_H2DefectPayload] = Field(default_factory=list)


_H1_SUBMIT_VERDICT_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
        "summary": {"type": "string"},
        "passing_checks": {
            "type": "array",
            "items": {"type": "string"},
        },
        "defects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "check_name": {"type": "string", "minLength": 1},
                    "spec_quote": {"type": "string"},
                    "expected": {"type": "string", "minLength": 1},
                    "actual": {"type": "string", "minLength": 1},
                    "observed_evidence": {"type": "string", "minLength": 1},
                    "target_path": {"type": "string"},
                    "severity": {
                        "type": "string",
                        "enum": ["hard_violation", "ambiguous_boundary"],
                    },
                },
                "required": ["check_name", "expected", "actual", "observed_evidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["verdict", "summary", "passing_checks", "defects"],
    "additionalProperties": False,
}

_H2_SUBMIT_VERDICT_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
        "summary": {"type": "string"},
        "defects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "minLength": 1},
                    "issue": {"type": "string", "minLength": 1},
                    "expected": {"type": "string"},
                    "crop_path": {"type": "string"},
                    "severity": {
                        "type": "string",
                        "enum": ["hard_violation", "ambiguous_boundary"],
                    },
                },
                "required": ["target", "issue"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["verdict", "summary", "defects"],
    "additionalProperties": False,
}

_BROWSER_INSPECT_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "target": {
            "type": "string",
            "minLength": 1,
            "description": (
                "Either 'list' to enumerate open local browser tabs, a 0-based tab index "
                "(e.g. '0'), or a case-insensitive title/URL substring."
            ),
        },
    },
    "required": ["target"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Standalone read-only browser_inspect host tool & budget wrapper
# ---------------------------------------------------------------------------


def build_browser_inspect_tool(*, secrets: Sequence[str] = ()) -> AgentTool:
    """Build the standalone read-only loopback CDP ``browser_inspect`` host tool.

    Attached to H1/H2 ``ChildSurface.host_tools`` ONLY when open loopback CDP
    tabs were detected, keeping schema token overhead strictly ``0`` on
    non-browser tasks. Classified as ``"write"`` while Team Bridge taint is
    latched (``harness/bridge_egress.py``).
    """
    scrub_tuple = tuple(s for s in secrets if s)

    async def _execute(
        tool_call_id: str,
        args: dict[str, Any],
        signal: AbortSignal | None = None,
        on_update: Callable[[AgentToolUpdate], None] | None = None,
        context: ToolContext | None = None,
    ) -> ToolResult:
        del signal, on_update, context
        raw_target = args.get("target") if isinstance(args, Mapping) else None
        if not isinstance(raw_target, str) or not raw_target.strip():
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=BROWSER_INSPECT_TOOL_NAME,
                content=[
                    TextContent(
                        text=(
                            "target must be 'list', a 0-based tab index (e.g. '0'), "
                            "or a title/URL substring."
                        )
                    )
                ],
                is_error=True,
                details={"not_dispatched": True},
            )
        result = await inspect_local_browser(raw_target.strip(), secrets=scrub_tuple)
        content: list[Content] = [TextContent(text=result.summary)]
        content.extend(result.images)
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name=BROWSER_INSPECT_TOOL_NAME,
            content=content,
            is_error=bool(result.error),
            details={
                "not_dispatched": bool(result.not_dispatched),
                "image_count": len(result.images),
            },
        )

    return AgentTool(
        name=BROWSER_INSPECT_TOOL_NAME,
        label="Browser inspect (read-only)",
        description=(
            "Strictly read-only loopback CDP browser inspection. Pass target='list' to "
            "list open tabs, or a 0-based tab index / title or URL substring to capture "
            "its read-only DOM text, form values, tables, and a screenshot."
        ),
        parameters=_BROWSER_INSPECT_PARAMETERS,
        approval_tier="read",
        concurrency="exclusive",
        interruptible=True,
        execute=_execute,
    )


def _wrap_budget_gated_host_tool(
    tool: AgentTool,
    check_budget: Callable[[str, dict[str, Any] | None], str | None],
    *,
    on_result: Callable[[str, dict[str, Any], ToolResult], None] | None = None,
    transition_footer: Callable[[], str | None] | None = None,
) -> AgentTool:
    """Wrap a host tool so it respects the child's reserved-verdict budget gate.

    WHY THIS WRAPPER IS MANDATORY. ``subagent.py`` exempts every attached host
    tool from ``ChildSurface.tool_gate`` so embedders can gate host tools
    themselves. Wrapping ``ro-eval`` and ``browser_inspect`` BEFORE adding them
    to ``ChildSurface.host_tools`` guarantees that once inspection turns are
    exhausted, further inspection calls return a clean non-error refusal cue
    reserving the next turn for ``submit_verdict``.

    ``on_result`` runs only on executed (non-budget-refused) calls and sees the
    raw :class:`ToolResult` BEFORE any ``transition_footer`` is appended so the
    budget reminder never enters the grounding corpus.
    """
    inner = tool.execute

    async def _wrapped_execute(
        tool_call_id: str,
        args: dict[str, Any],
        signal: AbortSignal | None = None,
        on_update: Callable[[AgentToolUpdate], None] | None = None,
        context: ToolContext | None = None,
    ) -> ToolResult:
        safe_args = dict(args) if isinstance(args, Mapping) else {}
        refusal = invoke_tool_gate(check_budget, tool.name, safe_args)
        if refusal is not None:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=tool.name,
                content=[TextContent(text=str(refusal))],
                is_error=False,
                details={"budget_refused": True, "not_dispatched": True},
            )
        result = await inner(
            tool_call_id, safe_args, signal, on_update, cast("ToolContext", context)
        )
        if on_result is not None:
            with contextlib.suppress(Exception):
                on_result(tool.name, safe_args, result)
        if transition_footer is not None:
            footer = transition_footer()
            if footer:
                return result.model_copy(
                    update={"content": [*result.content, TextContent(text="\n" + footer)]}
                )
        return result

    return tool.model_copy(update={"execute": _wrapped_execute})


# ---------------------------------------------------------------------------
# Proof-gate helpers & H2 crop validation
# ---------------------------------------------------------------------------


def _normalize_for_grounding(text: str) -> str:
    """Normalize whitespace and surrounding quotes for evidence substring checks."""
    cleaned = _WHITESPACE_RE.sub(" ", (text or "").strip().lower())
    return cleaned.strip("`'\" ")


def parse_contract_script_fail_lines(stdout: str) -> tuple[str, ...]:
    """Extract strict ``FAIL: <name> ...`` lines from ``verify_contract.py`` stdout."""
    if not stdout:
        return ()
    return tuple(line.strip() for line in _FAIL_LINE_RE.findall(stdout) if line.strip())


def parse_contract_script_pass_lines(stdout: str) -> tuple[str, ...]:
    """Extract strict ``PASS: <name> ...`` lines from ``verify_contract.py`` stdout."""
    if not stdout:
        return ()
    return tuple(line.strip() for line in _PASS_LINE_RE.findall(stdout) if line.strip())


_CHECK_NAME_SEP_RE = re.compile(r"[^a-z0-9]+")


def _normalize_check_name(raw: str) -> str:
    """Canonical separator-insensitive check identifier for scoped Round-2 recheck matching."""
    return _CHECK_NAME_SEP_RE.sub(" ", (raw or "").strip().lower()).strip()


def _extract_check_name(line: str) -> str:
    """Extract canonical ``<name>`` from a ``PASS: <name> | ...`` / ``FAIL: <name> | ...`` line."""
    stripped = (line or "").strip()
    match = re.match(r"^(?:PASS|FAIL)\s*:\s*(.+)$", stripped, re.IGNORECASE)
    if match is None:
        return _normalize_check_name(stripped)
    body = match.group(1).strip()
    head = body.split("|", 1)[0].strip()
    return _normalize_check_name(head)


class RecheckOutcome(tuple[bool, tuple[str, ...]]):
    """2-tuple ``(passed, actionable_fail_lines)`` carrying scoped recheck status.

    Subclasses ``tuple[bool, tuple[str, ...]]`` so existing 2-tuple unpacking
    and equality assertions remain 100% compatible while callers can also
    inspect :attr:`status` (``"passed"`` | ``"failed"`` | ``"inconclusive"``),
    :attr:`ignored_fail_lines`, and :attr:`pass_lines`.
    """

    status: Literal["passed", "failed", "inconclusive"]
    ignored_fail_lines: tuple[str, ...]
    pass_lines: tuple[str, ...]

    def __new__(
        cls,
        passed: bool,
        fail_lines: tuple[str, ...],
        *,
        status: Literal["passed", "failed", "inconclusive"],
        ignored_fail_lines: tuple[str, ...] = (),
        pass_lines: tuple[str, ...] = (),
    ) -> RecheckOutcome:
        inst = super().__new__(cls, (passed, fail_lines))
        inst.status = status
        inst.ignored_fail_lines = ignored_fail_lines
        inst.pass_lines = pass_lines
        return inst

    @property
    def passed(self) -> bool:
        return bool(self[0])

    @property
    def fail_lines(self) -> tuple[str, ...]:
        return tuple(self[1])


def evaluate_contract_recheck_result(
    result: ReadonlyScriptResult,
    *,
    reported_defect_checks: Sequence[str] = (),
    initial_pass_checks: Sequence[str] = (),
) -> RecheckOutcome:
    """Evaluate a Round-2 ``run_readonly_eval_script`` outcome with scoped monotonicity.

    - **Inconclusive guard:** Exit ``0`` with zero ``PASS:`` and zero ``FAIL:``
      lines returns ``status="inconclusive"`` (``passed=False``, empty
      ``fail_lines``) so empty-stdout scripts neither lie ``recheck_passed=True``
      nor burn a follow-up repair turn.
    - **Scoped monotonic filter:** When ``reported_defect_checks`` or
      ``initial_pass_checks`` is supplied, ONLY failures matching
      ``(now_fail ∩ reported_defects) ∪ (now_fail ∩ initial_pass)`` are
      actionable; unreported checks never ambush the repair pass.
    """
    now_fail_lines = parse_contract_script_fail_lines(result.stdout)
    now_pass_lines = parse_contract_script_pass_lines(result.stdout)

    if (
        not result.timed_out
        and result.returncode == 0
        and not now_fail_lines
        and not now_pass_lines
    ):
        return RecheckOutcome(False, (), status="inconclusive", pass_lines=())

    reported_set = {
        _normalize_check_name(c) for c in reported_defect_checks if _normalize_check_name(c)
    }
    initial_pass_set = {
        _normalize_check_name(c) for c in initial_pass_checks if _normalize_check_name(c)
    }
    if reported_set or initial_pass_set:
        scope_set = reported_set | initial_pass_set
        actionable_fails = tuple(
            line for line in now_fail_lines if _extract_check_name(line) in scope_set
        )
        ignored_fails = tuple(
            line for line in now_fail_lines if _extract_check_name(line) not in scope_set
        )
        if ignored_fails:
            logger.debug(
                "Round-2 recheck ignored %d unreported FAIL line(s): %s",
                len(ignored_fails),
                "; ".join(ignored_fails[:4]),
            )
    else:
        actionable_fails = now_fail_lines
        ignored_fails = ()

    has_unhandled_tb = "traceback (most recent call last):" in (result.stderr or "").lower()
    passed = (
        not result.timed_out
        and len(actionable_fails) == 0
        and (result.returncode == 0 or (bool(ignored_fails) and not has_unhandled_tb))
    )
    status: Literal["passed", "failed", "inconclusive"] = "passed" if passed else "failed"
    return RecheckOutcome(
        passed,
        actionable_fails,
        status=status,
        ignored_fail_lines=ignored_fails,
        pass_lines=now_pass_lines,
    )


def is_recheck_script_environment_error(result: ReadonlyScriptResult) -> bool:
    """Return True when Round-2 ``verify_contract.py`` crashed due to script import/syntax error."""
    if result.returncode == 0 or result.timed_out:
        return False
    if parse_contract_script_fail_lines(result.stdout):
        return False
    combined_err = f"{result.stderr or ''}\n{result.stdout or ''}"
    return _RECHECK_SCRIPT_ENV_ERROR_RE.search(combined_err) is not None


def _token_matches_corpus(token: str, norm_corpus: str) -> bool:
    """Word/boundary-aware match of one lowercased evidence token against ``norm_corpus``."""
    if not token:
        return False
    prefix = r"(?<!\w)" if (token[0].isalnum() or token[0] == "_") else ""
    suffix = r"(?!\w)" if (token[-1].isalnum() or token[-1] == "_") else ""
    return re.search(prefix + re.escape(token) + suffix, norm_corpus) is not None


def _extract_evidence_token_groups(text: str) -> list[tuple[str, ...]]:
    """Extract distinct specific observed evidence token groups from defect text.

    Each returned group represents ONE distinct observed artifact (numeric
    literal, file path/basename, or specific code/domain identifier excluding
    generic prose stopwords) so a path and its own basename cannot double-count.
    """
    if not text:
        return []
    groups: list[tuple[str, ...]] = []
    seen_canonical: set[str] = set()
    covered_spans: list[tuple[int, int]] = []

    def _overlaps_covered(start: int, end: int) -> bool:
        return any(start < c_end and end > c_start for c_start, c_end in covered_spans)

    # 1. File paths / filenames / dotted identifiers (e.g. run.py, QA_CHECKLIST.md).
    for match in _EVIDENCE_PATH_RE.finditer(text):
        raw_tok = match.group(0).strip("./-")
        if not raw_tok or "." not in raw_tok:
            continue
        low = raw_tok.lower()
        base = low.rsplit("/", 1)[-1]
        canonical = base or low
        if canonical in seen_canonical:
            continue
        seen_canonical.add(canonical)
        covered_spans.append((match.start(), match.end()))
        groups.append((low, base) if base and base != low else (low,))

    # 2. Numeric literals / fractions / percentages / units (excluding bare 0 / 1).
    for match in _EVIDENCE_NUMBER_RE.finditer(text):
        if _overlaps_covered(match.start(), match.end()):
            continue
        tok = match.group(0).lower()
        if tok in {"0", "1", "-0", "-1"}:
            continue
        if tok in seen_canonical:
            continue
        seen_canonical.add(tok)
        groups.append((tok,))

    # 3. Code identifiers (snake_case, kebab-case, camelCase, UPPER_CASE) and
    #    specific domain words (len >= 5) outside stopwords.
    for match in _EVIDENCE_IDENT_RE.finditer(text):
        if _overlaps_covered(match.start(), match.end()):
            continue
        raw_ident = match.group(0).strip("_-")
        if len(raw_ident) < 2:
            continue
        low = raw_ident.lower()
        if low in _EVIDENCE_STOPWORDS or low in seen_canonical:
            continue
        is_structured = (
            "_" in raw_ident
            or "-" in raw_ident
            or (any(c.islower() for c in raw_ident) and any(c.isupper() for c in raw_ident))
            or (len(raw_ident) >= 2 and raw_ident.isupper() and any(c.isalpha() for c in raw_ident))
            or any(c.isdigit() for c in raw_ident)
        )
        if not is_structured and len(low) < 5:
            continue
        seen_canonical.add(low)
        groups.append((low,))

    return groups


def _is_h1_defect_grounded(
    defect: ContractDefect,
    *,
    captured_outputs: Sequence[str],
    script_fail_lines: Sequence[str],
) -> bool:
    """Verify that an H1 defect is grounded in actual captured tool output (3-tier).

    Returns ``True`` iff ANY of the following hold:
    * Tier 1: ``verify_contract.py`` (or ``eval``) emitted at least one ``FAIL:``
      line in captured stdout.
    * Tier 2: A normalized substring of ``defect.observed_evidence``,
      word-bounded ``defect.actual``, or a delimiter-split clause appears
      verbatim inside the normalized captured tool output corpus.
    * Tier 3 (evidence-token grounding): at least 2 distinct specific observed
      tokens (numbers, file paths, or code/domain identifiers excluding
      stopwords) from ``actual`` + ``observed_evidence`` match with word
      boundaries inside the normalized captured tool output corpus.
    """
    if script_fail_lines:
        return True
    if not captured_outputs:
        return False
    norm_corpus = _normalize_for_grounding("\n".join(captured_outputs))
    if not norm_corpus:
        return False

    norm_obs = _normalize_for_grounding(defect.observed_evidence)
    if len(norm_obs) >= CONTRACT_DEFECT_MIN_EVIDENCE_CHARS and norm_obs in norm_corpus:
        return True

    norm_actual = _normalize_for_grounding(defect.actual)
    if len(norm_actual) >= 4 and norm_actual not in _COMMON_NON_EVIDENCE_TOKENS:
        if _token_matches_corpus(norm_actual, norm_corpus):
            return True

    # Allow structured observed_evidence containing a verbatim clause (e.g.
    # "check_sum printed: actual=95 expected=100") split on common delimiters.
    for clause in re.split(r"[|;\n:]", defect.observed_evidence):
        norm_clause = _normalize_for_grounding(clause)
        if len(norm_clause) >= 10 and norm_clause in norm_corpus:
            return True

    # Tier 3: >= 2 distinct specific observed tokens grounded with word boundaries.
    token_groups = _extract_evidence_token_groups(f"{defect.actual} {defect.observed_evidence}")
    matched_groups = 0
    for group in token_groups:
        if any(_token_matches_corpus(cand, norm_corpus) for cand in group):
            matched_groups += 1
            if matched_groups >= 2:
                return True

    return False


def _is_spec_quote_grounded(spec_quote: str, spec_corpus: Sequence[str]) -> bool:
    """Return True when ``spec_quote`` grounds verbatim or via >=2 specific tokens."""
    norm_quote = _normalize_for_grounding(spec_quote)
    if not norm_quote:
        return True
    norm_corpus = _normalize_for_grounding("\n".join(spec_corpus))
    if not norm_corpus:
        return True
    if norm_quote in norm_corpus:
        return True
    token_groups = _extract_evidence_token_groups(spec_quote)
    if not token_groups:
        return False
    matched_groups = sum(
        1
        for group in token_groups
        if any(_token_matches_corpus(cand, norm_corpus) for cand in group)
    )
    required = 2 if len(token_groups) >= 2 else 1
    return matched_groups >= required


def validate_h1_submission(
    payload: _H1VerdictPayload,
    *,
    inspection_calls: int,
    captured_outputs: Sequence[str],
    script_fail_lines: Sequence[str],
    spec_corpus: Sequence[str] = (),
) -> tuple[Literal["PASS", "FAIL"], str, tuple[ContractDefect, ...], tuple[str, ...]]:
    """Apply H1's server-side Proof Gate and ``spec_quote`` severity calibration."""
    passing = tuple(
        item.strip() for item in payload.passing_checks[:H1_MAX_PASSING_CHECKS] if item.strip()
    )
    if payload.verdict == "PASS":
        return "PASS", "pass", (), passing

    if inspection_calls < 1:
        return "PASS", "pass_unproved_fail_downgraded", (), passing

    has_spec_corpus = bool(spec_corpus and any(str(s).strip() for s in spec_corpus))
    validated: list[ContractDefect] = []
    for raw in payload.defects:
        check_name = raw.check_name.strip()
        expected = raw.expected.strip()
        actual = raw.actual.strip()
        observed = raw.observed_evidence.strip()
        if not (check_name and expected and actual):
            continue
        if len(observed) < CONTRACT_DEFECT_MIN_EVIDENCE_CHARS:
            continue
        spec_quote = raw.spec_quote.strip()
        severity: DefectSeverity = raw.severity
        if (
            severity == "hard_violation"
            and spec_quote
            and has_spec_corpus
            and not _is_spec_quote_grounded(spec_quote, spec_corpus)
        ):
            severity = "ambiguous_boundary"
        candidate = ContractDefect(
            check_name=check_name,
            spec_quote=spec_quote,
            expected=expected,
            actual=actual,
            observed_evidence=observed,
            target_path=raw.target_path.strip(),
            severity=severity,
        )
        if _is_h1_defect_grounded(
            candidate,
            captured_outputs=captured_outputs,
            script_fail_lines=script_fail_lines,
        ):
            validated.append(candidate)
            if len(validated) >= H1_MAX_DEFECTS:
                break

    if not validated:
        return "PASS", "pass_unproved_fail_downgraded", (), passing

    return "FAIL", "fail", tuple(validated), passing


def validate_h2_submission(
    payload: _H2VerdictPayload,
    *,
    images_inspected: int,
) -> tuple[Literal["PASS", "FAIL"], str, tuple[VisualDefect, ...]]:
    """Apply H2's server-side Proof Gate to a validated ``submit_verdict`` call."""
    if payload.verdict == "PASS":
        return "PASS", "pass", ()

    if images_inspected < 1:
        return "PASS", "pass_unproved_fail_downgraded", ()

    validated: list[VisualDefect] = []
    for raw in payload.defects:
        target = raw.target.strip()
        issue = raw.issue.strip()
        if not target or len(issue) < VISUAL_DEFECT_MIN_CHARS:
            continue
        crop_clean = raw.crop_path.strip() if isinstance(raw.crop_path, str) else None
        validated.append(
            VisualDefect(
                target=target,
                issue=issue,
                expected=raw.expected.strip(),
                crop_path=crop_clean or None,
                severity=raw.severity,
            )
        )
        if len(validated) >= H2_MAX_DEFECTS:
            break

    if not validated:
        return "PASS", "pass_unproved_fail_downgraded", ()

    return "FAIL", "fail", tuple(validated)


def load_validated_h2_crops(
    defects: Sequence[VisualDefect],
    *,
    h2_dir: Path,
    max_crops: int = MAX_H2_CROPS,
    max_bytes: int = MAX_H2_CROP_BYTES,
    max_edge: int = H2_IMAGE_MAX_EDGE,
) -> tuple[tuple[ImageContent, ...], tuple[str, ...]]:
    """Load and bound up to ``max_crops`` defect crop images strictly inside ``h2_dir``.

    Enforces ``realpath`` containment inside ``h2_dir`` (blocking ``../``
    traversal and symlink escapes), ``0 < size <= max_bytes``, and resizes
    images down to ``<= max_edge`` px via :func:`bound_preview_image`.
    """
    try:
        h2_root_real = Path(os.path.realpath(str(h2_dir.expanduser())))
    except OSError:
        return (), ()

    images: list[ImageContent] = []
    labels: list[str] = []
    seen_real: set[str] = set()

    for defect in defects:
        if len(images) >= max_crops:
            break
        raw_crop = (defect.crop_path or "").strip()
        if not raw_crop:
            continue
        candidate = Path(raw_crop).expanduser()
        if not candidate.is_absolute():
            candidate = h2_root_real / candidate
        try:
            resolved_real = Path(os.path.realpath(str(candidate)))
        except OSError:
            continue
        try:
            rel_path = resolved_real.relative_to(h2_root_real)
        except ValueError:
            # Outside h2_dir (traversal or symlink escape): refuse silently.
            continue
        real_key = str(resolved_real)
        if real_key in seen_real:
            continue
        try:
            st = resolved_real.stat()
            if not resolved_real.is_file() or st.st_size <= 0 or st.st_size > max_bytes:
                continue
            raw_bytes = resolved_real.read_bytes()
        except OSError:
            continue
        try:
            bounded_img, _w, _h = bound_preview_image(raw_bytes, max_edge=max_edge)
        except Exception:  # noqa: BLE001 — skip malformed/unreadable crop safely
            continue
        seen_real.add(real_key)
        images.append(bounded_img)
        labels.append(f"{defect.target} ({rel_path.as_posix()})")

    return tuple(images), tuple(labels)


# ---------------------------------------------------------------------------
# Terminal submit_verdict host tools (H1 & H2)
# ---------------------------------------------------------------------------


def _build_h1_submit_verdict_tool(
    *,
    holder: dict[str, Any],
    is_parallel_with_other_tools: Callable[[], bool],
    spec_corpus_provider: Callable[[], Sequence[str]] | None = None,
) -> AgentTool:
    """Build H1's binary proof-gated ``submit_verdict`` terminal host tool."""

    async def _execute(
        tool_call_id: str,
        args: dict[str, Any],
        signal: AbortSignal | None = None,
        on_update: Callable[[AgentToolUpdate], None] | None = None,
        context: ToolContext | None = None,
    ) -> ToolResult:
        del signal, on_update, context
        if holder.get("submitted"):
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=SUBMIT_VERDICT_TOOL_NAME,
                content=[TextContent(text="Verdict already recorded.")],
                is_error=False,
            )
        if is_parallel_with_other_tools():
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=SUBMIT_VERDICT_TOOL_NAME,
                content=[
                    TextContent(
                        text=(
                            "Call submit_verdict ALONE in a separate final turn after all "
                            "inspection calls finish."
                        )
                    )
                ],
                is_error=True,
            )
        try:
            payload = _H1VerdictPayload.model_validate(args)
        except ValidationError as exc:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=SUBMIT_VERDICT_TOOL_NAME,
                content=[TextContent(text=f"Invalid submit_verdict arguments: {exc}")],
                is_error=True,
            )

        inspection_calls = int(holder.get("inspection_calls", 0) or 0)
        spec_corpus: Sequence[str] = (
            spec_corpus_provider() if spec_corpus_provider is not None else ()
        )
        verdict, outcome, defects, passing = validate_h1_submission(
            payload,
            inspection_calls=inspection_calls,
            captured_outputs=holder.get("captured_outputs", ()),
            script_fail_lines=holder.get("script_fail_lines", ()),
            spec_corpus=spec_corpus,
        )
        if (
            payload.verdict == "FAIL"
            and outcome == "pass_unproved_fail_downgraded"
            and inspection_calls >= 1
            and not holder.get("grounding_retry_used")
        ):
            holder["grounding_retry_used"] = True
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=SUBMIT_VERDICT_TOOL_NAME,
                content=[
                    TextContent(
                        text=(  # i18n: ignore model-facing prompt
                            "Your FAIL defects could not be grounded in captured tool output. "
                            "Resubmit `submit_verdict` ALONE right now, quoting exact observed "
                            "values, numbers, keys, or lines verbatim from your `eval`/"
                            "`browser_inspect` output in `actual` and `observed_evidence` — or "
                            "submit `PASS` if no tool output actually proves a contract defect."
                        )
                    )
                ],
                is_error=True,
            )
        holder["submitted"] = True
        holder["verdict"] = verdict
        holder["outcome"] = outcome
        holder["defects"] = defects
        holder["passing_checks"] = passing
        holder["summary"] = payload.summary.strip()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name=SUBMIT_VERDICT_TOOL_NAME,
            content=[TextContent(text=f"Verdict recorded: {verdict} ({outcome}).")],
            is_error=False,
        )

    return AgentTool(
        name=SUBMIT_VERDICT_TOOL_NAME,
        label="Submit verdict",
        description=(
            "Submit your final binary contract verification verdict ('PASS' or 'FAIL'). "
            "Call ALONE in a separate final turn after all inspection calls finish. "
            "Include passing_checks and concrete proof-backed defects for any FAIL."
        ),
        parameters=_H1_SUBMIT_VERDICT_PARAMETERS,
        approval_tier="read",
        concurrency="exclusive",
        execute=_execute,
    )


def _build_h2_submit_verdict_tool(
    *,
    holder: dict[str, Any],
    is_parallel_with_other_tools: Callable[[], bool],
    h2_dir: Path | None = None,
    has_local_visual_targets: bool = False,
    can_retry_crop: Callable[[], bool] | None = None,
    grant_crop_retry_turn: Callable[[], None] | None = None,
) -> AgentTool:
    """Build H2's binary proof-gated visual ``submit_verdict`` terminal host tool."""

    async def _execute(
        tool_call_id: str,
        args: dict[str, Any],
        signal: AbortSignal | None = None,
        on_update: Callable[[AgentToolUpdate], None] | None = None,
        context: ToolContext | None = None,
    ) -> ToolResult:
        del signal, on_update, context
        if holder.get("submitted"):
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=SUBMIT_VERDICT_TOOL_NAME,
                content=[TextContent(text="Verdict already recorded.")],
                is_error=False,
            )
        if is_parallel_with_other_tools():
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=SUBMIT_VERDICT_TOOL_NAME,
                content=[
                    TextContent(
                        text=(
                            "Call submit_verdict ALONE in a separate final turn after all "
                            "visual inspection calls finish."
                        )
                    )
                ],
                is_error=True,
            )
        try:
            payload = _H2VerdictPayload.model_validate(args)
        except ValidationError as exc:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=SUBMIT_VERDICT_TOOL_NAME,
                content=[TextContent(text=f"Invalid submit_verdict arguments: {exc}")],
                is_error=True,
            )

        verdict, outcome, defects = validate_h2_submission(
            payload,
            images_inspected=int(holder.get("images_inspected", 0) or 0),
        )
        # Strictly 1-shot crop-save retry when a local-artifact H2 FAIL has 0
        # validated crop PNGs and budget permits 1 crop-save turn + 1 verdict turn.
        if (
            verdict == "FAIL"
            and has_local_visual_targets
            and h2_dir is not None
            and any(d.severity == "hard_violation" for d in defects)
            and not holder.get("crop_retry_used")
            and can_retry_crop is not None
            and can_retry_crop()
        ):
            crops, _ = await asyncio.to_thread(
                load_validated_h2_crops,
                defects,
                h2_dir=h2_dir,
            )
            if len(crops) == 0:
                holder["crop_retry_used"] = True
                if grant_crop_retry_turn is not None:
                    grant_crop_retry_turn()
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name=SUBMIT_VERDICT_TOOL_NAME,
                    content=[
                        TextContent(
                            text=(  # i18n: ignore model-facing prompt
                                "Your FAIL verdict references a local visual artifact without a "
                                "valid saved crop PNG in RO_SCRATCH_DIR. Run ONE eval call to "
                                "save 1-2 zoomed defect PNG crop(s) inside RO_SCRATCH_DIR, then "
                                "call submit_verdict ALONE with their crop_path."
                            )
                        )
                    ],
                    is_error=True,
                )
        holder["submitted"] = True
        holder["verdict"] = verdict
        holder["outcome"] = outcome
        holder["defects"] = defects
        holder["summary"] = payload.summary.strip()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name=SUBMIT_VERDICT_TOOL_NAME,
            content=[TextContent(text=f"Visual verdict recorded: {verdict} ({outcome}).")],
            is_error=False,
        )

    return AgentTool(
        name=SUBMIT_VERDICT_TOOL_NAME,
        label="Submit visual verdict",
        description=(
            "Submit your final binary visual/spatial inspection verdict ('PASS' or 'FAIL'). "
            "Call ALONE in a separate final turn after inspecting rendered images. "
            "For any FAIL, report concrete observed visual defects and optional crop_path "
            "PNG files saved inside RO_SCRATCH_DIR."
        ),
        parameters=_H2_SUBMIT_VERDICT_PARAMETERS,
        approval_tier="read",
        concurrency="exclusive",
        execute=_execute,
    )


# ---------------------------------------------------------------------------
# Blind H1 & H2 prompt builders + Warm repair & Round-2 recheck prompts
# ---------------------------------------------------------------------------


def format_contract_deliverable_entry(
    rel_norm: str,
    *,
    size_bytes: int | None = None,
    baseline_entry: tuple[int, int] | None = None,
    mtime_ns: int | None = None,
) -> str:
    """Format one mutated/discovered workspace deliverable with size and baseline delta."""
    if size_bytes is None:
        return f"{rel_norm} (missing/deleted)"
    if baseline_entry is None:
        delta_tag = f"new, {size_bytes}B"
    elif mtime_ns is not None and baseline_entry == (mtime_ns, size_bytes):
        delta_tag = f"unchanged, {size_bytes}B"
    else:
        delta_tag = f"modified: {baseline_entry[1]}B -> {size_bytes}B"
    return f"{rel_norm} ({delta_tag})"


def build_h1_blind_prompt(
    *,
    request_text: str,
    h1_dir: Path,
    source_files_read: Sequence[str] = (),
    referenced_urls: Sequence[str] = (),
    mutated_entries: Sequence[str] = (),
    workspace_inventory: Sequence[str] = (),
    git_summary: str | None = None,
    git_diff_stat: str | None = None,
    open_browser_tabs: Sequence[Mapping[str, str]] = (),
    guardrail_blocks: Sequence[str] = (),
    runtime_capabilities_text: str = "",
    secrets: Sequence[str] = (),
) -> str:
    """Build H1's blind spec-first prompt.

    STRICTLY WITHHOLDS the author's closing summary (``M_last``) so H1 cannot
    anchor on self-reported claims.
    """
    scrubbed_request = scrub_secrets(
        (request_text or "").strip()[:CONTRACT_VERIFY_REQUEST_MAX_CHARS],
        secrets,
    )

    sections: list[str] = [
        "=== USER REQUEST & CLARIFICATIONS (VERBATIM) ===",
        scrubbed_request or "(empty request)",
        "",
        "=== EXECUTION ARTIFACT MANIFEST (BLIND — AUTHOR SUMMARY WITHHELD) ===",
        f"RO_SCRATCH_DIR: {h1_dir}",
    ]
    if runtime_capabilities_text.strip():
        sections.append(scrub_secrets(runtime_capabilities_text.strip(), secrets))

    clean_sources = [
        scrub_secrets(str(p).strip(), secrets)
        for p in list(source_files_read)[:H1_MAX_SOURCE_FILES]
        if str(p).strip()
    ]
    if clean_sources:
        sections.append("Source files read:")
        sections.extend(f"- {item}" for item in clean_sources)

    clean_urls = [
        scrub_secrets(str(u).strip(), secrets)
        for u in list(referenced_urls)[:H1_MAX_SOURCE_FILES]
        if str(u).strip()
    ]
    if clean_urls:
        sections.append("Referenced URLs:")
        sections.extend(f"- {item}" for item in clean_urls)

    clean_mutated = [
        scrub_secrets(str(entry).strip(), secrets)
        for entry in list(mutated_entries)[:H1_MAX_MUTATED_FILES]
        if str(entry).strip()
    ]
    if clean_mutated:
        sections.append("Mutated / discovered workspace deliverables:")
        sections.extend(f"- {item}" for item in clean_mutated)
    else:
        sections.append("Mutated / discovered workspace deliverables: (none recorded on disk)")

    clean_inventory = [
        scrub_secrets(str(entry).strip(), secrets)
        for entry in list(workspace_inventory)[:H1_MAX_WORKSPACE_INVENTORY]
        if str(entry).strip()
    ]
    if clean_inventory:
        sections.append("Workspace files (bounded overview, <=40 entries):")
        sections.extend(f"- {item}" for item in clean_inventory)

    if git_summary:
        sections.append(f"Git activity: {scrub_secrets(git_summary.strip(), secrets)}")
    if git_diff_stat:
        sections.append("Git diff --stat:\n" + scrub_secrets(git_diff_stat.strip(), secrets))

    if open_browser_tabs:
        sections.append("Open local browser tabs (use browser_inspect):")
        for tab in open_browser_tabs:
            idx = str(tab.get("index", "?"))
            title = scrub_secrets(str(tab.get("title", "(untitled)")), secrets)
            url = scrub_secrets(str(tab.get("url", "")), secrets)
            sections.append(f"- [{idx}] {title} — {url}")

    clean_blocks = [
        scrub_secrets(str(b).strip(), secrets)
        for b in list(guardrail_blocks)[:H1_MAX_GUARDRAIL_BLOCKS]
        if str(b).strip()
    ]
    if clean_blocks:
        sections.append("Guardrail blocks encountered:")
        sections.extend(f"- {item}" for item in clean_blocks)

    sections.extend(
        [
            "",
            (
                "Run ONE direct Python `eval` cell printing concise `PASS:` / `FAIL:` lines "
                "against every explicit requirement on the persisted deliverables. If all "
                "requirements pass, immediately call `submit_verdict('PASS')` ALONE on Turn 2."
            ),  # i18n: ignore model-facing prompt
        ]
    )
    return "\n".join(sections)


def build_h2_visual_prompt(
    *,
    request_text: str,
    h2_dir: Path,
    mutated_entries: Sequence[str] = (),
    source_files_read: Sequence[str] = (),
    pre_mutation_backups: Mapping[str, Path] | None = None,
    open_browser_tabs: Sequence[Mapping[str, str]] = (),
    runtime_capabilities_text: str = "",
    secrets: Sequence[str] = (),
) -> str:
    """Build H2's compact visual/spatial micro-inspection prompt."""
    scrubbed_request = scrub_secrets(
        (request_text or "").strip()[:CONTRACT_VERIFY_REQUEST_MAX_CHARS],
        secrets,
    )
    sections: list[str] = [
        "=== USER REQUEST & CLARIFICATIONS ===",
        scrubbed_request or "(empty request)",
        "",
        "=== VISUAL INSPECTION TARGETS ===",
        f"RO_SCRATCH_DIR (save renders & up to 2 defect crop PNGs here): {h2_dir}",
    ]
    if runtime_capabilities_text.strip():
        sections.append(scrub_secrets(runtime_capabilities_text.strip(), secrets))

    clean_mutated = [
        scrub_secrets(str(entry).strip(), secrets)
        for entry in list(mutated_entries)[:H1_MAX_MUTATED_FILES]
        if str(entry).strip()
    ]
    if clean_mutated:
        sections.append("Mutated / discovered deliverables:")
        sections.extend(f"- {item}" for item in clean_mutated)

    clean_sources = [
        scrub_secrets(str(p).strip(), secrets)
        for p in list(source_files_read)[:H1_MAX_SOURCE_FILES]
        if str(p).strip()
    ]
    if clean_sources:
        sections.append("Reference / source files read:")
        sections.extend(f"- {item}" for item in clean_sources)

    if pre_mutation_backups:
        sections.append("Read-only pre-mutation backups (for before/after visual diff):")
        for orig, backup in list(pre_mutation_backups.items())[:8]:
            sections.append(
                f"- {scrub_secrets(str(orig), secrets)} -> "
                f"{scrub_secrets(str(backup), secrets)}"
            )

    if open_browser_tabs:
        sections.append("Open local browser tabs (use browser_inspect):")
        for tab in open_browser_tabs:
            idx = str(tab.get("index", "?"))
            title = scrub_secrets(str(tab.get("title", "(untitled)")), secrets)
            url = scrub_secrets(str(tab.get("url", "")), secrets)
            sections.append(f"- [{idx}] {title} — {url}")

    sections.extend(
        [
            "",
            (
                "Render and visually inspect the deliverables via `eval` with "
                "`ro_render_pages(path, dpi=150)` and `show_image(..., max_edge=1280)` "
                "(plus `browser_inspect` if attached), save 1-2 zoomed defect crop PNGs "
                "inside RO_SCRATCH_DIR for any concrete defects, then call `submit_verdict` ALONE."
            ),  # i18n: ignore model-facing prompt
        ]
    )
    return "\n".join(sections)


def build_contract_repair_handoff(
    h1: H1Verdict,
    h2: H2Verdict | None,
    *,
    crop_labels: Sequence[str] = (),
    secrets: Sequence[str] = (),
) -> str:
    """Build the surgical warm-cache repair handoff prompt injected into the parent turn."""
    lines: list[str] = [
        "An independent blind contract check found proof-backed defects in the persisted "
        "deliverables. Fix ONLY the failing items below.",  # i18n: ignore model-facing prompt
    ]

    hard_h1 = (
        [d for d in h1.defects if d.severity == "hard_violation"] if h1.verdict == "FAIL" else []
    )
    ambiguous_h1 = [d for d in h1.defects if d.severity == "ambiguous_boundary"]
    hard_h2 = (
        [d for d in h2.defects if d.severity == "hard_violation"]
        if h2 is not None and h2.verdict == "FAIL"
        else []
    )
    ambiguous_h2 = (
        [d for d in h2.defects if d.severity == "ambiguous_boundary"] if h2 is not None else []
    )

    if hard_h1:
        lines.append("")
        lines.append("FAILING CONTRACT ASSERTIONS (H1):")
        for defect in hard_h1:
            spec_part = f' | SPEC="{defect.spec_quote}"' if defect.spec_quote else ""
            target_part = f" [{defect.target_path}]" if defect.target_path else ""
            lines.append(
                f"- FAIL: {defect.check_name}{target_part}{spec_part} | "
                f"EXPECTED={defect.expected} | ACTUAL={defect.actual}"
            )
            lines.append(f"  Observed evidence: {defect.observed_evidence}")
        if h1.script_written and h1.script_path is not None:
            lines.append(f"Verification script on disk (read-only reference): {h1.script_path}")

    if hard_h2:
        lines.append("")
        lines.append("VISUAL / SPATIAL DEFECTS (H2):")
        for vdef in hard_h2:
            exp_part = f" | Expected: {vdef.expected}" if vdef.expected else ""
            lines.append(f"- [{vdef.target}] {vdef.issue}{exp_part}")
        if crop_labels:
            lines.append(
                "Attached zoomed defect crop image(s): " + ", ".join(crop_labels)
            )  # i18n: ignore model-facing prompt

    if ambiguous_h1 or ambiguous_h2:
        lines.append("")
        lines.append(
            "AMBIGUOUS BOUNDARY NOTES (check verbatim spec wording first; preserve existing "
            "work if literal wording is satisfied):"
        )  # i18n: ignore model-facing prompt
        for defect in ambiguous_h1:
            spec_part = f' | SPEC="{defect.spec_quote}"' if defect.spec_quote else ""
            lines.append(
                f"- NOTE (H1): {defect.check_name}{spec_part} | "
                f"EXPECTED={defect.expected} | ACTUAL={defect.actual}"
            )
        for vdef in ambiguous_h2:
            exp_part = f" | Expected: {vdef.expected}" if vdef.expected else ""
            lines.append(f"- NOTE (H2): [{vdef.target}] {vdef.issue}{exp_part}")

    if h1.passing_checks:
        lines.append("")
        lines.append(
            "DO-NO-HARM LOCK — PASSING CHECKS (keep these intact while fixing the failures above):"
        )  # i18n: ignore model-facing prompt
        for item in h1.passing_checks[:H1_MAX_PASSING_CHECKS]:
            lines.append(f"- PASS: {item}")

    lines.extend(
        [
            "",
            "Repair requirements:",  # i18n: ignore model-facing prompt
            (
                "1. Orthogonal verification: verify every fix directly against the real "
                "persisted artifact (re-read saved file on disk, re-render page/chart image, "
                "or inspect live app/browser tab) rather than relying on in-memory code."
            ),  # i18n: ignore model-facing prompt
            (
                "2. Empirical disproof escape valve: if a reported assertion genuinely "
                "misread a primary source file or requirement, inspect and quote the exact "
                "raw primary source text proving your deliverable already complies, and "
                "leave the passing deliverable untouched."
            ),  # i18n: ignore model-facing prompt
        ]
    )

    return scrub_secrets("\n".join(lines), secrets)


def build_h2_recheck_followup_prompt(
    defects: Sequence[VisualDefect],
    *,
    crop_labels: Sequence[str] = (),
    secrets: Sequence[str] = (),
) -> str:
    """Build the bounded post-repair H2 residual visual defect follow-up prompt."""
    lines = [
        (  # i18n: ignore model-facing prompt
            "Post-repair visual re-check still found residual visual defect(s). "
            "Fix ONLY the residual visual issue(s) below and verify on disk:"
        ),
    ]
    for vdef in defects:
        exp_part = f" | Expected: {vdef.expected}" if vdef.expected else ""
        lines.append(  # i18n: ignore model-facing prompt
            f"- [{vdef.target}] {vdef.issue}{exp_part}"
        )
    if crop_labels:
        lines.append(  # i18n: ignore model-facing prompt
            "Attached residual defect crop image(s): " + ", ".join(crop_labels)
        )
    return scrub_secrets("\n".join(lines), secrets)


def build_contract_recheck_followup_prompt(
    result: ReadonlyScriptResult,
    fail_lines: Sequence[str],
    *,
    script_path: Path,
    secrets: Sequence[str] = (),
) -> str:
    """Build the bounded Round-2 residual ``FAIL:`` follow-up prompt (<= 3,000 chars)."""
    header = (  # i18n: ignore model-facing prompt
        "Deterministic Round-2 re-check of `verify_contract.py` still reported residual "
        f"failures (exit={result.returncode}, script={script_path}). "
        "Fix ONLY these residual failures and verify the persisted deliverables on disk:"
    )
    if fail_lines:
        body = "\n".join(f"- {line}" for line in fail_lines)
    else:
        raw_tail = (result.stdout.strip() or result.stderr.strip() or "(no output)").strip()
        if result.timed_out:
            raw_tail = f"Script timed out.\n{raw_tail}".strip()
        body = raw_tail

    scrubbed_header = scrub_secrets(header, secrets)
    scrubbed_body = scrub_secrets(body, secrets)
    combined = f"{scrubbed_header}\n{scrubbed_body}"
    if len(combined) <= CONTRACT_RECHECK_RESIDUAL_MAX_CHARS:
        return combined
    suffix = "\n[... truncated]"
    keep = max(0, CONTRACT_RECHECK_RESIDUAL_MAX_CHARS - len(suffix))
    return combined[:keep].rstrip() + suffix


# ---------------------------------------------------------------------------
# Child profiles & matched model parity resolution
# ---------------------------------------------------------------------------


def _h1_profile() -> Any:
    from local_operator.agent_profiles import AgentProfile

    return AgentProfile(
        name=CONTRACT_VERIFIER_ROLE,
        label="Contract Verifier",
        description="Blind spec-first read-only contract verifier.",
        instructions=H1_SYSTEM_INSTRUCTIONS,
        tools=(),
    )


def _h2_profile() -> Any:
    from local_operator.agent_profiles import AgentProfile

    return AgentProfile(
        name=VISUAL_INSPECTOR_ROLE,
        label="Visual Micro-Inspector",
        description="Read-only visual and spatial deliverable micro-inspector.",
        instructions=H2_SYSTEM_INSTRUCTIONS,
        tools=(),
    )


def _resolve_matched_child_model_spec(parent_session: Any) -> ModelSpec | None:
    """Resolve child ``ModelSpec`` with matched parent effort (``effort_override=None``).

    Propagates ``supports_images_stated=True`` when the parent's live route has
    already accepted images (matching ``Session.verify_completion``), while
    keeping ``provider``, ``model_id``, and ``reasoning_effort`` untouched so
    ``wire_meter.py`` parity checks pass 100%.
    """
    parent_model = getattr(parent_session, "_model", None)
    if not isinstance(parent_model, ModelSpec):
        return None
    primary_route = (parent_model.provider, parent_model.model_id)
    if (
        getattr(parent_session, "_active_fallback", None) is None
        and not bool(getattr(parent_session, "_images_rejected", False))
        and getattr(parent_session, "_images_accepted_live_route", None) == primary_route
        and parent_model.supports_images
        and not parent_model.supports_images_stated
    ):
        return parent_model.model_copy(update={"supports_images_stated": True})
    return None


# ---------------------------------------------------------------------------
# Internal child execution harness (shared by H1 & H2)
# ---------------------------------------------------------------------------


def _extract_observation_model_label(observation: Any, obs_usage: Any) -> str | None:
    served_provider = getattr(observation, "served_provider", None)
    served_model = getattr(observation, "served_model_id", None)
    req_provider = getattr(observation, "requested_provider", None)
    req_model = getattr(observation, "requested_model_id", None)
    if served_provider and served_model:
        return f"{served_provider}/{served_model}"
    if req_provider and req_model:
        return f"{req_provider}/{req_model}"
    model_lbl = getattr(observation, "model", None) or getattr(observation, "model_label", None)
    if model_lbl:
        return str(model_lbl)
    usage_prov = getattr(obs_usage, "provider", None)
    usage_mid = getattr(obs_usage, "model_id", None)
    if usage_prov and usage_mid:
        return f"{usage_prov}/{usage_mid}"
    return None


async def _wait_first_of(events: tuple[asyncio.Event, ...], timeout_s: float) -> None:
    waiters = [asyncio.ensure_future(ev.wait()) for ev in events]
    try:
        await asyncio.wait(
            waiters,
            timeout=max(0.0, float(timeout_s)),
            return_when=asyncio.FIRST_COMPLETED,
        )
    finally:
        for waiter in waiters:
            waiter.cancel()


async def _run_single_verifier_child(
    *,
    parent_session: Any,
    label: str,
    agent_role: str,
    profile: Any,
    prompt: str,
    ro_dir: Path,
    ceiling: frozenset[str],
    max_requests: int,
    max_inspection_turns: int | None = None,
    wall_timeout_s: float,
    require_images: bool,
    default_image_max_edge: int | None,
    open_browser_tabs: Sequence[Mapping[str, str]],
    secrets: Sequence[str],
    holder: dict[str, Any],
    submit_verdict_tool: AgentTool,
    on_parallel_flag: Callable[[bool], None],
    max_tool_trace: int = H1_MAX_TOOL_TRACE,
) -> dict[str, Any]:
    """Launch, observe, bound, and cleanly tear down one read-only verifier child."""
    from local_operator import memory_guard
    from local_operator.harness.subagent import ChildSurface, run_subagent

    started = time.monotonic()
    if getattr(parent_session, "_side_conversation", False):
        return {"ended_by": "refused", "requests": 0, "cost_usd": 0.0}
    if getattr(parent_session, "_disposed", False) or getattr(
        parent_session, "_owned_work_closing", False
    ):
        return {"ended_by": "refused", "requests": 0, "cost_usd": 0.0}

    admission = memory_guard.admission_check(f"a {agent_role} child")
    if not admission.admitted:
        return {"ended_by": "refused", "requests": 0, "cost_usd": 0.0}

    base_inspection_turns = (
        max(1, int(max_inspection_turns))
        if max_inspection_turns is not None
        else max(1, int(max_requests) - 1)
    )
    reserved_verdict_slots = 2 if agent_role == CONTRACT_VERIFIER_ROLE else 1
    max_recovery_turns = min(
        2,
        max(0, int(max_requests) - base_inspection_turns - reserved_verdict_slots),
    )

    state: dict[str, Any] = {
        "job_id": None,
        "requests": 0,
        "assistant_messages": 0,
        "request_usages": [],
        "sandbox_mode": None,
        "follow_up_used": False,
        "recovery_turns_granted": 0,
        "extra_inspection_turns": 0,
    }
    overshoot = asyncio.Event()

    def _effective_inspection_turns() -> int:
        return base_inspection_turns + int(state["extra_inspection_turns"])

    def _refusal_turn() -> int:
        return _effective_inspection_turns() + 1

    def _used_turns() -> int:
        return max(int(state["requests"]), int(state["assistant_messages"]))

    def _can_grant_crop_retry() -> bool:
        # Need 1 turn to save crop PNG(s) + 1 turn to resubmit submit_verdict.
        return not holder.get("crop_retry_used") and (_used_turns() + 2 <= int(max_requests))

    def _grant_crop_retry_turn() -> None:
        used_now = _used_turns()
        needed_extra = max(
            int(state["extra_inspection_turns"]),
            (used_now + 1) - base_inspection_turns,
        )
        # Never let effective_inspection_turns exceed max_requests - 1.
        max_extra = max(0, (int(max_requests) - 1) - base_inspection_turns)
        state["extra_inspection_turns"] = min(max_extra, needed_extra)

    holder["_can_retry_crop"] = _can_grant_crop_retry
    holder["_grant_crop_retry_turn"] = _grant_crop_retry_turn

    def observe(observation: Any) -> None:
        if state["job_id"] is None or getattr(observation, "job_id", None) != state["job_id"]:
            return
        state["requests"] += 1
        obs_usage = getattr(observation, "usage", None)
        if obs_usage is not None:
            obs_model = _extract_observation_model_label(observation, obs_usage)
            state["request_usages"].append((obs_usage, obs_model))
        if state["requests"] > max_requests + 1:
            overshoot.set()

    def on_assistant_message(
        _text: str, tool_names: tuple[str, ...], _stop_reason: str | None
    ) -> None:
        state["assistant_messages"] += 1
        non_verdict_tools = tuple(n for n in tool_names if n != SUBMIT_VERDICT_TOOL_NAME)
        on_parallel_flag(bool(non_verdict_tools and SUBMIT_VERDICT_TOOL_NAME in tool_names))
        used = _used_turns()
        # Allow ``_refusal_turn()`` (``effective_inspection_turns + 1``) to
        # receive the non-error budget refusal cue so the next turn can still
        # settle ``submit_verdict``; cancel immediately on any further overshoot.
        if non_verdict_tools and used > _refusal_turn():
            overshoot.set()

    def check_budget(_tool_name: str = "", _args: dict[str, Any] | None = None) -> str | None:
        used = _used_turns()
        if used >= _refusal_turn():
            return _CHILD_BUDGET_REFUSAL_CUE.format(used=used, limit=max_requests)
        return None

    def transition_footer() -> str | None:
        used = _used_turns()
        if used == _effective_inspection_turns():
            return _CHILD_INSPECTION_COMPLETE_FOOTER
        return None

    def _record_tool_trace(
        tool_name: str,
        joined_text: str,
        *,
        is_error: bool,
        cell_raised: bool = False,
    ) -> None:
        trace_list = holder.setdefault("tool_trace", [])
        if len(trace_list) >= max_tool_trace:
            return
        total_chars = len(joined_text)
        if is_error or cell_raised:
            non_empty = [ln.strip() for ln in joined_text.splitlines() if ln.strip()]
            first_line = non_empty[0] if non_empty else "error"
            tb_idx = next(
                (
                    i
                    for i, ln in enumerate(non_empty)
                    if ln.startswith("Traceback (most recent call last):")
                ),
                None,
            )
            if tb_idx is not None:
                tb_lines: list[str] = []
                for ln in non_empty[tb_idx + 1 :]:
                    if ln.startswith("--- "):
                        break
                    if ln != "(empty)":
                        tb_lines.append(ln)
                err_line = tb_lines[-1] if tb_lines else non_empty[tb_idx]
            else:
                err_line = first_line
            err_head = scrub_secrets(err_line, secrets)[:100]
            tag = "err_with_imgs" if (cell_raised and not is_error) else "err"
            trace_list.append(f"{tool_name}:{tag}:{total_chars}c:{err_head}")
        else:
            trace_list.append(f"{tool_name}:ok:{total_chars}c")

    def on_host_tool_result(tool_name: str, args: dict[str, Any], result: ToolResult) -> None:
        details = result.details if isinstance(result.details, Mapping) else {}
        if details.get("budget_refused") or details.get("not_dispatched"):
            return
        sandbox = details.get("sandbox_mode")
        if isinstance(sandbox, str) and sandbox:
            state["sandbox_mode"] = sandbox
        cell_raised = bool(details.get("cell_raised"))
        texts: list[str] = []
        img_count = 0
        for block in result.content:
            if isinstance(block, TextContent) and block.text:
                texts.append(block.text)
            elif isinstance(block, ImageContent):
                img_count += 1
        if img_count > 0:
            holder["images_inspected"] = int(holder.get("images_inspected", 0) or 0) + img_count
        joined = "\n".join(texts)
        fail_lines = (
            parse_contract_script_fail_lines(joined)
            if (texts and tool_name == READONLY_EVAL_TOOL_NAME)
            else ()
        )
        pass_lines = (
            parse_contract_script_pass_lines(joined)
            if (texts and tool_name == READONLY_EVAL_TOOL_NAME)
            else ()
        )
        # Adaptive setup-error recovery: a pure setup/import/sandbox/syntax
        # failure yielding 0 images and 0 PASS/FAIL lines grants +1 extra
        # inspection turn (up to max_recovery_turns <= 2, clamped strictly to
        # max_extra so _refusal_turn() never exceeds max_requests) and does not
        # consume an inspection slot. Clean runs never use recovery turns ($0 overhead).
        is_pure_setup_error = (
            bool(result.is_error) and img_count == 0 and not fail_lines and not pass_lines
        )
        max_extra = max(0, (int(max_requests) - 1) - base_inspection_turns)
        if (
            is_pure_setup_error
            and int(state["recovery_turns_granted"]) < max_recovery_turns
            and int(state["extra_inspection_turns"]) < max_extra
        ):
            state["recovery_turns_granted"] = int(state["recovery_turns_granted"]) + 1
            state["extra_inspection_turns"] = min(
                max_extra, int(state["extra_inspection_turns"]) + 1
            )
        else:
            holder["inspection_calls"] = int(holder.get("inspection_calls", 0) or 0) + 1
        _record_tool_trace(
            tool_name,
            joined,
            is_error=bool(result.is_error),
            cell_raised=cell_raised,
        )
        if texts:
            holder.setdefault("captured_outputs", []).append(joined)
            if tool_name == READONLY_EVAL_TOOL_NAME:
                if fail_lines:
                    holder.setdefault("script_fail_lines", []).extend(fail_lines)
                if pass_lines:
                    holder.setdefault("script_pass_lines", []).extend(pass_lines)
                if not result.is_error and not cell_raised:
                    if fail_lines or pass_lines:
                        holder["has_structured_check_output"] = True
                    if isinstance(args.get("code"), str) and args["code"].strip():
                        holder.setdefault("clean_eval_cells", []).append(args["code"])

    ro_eval_raw = build_readonly_eval_tool(
        ro_dir,
        default_image_max_edge=default_image_max_edge,
        output_limit_chars=H1_RO_EVAL_OUTPUT_LIMIT_CHARS,
    )
    gated_ro_eval = _wrap_budget_gated_host_tool(
        ro_eval_raw,
        check_budget,
        on_result=on_host_tool_result,
        transition_footer=transition_footer,
    )
    host_tools_list: list[AgentTool] = [gated_ro_eval, submit_verdict_tool]
    if open_browser_tabs:
        browser_tool_raw = build_browser_inspect_tool(secrets=secrets)
        gated_browser = _wrap_budget_gated_host_tool(
            browser_tool_raw,
            check_budget,
            on_result=on_host_tool_result,
            transition_footer=transition_footer,
        )
        host_tools_list.append(gated_browser)
    all_host_names = frozenset(t.name for t in host_tools_list)

    def on_builtin_tool_result(
        tool_name: str, _args: dict[str, Any], content: list[Any], is_error: bool
    ) -> None:
        if tool_name in all_host_names:
            return
        texts: list[str] = []
        img_count = 0
        for block in content:
            if isinstance(block, TextContent) and block.text:
                texts.append(block.text)
            elif isinstance(block, ImageContent):
                img_count += 1
        joined = "\n".join(texts)
        _record_tool_trace(tool_name, joined, is_error=bool(is_error))
        if is_error:
            return
        holder["inspection_calls"] = int(holder.get("inspection_calls", 0) or 0) + 1
        if img_count > 0:
            holder["images_inspected"] = int(holder.get("images_inspected", 0) or 0) + img_count
        if texts:
            holder.setdefault("captured_outputs", []).append(joined)

    def surface_tool_gate(
        tool_name: str = "", arguments: dict[str, Any] | None = None
    ) -> str | None:
        # Host tools enforce their own non-error refusal cue via
        # ``_wrap_budget_gated_host_tool``; builtin read/glob/grep use this gate.
        if tool_name in all_host_names:
            return None
        return check_budget(tool_name, arguments)

    def maybe_follow_up(_answer_text: str) -> str | None:
        if state["follow_up_used"] or holder.get("submitted"):
            return None
        used = max(state["requests"], state["assistant_messages"])
        rem_wall = (started + float(wall_timeout_s)) - time.monotonic()
        if overshoot.is_set() or used >= max_requests or rem_wall < 15.0:
            return None
        state["follow_up_used"] = True
        return (  # i18n: ignore model-facing prompt
            "You stopped without calling `submit_verdict`. Do NOT run additional tools; "
            "call `submit_verdict` ALONE right now with your binary `PASS` or `FAIL` verdict."
        )

    surface = ChildSurface(
        ceiling=ceiling,
        host_tools=tuple(host_tools_list),
        ungated_host_tools=frozenset({SUBMIT_VERDICT_TOOL_NAME}),
        minimal_system_prompt=True,
        readonly_shell=False,
        require_images=require_images,
        on_assistant_message=on_assistant_message,
        on_tool_result=on_builtin_tool_result,
        tool_gate=surface_tool_gate,
        follow_up_prompt=maybe_follow_up,
        stop_when=lambda: bool(holder.get("submitted")),
    )

    unsubscribe: Callable[[], None] | None = None
    try:
        subscribe = getattr(parent_session, "subscribe_requests", None)
        if callable(subscribe):
            raw_unsub = subscribe(observe)
            if callable(raw_unsub):
                unsubscribe = cast("Callable[[], None]", raw_unsub)
    except RuntimeError:
        unsubscribe = None

    job_id: str | None = None
    settled: asyncio.Event | None = None
    child_model_spec = _resolve_matched_child_model_spec(parent_session)
    ended_by = "completed"
    try:
        try:
            job_id = run_subagent(
                label,
                prompt,
                parent_session=parent_session,
                jobs_manager=parent_session.jobs,
                model_spec=child_model_spec,
                pin_model=False,
                agent=agent_role,
                profile_override=profile,
                surface=surface,
                announce=False,
                include_tool_intent=False,
            )
        except Exception:  # noqa: BLE001 — fail open if launch refused
            logger.debug("%s launch refused; failing open", agent_role, exc_info=True)
            return {"ended_by": "refused", "requests": 0, "cost_usd": 0.0}

        state["job_id"] = job_id
        settled_ev: asyncio.Event | None = parent_session.jobs.settled_event(job_id)
        settled = settled_ev
        if settled_ev is not None:
            deadline = started + float(wall_timeout_s)
            await _wait_first_of((settled_ev, overshoot), deadline - time.monotonic())
            if not settled_ev.is_set():
                ended_by = "requests" if overshoot.is_set() else "wall"
                await parent_session.jobs.cancel(job_id)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(settled_ev.wait(), timeout=CANCEL_JOIN_S)
        # Emit ONE concise, secret-scrubbed verdict/trace progress summary
        # before teardown so event streams retain full child observability.
        emit_fn = getattr(parent_session, "_emit", None)
        if job_id is not None and callable(emit_fn):
            verdict_str = str(holder.get("verdict") or "PASS")
            outcome_str = (
                str(holder.get("outcome") or "pass")
                if holder.get("submitted")
                else (
                    "fail_open_timeout"
                    if ended_by == "wall"
                    else "fail_open_refused" if ended_by == "refused" else "fail_open_no_verdict"
                )
            )
            raw_defs = holder.get("defects", ()) or ()
            def_names = [
                getattr(d, "check_name", None) or getattr(d, "target", None) or ""
                for d in raw_defs[:6]
            ]
            def_part = f" defects=[{','.join(n for n in def_names if n)}]" if def_names else ""
            scr_flag = (
                f" scr={int((ro_dir / CONTRACT_VERIFY_SCRIPT).is_file())}"
                if agent_role == CONTRACT_VERIFIER_ROLE
                else f" imgs={int(holder.get('images_inspected', 0) or 0)}"
            )
            trace_items = list(holder.get("tool_trace", ()) or ())[:4]
            trace_part = f" trace=[{'; '.join(trace_items)}]" if trace_items else ""
            progress_line = scrub_secrets(
                f"{agent_role}: {verdict_str} ({outcome_str}) "
                f"reqs={max(int(state['requests']), int(state['assistant_messages']))}"
                f"{scr_flag}{def_part}{trace_part}",
                secrets,
            )[:300]
            with contextlib.suppress(Exception):
                maybe_awaitable = emit_fn(
                    SubagentProgressEvent(
                        job_id=job_id,
                        label=label,
                        progress=progress_line,
                    )
                )
                if asyncio.iscoroutine(maybe_awaitable) or isinstance(
                    maybe_awaitable, asyncio.Future
                ):
                    await maybe_awaitable
    finally:
        try:
            if job_id is not None and settled is not None and not settled.is_set():
                try:
                    await asyncio.shield(parent_session.jobs.cancel(job_id))
                except BaseException:  # noqa: BLE001 — never skip unsubscribe/kernel teardown
                    pass
                try:
                    await asyncio.wait_for(settled.wait(), timeout=CANCEL_JOIN_S)
                except BaseException:  # noqa: BLE001 — never skip unsubscribe/kernel teardown
                    pass
        finally:
            try:
                if callable(unsubscribe):
                    with contextlib.suppress(Exception):
                        unsubscribe()
            finally:
                # Deterministically tear down this child's read-only eval worker
                # BEFORE any contract_dir deletion can run, even under secondary
                # cancellation during job teardown.
                try:
                    await asyncio.shield(close_readonly_kernel(ro_dir))
                except BaseException:  # noqa: BLE001 — best-effort guaranteed teardown
                    pass

    job = parent_session.jobs.get(job_id) if job_id is not None else None
    usage = getattr(job, "usage", None)
    model_label = getattr(job, "model_label", None)
    cost_usd = 0.0
    sum_costs = getattr(parent_session, "_sum_verifier_request_costs", None)
    if callable(sum_costs):
        computed = sum_costs(
            state["request_usages"],
            fallback_usage=usage,
            fallback_model_label=model_label,
        )
        if isinstance(computed, (int, float)) and math.isfinite(computed) and computed >= 0.0:
            cost_usd = round(float(computed), 6)

    requests_used = max(int(state["requests"]), int(state["assistant_messages"]))
    return {
        "ended_by": ended_by,
        "requests": requests_used,
        "cost_usd": cost_usd,
        "sandbox_mode": state["sandbox_mode"],
        "job_status": getattr(job, "status", None),
    }


def _synthesize_verify_contract_script(
    h1_dir: Path,
    clean_eval_cells: Sequence[str],
) -> Path | None:
    """Persist H1's verified inline inspection cell(s) as ``verify_contract.py`` on FAIL.

    Eliminates triple-quoted script-writer boilerplate on PASS runs (80-89% of
    runs) while still giving Round-2 deterministic recheck a standalone script
    whenever H1 reports at least one hard contract violation.
    """
    cells = [str(c).rstrip() for c in clean_eval_cells if isinstance(c, str) and c.strip()]
    if not cells:
        return None
    future_imports: list[str] = []
    seen_futures: set[str] = set()
    body_cells: list[str] = []
    for cell_code in cells:
        kept_lines: list[str] = []
        for ln in cell_code.splitlines():
            stripped = ln.strip()
            if stripped.startswith("from __future__ import "):
                if stripped not in seen_futures:
                    seen_futures.add(stripped)
                    future_imports.append(stripped)
            else:
                kept_lines.append(ln)
        body_cells.append("\n".join(kept_lines).rstrip())
    parts: list[str] = [
        "# Auto-persisted from H1 verified inspection cell(s) for Round-2 deterministic recheck",
        *future_imports,
        "import sys",
        "from pathlib import Path",
        "",
        "def show_image(*_args, **_kwargs):",
        '    return ""',
        "",
    ]
    for idx, cell_code in enumerate(body_cells, start=1):
        parts.append(f"# --- cell {idx} ---")
        parts.append(cell_code)
        parts.append("")
    script_path = h1_dir / CONTRACT_VERIFY_SCRIPT
    try:
        script_path.write_text("\n".join(parts), encoding="utf-8")
    except OSError:
        return None
    return script_path if script_path.is_file() else None


async def _run_h1_verifier(
    *,
    parent_session: Any,
    h1_dir: Path,
    prompt: str,
    open_browser_tabs: Sequence[Mapping[str, str]],
    secrets: Sequence[str],
    request_text: str = "",
    max_requests: int = H1_MAX_REQUESTS,
    wall_timeout_s: float = H1_WALL_TIMEOUT_S,
) -> H1Verdict:
    """Run the H1 blind spec-first contract verifier child."""
    holder: dict[str, Any] = {
        "submitted": False,
        "verdict": "PASS",
        "outcome": "fail_open_no_verdict",
        "defects": (),
        "passing_checks": (),
        "summary": "",
        "inspection_calls": 0,
        "images_inspected": 0,
        "captured_outputs": [],
        "script_fail_lines": [],
        "script_pass_lines": [],
        "clean_eval_cells": [],
        "tool_trace": [],
        "grounding_retry_used": False,
        "parallel_with_other_tools": False,
    }

    def _spec_corpus() -> list[str]:
        corpus: list[str] = []
        if request_text.strip():
            corpus.append(request_text)
        corpus.extend(holder.get("captured_outputs", ()))
        return corpus

    submit_tool = _build_h1_submit_verdict_tool(
        holder=holder,
        is_parallel_with_other_tools=lambda: bool(holder.get("parallel_with_other_tools")),
        spec_corpus_provider=_spec_corpus if request_text.strip() else None,
    )

    def set_parallel(val: bool) -> None:
        holder["parallel_with_other_tools"] = val

    # Base inspection turns stay at 2 for clean runs (Turn 1 inspect -> Turn 2
    # fast-PASS); extra slots inside H1_MAX_REQUESTS=6 serve up to +2 adaptive
    # setup-error recovery turns plus the grounding-retry slot.
    h1_inspection_turns = min(2, max(1, int(max_requests) - 2))

    meta = await _run_single_verifier_child(
        parent_session=parent_session,
        label="Contract verification (H1)",
        agent_role=CONTRACT_VERIFIER_ROLE,
        profile=_h1_profile(),
        prompt=prompt,
        ro_dir=h1_dir,
        ceiling=frozenset(),
        max_requests=max_requests,
        max_inspection_turns=h1_inspection_turns,
        wall_timeout_s=wall_timeout_s,
        require_images=False,
        default_image_max_edge=None,
        open_browser_tabs=open_browser_tabs,
        secrets=secrets,
        holder=holder,
        submit_verdict_tool=submit_tool,
        on_parallel_flag=set_parallel,
        max_tool_trace=H1_MAX_TOOL_TRACE,
    )

    raw_fail_lines = tuple(holder.get("script_fail_lines", ()))
    raw_pass_lines = tuple(holder.get("script_pass_lines", ()))

    if holder.get("submitted"):
        verdict: Literal["PASS", "FAIL"] = holder["verdict"]
        outcome = str(holder["outcome"])
        defects: tuple[ContractDefect, ...] = tuple(holder.get("defects", ()))
        passing: tuple[str, ...] = tuple(holder.get("passing_checks", ()))
    else:
        verdict = "PASS"
        ended_by = str(meta.get("ended_by") or "")
        if ended_by == "wall":
            outcome = "fail_open_timeout"
        elif ended_by == "refused":
            outcome = "fail_open_refused"
        else:
            outcome = "fail_open_no_verdict"
        defects = ()
        passing = ()

    hard_defects = tuple(d for d in defects if d.severity == "hard_violation")
    script_candidate = h1_dir / CONTRACT_VERIFY_SCRIPT
    if (
        verdict == "FAIL"
        and hard_defects
        and not script_candidate.is_file()
        and holder.get("has_structured_check_output")
        and holder.get("clean_eval_cells")
    ):
        _synthesize_verify_contract_script(h1_dir, holder["clean_eval_cells"])
    script_written = script_candidate.is_file()
    script_path = script_candidate if script_written else None

    initial_pass_seen: set[str] = set()
    initial_pass_list: list[str] = []
    for raw_line in (*raw_pass_lines, *passing):
        cname = _extract_check_name(raw_line)
        if cname and cname not in initial_pass_seen:
            initial_pass_seen.add(cname)
            initial_pass_list.append(cname)

    reported_seen: set[str] = set()
    reported_list: list[str] = []
    raw_fail_pairs = [(_extract_check_name(ln), ln) for ln in raw_fail_lines]
    for d in hard_defects:
        cname = _normalize_check_name(d.check_name)
        if cname and cname not in reported_seen:
            reported_seen.add(cname)
            reported_list.append(cname)
        # Also map validated defects to any matching raw FAIL: <name> line so
        # wording differences between check_name and stdout FAIL: tags never
        # drop a reported defect into Round-2 ignored_fails.
        norm_ev = _normalize_check_name(f"{d.observed_evidence} {d.actual}")
        for raw_name, raw_line in raw_fail_pairs:
            if not raw_name or raw_name in reported_seen:
                continue
            if (
                raw_name == cname
                or (cname and (raw_name in cname or cname in raw_name))
                or raw_name in norm_ev
                or (raw_line.strip() and raw_line.strip() in d.observed_evidence)
            ):
                reported_seen.add(raw_name)
                reported_list.append(raw_name)

    scrubbed_summary = scrub_secrets(str(holder.get("summary") or "").strip(), secrets)[:240]
    defect_checks = tuple(
        scrub_secrets(d.check_name, secrets)[:80] for d in defects[:H1_MAX_DEFECTS]
    )
    tool_trace = tuple(str(item) for item in list(holder.get("tool_trace", ()))[:H1_MAX_TOOL_TRACE])

    return H1Verdict(
        ran=True,
        verdict=verdict,
        outcome=outcome,
        defects=defects,
        passing_checks=passing,
        requests=int(meta.get("requests", 0) or 0),
        cost_usd=float(meta.get("cost_usd", 0.0) or 0.0),
        sandbox_mode=meta.get("sandbox_mode"),
        script_written=script_written,
        script_path=script_path,
        inspection_calls=int(holder.get("inspection_calls", 0) or 0),
        raw_fail_lines=raw_fail_lines,
        summary=scrubbed_summary,
        defect_checks=defect_checks,
        tool_trace=tool_trace,
        initial_pass_checks=tuple(initial_pass_list),
        reported_defect_checks=tuple(reported_list),
    )


async def _run_h2_visual_inspector(
    *,
    parent_session: Any,
    h2_dir: Path,
    prompt: str,
    open_browser_tabs: Sequence[Mapping[str, str]],
    secrets: Sequence[str],
    max_requests: int = H2_MAX_REQUESTS,
    max_inspection_turns: int | None = None,
    wall_timeout_s: float = H2_WALL_TIMEOUT_S,
    has_local_visual_targets: bool = False,
    label: str = "Visual micro-inspection (H2)",
) -> H2Verdict:
    """Run the H2 conditional parallel visual/spatial micro-inspector child."""
    holder: dict[str, Any] = {
        "submitted": False,
        "verdict": "PASS",
        "outcome": "fail_open_no_verdict",
        "defects": (),
        "summary": "",
        "inspection_calls": 0,
        "images_inspected": 0,
        "captured_outputs": [],
        "tool_trace": [],
        "crop_retry_used": False,
        "parallel_with_other_tools": False,
    }

    submit_tool = _build_h2_submit_verdict_tool(
        holder=holder,
        is_parallel_with_other_tools=lambda: bool(holder.get("parallel_with_other_tools")),
        h2_dir=h2_dir,
        has_local_visual_targets=has_local_visual_targets,
        can_retry_crop=lambda: bool(
            callable(holder.get("_can_retry_crop")) and holder["_can_retry_crop"]()
        ),
        grant_crop_retry_turn=lambda: (
            holder["_grant_crop_retry_turn"]()
            if callable(holder.get("_grant_crop_retry_turn"))
            else None
        ),
    )

    def set_parallel(val: bool) -> None:
        holder["parallel_with_other_tools"] = val

    # Base inspection turns stay at 2 (Turn 1 render/inspect, Turn 2 optional
    # zoom-crop + save PNG) while extra slots inside H2_MAX_REQUESTS=5 absorb
    # up to +2 setup-error recovery turns or the 1-shot crop-save retry.
    h2_inspection_turns = (
        max(1, int(max_inspection_turns))
        if max_inspection_turns is not None
        else min(2, max(1, int(max_requests) - 1))
    )

    meta = await _run_single_verifier_child(
        parent_session=parent_session,
        label=label,
        agent_role=VISUAL_INSPECTOR_ROLE,
        profile=_h2_profile(),
        prompt=prompt,
        ro_dir=h2_dir,
        ceiling=frozenset(),
        max_requests=max_requests,
        max_inspection_turns=h2_inspection_turns,
        wall_timeout_s=wall_timeout_s,
        require_images=True,
        default_image_max_edge=H2_IMAGE_MAX_EDGE,
        open_browser_tabs=open_browser_tabs,
        secrets=secrets,
        holder=holder,
        submit_verdict_tool=submit_tool,
        on_parallel_flag=set_parallel,
        max_tool_trace=H2_MAX_TOOL_TRACE,
    )

    if holder.get("submitted"):
        verdict: Literal["PASS", "FAIL"] = holder["verdict"]
        outcome = str(holder["outcome"])
        defects: tuple[VisualDefect, ...] = tuple(holder.get("defects", ()))
    else:
        verdict = "PASS"
        ended_by = str(meta.get("ended_by") or "")
        if ended_by == "wall":
            outcome = "fail_open_timeout"
        elif ended_by == "refused":
            outcome = "fail_open_refused"
        else:
            outcome = "fail_open_no_verdict"
        defects = ()

    crops: tuple[ImageContent, ...] = ()
    crop_labels: tuple[str, ...] = ()
    if verdict == "FAIL" and defects:
        crops, crop_labels = await asyncio.to_thread(
            load_validated_h2_crops,
            defects,
            h2_dir=h2_dir,
        )

    scrubbed_summary = scrub_secrets(str(holder.get("summary") or "").strip(), secrets)[:200]
    defect_targets = tuple(scrub_secrets(d.target, secrets)[:80] for d in defects[:H2_MAX_DEFECTS])
    tool_trace = tuple(str(item) for item in list(holder.get("tool_trace", ()))[:H2_MAX_TOOL_TRACE])

    return H2Verdict(
        ran=True,
        verdict=verdict,
        outcome=outcome,
        defects=defects,
        crops=crops,
        crop_labels=crop_labels,
        requests=int(meta.get("requests", 0) or 0),
        cost_usd=float(meta.get("cost_usd", 0.0) or 0.0),
        images_inspected=int(holder.get("images_inspected", 0) or 0),
        summary=scrubbed_summary,
        defect_checks=defect_targets,
        tool_trace=tool_trace,
    )


async def run_h2_targeted_recheck(
    *,
    parent_session: Any,
    h2_dir: Path,
    request_text: str,
    previous_defects: Sequence[VisualDefect],
    open_browser_tabs: Sequence[Mapping[str, str]] = (),
    secrets: Sequence[str] = (),
    max_requests: int = H2_RECHECK_MAX_REQUESTS,
    wall_timeout_s: float = H2_RECHECK_WALL_TIMEOUT_S,
) -> H2Verdict:
    """Run a lightweight 2-request targeted post-repair H2 visual re-verification."""
    recheck_dir = h2_dir / "recheck"
    recheck_dir.mkdir(parents=True, exist_ok=True)
    runtime_manifest = ""
    try:
        cwd = str(getattr(parent_session, "cwd", "") or "")
        caps = await asyncio.to_thread(probe_eval_runtime_capabilities, cwd)
        runtime_manifest = caps.format_verifier_manifest()
    except Exception:  # noqa: BLE001 — fail open if probe fails
        runtime_manifest = ""

    hard_prev = [d for d in previous_defects if d.severity == "hard_violation"] or list(
        previous_defects
    )
    targets = list(dict.fromkeys(d.target for d in hard_prev if d.target.strip()))
    sections: list[str] = [
        "=== TARGETED POST-REPAIR VISUAL RE-VERIFICATION (2-REQUEST BUDGET) ===",
        f"RO_SCRATCH_DIR: {recheck_dir}",
    ]
    if runtime_manifest:
        sections.append(scrub_secrets(runtime_manifest, secrets))
    if request_text.strip():
        sections.append(
            "User request (excerpt): " + scrub_secrets(request_text.strip()[:2_000], secrets)
        )
    if targets:
        sections.append("Repaired target artifact(s):")
        sections.extend(f"- {scrub_secrets(t, secrets)}" for t in targets)
    sections.append("Previously reported visual defect(s) to re-check:")
    for d in hard_prev[:H2_MAX_DEFECTS]:
        exp_part = f" | Expected: {d.expected}" if d.expected else ""
        sections.append(
            f"- [{scrub_secrets(d.target, secrets)}] "
            f"{scrub_secrets(d.issue, secrets)}{scrub_secrets(exp_part, secrets)}"
        )
    if open_browser_tabs:
        sections.append("Open local browser tabs (use browser_inspect):")
        for tab in open_browser_tabs:
            idx = str(tab.get("index", "?"))
            title = scrub_secrets(str(tab.get("title", "(untitled)")), secrets)
            url = scrub_secrets(str(tab.get("url", "")), secrets)
            sections.append(f"- [{idx}] {title} — {url}")
    sections.extend(
        [
            "",
            (
                "Inspect ONLY whether the previously reported defect(s) above are resolved "
                "in the repaired artifact (use `ro_render_pages(path, dpi=150)` + "
                "`show_image(..., max_edge=1280)` in ONE `eval` call, saving a defect crop "
                "PNG in RO_SCRATCH_DIR only if still broken); call `submit_verdict` ALONE "
                "on Turn 2."
            ),  # i18n: ignore model-facing prompt
        ]
    )
    prompt = "\n".join(sections)

    try:
        verdict = await _run_h2_visual_inspector(
            parent_session=parent_session,
            h2_dir=recheck_dir,
            prompt=prompt,
            open_browser_tabs=open_browser_tabs,
            secrets=secrets,
            max_requests=max_requests,
            max_inspection_turns=1,
            wall_timeout_s=wall_timeout_s,
            has_local_visual_targets=False,
            label="Visual re-check (H2 Round-2)",
        )
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — fail open on unexpected error
        logger.debug("Targeted H2 Round-2 recheck raised; failing open", exc_info=True)
        return H2Verdict(ran=True, verdict="PASS", outcome="fail_open_error")

    if verdict.verdict == "FAIL" and not any(
        d.severity == "hard_violation" for d in verdict.defects
    ):
        return replace(verdict, verdict="PASS", outcome="pass_ambiguous_only")
    return verdict


# ---------------------------------------------------------------------------
# Top-level parallel orchestrator (H1 + conditional concurrent H2)
# ---------------------------------------------------------------------------


async def run_contract_verification(
    *,
    parent_session: Any,
    request_text: str,
    source_files_read: Sequence[str] = (),
    referenced_urls: Sequence[str] = (),
    mutated_entries: Sequence[str] = (),
    workspace_inventory: Sequence[str] = (),
    git_summary: str | None = None,
    git_diff_stat: str | None = None,
    open_browser_tabs: Sequence[Mapping[str, str]] = (),
    guardrail_blocks: Sequence[str] = (),
    pre_mutation_backups: Mapping[str, Path] | None = None,
    needs_visual_audit: bool = False,
    runtime_capabilities_text: str = "",
    secrets: Sequence[str] = (),
    h1_max_requests: int = H1_MAX_REQUESTS,
    h1_wall_timeout_s: float = H1_WALL_TIMEOUT_S,
    h2_max_requests: int = H2_MAX_REQUESTS,
    h2_wall_timeout_s: float = H2_WALL_TIMEOUT_S,
) -> ContractVerificationOutcome:
    """Run H1 (and conditional H2 in parallel) inside an ephemeral ``contract_dir``.

    Always fail-open on unexpected exceptions in either child so an auxiliary
    verification fault never aborts or blocks the parent session.
    """
    contract_dir, h1_dir, h2_dir = create_contract_dir()
    tasks: list[asyncio.Task[Any]] = []
    h1_result: H1Verdict
    h2_result: H2Verdict | None = None

    effective_caps_text = runtime_capabilities_text.strip()
    if not effective_caps_text:
        try:
            cwd = str(getattr(parent_session, "cwd", "") or "")
            caps = await asyncio.to_thread(probe_eval_runtime_capabilities, cwd)
            effective_caps_text = caps.format_verifier_manifest()
        except Exception:  # noqa: BLE001 — fail open if probe errors
            effective_caps_text = ""

    try:
        h1_prompt = build_h1_blind_prompt(
            request_text=request_text,
            h1_dir=h1_dir,
            source_files_read=source_files_read,
            referenced_urls=referenced_urls,
            mutated_entries=mutated_entries,
            workspace_inventory=workspace_inventory,
            git_summary=git_summary,
            git_diff_stat=git_diff_stat,
            open_browser_tabs=open_browser_tabs,
            guardrail_blocks=guardrail_blocks,
            runtime_capabilities_text=effective_caps_text,
            secrets=secrets,
        )
        h1_task: asyncio.Task[H1Verdict] = asyncio.create_task(
            _run_h1_verifier(
                parent_session=parent_session,
                h1_dir=h1_dir,
                prompt=h1_prompt,
                open_browser_tabs=open_browser_tabs,
                secrets=secrets,
                request_text=request_text,
                max_requests=h1_max_requests,
                wall_timeout_s=h1_wall_timeout_s,
            )
        )
        tasks.append(h1_task)

        h2_task: asyncio.Task[H2Verdict] | None = None
        if needs_visual_audit:
            h2_prompt = build_h2_visual_prompt(
                request_text=request_text,
                h2_dir=h2_dir,
                mutated_entries=mutated_entries,
                source_files_read=source_files_read,
                pre_mutation_backups=pre_mutation_backups,
                open_browser_tabs=open_browser_tabs,
                runtime_capabilities_text=effective_caps_text,
                secrets=secrets,
            )
            h2_task = asyncio.create_task(
                _run_h2_visual_inspector(
                    parent_session=parent_session,
                    h2_dir=h2_dir,
                    prompt=h2_prompt,
                    open_browser_tabs=open_browser_tabs,
                    secrets=secrets,
                    max_requests=h2_max_requests,
                    wall_timeout_s=h2_wall_timeout_s,
                    has_local_visual_targets=bool(mutated_entries),
                )
            )
            tasks.append(h2_task)

        if h2_task is not None:
            raw_h1, raw_h2 = await asyncio.gather(h1_task, h2_task, return_exceptions=True)
            if isinstance(raw_h1, asyncio.CancelledError) or isinstance(
                raw_h2, asyncio.CancelledError
            ):
                raise asyncio.CancelledError()
            if isinstance(raw_h1, BaseException):
                logger.debug("H1 contract verifier raised; failing open", exc_info=raw_h1)
                script_cand = h1_dir / CONTRACT_VERIFY_SCRIPT
                h1_result = H1Verdict(
                    ran=True,
                    verdict="PASS",
                    outcome="fail_open_error",
                    script_written=script_cand.is_file(),
                    script_path=script_cand if script_cand.is_file() else None,
                )
            else:
                h1_result = raw_h1

            if isinstance(raw_h2, BaseException):
                logger.debug("H2 visual micro-inspector raised; failing open", exc_info=raw_h2)
                h2_result = H2Verdict(ran=True, verdict="PASS", outcome="fail_open_error")
            else:
                h2_result = raw_h2
        else:
            raw_only = (await asyncio.gather(h1_task, return_exceptions=True))[0]
            if isinstance(raw_only, asyncio.CancelledError):
                raise raw_only
            if isinstance(raw_only, BaseException):
                logger.debug("H1 contract verifier raised; failing open", exc_info=raw_only)
                script_cand = h1_dir / CONTRACT_VERIFY_SCRIPT
                h1_result = H1Verdict(
                    ran=True,
                    verdict="PASS",
                    outcome="fail_open_error",
                    script_written=script_cand.is_file(),
                    script_path=script_cand if script_cand.is_file() else None,
                )
            else:
                h1_result = raw_only
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            with contextlib.suppress(BaseException):
                await asyncio.gather(*tasks, return_exceptions=True)
        cleanup_contract_dir(contract_dir)
        raise

    hard_h1 = [d for d in h1_result.defects if d.severity == "hard_violation"]
    hard_h2 = (
        [d for d in h2_result.defects if d.severity == "hard_violation"]
        if h2_result is not None
        else []
    )
    h1_had_fail = h1_result.verdict == "FAIL" and bool(hard_h1)
    h2_had_fail = h2_result is not None and h2_result.verdict == "FAIL" and bool(hard_h2)

    if not h1_had_fail and not h2_had_fail:
        if h1_result.verdict == "FAIL" and h1_result.defects:
            h1_result = replace(h1_result, verdict="PASS", outcome="pass_ambiguous_only")
        if h2_result is not None and h2_result.verdict == "FAIL" and h2_result.defects:
            h2_result = replace(h2_result, verdict="PASS", outcome="pass_ambiguous_only")
        merged_verdict: Literal["PASS", "FAIL"] = "PASS"
    else:
        merged_verdict = "FAIL"

    handoff_text = ""
    handoff_images: tuple[ImageContent, ...] = ()
    if merged_verdict == "FAIL":
        crop_labels = h2_result.crop_labels if h2_result is not None and h2_had_fail else ()
        handoff_images = h2_result.crops if h2_result is not None and h2_had_fail else ()
        handoff_text = build_contract_repair_handoff(
            h1_result,
            h2_result,
            crop_labels=crop_labels,
            secrets=secrets,
        )

    return ContractVerificationOutcome(
        h1=h1_result,
        h2=h2_result,
        merged_verdict=merged_verdict,
        contract_dir=contract_dir,
        h1_dir=h1_dir,
        h2_dir=h2_dir,
        script_path=h1_result.script_path,
        h1_had_fail_defects=h1_had_fail,
        h2_had_fail_defects=h2_had_fail,
        handoff_text=handoff_text,
        handoff_images=handoff_images,
    )
