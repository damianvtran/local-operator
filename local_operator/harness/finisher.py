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
* **5 deterministic ``finish_qa`` gates:** standalone call (never batched with
  another tool), at least one inspection tool call, direct image inspection
  when visual deliverables require visual audit on a vision-capable model,
  a non-error read/inspect/render check AFTER the final deliverable mutation
  (or any mutation when claiming ``outcome="fixed"``), and an anti-rubber-stamp
  check rejecting ``outcome="verified_clean"`` when checkable skipped checks are
  listed in ``unfixed_risks`` with request headroom remaining (plus mode-locked
  tool schemas and runtime guards forbidding ``outcome="needs_fix"`` in
  ``verify_and_fix`` mode and ``outcome="fixed"`` in ``audit_only`` mode).
  Each validation gate rejects at most once so the Finisher can never loop.
* **Two-stage request gate + Irreversible-Action Lock:** refuses new mutating
  calls once ``requests_used >= max_requests - mutating_cutoff_reserve`` if no
  mutation has started yet (preventing late half-edits), refuses all non-
  ``finish_qa`` tools at ``requests_used >= max_requests``, and defensively
  refuses any mutating tool call in ``audit_only`` mode.
"""

from __future__ import annotations

import ast
import json
import math
import os
import posixpath
import re
import shlex
import tempfile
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
#: destructive admin deletes, cross-session fleet status, and user prompts.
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
        "overview",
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
        "computer",
        # Can park a live location-consent prompt and spend metered Maps credit.
        "places",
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

#: Extra conservative ``eval`` mutation patterns beyond
#: ``artifact_ledger._is_mutating_eval_code``: nested ``tool(...)`` dispatch
#: (which can invoke ``edit``/``write``/``bash``/MCP tools), single-arg
#: ``Path(...).open("w"|"a"|"x"|"+")``, dynamic ``__import__(...)``, and
#: dynamic ``exec(...)``/``eval(...)`` execution.
_FINISHER_EVAL_MUTATING_RE = re.compile(
    r"""(?:\btool\s*\("""
    r"""|\b__import__\s*\("""
    r"""|\b(?:exec|eval)\s*\("""
    r"""|\b(?:mkdtemp|TemporaryDirectory)\s*\("""
    r"""|\.open\s*\(\s*(?:mode\s*=\s*)?[rRuU]?['"][rbtuU]*[wax+])"""
)

#: Gate 5 exemption patterns: genuine impossibility, masked irreversible receipts,
#: unavailable external surfaces, or purely cosmetic caveats that cannot be
#: resolved by further Finisher verification.
_UNCHECKABLE_RISK_RE = re.compile(
    r"site does not show|does not display|receipt masks|masked|not available|"
    r"unavailable|cannot be independently|could not (?:read|access|connect|confirm|verify)|"
    r"no longer|already (?:paid|booked|submitted|sent|purchased)|"
    r"pdftotext returned nothing|cosmetic",
    re.IGNORECASE,
)

#: Gate 5 lazy-clean patterns: explicit admissions in ``unfixed_risks`` that the
#: Finisher skipped directly inspecting raw sources, saved deliverables, or
#: freshly rendered visuals (or trusted the worker's stale render/summary).
_CHECKABLE_SKIPPED_RISK_RE = re.compile(
    r"(?:did not|didn['\u2019]t|have not|haven['\u2019]t)\s+"
    r"(?:independently\s+|visually\s+)?(?:re-?)?"
    r"(?:check|verify|render|read|inspect|open|confirm|compare|recompute|test|run)\b"
    r"|\bnot\s+(?:independently\s+|visually\s+)?"
    r"(?:inspected|verified|checked|rendered|re-?verified|confirmed)\b"
    r"|\brelied\s+on\s+the\s+worker\b"
    r"|\bworker(?:'s|\u2019s)\s+(?:render|report|claim|summary|contact\s+sheet)\b",
    re.IGNORECASE,
)

#: Sentence boundary splitter for Gate 5 ``unfixed_risks`` entries (keeps ``;``
#: clauses together and avoids splitting common Latin abbreviations like
#: ``e.g.`` / ``i.e.`` / ``vs.``).
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)[.!?]+(?:\s+|$)",
    re.IGNORECASE,
)

#: Causal follow-up connectors that inherit a preceding sentence's
#: ``_UNCHECKABLE_RISK_RE`` exemption (e.g. ``"Receipt masks digits. Therefore,
#: I did not verify the card."``).
_CAUSAL_FOLLOWUP_RE = re.compile(
    r"^(?:therefore|as\s+a\s+result|consequently|accordingly|hence|thus|so)\b",
    re.IGNORECASE,
)

#: Standalone ``python3 <<'EOF'`` shell heredoc header pattern for Gate 4
#: deliverable-vs-scratch classification.
_BASH_PYTHON_HEREDOC_HEADER_RE = re.compile(
    r"^\s*(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*"
    r"(?:/\S*/)?python3?(?:\s+-[uBsE])*\s+(?:-\s+)?(<<-?)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2"
    r"(?:\s+2>&1|\s+2>/dev/null)?\s*$"
)

_PDF_RENDER_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-f",
        "-l",
        "-r",
        "-rx",
        "-ry",
        "-scale-to",
        "-scale-to-x",
        "-scale-to-y",
        "-x",
        "-y",
        "-W",
        "-H",
        "-sz",
        "-sep",
        "-opw",
        "-upw",
        "-jpegopt",
        "-tiffcompression",
        "-freetype",
        "-thinlinemode",
        "-aa",
        "-aaVector",
        "-paper",
        "-paperw",
        "-paperh",
        "-antialias",
    }
)

_EVAL_SAVE_METHODS: frozenset[str] = frozenset(
    {
        "save",
        "savefig",
        "imwrite",
        "imsave",
        "to_csv",
        "to_excel",
        "to_json",
        "to_html",
        "to_markdown",
        "to_parquet",
        "to_pickle",
        "savetxt",
        "savez",
        "savez_compressed",
    }
)

_EVAL_PATH_RECEIVER_MUTATORS: frozenset[str] = frozenset(
    {"open", "write_text", "write_bytes", "mkdir", "unlink", "rmdir", "touch"}
)

_EVAL_TEMP_FS_FUNCS: frozenset[str] = frozenset(
    {"os.makedirs", "os.mkdir", "os.remove", "os.unlink", "os.rmdir", "shutil.rmtree"}
)

_EVAL_SUBPROCESS_FUNCS: frozenset[str] = frozenset(
    {
        "subprocess.run",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.Popen",
    }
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
2. Audit fast via 1–2 batched `bash`/`eval` Python scripts: independently re-read
   raw primary sources and recompute totals, counts, constraints, and external
   references from scratch — NEVER trust the worker's cached numbers, pre-existing
   renders/contact sheets, or eyeballed guesses. Check 100% of rows, sheets,
   formulas (`data_only=False`) AND cached values (`data_only=True`; catch
   `#REF!`, `#DIV/0!`, `#VALUE!`, `#NAME?`, `#N/A`, or hardcoded numbers where
   formulas belong), and borderline items. Use GUI/browser actions only for live
   UI state that cannot be inspected directly.
3. For visual deliverables (PDFs, decks, documents, images, charts, HTML, video),
   freshly render ALL pages/slides into a labeled contact-sheet grid and inspect
   it directly with `read`, zooming any suspicious seams, clipping, overlap, or
   misaligned charts. For live GUI/browser/service deliverables, inspect the live
   window, tabs, or records directly.
4. When external facts, citations, or URLs look questionable and web/search tools
   are available, verify them live.

Phase 2 — Bug-Only Surgical Fix + Direct Re-Verify:
1. Once all explicit requirements genuinely pass, touch NOTHING and exit
   immediately (3–5 turns) with `finish_qa(outcome="verified_clean")` without
   wasting turns re-clicking verified pages.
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

_VERIFY_AND_FIX_OUTCOMES: tuple[str, ...] = (
    "verified_clean",
    "fixed",
    "blocked_irreversible",
    "inconclusive",
)
_AUDIT_ONLY_OUTCOMES: tuple[str, ...] = (
    "verified_clean",
    "needs_fix",
    "blocked_irreversible",
    "inconclusive",
)


def _build_finish_qa_parameters(*, audit_only: bool) -> dict[str, Any]:
    """Build mode-specific JSON schema parameters for ``finish_qa``.

    Removes ``"needs_fix"`` in ``verify_and_fix`` mode (preventing full-capability
    Finishers from punting defects back to a warm parent turn) and removes
    ``"fixed"`` in read-only ``audit_only`` mode.
    """
    outcomes = list(_AUDIT_ONLY_OUTCOMES if audit_only else _VERIFY_AND_FIX_OUTCOMES)
    return {
        "type": "object",
        "properties": {
            "outcome": {
                "type": "string",
                "enum": outcomes,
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

    max_requests: int = 12
    mutating_cutoff_reserve: int = 2
    wall_s: float = 180.0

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
    deliverable_mutating_tool_calls: int = 0
    deliverable_mutated_since_last_read: bool = False
    saw_image: bool = False
    accepted_params: FinishQaParams | None = None
    validation_retries: dict[str, int] = field(default_factory=dict)
    requests_used: int = 0
    batch_has_other_tools: bool = False
    #: Snapshots captured at the start of each assistant turn so an outer
    #: ``eval`` completion can never clear ``mutated_since_last_read`` or
    #: ``deliverable_mutated_since_last_read`` if a nested mutation ran inside
    #: that turn.
    turn_start_mutating_calls: int | None = None
    turn_start_deliverable_mutations: int | None = None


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
        if not command.strip():
            return False
        chunks = _split_shell_command_chunks(command)
        if chunks is None:
            return True
        for chunk in chunks:
            if chunk.kind == "python_heredoc":
                return True
            if _is_mutating_shell_command(chunk.text):
                return True
        return False
    if name == "eval":
        if arguments is not None and not isinstance(arguments, dict):
            return True
        code = str((arguments or {}).get("code") or "")
        return _is_mutating_eval_code(code) or bool(_FINISHER_EVAL_MUTATING_RE.search(code))
    # Conservative do-no-harm default for any other/unknown tool.
    return True


def _temp_root_prefixes() -> tuple[str, ...]:
    """Return normalized POSIX prefixes considered scratch/temp render targets."""
    roots: set[str] = {"/tmp", "/private/tmp"}
    sys_tmp = tempfile.gettempdir()
    if sys_tmp:
        norm = posixpath.normpath(sys_tmp.replace("\\", "/")).rstrip("/")
        if norm:
            roots.add(norm)
        try:
            real = posixpath.normpath(os.path.realpath(sys_tmp).replace("\\", "/")).rstrip("/")
            if real:
                roots.add(real)
        except OSError:
            pass
    return tuple(sorted(roots))


def _is_scratch_temp_path(raw_path: str) -> bool:
    """Return True when ``raw_path`` targets ``/tmp``, system tempdir, or ``scratchpad://``."""
    cleaned = (raw_path or "").strip().strip("\"'")
    if not cleaned:
        return False
    posix = cleaned.replace("\\", "/")
    if posix.lower().startswith("scratchpad://"):
        parts = [p for p in posix[len("scratchpad://") :].split("/") if p]
        return ".." not in parts
    if not posix.startswith("/"):
        return False
    norm = posixpath.normpath(posix)
    roots = _temp_root_prefixes()
    if not any(norm == root or norm.startswith(root + "/") for root in roots):
        return False
    # Resolve symlinks (including existing parent dir symlinks) so a symlink inside
    # /tmp pointing into the workspace is still treated as a deliverable mutation.
    try:
        real = posixpath.normpath(os.path.realpath(cleaned).replace("\\", "/"))
        if not any(real == root or real.startswith(root + "/") for root in roots):
            return False
    except OSError:
        return False
    return True


def _extract_segment_words_and_redirect_targets(
    segment: Sequence[Any],
) -> tuple[list[str], list[str] | None]:
    """Return ``(words, output_redirect_targets)`` for one shell segment.

    Returns ``None`` for ``output_redirect_targets`` on malformed redirects so
    callers fail closed.
    """
    from local_operator.harness.artifact_ledger import (
        _BENIGN_REDIRECT_TARGETS,
        _SHELL_REDIRECT_OPS,
    )

    words: list[str] = []
    redirect_targets: list[str] = []
    idx = 0
    length = len(segment)
    while idx < length:
        tok = segment[idx]
        if tok.is_op and tok.value in _SHELL_REDIRECT_OPS:
            if tok.adjacent_prev and words and words[-1].isdigit():
                words.pop()
            if idx + 1 >= length or segment[idx + 1].is_op:
                return words, None
            target = segment[idx + 1].value
            if tok.value == ">&":
                if target not in {"0", "1", "2", "-"} and target not in _BENIGN_REDIRECT_TARGETS:
                    redirect_targets.append(target)
            elif target not in _BENIGN_REDIRECT_TARGETS:
                redirect_targets.append(target)
            idx += 2
            continue
        if tok.is_op and tok.value in {"<", "<<"}:
            if tok.adjacent_prev and words and words[-1].isdigit():
                words.pop()
            idx += 2 if idx + 1 < length else 1
            continue
        words.append(tok.value)
        idx += 1
    return words, redirect_targets


def _is_deliverable_shell_words(cmd: str, rest: Sequence[str]) -> bool:
    """Return False when a single shell command (ignoring redirects) is read-only
    or provably writes only under scratch/temp directories."""
    from local_operator.harness.artifact_ledger import _is_mutating_shell_command

    rebuilt = " ".join(shlex.quote(w) for w in (cmd, *rest))
    if not _is_mutating_shell_command(rebuilt):
        return False

    if cmd in {"mkdir", "rm", "rmdir", "touch", "tee"}:
        positionals: list[str] = []
        after_dd = False
        for tok in rest:
            if not after_dd and tok == "--":
                after_dd = True
                continue
            if not after_dd and tok.startswith("-"):
                continue
            positionals.append(tok)
        return not (bool(positionals) and all(_is_scratch_temp_path(p) for p in positionals))

    if cmd in {"cp", "install", "mv"}:
        target_dirs: list[str] = []
        positionals = []
        install_dir_mode = False
        idx = 0
        after_dd = False
        while idx < len(rest):
            tok = rest[idx]
            if not after_dd and tok == "--":
                after_dd = True
                idx += 1
                continue
            if not after_dd and tok in {"-t", "--target-directory"}:
                if idx + 1 >= len(rest):
                    return True
                target_dirs.append(rest[idx + 1])
                idx += 2
                continue
            if not after_dd and tok.startswith("--target-directory="):
                target_dirs.append(tok.split("=", 1)[1])
                idx += 1
                continue
            if not after_dd and tok == "--directory":
                install_dir_mode = True
                idx += 1
                continue
            if not after_dd and tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
                short_flags = tok[1:]
                s_idx = 0
                consumed = False
                while s_idx < len(short_flags):
                    ch = short_flags[s_idx]
                    if ch == "d":
                        install_dir_mode = True
                    elif ch == "t":
                        if s_idx + 1 < len(short_flags):
                            target_dirs.append(short_flags[s_idx + 1 :])
                            idx += 1
                        else:
                            if idx + 1 >= len(rest):
                                return True
                            target_dirs.append(rest[idx + 1])
                            idx += 2
                        consumed = True
                        break
                    elif ch in {"S", "g", "m", "o"}:
                        if s_idx + 1 >= len(short_flags) and idx + 1 < len(rest):
                            idx += 2
                        else:
                            idx += 1
                        consumed = True
                        break
                    s_idx += 1
                if consumed:
                    continue
                idx += 1
                continue
            if not after_dd and tok.startswith("-"):
                idx += 1
                continue
            positionals.append(tok)
            idx += 1
        if target_dirs:
            if not all(_is_scratch_temp_path(d) for d in target_dirs):
                return True
            if cmd == "mv":
                return not (
                    bool(positionals) and all(_is_scratch_temp_path(p) for p in positionals)
                )
            return False
        if cmd == "install" and install_dir_mode:
            return not (bool(positionals) and all(_is_scratch_temp_path(p) for p in positionals))
        if len(positionals) < 2:
            return True
        if cmd == "mv":
            return not all(_is_scratch_temp_path(p) for p in positionals)
        return not _is_scratch_temp_path(positionals[-1])

    if cmd in {"soffice", "libreoffice"}:
        has_convert = False
        outdirs: list[str] = []
        idx = 0
        while idx < len(rest):
            tok = rest[idx]
            lower = tok.lower()
            if lower in {"--convert-to", "-convert-to"} or lower.startswith("--convert-to="):
                has_convert = True
            if lower in {"--outdir", "-outdir"}:
                if idx + 1 >= len(rest):
                    return True
                outdirs.append(rest[idx + 1])
                idx += 2
                continue
            if lower.startswith("--outdir="):
                outdirs.append(tok.split("=", 1)[1])
            idx += 1
        return not (
            has_convert and bool(outdirs) and all(_is_scratch_temp_path(d) for d in outdirs)
        )

    if cmd in {"pdftoppm", "pdftocairo"}:
        positionals = []
        idx = 0
        while idx < len(rest):
            tok = rest[idx]
            if tok == "--":
                positionals.extend(rest[idx + 1 :])
                break
            if tok in _PDF_RENDER_VALUE_FLAGS:
                idx += 2
                continue
            if tok.startswith("-") and tok != "-":
                idx += 1
                continue
            positionals.append(tok)
            idx += 1
        if len(positionals) == 1:
            # Only ``pdftoppm`` writes to stdout with 1 positional; ``pdftocairo``
            # derives an output filename in CWD unless a 2nd positional (``-`` or
            # a scratch path) is explicitly given.
            return cmd != "pdftoppm"
        if len(positionals) == 2:
            out_prefix = positionals[1]
            if out_prefix == "-":
                # Explicit stdout output; shell redirects were already checked.
                return False
            return not _is_scratch_temp_path(out_prefix)
        return True

    if cmd in {"montage", "convert", "magick"}:
        if len(rest) < 2 or rest[0].lower() == "mogrify":
            return True
        if any(tok.lower() in {"-write", "+write"} for tok in rest):
            return True
        return rest[-1].startswith("-") or not _is_scratch_temp_path(rest[-1])

    if cmd == "mutool":
        if not rest or rest[0].lower() != "draw":
            return True
        outputs: list[str] = []
        idx = 1
        while idx < len(rest):
            tok = rest[idx]
            if tok == "-o":
                if idx + 1 >= len(rest):
                    return True
                outputs.append(rest[idx + 1])
                idx += 2
                continue
            if tok.startswith("-o") and len(tok) > 2:
                outputs.append(tok[2:])
            idx += 1
        return not (bool(outputs) and all(_is_scratch_temp_path(out) for out in outputs))

    if cmd == "gs":
        outputs = []
        idx = 0
        while idx < len(rest):
            tok = rest[idx]
            if tok == "-c":
                # Arbitrary PostScript code may write files directly.
                return True
            if tok.startswith("-sOutputFile="):
                outputs.append(tok.split("=", 1)[1])
                idx += 1
                continue
            if tok == "-o":
                if idx + 1 >= len(rest):
                    return True
                outputs.append(rest[idx + 1])
                idx += 2
                continue
            if tok.startswith("-o") and len(tok) > 2:
                outputs.append(tok[2:])
            idx += 1
        return not (bool(outputs) and all(_is_scratch_temp_path(out) for out in outputs))

    if cmd in {"python", "python3"}:
        idx = 0
        while idx < len(rest):
            tok = rest[idx]
            if tok == "-c":
                if idx + 1 >= len(rest):
                    return True
                return _is_deliverable_eval_code(rest[idx + 1])
            if tok in {"-W", "-X"}:
                idx += 2
                continue
            if tok.startswith("-") and tok != "-":
                idx += 1
                continue
            return True
        return True

    return True


@dataclass(frozen=True)
class _ShellChunk:
    """One logical shell line or standalone Python heredoc block."""

    kind: Literal["shell_line", "python_heredoc"]
    text: str
    quoted_heredoc: bool = False


def _split_shell_command_chunks(command: str) -> list[_ShellChunk] | None:
    """Split a shell command on unquoted newlines and parse Python heredocs.

    Respects single/double quotes, ``\\`` + ``\\n`` line continuations, and
    unquoted ``#`` comments. Returns ``None`` (fail closed) on unterminated
    quotes, trailing escapes, unterminated heredocs, non-Python ``<<``
    heredocs, or heredoc headers containing command substitution.
    """
    from local_operator.harness.artifact_ledger import _has_command_substitution

    chunks: list[_ShellChunk] = []
    idx = 0
    length = len(command)
    buf: list[str] = []
    in_single = False
    in_double = False
    at_word_start = True
    line_has_heredoc = False

    while idx < length:
        ch = command[idx]
        if in_single:
            if ch == "'":
                in_single = False
            buf.append(ch)
            idx += 1
            continue
        if in_double:
            if ch == "\\":
                if idx + 1 >= length:
                    return None
                nxt = command[idx + 1]
                if nxt == "\n":
                    idx += 2
                    continue
                if nxt == "\r" and idx + 2 < length and command[idx + 2] == "\n":
                    idx += 3
                    continue
                buf.append(command[idx : idx + 2])
                idx += 2
                continue
            if ch == '"':
                in_double = False
            buf.append(ch)
            idx += 1
            continue

        # Unquoted context.
        if ch == "#" and at_word_start:
            while idx < length and command[idx] != "\n":
                idx += 1
            continue
        if ch == "\\":
            if idx + 1 >= length:
                return None
            nxt = command[idx + 1]
            if nxt == "\n":
                idx += 2
                continue
            if nxt == "\r" and idx + 2 < length and command[idx + 2] == "\n":
                idx += 3
                continue
            buf.append(command[idx : idx + 2])
            idx += 2
            at_word_start = False
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            idx += 1
            at_word_start = False
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
            idx += 1
            at_word_start = False
            continue
        if ch == "\r" and idx + 1 < length and command[idx + 1] == "\n":
            idx += 1
            continue
        if ch == "<" and idx + 1 < length and command[idx + 1] == "<":
            if idx + 2 < length and command[idx + 2] == "<":
                # Here-string ``<<<`` does not consume subsequent lines.
                buf.append("<<<")
                idx += 3
            else:
                line_has_heredoc = True
                buf.append("<<")
                idx += 2
            at_word_start = True
            continue
        if ch == "\n":
            idx += 1
            line = "".join(buf)
            buf = []
            at_word_start = True
            has_heredoc = line_has_heredoc
            line_has_heredoc = False
            if has_heredoc:
                if _has_command_substitution(line):
                    return None
                hd_match = _BASH_PYTHON_HEREDOC_HEADER_RE.match(line)
                if hd_match is None:
                    return None
                strip_tabs = hd_match.group(1) == "<<-"
                is_quoted = bool(hd_match.group(2))
                delimiter = hd_match.group(3)
                body_lines: list[str] = []
                closed = False
                while idx < length:
                    nl = command.find("\n", idx)
                    if nl == -1:
                        raw_line = command[idx:]
                        idx = length
                    else:
                        raw_line = command[idx:nl]
                        idx = nl + 1
                    candidate = raw_line.rstrip("\r")
                    if strip_tabs:
                        candidate = candidate.lstrip("\t")
                    if candidate == delimiter:
                        closed = True
                        break
                    body_lines.append(raw_line.lstrip("\t") if strip_tabs else raw_line)
                if not closed:
                    return None
                chunks.append(
                    _ShellChunk(
                        kind="python_heredoc",
                        text="\n".join(body_lines),
                        quoted_heredoc=is_quoted,
                    )
                )
            elif line.strip():
                chunks.append(_ShellChunk(kind="shell_line", text=line))
            continue

        buf.append(ch)
        at_word_start = ch in " \t;|&<>()"
        idx += 1

    if in_single or in_double or line_has_heredoc:
        return None
    tail = "".join(buf)
    if tail.strip():
        chunks.append(_ShellChunk(kind="shell_line", text=tail))
    return chunks


def _is_deliverable_shell_command(command: str) -> bool:
    """Return True when a shell command may mutate non-temp deliverables."""
    from local_operator.harness.artifact_ledger import (
        _SHELL_ENV_ASSIGN_RE,
        _has_command_substitution,
        _split_shell_segments,
        _tokenize_shell,
    )

    raw_command = command or ""
    if not raw_command.strip():
        return False
    chunks = _split_shell_command_chunks(raw_command)
    if chunks is None:
        return True
    for chunk in chunks:
        if chunk.kind == "python_heredoc":
            # In bash, unquoted heredocs (``<<EOF``) expand ``$(...)`` and
            # backticks even inside Python single quotes.
            if not chunk.quoted_heredoc and ("$(" in chunk.text or "`" in chunk.text):
                return True
            if _is_deliverable_eval_code(chunk.text):
                return True
            continue
        if _has_command_substitution(chunk.text):
            return True
        try:
            tokens = _tokenize_shell(chunk.text)
        except ValueError:
            return True
        segments = _split_shell_segments(tokens)
        for segment in segments:
            words, redirect_targets = _extract_segment_words_and_redirect_targets(segment)
            if redirect_targets is None:
                return True
            if any(not _is_scratch_temp_path(target) for target in redirect_targets):
                return True
            idx = 0
            while idx < len(words) and _SHELL_ENV_ASSIGN_RE.match(words[idx]):
                idx += 1
            if idx >= len(words):
                continue
            cmd = os.path.basename(words[idx]).lower()
            rest = words[idx + 1 :]
            if _is_deliverable_shell_words(cmd, rest):
                return True
    return False


def _is_deliverable_eval_code(code: str) -> bool:
    """Return True when Python ``eval`` code may mutate non-temp deliverables.

    Used strictly for Gate 4 (``deliverable_mutated_since_last_read``) so
    contact-sheet/preview renders into ``/tmp`` or ``scratchpad://`` never cause
    false Gate 4 rejections on ``verified_clean``, while any real deliverable
    write, nested ``tool(...)`` call, or unresolvable target fails closed to
    ``True``.
    """
    from local_operator.harness.artifact_ledger import (
        _collect_eval_http_clients,
        _collect_eval_imports,
        _extract_constant_str,
        _get_call_keyword,
        _is_mutating_eval_call,
        _is_mutating_eval_code,
        _resolve_ast_dotted_name,
    )

    stripped = (code or "").strip()
    if not stripped:
        return False
    if not (_is_mutating_eval_code(stripped) or bool(_FINISHER_EVAL_MUTATING_RE.search(stripped))):
        return False
    try:
        tree = ast.parse(stripped)
    except (SyntaxError, ValueError):
        return True

    module_aliases, symbol_aliases = _collect_eval_imports(tree)
    http_clients = _collect_eval_http_clients(tree, module_aliases, symbol_aliases)

    # Count assignments and local bindings per variable name so rebound or
    # shadowed names (function/lambda params, comprehensions, walrus targets,
    # exception handlers, pattern captures) are never trusted as constant /tmp.
    assign_counts: dict[str, int] = {}

    def _count_name(name: str | None) -> None:
        if name:
            assign_counts[name] = assign_counts.get(name, 0) + 1

    def _count_target(target: ast.AST | None) -> None:
        if target is None:
            return
        if isinstance(target, ast.Name):
            _count_name(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _count_target(elt)
        elif isinstance(target, ast.Starred):
            _count_target(target.value)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _count_target(tgt)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            _count_target(node.target)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _count_target(node.target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                _count_target(item.optional_vars)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                _count_name(arg.arg)
            if node.args.vararg is not None:
                _count_name(node.args.vararg.arg)
            if node.args.kwarg is not None:
                _count_name(node.args.kwarg.arg)
        elif isinstance(node, ast.comprehension):
            _count_target(node.target)
        elif isinstance(node, ast.NamedExpr):
            _count_target(node.target)
        elif isinstance(node, ast.ExceptHandler):
            _count_name(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            _count_name(node.name)
        elif isinstance(node, ast.MatchMapping):
            _count_name(node.rest)

    path_bindings: dict[str, str] = {}
    temp_handles: set[str] = set()

    def _resolve_tempdir_call(call: ast.Call) -> str | None:
        """Resolve ``tempfile.mkdtemp`` / ``TemporaryDirectory`` only when ``dir``
        is omitted, ``None``, or provably a scratch/temp path."""
        if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
            kw.arg is None for kw in call.keywords
        ):
            return None
        dir_node = _get_call_keyword(call, "dir")
        if dir_node is None and len(call.args) >= 3:
            dir_node = call.args[2]
        if dir_node is None or (isinstance(dir_node, ast.Constant) and dir_node.value is None):
            return "/tmp/__finisher_tempdir__"
        resolved_dir = _resolve_path_expr(dir_node)
        if resolved_dir is not None and _is_scratch_temp_path(resolved_dir):
            return resolved_dir
        return None

    def _resolve_path_expr(node: ast.AST | None) -> str | None:
        if node is None:
            return None
        const = _extract_constant_str(node)
        if const is not None:
            return const
        if isinstance(node, ast.Name):
            return path_bindings.get(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            left = _resolve_path_expr(node.left)
            right = _resolve_path_expr(node.right)
            if left is not None and right is not None and ".." not in right.split("/"):
                return posixpath.join(left, right)
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = _resolve_path_expr(node.left)
            right = _resolve_path_expr(node.right)
            if left is not None and right is not None:
                return left + right
            return None
        if isinstance(node, ast.JoinedStr) and node.values:
            parts: list[str] = []
            for idx_part, part in enumerate(node.values):
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    if ".." in part.value:
                        return None
                    parts.append(part.value)
                elif isinstance(part, ast.FormattedValue):
                    resolved_val = _resolve_path_expr(part.value)
                    if resolved_val is not None:
                        if ".." in resolved_val:
                            return None
                        parts.append(resolved_val)
                    elif idx_part == 0:
                        return None
                    else:
                        parts.append("__dyn__")
                else:
                    return None
            return "".join(parts)
        if isinstance(node, ast.Call):
            dotted = _resolve_ast_dotted_name(node.func, module_aliases, symbol_aliases) or ""
            if dotted in {"pathlib.Path", "Path", "str"} and node.args:
                resolved_parts = [_resolve_path_expr(arg) for arg in node.args]
                if all(p is not None for p in resolved_parts):
                    return posixpath.join(*[p for p in resolved_parts if p is not None])
            if dotted in {"os.path.join", "posixpath.join"} and node.args:
                resolved_parts = [_resolve_path_expr(arg) for arg in node.args]
                if all(p is not None for p in resolved_parts):
                    return posixpath.join(*[p for p in resolved_parts if p is not None])
            if dotted == "tempfile.gettempdir":
                return "/tmp/__finisher_tempdir__"
            if dotted in {"tempfile.mkdtemp", "tempfile.TemporaryDirectory"}:
                return _resolve_tempdir_call(node)
        return None

    def _is_temp_open_call(call: ast.Call) -> bool:
        dotted = _resolve_ast_dotted_name(call.func, module_aliases, symbol_aliases) or ""
        attr = call.func.attr if isinstance(call.func, ast.Attribute) else ""
        if dotted in {"open", "builtins.open", "io.open", "codecs.open"}:
            target = call.args[0] if call.args else _get_call_keyword(call, "file")
            resolved = _resolve_path_expr(target)
            return resolved is not None and _is_scratch_temp_path(resolved)
        if attr == "open" and isinstance(call.func, ast.Attribute):
            resolved = _resolve_path_expr(call.func.value)
            return resolved is not None and _is_scratch_temp_path(resolved)
        return False

    # Two passes resolve chained bindings like ``d = Path('/tmp/qa'); p = d / 'grid.png'``.
    for _ in range(2):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt = node.targets[0]
                if isinstance(tgt, ast.Name) and assign_counts.get(tgt.id, 0) == 1:
                    resolved = _resolve_path_expr(node.value)
                    if resolved is not None:
                        path_bindings[tgt.id] = resolved
                    elif isinstance(node.value, ast.Call) and _is_temp_open_call(node.value):
                        temp_handles.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if isinstance(node.target, ast.Name) and assign_counts.get(node.target.id, 0) == 1:
                    resolved = _resolve_path_expr(node.value)
                    if resolved is not None:
                        path_bindings[node.target.id] = resolved
                    elif isinstance(node.value, ast.Call) and _is_temp_open_call(node.value):
                        temp_handles.add(node.target.id)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    var = item.optional_vars
                    if not (isinstance(var, ast.Name) and assign_counts.get(var.id, 0) == 1):
                        continue
                    if isinstance(item.context_expr, ast.Call):
                        ctx_dotted = (
                            _resolve_ast_dotted_name(
                                item.context_expr.func, module_aliases, symbol_aliases
                            )
                            or ""
                        )
                        if ctx_dotted == "tempfile.TemporaryDirectory":
                            resolved_tmp = _resolve_tempdir_call(item.context_expr)
                            if resolved_tmp is not None:
                                path_bindings[var.id] = resolved_tmp
                        elif _is_temp_open_call(item.context_expr):
                            temp_handles.add(var.id)

    def _is_temp_only_call(call: ast.Call) -> bool:
        dotted = _resolve_ast_dotted_name(call.func, module_aliases, symbol_aliases) or ""
        attr = call.func.attr if isinstance(call.func, ast.Attribute) else ""
        if dotted in {"tool", "__import__", "builtins.__import__", "exec", "builtins.exec"}:
            return False
        if dotted in {"eval", "builtins.eval"}:
            return False
        if _is_temp_open_call(call):
            return True
        if attr in _EVAL_PATH_RECEIVER_MUTATORS and isinstance(call.func, ast.Attribute):
            resolved = _resolve_path_expr(call.func.value)
            return resolved is not None and _is_scratch_temp_path(resolved)
        if attr in _EVAL_SAVE_METHODS:
            target_node = (
                call.args[0]
                if call.args
                else (
                    _get_call_keyword(call, "fp")
                    or _get_call_keyword(call, "fname")
                    or _get_call_keyword(call, "filename")
                    or _get_call_keyword(call, "path_or_buf")
                )
            )
            if isinstance(target_node, ast.Name) and target_node.id in temp_handles:
                return True
            resolved = _resolve_path_expr(target_node)
            return resolved is not None and _is_scratch_temp_path(resolved)
        if attr in {"write", "writelines"} and isinstance(call.func, ast.Attribute):
            recv = call.func.value
            if isinstance(recv, ast.Name) and recv.id in temp_handles:
                return True
            if isinstance(recv, ast.Call) and _is_temp_open_call(recv):
                return True
            return False
        if attr in {"dump", "safe_dump", "dump_all", "safe_dump_all"}:
            fp_node = (
                call.args[1]
                if len(call.args) >= 2
                else (_get_call_keyword(call, "fp") or _get_call_keyword(call, "stream"))
            )
            return isinstance(fp_node, ast.Name) and fp_node.id in temp_handles
        if dotted in _EVAL_TEMP_FS_FUNCS:
            target_node = call.args[0] if call.args else _get_call_keyword(call, "path")
            resolved = _resolve_path_expr(target_node)
            return resolved is not None and _is_scratch_temp_path(resolved)
        if dotted.startswith("shutil.copy") and len(call.args) >= 2:
            resolved_dst = _resolve_path_expr(call.args[1])
            return resolved_dst is not None and _is_scratch_temp_path(resolved_dst)
        if dotted == "shutil.move" and len(call.args) >= 2:
            resolved_src = _resolve_path_expr(call.args[0])
            resolved_dst = _resolve_path_expr(call.args[1])
            return (
                resolved_src is not None
                and resolved_dst is not None
                and _is_scratch_temp_path(resolved_src)
                and _is_scratch_temp_path(resolved_dst)
            )
        if dotted in _EVAL_SUBPROCESS_FUNCS:
            for stream_kw in ("stdout", "stderr"):
                stream_node = _get_call_keyword(call, stream_kw)
                if stream_node is None:
                    continue
                if isinstance(stream_node, ast.Constant) and stream_node.value is None:
                    continue
                if isinstance(stream_node, ast.Name) and stream_node.id in temp_handles:
                    continue
                stream_dotted = (
                    _resolve_ast_dotted_name(stream_node, module_aliases, symbol_aliases) or ""
                )
                if stream_dotted not in {
                    "subprocess.PIPE",
                    "subprocess.DEVNULL",
                    "subprocess.STDOUT",
                    "PIPE",
                    "DEVNULL",
                    "STDOUT",
                }:
                    return False
            cmd_node = call.args[0] if call.args else _get_call_keyword(call, "args")
            if cmd_node is None:
                return False
            cmd_str = _resolve_path_expr(cmd_node)
            if cmd_str is not None:
                if "__dyn__" in cmd_str:
                    return False
                return not _is_deliverable_shell_command(cmd_str)
            if isinstance(cmd_node, (ast.List, ast.Tuple)) and cmd_node.elts:
                parts = [_resolve_path_expr(elt) for elt in cmd_node.elts]
                if not all(p is not None and "__dyn__" not in p for p in parts):
                    return False
                resolved_list = [p for p in parts if p is not None]
                return not _is_deliverable_shell_words(
                    os.path.basename(resolved_list[0]).lower(), resolved_list[1:]
                )
            return False
        return False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        dotted = _resolve_ast_dotted_name(node.func, module_aliases, symbol_aliases) or ""
        if dotted in {
            "tool",
            "__import__",
            "builtins.__import__",
            "exec",
            "builtins.exec",
            "eval",
            "builtins.eval",
        }:
            return True
        if dotted in {"tempfile.mkdtemp", "tempfile.TemporaryDirectory"}:
            if _resolve_tempdir_call(node) is None:
                return True
            continue
        if _is_mutating_eval_call(node, module_aliases, symbol_aliases, http_clients):
            if not _is_temp_only_call(node):
                return True
    return False


def _is_deliverable_mutation(tool_name: str, arguments: dict[str, Any] | None) -> bool:
    """Classify whether a tool call may mutate a real deliverable (for Gate 4).

    Unlike :func:`is_finisher_mutating_tool_call` (which stays conservative for
    ``audit_only`` and the late-mutation cutoff), this excludes inspection-only
    UI clicks (``mcp__desktop_actions``) and scratch/temp preview renders into
    ``/tmp`` or ``scratchpad://`` so ``verified_clean`` runs are never falsely
    Gate-4 rejected.
    """
    if not is_finisher_mutating_tool_call(tool_name, arguments):
        return False
    name = (tool_name or "").strip()
    if name in ("edit", "write"):
        if not isinstance(arguments, dict):
            return True
        raw_target = arguments.get("path") or arguments.get("file_path")
        if isinstance(raw_target, str) and raw_target.strip():
            return not _is_scratch_temp_path(raw_target)
        return True
    if name in ("mcp__desktop_actions", "desktop_actions"):
        # Browser tab / UI inspection clicks are not deliverable file edits;
        # Gate 4 still enforces post-mutation re-verify when outcome == "fixed".
        return False
    if name == "bash":
        if arguments is not None and not isinstance(arguments, dict):
            return True
        command = str((arguments or {}).get("command") or "")
        return _is_deliverable_shell_command(command)
    if name == "eval":
        if arguments is not None and not isinstance(arguments, dict):
            return True
        code = str((arguments or {}).get("code") or "")
        return _is_deliverable_eval_code(code)
    return True


def _has_checkable_skipped_risk(risks: Sequence[str]) -> bool:
    """Return True when ``unfixed_risks`` admits skipping a checkable audit step.

    Genuine impossibilities, masked irreversible receipts, and unavailable
    external surfaces are exempted per sentence (keeping semicolon-joined
    clauses and immediate causal follow-ups intact) so Gate 5 never rejects
    legitimate caveats while catching unrelated skipped checks appended to a
    cosmetic note in the same entry.
    """
    for raw in risks:
        text = (raw or "").strip()
        if not text:
            continue
        prev_uncheckable = False
        for sentence in _SENTENCE_SPLIT_RE.split(text):
            clause = sentence.strip()
            if not clause:
                continue
            if _UNCHECKABLE_RISK_RE.search(clause):
                prev_uncheckable = True
                continue
            if prev_uncheckable and _CAUSAL_FOLLOWUP_RE.match(clause):
                prev_uncheckable = False
                continue
            prev_uncheckable = False
            if _CHECKABLE_SKIPPED_RISK_RE.search(clause):
                return True
    return False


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
            if _is_deliverable_mutation(tool_name, arguments):
                state.deliverable_mutating_tool_calls += 1
                state.deliverable_mutated_since_last_read = True
        else:
            nested_mutation_this_turn = (
                tool_name == "eval"
                and state.turn_start_mutating_calls is not None
                and state.mutating_tool_calls > state.turn_start_mutating_calls
            )
            nested_deliverable_mutation_this_turn = (
                tool_name == "eval"
                and state.turn_start_deliverable_mutations is not None
                and state.deliverable_mutating_tool_calls > state.turn_start_deliverable_mutations
            )
            if not nested_mutation_this_turn:
                state.mutated_since_last_read = False
            if not nested_deliverable_mutation_this_turn:
                state.deliverable_mutated_since_last_read = False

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
        state.turn_start_deliverable_mutations = state.deliverable_mutating_tool_calls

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
    limits: FinisherLimits | None = None,
    irreversible_signals_detected: bool = False,
    on_accepted: Callable[[], None] | None = None,
    is_parallel_with_other_tools: Callable[[], bool] | None = None,
    can_retry_validation: Callable[[], bool] | None = None,
) -> AgentTool:
    """Build the Finisher's terminal ``finish_qa`` host tool with 5 deterministic gates.

    Tool schema dynamically removes ``"needs_fix"`` in ``verify_and_fix`` mode
    and ``"fixed"`` in ``audit_only`` mode, backed by runtime guards.

    Gates enforced before accepting ``state.accepted_params``:
    1. **Standalone check:** rejects whenever ``finish_qa`` is batched with
       another tool call in the same assistant turn.
    2. **Non-zero inspection:** rejects once if ``state.tool_calls == 0``.
    3. **Visual inspection:** rejects once if visual audit is required on a
       vision-capable model and no non-error tool result returned an image block.
    4. **Post-mutation re-verify:** rejects once if
       ``(params.outcome == "fixed" and state.mutated_since_last_read)`` OR
       ``state.deliverable_mutated_since_last_read`` is True (so UI inspection
       clicks and ``/tmp`` preview renders never falsely reject
       ``verified_clean`` while real deliverable edits and ``outcome="fixed"``
       always require a post-mutation verification read).
    5. **Anti-rubber-stamp ("No-Lazy-Clean"):** rejects once when
       ``params.outcome == "verified_clean"``, ``params.unfixed_risks`` lists
       checkable skipped verifications, ``not irreversible_signals_detected``,
       and at least 4 requests remain in ``limits.max_requests``.
    """
    requires_visual_image = bool(needs_visual_audit or has_local_visual_deliverables)
    effective_limits = limits or FinisherLimits()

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

        # Verify-and-fix mode guard: Finisher has full edit tools and must fix
        # concrete defects directly rather than punting via outcome="needs_fix".
        if not audit_only and params.outcome == "needs_fix":
            if _try_consume_gate_retry("verify_and_fix_no_needs_fix"):
                return _error_result(
                    tool_call_id,
                    'outcome="needs_fix" is not allowed in verify_and_fix mode. You have '
                    "direct edit capabilities — fix the concrete defects in place right now, "
                    "re-verify the saved, rendered, or live deliverable, and call "
                    '`finish_qa` with outcome="fixed" (or "blocked_irreversible" if an '
                    "existing irreversible submission prevents editing).",
                )
            # Second attempt (or no retry headroom left): fail closed to inconclusive
            # so verify_and_fix never silently triggers a warm-parent turn.
            params = params.model_copy(update={"outcome": "inconclusive"})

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

        # Gate 4: real deliverable mutations (or any mutation when claiming "fixed")
        # must be followed by a non-error read/inspect verification check.
        if (
            (params.outcome == "fixed" and state.mutated_since_last_read)
            or state.deliverable_mutated_since_last_read
        ) and _try_consume_gate_retry("post_mutation_reverify"):
            return _error_result(
                tool_call_id,
                "State was mutated since your last verification read. Directly re-verify "
                "the saved, rendered, or live deliverable with a non-error read/inspect/"
                f"render tool AFTER your final edit, then call `{FINISH_QA_TOOL_NAME}`.",
            )

        # Gate 5: reject lazy "verified_clean" when unfixed_risks admits skipping
        # checkable raw-source, deliverable, or visual checks with budget remaining.
        if (
            params.outcome == "verified_clean"
            and params.unfixed_risks
            and not irreversible_signals_detected
            and state.requests_used <= effective_limits.max_requests - 4
            and _has_checkable_skipped_risk(params.unfixed_risks)
            and _try_consume_gate_retry("skipped_checks")
        ):
            tail = (
                'report any concrete defect found with outcome="needs_fix" before calling '
                "finish_qa."
                if audit_only
                else "fix any concrete defect found, and re-verify before calling finish_qa."
            )
            return _error_result(
                tool_call_id,
                "You declared verified_clean while listing checkable skipped verifications in "
                "unfixed_risks with request budget remaining. Directly verify those raw primary "
                "sources, saved deliverables, or freshly rendered visuals right now (never rely "
                f"on the worker's stale render or summary), {tail}",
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
        parameters=_build_finish_qa_parameters(audit_only=audit_only),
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
    """Choose the Finisher's reasoning effort (strictly capped at ``high``).

    * Never returns ``"xhigh"`` or ``"max"`` even when the parent ran at
      ``"xhigh"``/``"max"`` — caps strictly at ``"high"``.
    * Defaults to ``"high"`` whenever ``parent_effort`` is ``"high"``/``"xhigh"``/
      ``"max"``, OR when ``has_unresolved_caveats`` is True or
      ``guardrail_blocks > 0``.
    * Keeps ``"medium"`` for clean ``"medium"``/``"low"``/unset parents so low-
      and medium-effort interactive sessions do not unexpectedly jump to ``"high"``.
    """
    normalized = (parent_effort or "").strip().lower()
    safe_guardrails = (
        0
        if isinstance(guardrail_blocks, bool) or not isinstance(guardrail_blocks, int)
        else guardrail_blocks
    )
    escalate = bool(has_unresolved_caveats) or safe_guardrails > 0
    if normalized in ("high", "xhigh", "max") or escalate:
        return "high"
    return "medium"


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
