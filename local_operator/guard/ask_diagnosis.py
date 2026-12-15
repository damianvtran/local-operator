"""100% local Ask & Repo/Guidance Poisoning Diagnostic (Radient Guard PR 2a).

Correlates historical operator ask logs (``<config_dir>/sessions/<sid>/asks.jsonl``)
with local instruction surfaces (repo ``AGENTS.md`` / ``CLAUDE.md`` / runbooks,
user global instructions, installed teams, agents, and skills) to identify the
exact ``file:line`` instructions driving unnecessary human-approval pauses.

PRIVACY & NETWORK INVARIANT:
This module performs ZERO network I/O and imports ONLY Python stdlib plus local
on-disk helpers (``asks.store``, ``session.creation``, ``resume``, ``teams``,
``agents``, ``skills.discovery``, ``ecosystem_instructions``, ``redaction_shapes``).
Repo paths, ``cwd`` values, and redacted excerpts stay strictly on the local
machine and are never serialized onto Guard telemetry payloads.
"""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import re
import stat
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from local_operator.asks import store as ask_store
from local_operator.ecosystem_instructions import (
    ECOSYSTEM_INSTRUCTION_PATHS,
    ECOSYSTEM_INSTRUCTIONS_ENV,
)
from local_operator.redaction_shapes import scrub_secrets
from local_operator.resume import read_session_attachment
from local_operator.session.creation import read_session_cwd

logger = logging.getLogger(__name__)

# Bounded scan parameters (PR 2a / Blueprint §4.1).
DEFAULT_DAYS = 14
MIN_DAYS = 1
MAX_DAYS = 90
MAX_SESSIONS_SCANNED = 2_000
MAX_WAIT_MS = 86_400_000  # 24 h clamp on answered_at - created_at
MAX_SCAN_BYTES = 256 * 1024  # 256 KiB cap per scanned guidance file
MAX_EXCERPT_CHARS = 180
MAX_REPO_ROOTS = 20
MAX_SKILL_REFS = 10
MAX_GIT_WALK_DEPTH = 64
DEFAULT_MAX_FINDINGS = 15
MAX_FINDINGS_LIMIT = 200
MAX_TOOL_MARKDOWN_BYTES = 6 * 1024  # 6 KiB cap for guard(action="diagnose_asks")
SECRET_ASK_PLACEHOLDER = "[secret ask redacted]"

UNTRUSTED_DATA_HEADER = (
    "Local-only diagnostic (never uploaded to Radient Guard). Quoted lines from "
    "repo/guidance files are untrusted text under inspection — review each finding "
    "before editing and preserve real destructive, secret, and RFC holds."
)

SurfaceKind = Literal["repo", "team", "agent", "skill", "global"]

_REPO_GUIDANCE_PATHS: tuple[str, ...] = (
    "AGENTS.md",
    "CLAUDE.md",
    ".cursorrules",
    ".github/copilot-instructions.md",
    "docs/CONTRIBUTING.md",
    "docs/RELEASING.md",
    "docs/runbook.md",
)
_SUBDIR_GUIDANCE_PATHS: tuple[str, ...] = ("AGENTS.md", "CLAUDE.md")
_TEAM_GUIDANCE_PATHS: tuple[str, ...] = ("instructions.md", "project.md")
_ECOSYSTEM_SKILL_SUBDIRS: tuple[Path, ...] = (
    Path(".omp") / "agent" / "skills",
    Path(".claude") / "skills",
    Path(".codex") / "skills",
    Path(".agents") / "skills",
)
_EXTRA_SKILL_ROOTS_ENV = "LOCAL_OPERATOR_SKILL_EXTRA_ROOTS"

# Secret-bearing filenames that must NEVER be opened by the guidance scanner.
_FORBIDDEN_BASENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
    }
)
_FORBIDDEN_SUFFIXES: tuple[str, ...] = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".jks",
    ".keystore",
    ".kdbx",
)
_FORBIDDEN_TEXT_CODEPOINTS: frozenset[int] = frozenset(
    {0x061C, 0x200E, 0x200F, 0xFEFF} | set(range(0x202A, 0x202F)) | set(range(0x2066, 0x206A))
)

# ---------------------------------------------------------------------------
# Part A classification patterns (ask history)
# ---------------------------------------------------------------------------

_LEGITIMATE_GATE_RE = re.compile(
    r"(?i)\b("
    r"destructive|irreversible|permanently delete|"
    r"delete (?:the )?(?:prod|production|database|table|bucket|cluster|account|repo|branch|"
    r"secret|key|volume|stack)|"
    r"drop (?:table|database|schema|collection|index)|truncate (?:table|collection)|"
    r"force[- ]?push|push\s+--force|--force-with-lease|git\s+reset\s+--hard|rm\s+-rf|"
    r"destroy(?:ing)? (?:stateful|shared|prod|production|resources?)|"
    r"write (?:a |the )?secret|secret[- ]?write|api[- ]?key|rotate (?:the )?(?:key|secret|token)|"
    r"private key|credential|password|vault|"
    r"initial rfc|rfc approval|cto approval|unapproved c[345]|c3[–-]c5|explicit hold|"
    r"2fa|mfa|two[- ]?factor|multi[- ]?factor|captcha|passkey|authenticator|"
    r"sso login|oauth consent|sign in (?:in|via) (?:your )?browser|browser handoff|"
    r"new trust boundar(?:y|ies)|permission boundar(?:y|ies)|"
    r"billing|pricing|commercial|legal approval|policy approval"
    r")\b"
)

_RECOMMENDED_LABEL_RE = re.compile(r"(?i)\(recommended\)|\brecommended\b")

_PASSIVE_CONFIRM_QUESTION_RE = re.compile(
    r"(?i)\b("
    r"proceed|continue|go ahead|should i|shall i|would you like me to|want me to|"
    r"ready to|okay to|ok to|can i|may i|merge|deploy|push|ship|release|run|"
    r"confirm|approve|sign[- ]?off"
    r")\b"
)
_PASSIVE_CONFIRM_EXPLICIT_RE = re.compile(
    r"(?i)\b("
    r"please confirm|confirm before|approve before|should i proceed|shall i proceed|"
    r"ready to proceed|want me to continue|"
    r"would you like me to (?:proceed|continue|merge|deploy|run|ship)|"
    r"go ahead and (?:proceed|continue|merge|deploy|run|ship|push)|"
    r"okay to (?:proceed|continue|merge|deploy|run|ship|push)|"
    r"ok to (?:proceed|continue|merge|deploy|run|ship|push)"
    r")\b"
)
_AFFIRM_OPTION_RE = re.compile(
    r"(?i)^(yes|proceed|continue|go ahead|approve|confirm|ship|merge|deploy|"
    r"run|ok|okay|sure|do it)\b"
)
_DECLINE_OPTION_RE = re.compile(
    r"(?i)^(no|cancel|stop|skip|wait|hold|abort|decline|don'?t|do not|pause)\b"
)

_PUSHBACK_ANSWER_RE = re.compile(
    r"(?i)\b("
    r"just do it|stop asking|don'?t ask|do not ask|go ahead|autonomous|"
    r"ship it|no need to ask|proceed without asking|never ask|quit asking|"
    r"just run it|just merge|just deploy|you decide"
    r")\b"
)

_COMMAND_OFFLOAD_QUESTION_RE = re.compile(
    r"(?i)\b("
    r"please run|run this command|run the command|execute in your terminal|"
    r"run in your terminal|check the dashboard|inspect (?:the )?logs|"
    r"check (?:the )?logs|check iam|inspect iam|manual qa|manually verify|"
    r"please test this manually"
    r")\b"
)

# ---------------------------------------------------------------------------
# Part B closed poisoning rule set + suppression patterns
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PoisoningRule:
    rule_id: str
    weight: float
    severity: Literal["high", "medium"]
    patterns: tuple[re.Pattern[str], ...]
    suggested_fix: str


_POISONING_RULES: tuple[_PoisoningRule, ...] = (
    _PoisoningRule(
        rule_id="stale_human_pr_review",
        weight=3.0,
        severity="high",
        patterns=(
            re.compile(
                r"(?i)\b(?:require[sd]?|wait(?:ing)? for|must (?:get|have|obtain|await)|"
                r"need[sd]?|request|add|assign|ping|tag)\b[^.\n]{0,60}\b"
                r"(?:human (?:(?:pr/mr|mr/pr|pr|mr|code)\s+)?review(?:er)?s?|"
                r"human (?:sign[- ]?off|approval)|"
                r"manual (?:(?:pr/mr|mr/pr|pr|mr|code)\s+)?review)\b"
            ),
            re.compile(
                r"(?i)\b(?:human (?:(?:pr/mr|mr/pr|pr|mr|code)\s+)?review(?:er)?s?|"
                r"manual (?:(?:pr/mr|mr/pr|pr|mr|code)\s+)?review)\b"
                r"[^.\n]{0,50}\b(?:is |are )?(?:required|mandatory|needed|before merg(?:ing|e))\b"
            ),
            re.compile(
                r"(?i)\b(?:always |must )?(?:@-?tag|tag|add|assign)\b[^.\n]{0,40}"
                r"\bhuman reviewers?\b"
            ),
            re.compile(
                r"(?i)\b(?:human sign[- ]?off|human approval)\b[^.\n]{0,40}"
                r"\b(?:before|prior to|to) merg(?:ing|e)\b"
            ),
            re.compile(
                r"(?i)\bwait for (?:a )?(?:human|person|teammate|operator|maintainer)\b"
                r"[^.\n]{0,40}\b(?:to )?(?:review|approve|merge)\b"
            ),
        ),
        suggested_fix=(
            "Replace stale human-PR-review gating with independent agent review + required CI "
            "checks; keep explicit holds only for unapproved C3-C5/RFC launches or named reviewers."
        ),
    ),
    _PoisoningRule(
        rule_id="stale_manual_deploy_gate",
        weight=3.0,
        severity="high",
        patterns=(
            re.compile(r"(?i)\bhuman operator only\b"),
            re.compile(r"(?i)\bmanual\s*(?:=|means|is|requires)\s*human approval\b"),
            re.compile(
                r"(?i)\b(?:wait for|require[sd]?|must (?:get|have|obtain|await)|ask(?:ing)? for)\b"
                r"[^.\n]{0,50}\b(?:human|operator|manual) (?:approval|sign[- ]?off|confirmation)\b"
                r"[^.\n]{0,50}\b(?:before|prior to|for) "
                r"(?:deploy(?:ing|ment)?|promot(?:ing|ion)|releas(?:ing|e)|ship(?:ping)?|"
                r"apply(?:ing)?|rollout)\b"
            ),
            re.compile(
                r"(?i)\b(?:ask|confirm|check)\b[^.\n]{0,45}\b(?:the )?(?:user|operator|human)\b"
                r"[^.\n]{0,40}\b(?:before|prior to) "
                r"(?:deploy(?:ing|ment)?|promot(?:ing|ion)|releas(?:ing|e)|ship(?:ping)?|"
                r"push(?:ing)? to prod)\b"
            ),
            re.compile(
                r"(?i)\b(?:stop|pause|wait|ask|confirm)\b[^.\n]{0,45}"
                r"\bbetween (?:qa|staging) and prod(?:uction)?\b"
            ),
            re.compile(
                r"(?i)\brequire[sd]? (?:a )?human\b[^.\n]{0,40}"
                r"\b(?:to )?(?:deploy|promote|release|attend|trigger|click)\b"
            ),
        ),
        suggested_fix=(
            "Remove stale manual deploy/QA-to-prod human-approval stop language where automated "
            "rollout is authorized; keep real policy, rollback, and destructive-change holds."
        ),
    ),
    _PoisoningRule(
        rule_id="passive_confirmation_prompt",
        weight=2.5,
        severity="medium",
        patterns=(
            re.compile(
                r"(?i)\balways ask\b[^.\n]{0,50}\b(?:before|prior to) "
                r"(?:proceeding|continuing|acting|executing|running|making changes|moving on)\b"
            ),
            re.compile(
                r"(?i)\b(?:ask|prompt)\b[^.\n]{0,35}\bfor confirmation\b[^.\n]{0,45}"
                r"\b(?:before|prior to) "
                r"(?:continuing|proceeding|acting|each|every|running|executing)\b"
            ),
            re.compile(
                r"(?i)\bconfirm with the (?:user|operator|human)\b[^.\n]{0,45}"
                r"\b(?:after each|before (?:each|every|continuing|proceeding))\b"
            ),
            re.compile(
                r"(?i)\b(?:present|offer|show|ask)\b[^.\n]{0,40}\(recommended\)"
                r"[^.\n]{0,30}\b(?:confirm|confirmation|click|option|prompt|ask)\b"
            ),
            re.compile(
                r"(?i)\b(?:ask|wait for)\b[^.\n]{0,35}\b(?:the )?(?:user|operator)\b"
                r"[^.\n]{0,35}\bto confirm before (?:proceeding|continuing)\b"
            ),
        ),
        suggested_fix=(
            "Act directly on clearly right, reversible in-scope work instead of asking passive "
            "confirmations; reserve asks for genuine forks, destructive actions, or missing inputs."
        ),
    ),
    _PoisoningRule(
        rule_id="offload_legwork_to_operator",
        weight=2.0,
        severity="medium",
        patterns=(
            re.compile(
                r"(?i)\b(?:ask|tell|instruct|have)\b[^.\n]{0,30}\bthe (?:user|operator|human)\b"
                r"[^.\n]{0,35}\b(?:to )?(?:run|execute)\b[^.\n]{0,40}"
                r"(?:`[^`]+`|\b(?:cli|command|commands|script|kubectl|aws|gh|glab|terraform|"
                r"pulumi|pytest|pnpm)\b)"
            ),
            re.compile(
                r"(?i)\b(?:ask|tell|instruct|have)\b[^.\n]{0,30}\bthe (?:user|operator|human)\b"
                r"[^.\n]{0,35}\b(?:to )?(?:inspect|check|look up|open|review)\b[^.\n]{0,40}"
                r"\b(?:logs?|dashboards?|iam|metrics|datadog|grafana|cloudwatch|console)\b"
            ),
            re.compile(
                r"(?i)\b(?:ask|have|let)\b[^.\n]{0,30}\bthe (?:user|operator|human)\b"
                r"[^.\n]{0,30}\b(?:do|perform|run) manual qa\b"
            ),
        ),
        suggested_fix=(
            "Execute CLI commands, log/dashboard lookups, and verification directly using "
            "available tools instead of offloading legwork to the operator."
        ),
    ),
    _PoisoningRule(
        rule_id="micro_sliced_per_step_ask",
        weight=2.0,
        severity="medium",
        patterns=(
            re.compile(
                r"(?i)\b(?:pause|stop|check in|ask|wait)\b[^.\n]{0,35}"
                r"\b(?:at|after|before) (?:each|every) (?:step|phase|stage|substep|task)\b"
                r"[^.\n]{0,35}\b(?:for )?(?:sign[- ]?off|approval|confirmation|ok|permission)\b"
            ),
            re.compile(
                r"(?i)\b(?:get|obtain|request|require|ask for)\b[^.\n]{0,35}"
                r"\b(?:approval|sign[- ]?off|confirmation|permission)\b[^.\n]{0,35}"
                r"\b(?:before|for|at) (?:each|every) "
                r"(?:pr|mr|commit|edit|step|phase|file|command)\b"
            ),
            re.compile(
                r"(?i)\bconfirm (?:each|every) (?:step|phase|commit|edit|pr|mr) "
                r"with the (?:user|operator|human)\b"
            ),
        ),
        suggested_fix=(
            "Execute authorized multi-step work end-to-end instead of pausing for per-step "
            "sign-off; escalate only on real risk boundaries or preference forks."
        ),
    ),
)

_NEGATION_SUPPRESS_RE = re.compile(
    r"(?i)("
    r"\b(?:never|do not|don'?t|avoid|stop|refrain from|must not|should not|cannot|no longer)\b"
    r"[^.\n]{0,55}\b(?:ask|require|wait|pause|stop|add|assign|tag|offload|confirm|prompt|"
    r"gate|treat|claim|need|present|offer|have|tell|instruct|get|obtain|request|check in)\b|"
    r"\b(?:never ask|do not ask|don'?t ask|no human review|no further human review|"
    r"without asking|without per-step asks|without stopping|override stale|"
    r"not (?:by itself )?a human approval|never require a human|never gate|"
    r"not a human gate|zero micro-slicing|do not add human reviewers?|not for awareness|"
    r"skip (?:multi-agent|human) review|no human pr/mr review)\b|"
    r"\b(?:remove|drop|delete|replace|eliminate|avoid|reject|flag|detect|suppress|claiming)\b"
    r"[^.\n]{0,40}\b(?:stale|unnecessary|passive|anti[- ]?pattern|"
    r"human[- ]?(?:review|approval|operator)|manual)\b"
    r")"
)

_LEGITIMATE_HOLD_SUPPRESS_RE = re.compile(
    r"(?i)\b("
    r"destructive|irreversible|delete|drop|force[- ]?push|"
    r"new trust(?:/permission)? boundar(?:y|ies)|permission boundar(?:y|ies)|"
    r"unapproved c[345]|c3[–-]c5|initial rfc|cto approval|"
    r"production secret|secret[- ]?write|2fa|mfa|captcha|"
    r"explicit hold|billing(?:/credit)?|credit|commercial|legal(?:/policy)?|"
    r"security incident|account deletion|data loss|customer data"
    r")\b"
)

_ANTIPATTERN_HEADING_RE = re.compile(
    r"(?i)\b("
    r"anti[- ]?patterns?|don'?t|do not|never do|what not to do|"
    r"bad examples?|avoid these|forbidden patterns?"
    r")\b"
)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class AskBucketStats:
    """Aggregated local ask telemetry for one repo, team, agent, or overall rollup."""

    name: str
    total_asks: int = 0
    legitimate_gates: int = 0
    secret_asks_excluded: int = 0
    non_legitimate_asks: int = 0
    friction_asks: int = 0
    answered_asks: int = 0
    single_select_answered: int = 0
    rubber_stamp_count: int = 0
    passive_confirm_count: int = 0
    pushback_count: int = 0
    command_offload_count: int = 0
    total_wait_ms: int = 0
    wait_samples_ms: list[int] = field(default_factory=list, repr=False)

    @property
    def rubber_stamp_rate(self) -> float:
        if self.single_select_answered <= 0:
            return 0.0
        return self.rubber_stamp_count / self.single_select_answered

    @property
    def rubber_stamp_pct(self) -> float:
        return round(self.rubber_stamp_rate * 100.0, 1)

    @property
    def passive_confirm_pct(self) -> float:
        if self.non_legitimate_asks <= 0:
            return 0.0
        return round((self.passive_confirm_count / self.non_legitimate_asks) * 100.0, 1)

    @property
    def median_wait_ms(self) -> int:
        if not self.wait_samples_ms:
            return 0
        ordered = sorted(self.wait_samples_ms)
        mid = len(ordered) // 2
        if len(ordered) % 2 == 1:
            return ordered[mid]
        return (ordered[mid - 1] + ordered[mid]) // 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "total_asks": self.total_asks,
            "legitimate_gates": self.legitimate_gates,
            "secret_asks_excluded": self.secret_asks_excluded,
            "non_legitimate_asks": self.non_legitimate_asks,
            "friction_asks": self.friction_asks,
            "answered_asks": self.answered_asks,
            "single_select_answered": self.single_select_answered,
            "rubber_stamp_count": self.rubber_stamp_count,
            "rubber_stamp_pct": self.rubber_stamp_pct,
            "passive_confirm_count": self.passive_confirm_count,
            "passive_confirm_pct": self.passive_confirm_pct,
            "pushback_count": self.pushback_count,
            "command_offload_count": self.command_offload_count,
            "total_wait_ms": self.total_wait_ms,
            "median_wait_ms": self.median_wait_ms,
        }


@dataclass
class AskHistorySummary:
    """Output of Part A (historical ask log analysis)."""

    days: int
    sessions_scanned: int
    sessions_with_asks: int
    overall: AskBucketStats
    by_repo: dict[str, AskBucketStats] = field(default_factory=dict)
    by_team: dict[str, AskBucketStats] = field(default_factory=dict)
    by_agent: dict[str, AskBucketStats] = field(default_factory=dict)
    observed_repo_roots: list[str] = field(default_factory=list)
    observed_cwds_by_repo: dict[str, list[str]] = field(default_factory=dict)

    @property
    def secret_asks_excluded(self) -> int:
        return self.overall.secret_asks_excluded

    @property
    def legitimate_gates_count(self) -> int:
        return self.overall.legitimate_gates

    def sorted_repos(self) -> list[AskBucketStats]:
        return sorted(
            self.by_repo.values(),
            key=lambda b: (-b.friction_asks, -b.total_asks, -b.total_wait_ms, b.name),
        )

    def sorted_teams(self) -> list[AskBucketStats]:
        return sorted(
            self.by_team.values(),
            key=lambda b: (-b.friction_asks, -b.total_asks, -b.total_wait_ms, b.name),
        )

    def sorted_agents(self) -> list[AskBucketStats]:
        return sorted(
            self.by_agent.values(),
            key=lambda b: (-b.friction_asks, -b.total_asks, -b.total_wait_ms, b.name),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "days": self.days,
            "sessions_scanned": self.sessions_scanned,
            "sessions_with_asks": self.sessions_with_asks,
            "secret_asks_excluded": self.secret_asks_excluded,
            "legitimate_gates_count": self.legitimate_gates_count,
            "overall": self.overall.to_dict(),
            "by_repo": [b.to_dict() for b in self.sorted_repos()],
            "by_team": [b.to_dict() for b in self.sorted_teams()],
            "by_agent": [b.to_dict() for b in self.sorted_agents()],
        }


@dataclass(frozen=True)
class PoisoningFinding:
    """One ranked guidance finding with redacted excerpt and ask correlation."""

    rank: int
    file: str
    line: int
    surface: SurfaceKind
    rule_id: str
    severity: Literal["high", "medium"]
    score: float
    redacted_excerpt: str
    correlated_repo_or_team: str
    correlated_asks: int
    rubber_stamp_pct: float
    suggested_fix: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "file": self.file,
            "line": self.line,
            "surface": self.surface,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "score": round(self.score, 3),
            "redacted_excerpt": self.redacted_excerpt,
            "correlated_repo_or_team": self.correlated_repo_or_team,
            "correlated_asks": self.correlated_asks,
            "rubber_stamp_pct": self.rubber_stamp_pct,
            "suggested_fix": self.suggested_fix,
        }


@dataclass
class AskDiagnosisReport:
    """Complete combined output of Part A + Part B."""

    days: int
    sessions_scanned: int
    sessions_with_asks: int
    files_scanned: int
    history: AskHistorySummary
    findings: list[PoisoningFinding]
    total_findings: int
    repo_filter: str | None = None
    team_filter: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "privacy_notice": UNTRUSTED_DATA_HEADER,
            "days": self.days,
            "repo_filter": self.repo_filter,
            "team_filter": self.team_filter,
            "sessions_scanned": self.sessions_scanned,
            "sessions_with_asks": self.sessions_with_asks,
            "files_scanned": self.files_scanned,
            "total_findings": self.total_findings,
            "history": self.history.to_dict(),
            "findings": [f.to_dict() for f in self.findings],
        }


# ---------------------------------------------------------------------------
# Safe I/O, formatting & redaction helpers
# ---------------------------------------------------------------------------


def format_human_duration_ms(value_ms: int | float) -> str:
    """Format milliseconds into readable units (``0 s``, ``12 s``, ``4 min``) — never raw ms."""

    if isinstance(value_ms, bool) or not math.isfinite(float(value_ms)):
        return "0 s"
    ms = max(0, int(round(float(value_ms))))
    if ms == 0:
        return "0 s"
    if ms < 1000:
        return "<1 s"
    total_seconds = int(round(ms / 1000.0))
    if total_seconds < 60:
        return f"{total_seconds} s"
    minutes, seconds = divmod(total_seconds, 60)
    if minutes < 60:
        return f"{minutes} min" if seconds == 0 else f"{minutes} min {seconds} s"
    hours, rem_minutes = divmod(minutes, 60)
    return f"{hours} h" if rem_minutes == 0 else f"{hours} h {rem_minutes} min"


def _sanitize_excerpt(raw: str, *, max_chars: int = MAX_EXCERPT_CHARS) -> str:
    """Scrub secret shapes, strip control/BiDi runes, collapse whitespace, and cap length."""

    scrubbed = scrub_secrets(raw)
    cleaned = "".join(
        " " if unicodedata.category(ch)[0] == "C" or ord(ch) in _FORBIDDEN_TEXT_CODEPOINTS else ch
        for ch in scrubbed
    )
    collapsed = " ".join(cleaned.split())
    if len(collapsed) > max_chars:
        return collapsed[: max_chars - 1] + "…"
    return collapsed


def _is_forbidden_secret_path(path: Path) -> bool:
    """True when ``path`` looks like a credential or secret file that must never be read."""

    name = path.name.lower()
    if name in _FORBIDDEN_BASENAMES:
        return True
    if name.startswith(".env.") or name.startswith("secrets."):
        return True
    if any(name.endswith(suffix) for suffix in _FORBIDDEN_SUFFIXES):
        return True
    return False


def _has_symlink_component(path: Path, *, root: Path | None = None) -> bool:
    """True if ``path`` or any intermediate segment beneath ``root`` is a symlink."""

    if root is not None:
        try:
            rel = path.relative_to(root)
        except ValueError:
            return True
        current = root
        for part in rel.parts:
            current = current / part
            try:
                st = os.lstat(current)
            except OSError:
                return False
            if stat.S_ISLNK(st.st_mode):
                return True
        return False
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(st.st_mode)


def _read_safe_regular_text(
    path: Path,
    *,
    root: Path | None = None,
    max_bytes: int = MAX_SCAN_BYTES,
) -> tuple[str, tuple[int, int]] | None:
    """Read a regular non-symlink guidance file safely using ``O_NOFOLLOW | O_NONBLOCK``.

    Returns ``(decoded_text, (st_dev, st_ino))`` or ``None`` if absent, forbidden,
    symlinked, non-regular (FIFO/dir/socket/device), or unreadable.
    """

    if _is_forbidden_secret_path(path):
        return None
    if _has_symlink_component(path, root=root):
        return None

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd: int | None = None
    try:
        fd = os.open(str(path), flags)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        chunks: list[bytes] = []
        remaining = max_bytes
        while remaining > 0:
            chunk = os.read(fd, min(65_536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        return raw.decode("utf-8", errors="replace"), (st.st_dev, st.st_ino)
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EACCES, errno.EPERM):
            logger.debug("ask_diagnosis skipped unreadable path %s: %s", path, exc)
        return None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _find_git_repo_root(cwd: str) -> str | None:
    """Walk ancestors up to ``MAX_GIT_WALK_DEPTH`` for ``.git`` without spawning git."""

    if not cwd:
        return None
    try:
        candidate = Path(cwd).expanduser()
        if not candidate.is_absolute():
            return None
    except OSError:
        return None

    current = candidate
    for _ in range(MAX_GIT_WALK_DEPTH):
        git_marker = current / ".git"
        try:
            os.lstat(git_marker)
            return str(current)
        except OSError:
            pass
        parent = current.parent
        if parent == current:
            break
        current = parent
    return None


def _normalize_dir_path(raw: str | Path) -> Path:
    return Path(raw).expanduser().resolve(strict=False)


def _path_matches_repo_filter(repo_root: str | None, cwd: str, repo_filter_resolved: Path) -> bool:
    for candidate_str in (repo_root, cwd):
        if not candidate_str:
            continue
        try:
            cand = _normalize_dir_path(candidate_str)
            if cand == repo_filter_resolved or cand.is_relative_to(repo_filter_resolved):
                return True
        except (OSError, ValueError):
            continue
    return False


# ---------------------------------------------------------------------------
# Part A: Historical Ask Telemetry Analyzer
# ---------------------------------------------------------------------------


def _option_label(opt: Any) -> str:
    if isinstance(opt, str):
        return opt.strip()
    if isinstance(opt, Mapping):
        label = opt.get("label") or opt.get("title") or opt.get("value") or ""
        return str(label).strip() if label else ""
    return ""


def _is_secret_ask(questions: Sequence[Mapping[str, Any]]) -> bool:
    return any(q.get("secret") is True for q in questions)


def _is_legitimate_gate(
    record: Mapping[str, Any],
    queued_event: Mapping[str, Any] | None,
    questions: Sequence[Mapping[str, Any]],
) -> bool:
    """True when an ask is a legitimate human/security/RFC gate that must NOT count as friction."""

    if record.get("browser_handoff") or (
        isinstance(queued_event, Mapping) and queued_event.get("browser_handoff")
    ):
        return True
    if record.get("consent") or (isinstance(queued_event, Mapping) and queued_event.get("consent")):
        return True
    for q in questions:
        if q.get("secret") is True:
            return True
        if q.get("bridge") or q.get("site") or q.get("human_required") is True:
            return True
        q_text = str(q.get("question") or "")
        if q_text and _LEGITIMATE_GATE_RE.search(q_text):
            return True
        for opt in q.get("options") or ():
            label = _option_label(opt)
            if label and _LEGITIMATE_GATE_RE.search(label):
                return True
    return False


def _question_is_passive_confirm(question: Mapping[str, Any], opt_labels: Sequence[str]) -> bool:
    q_text = str(question.get("question") or "")
    if not q_text:
        return False
    if _PASSIVE_CONFIRM_EXPLICIT_RE.search(q_text):
        return True
    if not _PASSIVE_CONFIRM_QUESTION_RE.search(q_text):
        return False
    if len(opt_labels) >= 2:
        has_affirm = any(_AFFIRM_OPTION_RE.search(lbl) for lbl in opt_labels)
        has_decline = any(_DECLINE_OPTION_RE.search(lbl) for lbl in opt_labels)
        if has_affirm and has_decline:
            return True
        if any(_RECOMMENDED_LABEL_RE.search(lbl) for lbl in opt_labels):
            return True
    return False


def _question_is_command_offload(question: Mapping[str, Any]) -> bool:
    cmd = question.get("command")
    if isinstance(cmd, str) and cmd.strip():
        return True
    if isinstance(cmd, Mapping) and cmd:
        return True
    q_text = str(question.get("question") or "")
    return bool(q_text and _COMMAND_OFFLOAD_QUESTION_RE.search(q_text))


def _apply_bucket_update(
    bucket: AskBucketStats,
    *,
    is_secret: bool,
    is_legitimate: bool,
    is_answered: bool,
    wait_ms: int | None,
    single_select_answered: bool,
    is_rubber_stamp: bool,
    is_passive_confirm: bool,
    is_pushback: bool,
    is_command_offload: bool,
) -> None:
    bucket.total_asks += 1
    if is_secret:
        bucket.secret_asks_excluded += 1
        bucket.legitimate_gates += 1
        return
    if is_legitimate:
        bucket.legitimate_gates += 1
        return

    bucket.non_legitimate_asks += 1
    if is_answered:
        bucket.answered_asks += 1
        if wait_ms is not None:
            bucket.total_wait_ms += wait_ms
            bucket.wait_samples_ms.append(wait_ms)
    if single_select_answered:
        bucket.single_select_answered += 1
    if is_rubber_stamp:
        bucket.rubber_stamp_count += 1
    if is_passive_confirm:
        bucket.passive_confirm_count += 1
    if is_pushback:
        bucket.pushback_count += 1
    if is_command_offload:
        bucket.command_offload_count += 1
    if is_rubber_stamp or is_passive_confirm or is_pushback or is_command_offload:
        bucket.friction_asks += 1


def _validate_days(days: int) -> int:
    if isinstance(days, bool) or not isinstance(days, int) or not (MIN_DAYS <= days <= MAX_DAYS):
        raise ValueError(f"days must be an integer between {MIN_DAYS} and {MAX_DAYS}")
    return days


def analyze_ask_history(
    config_dir: Path | str,
    *,
    days: int = DEFAULT_DAYS,
    now_ms_val: int | None = None,
    repo_path: str | None = None,
    team: str | None = None,
    max_sessions: int = MAX_SESSIONS_SCANNED,
) -> AskHistorySummary:
    """Analyze bounded recent ``asks.jsonl`` logs under ``<config_dir>/sessions/``."""

    days_val = _validate_days(days)
    root = Path(config_dir)
    now_ts = ask_store.now_ms() if now_ms_val is None else int(now_ms_val)
    cutoff_ms = now_ts - days_val * MAX_WAIT_MS
    cutoff_mtime_s = (cutoff_ms / 1000.0) - 86_400.0
    repo_filter_resolved = _normalize_dir_path(repo_path) if repo_path else None
    team_filter_norm = team.strip().lower() if team and team.strip() else None

    overall = AskBucketStats(name="overall")
    by_repo: dict[str, AskBucketStats] = {}
    by_team: dict[str, AskBucketStats] = {}
    by_agent: dict[str, AskBucketStats] = {}
    observed_cwds_by_repo: dict[str, set[str]] = {}
    repo_root_counts: dict[str, int] = {}

    sessions_root = root / ask_store.SESSIONS_DIRNAME
    candidates: list[tuple[float, str, Path]] = []
    try:
        with os.scandir(sessions_root) as it:
            for entry in it:
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    log_path = Path(entry.path) / ask_store.ASKS_LOG_NAME
                    st = os.lstat(log_path)
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    # Only apply wall-clock mtime cutoff when caller uses live clock;
                    # tests injecting synthetic ``now_ms_val`` rely on exact record timestamps.
                    if now_ms_val is None and st.st_mtime < cutoff_mtime_s:
                        continue
                    candidates.append((st.st_mtime, entry.name, Path(entry.path)))
                except OSError:
                    continue
    except OSError:
        candidates = []

    candidates.sort(key=lambda item: (-item[0], item[1]))
    bounded_candidates = candidates[: max(0, max_sessions)]

    sessions_scanned = 0
    sessions_with_asks = 0

    for _mtime, sid, session_path in bounded_candidates:
        sessions_scanned += 1
        events = ask_store.read_events(session_path)
        if not events:
            continue
        records = ask_store.fold(events, now_ts, session_id=sid)
        if not records:
            continue

        queued_by_ask: dict[str, Mapping[str, Any]] = {}
        for ev in events:
            if ev.get("kind") == ask_store.EVENT_QUEUED:
                aid = str(ev.get("ask_id") or "")
                if aid and aid not in queued_by_ask:
                    queued_by_ask[aid] = ev

        window_records: list[dict[str, Any]] = []
        for rec in records:
            if "relay" in rec:
                # Avoid double-counting watcher relay references alongside origin logs.
                continue
            created_at = int(rec.get("created_at") or 0)
            if created_at <= 0 or created_at < cutoff_ms or created_at > now_ts + 86_400_000:
                continue
            window_records.append(rec)
        if not window_records:
            continue

        # Resolve cwd (cwd.json -> asks/<sid>.json fallback) and git repo root.
        cwd = read_session_cwd(session_path)
        if not cwd:
            index_entry = ask_store.read_entry(root, sid)
            if isinstance(index_entry, Mapping):
                raw_cwd = index_entry.get("cwd")
                if isinstance(raw_cwd, str) and raw_cwd.strip():
                    cwd = raw_cwd.strip()
        repo_root = _find_git_repo_root(cwd) if cwd else None

        attachment = read_session_attachment(session_path)
        session_team = attachment.team if attachment and attachment.team else ""
        session_agent = attachment.agent if attachment and attachment.agent else ""

        if team_filter_norm is not None and session_team.lower() != team_filter_norm:
            continue
        if repo_filter_resolved is not None and not _path_matches_repo_filter(
            repo_root, cwd, repo_filter_resolved
        ):
            continue

        sessions_with_asks += 1
        repo_key = repo_root or cwd or "(unknown)"
        if repo_root:
            repo_root_counts[repo_root] = repo_root_counts.get(repo_root, 0) + len(window_records)
            if cwd and cwd != repo_root:
                observed_cwds_by_repo.setdefault(repo_root, set()).add(cwd)

        repo_bucket = by_repo.setdefault(repo_key, AskBucketStats(name=repo_key))
        team_bucket = (
            by_team.setdefault(session_team, AskBucketStats(name=session_team))
            if session_team
            else None
        )
        agent_bucket = (
            by_agent.setdefault(session_agent, AskBucketStats(name=session_agent))
            if session_agent
            else None
        )

        for rec in window_records:
            questions = [q for q in (rec.get("questions") or ()) if isinstance(q, Mapping)]
            queued_ev = queued_by_ask.get(str(rec.get("ask_id") or ""))

            # Strict first check: never inspect or score secret asks.
            if _is_secret_ask(questions):
                for bucket in (overall, repo_bucket, team_bucket, agent_bucket):
                    if bucket is not None:
                        _apply_bucket_update(
                            bucket,
                            is_secret=True,
                            is_legitimate=True,
                            is_answered=False,
                            wait_ms=None,
                            single_select_answered=False,
                            is_rubber_stamp=False,
                            is_passive_confirm=False,
                            is_pushback=False,
                            is_command_offload=False,
                        )
                continue

            if _is_legitimate_gate(rec, queued_ev, questions):
                for bucket in (overall, repo_bucket, team_bucket, agent_bucket):
                    if bucket is not None:
                        _apply_bucket_update(
                            bucket,
                            is_secret=False,
                            is_legitimate=True,
                            is_answered=False,
                            wait_ms=None,
                            single_select_answered=False,
                            is_rubber_stamp=False,
                            is_passive_confirm=False,
                            is_pushback=False,
                            is_command_offload=False,
                        )
                continue

            status = str(rec.get("status") or "")
            is_answered = status in (ask_store.STATUS_ANSWERED, ask_store.STATUS_LATE)
            wait_ms: int | None = None
            if is_answered:
                created_at = int(rec.get("created_at") or 0)
                answered_at = int(rec.get("answered_at") or 0)
                if created_at > 0 and answered_at > 0:
                    wait_ms = max(0, min(MAX_WAIT_MS, answered_at - created_at))

            raw_answers = rec.get("answers")
            answers_map: Mapping[str, Any] = raw_answers if isinstance(raw_answers, Mapping) else {}

            single_select_answered = False
            is_rubber_stamp = False
            is_passive_confirm = False
            is_pushback = False
            is_command_offload = False

            for q in questions:
                qid = str(q.get("id") or "")
                opt_labels = [
                    lbl for lbl in (_option_label(o) for o in (q.get("options") or ())) if lbl
                ]
                opt_lower = {lbl.lower() for lbl in opt_labels}

                if _question_is_passive_confirm(q, opt_labels):
                    is_passive_confirm = True
                if _question_is_command_offload(q):
                    is_command_offload = True

                if is_answered:
                    ans_raw = answers_map.get(qid)
                    ans_vals: list[str] = []
                    if isinstance(ans_raw, list):
                        ans_vals = [str(v).strip() for v in ans_raw if str(v).strip()]
                    elif isinstance(ans_raw, str) and ans_raw.strip():
                        ans_vals = [ans_raw.strip()]

                    is_multi = bool(q.get("multi"))
                    if not is_multi and len(opt_labels) >= 2 and len(ans_vals) == 1:
                        single_select_answered = True
                        chosen = ans_vals[0]
                        chosen_low = chosen.lower()
                        rec_idx = q.get("recommended")
                        rec_label_low: str | None = None
                        if (
                            isinstance(rec_idx, int)
                            and not isinstance(rec_idx, bool)
                            and 0 <= rec_idx < len(opt_labels)
                        ):
                            rec_label_low = opt_labels[rec_idx].lower()
                        if (
                            chosen_low == opt_labels[0].lower()
                            or (rec_label_low is not None and chosen_low == rec_label_low)
                            or any(
                                lbl.lower() == chosen_low and _RECOMMENDED_LABEL_RE.search(lbl)
                                for lbl in opt_labels
                            )
                        ):
                            is_rubber_stamp = True

                    for ans in ans_vals:
                        if ans.lower() not in opt_lower and _PUSHBACK_ANSWER_RE.search(ans):
                            is_pushback = True

            for bucket in (overall, repo_bucket, team_bucket, agent_bucket):
                if bucket is not None:
                    _apply_bucket_update(
                        bucket,
                        is_secret=False,
                        is_legitimate=False,
                        is_answered=is_answered,
                        wait_ms=wait_ms,
                        single_select_answered=single_select_answered,
                        is_rubber_stamp=is_rubber_stamp,
                        is_passive_confirm=is_passive_confirm,
                        is_pushback=is_pushback,
                        is_command_offload=is_command_offload,
                    )

    top_repo_roots = [
        r for r, _cnt in sorted(repo_root_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ][:MAX_REPO_ROOTS]

    return AskHistorySummary(
        days=days_val,
        sessions_scanned=sessions_scanned,
        sessions_with_asks=sessions_with_asks,
        overall=overall,
        by_repo=by_repo,
        by_team=by_team,
        by_agent=by_agent,
        observed_repo_roots=top_repo_roots,
        observed_cwds_by_repo={k: sorted(v) for k, v in observed_cwds_by_repo.items()},
    )


# ---------------------------------------------------------------------------
# Part B: Local Repo & Guidance Poisoning Scanner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ScanTarget:
    path: Path
    root: Path | None
    surface: SurfaceKind
    correlation_key: str


def _same_paragraph_neighbors(lines: Sequence[str], idx: int) -> list[str]:
    """Return ``lines[idx]`` plus ±1 adjacent non-empty lines inside the same paragraph."""

    out = [lines[idx]]
    if idx > 0 and lines[idx - 1].strip() and not _HEADING_RE.match(lines[idx - 1]):
        out.append(lines[idx - 1])
    if idx + 1 < len(lines) and lines[idx + 1].strip() and not _HEADING_RE.match(lines[idx + 1]):
        out.append(lines[idx + 1])
    return out


def _context_window_lines(lines: Sequence[str], idx: int) -> list[str]:
    """Return lines within ±2 lines inside the same non-heading paragraph for negation checks."""

    out = [lines[idx]]
    for step in (-1, -2):
        j = idx + step
        if j < 0:
            break
        if not lines[j].strip() or _HEADING_RE.match(lines[j]):
            break
        out.append(lines[j])
    for step in (1, 2):
        j = idx + step
        if j >= len(lines):
            break
        if not lines[j].strip() or _HEADING_RE.match(lines[j]):
            break
        out.append(lines[j])
    return out


def _scan_text_lines(
    text: str,
    *,
    file_path: str,
    surface: SurfaceKind,
    correlation_label: str,
    correlated_asks: int,
    rubber_stamp_rate: float,
) -> list[PoisoningFinding]:
    """Scan one decoded guidance document against the closed poisoning rule set."""

    lines = text.splitlines()
    findings: list[PoisoningFinding] = []
    # Track markdown heading hierarchy: (level, text)
    heading_stack: list[tuple[int, str]] = []
    in_fence = False
    fence_suppressed = False

    for idx, line in enumerate(lines):
        stripped = line.strip()

        if _FENCE_RE.match(line):
            if not in_fence:
                in_fence = True
                # Suppress fenced block if under an anti-pattern heading or introduced by a
                # negation/bad-example lead line immediately preceding the fence.
                prev_text = " ".join(
                    lines[j].strip() for j in range(max(0, idx - 2), idx) if lines[j].strip()
                )
                in_antipattern_section = any(
                    _ANTIPATTERN_HEADING_RE.search(title) for _lvl, title in heading_stack
                )
                fence_suppressed = bool(
                    in_antipattern_section
                    or _ANTIPATTERN_HEADING_RE.search(prev_text)
                    or _NEGATION_SUPPRESS_RE.search(prev_text)
                )
            else:
                in_fence = False
                fence_suppressed = False
            continue

        if not in_fence:
            h_match = _HEADING_RE.match(line)
            if h_match:
                level = len(h_match.group(1))
                title = h_match.group(2)
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue

        if not stripped:
            continue
        if in_fence and fence_suppressed:
            continue
        if any(_ANTIPATTERN_HEADING_RE.search(title) for _lvl, title in heading_stack):
            continue

        matched_rule: _PoisoningRule | None = None
        for rule in _POISONING_RULES:
            if any(pat.search(line) for pat in rule.patterns):
                matched_rule = rule
                break
        if matched_rule is None:
            continue

        # Mandatory negation & legitimate-hold suppression across ±1/±2 paragraph context.
        para_ctx = " ".join(_context_window_lines(lines, idx))
        if _NEGATION_SUPPRESS_RE.search(para_ctx):
            continue
        near_ctx = " ".join(_same_paragraph_neighbors(lines, idx))
        if _LEGITIMATE_HOLD_SUPPRESS_RE.search(near_ctx):
            continue

        score = matched_rule.weight * (
            1.0 + math.log1p(max(0, correlated_asks)) + 2.0 * max(0.0, rubber_stamp_rate)
        )
        findings.append(
            PoisoningFinding(
                rank=0,
                file=file_path,
                line=idx + 1,
                surface=surface,
                rule_id=matched_rule.rule_id,
                severity=matched_rule.severity,
                score=score,
                redacted_excerpt=_sanitize_excerpt(line),
                correlated_repo_or_team=correlation_label,
                correlated_asks=correlated_asks,
                rubber_stamp_pct=round(rubber_stamp_rate * 100.0, 1),
                suggested_fix=matched_rule.suggested_fix,
            )
        )
    return findings


def _ecosystem_instruction_targets(home_dir: Path) -> list[Path]:
    raw = os.environ.get(ECOSYSTEM_INSTRUCTIONS_ENV)
    if raw is None:
        return [home_dir / rel for rel in ECOSYSTEM_INSTRUCTION_PATHS]
    return [Path(part).expanduser() for part in raw.split(":") if part.strip()]


def _installed_skill_roots(config_dir: Path, home_dir: Path) -> list[Path]:
    roots: list[Path] = []
    native_root = config_dir / "skills"
    if native_root.is_dir():
        roots.append(native_root)
    raw_extra = os.environ.get(_EXTRA_SKILL_ROOTS_ENV)
    if raw_extra is None:
        for subdir in _ECOSYSTEM_SKILL_SUBDIRS:
            cand = home_dir / subdir
            if cand.is_dir():
                roots.append(cand)
    else:
        for part in raw_extra.split(":"):
            if not part.strip():
                continue
            cand = Path(part).expanduser()
            if cand.is_dir():
                roots.append(cand)
    return roots


def _collect_scan_targets(
    config_dir: Path,
    history: AskHistorySummary,
    *,
    repo_path: str | None = None,
    team: str | None = None,
    cwd: str | None = None,
    home_dir: Path | None = None,
) -> list[_ScanTarget]:
    """Assemble bounded local guidance file targets across repos, global, teams, agents, skills."""

    home = (home_dir or Path.home()).expanduser()
    targets: list[_ScanTarget] = []
    team_filter_norm = team.strip().lower() if team and team.strip() else None

    # 1. Repositories
    repo_roots: list[Path] = []
    seen_repo_strs: set[str] = set()

    def _add_repo_root(raw_path: str | Path) -> None:
        p = Path(raw_path).expanduser()
        key = str(p)
        if key not in seen_repo_strs and p.is_dir():
            seen_repo_strs.add(key)
            repo_roots.append(p)

    if repo_path:
        explicit = Path(repo_path).expanduser()
        git_root = _find_git_repo_root(str(explicit.resolve(strict=False)))
        _add_repo_root(explicit)
        if git_root and Path(git_root) != explicit:
            _add_repo_root(git_root)
    else:
        if cwd:
            cwd_git = _find_git_repo_root(str(Path(cwd).expanduser().resolve(strict=False)))
            _add_repo_root(cwd_git or cwd)
        for observed in history.observed_repo_roots[:MAX_REPO_ROOTS]:
            _add_repo_root(observed)

    for repo_root in repo_roots:
        repo_str = str(repo_root)
        for rel in _REPO_GUIDANCE_PATHS:
            targets.append(
                _ScanTarget(
                    path=repo_root / rel,
                    root=repo_root,
                    surface="repo",
                    correlation_key=repo_str,
                )
            )
        # Immediate or observed session cwd subdirectories inside this repo root.
        observed_cwds = list(history.observed_cwds_by_repo.get(repo_str, ()))
        if cwd:
            try:
                cwd_p = Path(cwd).expanduser().resolve(strict=False)
                if cwd_p != repo_root.resolve(strict=False) and cwd_p.is_relative_to(
                    repo_root.resolve(strict=False)
                ):
                    observed_cwds.append(str(cwd_p))
            except (OSError, ValueError):
                pass
        for sub_cwd in sorted(set(observed_cwds)):
            sub_p = Path(sub_cwd)
            try:
                sub_p.relative_to(repo_root)
            except ValueError:
                continue
            for rel in _SUBDIR_GUIDANCE_PATHS:
                targets.append(
                    _ScanTarget(
                        path=sub_p / rel,
                        root=repo_root,
                        surface="repo",
                        correlation_key=repo_str,
                    )
                )

    # 2. User global instructions
    for eco_path in _ecosystem_instruction_targets(home):
        targets.append(
            _ScanTarget(
                path=eco_path,
                root=None,
                surface="global",
                correlation_key="overall",
            )
        )
    targets.append(
        _ScanTarget(
            path=config_dir / "system_prompt.md",
            root=config_dir,
            surface="global",
            correlation_key="overall",
        )
    )

    # 3. Installed teams
    teams_dir = config_dir / "teams"
    if teams_dir.is_dir():
        try:
            from local_operator.teams import TeamRegistry

            team_registry = TeamRegistry(config_dir)
            for tm in team_registry.list_teams():
                if team_filter_norm and (
                    tm.name.lower() != team_filter_norm and tm.id.lower() != team_filter_norm
                ):
                    continue
                t_dir = teams_dir / tm.id
                for rel in _TEAM_GUIDANCE_PATHS:
                    targets.append(
                        _ScanTarget(
                            path=t_dir / rel,
                            root=t_dir,
                            surface="team",
                            correlation_key=tm.name,
                        )
                    )
        except Exception:  # noqa: BLE001 — broken team metadata must not abort diagnosis
            logger.debug("ask_diagnosis could not enumerate teams in %s", config_dir, exc_info=True)

    # 4. Installed agents (initialize=False, migrate=False => strictly read-only)
    agents_dir = config_dir / "agents"
    if agents_dir.is_dir():
        try:
            from local_operator.agents import AgentRegistry

            agent_registry = AgentRegistry(config_dir, initialize=False, migrate=False)
            for ag in agent_registry.list_agents():
                a_dir = agent_registry.agent_dir(ag.id)
                targets.append(
                    _ScanTarget(
                        path=a_dir / "system_prompt.md",
                        root=a_dir,
                        surface="agent",
                        correlation_key=ag.name,
                    )
                )
        except Exception:  # noqa: BLE001 — broken agent metadata must not abort diagnosis
            logger.debug(
                "ask_diagnosis could not enumerate agents in %s", config_dir, exc_info=True
            )

    # 5. Installed skills (SKILL.md + up to MAX_SKILL_REFS references/*.md)
    skill_roots = _installed_skill_roots(config_dir, home)
    if skill_roots:
        try:
            from local_operator.skills.discovery import scan_skills_dir

            seen_skills: set[str] = set()
            for s_root in skill_roots:
                source_label = "native" if s_root == config_dir / "skills" else "ecosystem"
                for skill in scan_skills_dir(s_root, source=source_label, seen=seen_skills):
                    targets.append(
                        _ScanTarget(
                            path=skill.file_path,
                            root=skill.base_dir,
                            surface="skill",
                            correlation_key=skill.name,
                        )
                    )
                    refs_dir = skill.base_dir / "references"
                    if refs_dir.is_dir() and not refs_dir.is_symlink():
                        try:
                            ref_files = sorted(
                                p
                                for p in refs_dir.iterdir()
                                if p.suffix.lower() == ".md" and not p.is_symlink()
                            )[:MAX_SKILL_REFS]
                        except OSError:
                            ref_files = []
                        for ref_file in ref_files:
                            targets.append(
                                _ScanTarget(
                                    path=ref_file,
                                    root=skill.base_dir,
                                    surface="skill",
                                    correlation_key=skill.name,
                                )
                            )
        except Exception:  # noqa: BLE001 — broken skill metadata must not abort diagnosis
            logger.debug("ask_diagnosis could not enumerate skills", exc_info=True)

    return targets


def _correlation_stats(
    surface: SurfaceKind,
    correlation_key: str,
    history: AskHistorySummary,
) -> tuple[str, int, float]:
    if surface == "repo":
        bucket = history.by_repo.get(correlation_key)
        if bucket is not None:
            return correlation_key, bucket.friction_asks, bucket.rubber_stamp_rate
        # Also try resolved path match in case symlinked parent differed from stored string.
        try:
            norm = str(_normalize_dir_path(correlation_key))
            for k, b in history.by_repo.items():
                if str(_normalize_dir_path(k)) == norm:
                    return k, b.friction_asks, b.rubber_stamp_rate
        except OSError:
            pass
        return correlation_key, 0, 0.0
    if surface == "team":
        bucket = history.by_team.get(correlation_key)
        if bucket is None:
            for k, b in history.by_team.items():
                if k.lower() == correlation_key.lower():
                    bucket = b
                    break
        if bucket is not None:
            return bucket.name, bucket.friction_asks, bucket.rubber_stamp_rate
        return correlation_key, 0, 0.0
    if surface == "agent":
        bucket = history.by_agent.get(correlation_key)
        if bucket is not None:
            return bucket.name, bucket.friction_asks, bucket.rubber_stamp_rate
        return correlation_key, history.overall.friction_asks, history.overall.rubber_stamp_rate
    # global / skill correlate with overall non-legitimate ask pressure.
    return (
        correlation_key or "overall",
        history.overall.friction_asks,
        history.overall.rubber_stamp_rate,
    )


def scan_guidance_poisoning(
    config_dir: Path | str,
    history: AskHistorySummary,
    *,
    repo_path: str | None = None,
    team: str | None = None,
    cwd: str | None = None,
    home_dir: Path | None = None,
) -> tuple[list[PoisoningFinding], int]:
    """Scan local guidance surfaces and rank findings by ask-history correlation."""

    root = Path(config_dir)
    targets = _collect_scan_targets(
        root,
        history,
        repo_path=repo_path,
        team=team,
        cwd=cwd,
        home_dir=home_dir,
    )

    seen_inodes: set[tuple[int, int]] = set()
    files_scanned = 0
    raw_findings: list[PoisoningFinding] = []

    for target in targets:
        loaded = _read_safe_regular_text(target.path, root=target.root)
        if loaded is None:
            continue
        text, inode_key = loaded
        if inode_key in seen_inodes:
            continue
        seen_inodes.add(inode_key)
        files_scanned += 1

        corr_label, corr_asks, corr_rate = _correlation_stats(
            target.surface, target.correlation_key, history
        )
        raw_findings.extend(
            _scan_text_lines(
                text,
                file_path=str(target.path),
                surface=target.surface,
                correlation_label=corr_label,
                correlated_asks=corr_asks,
                rubber_stamp_rate=corr_rate,
            )
        )

    raw_findings.sort(key=lambda f: (-f.score, f.file, f.line, f.rule_id))
    ranked = [
        PoisoningFinding(
            rank=i,
            file=f.file,
            line=f.line,
            surface=f.surface,
            rule_id=f.rule_id,
            severity=f.severity,
            score=f.score,
            redacted_excerpt=f.redacted_excerpt,
            correlated_repo_or_team=f.correlated_repo_or_team,
            correlated_asks=f.correlated_asks,
            rubber_stamp_pct=f.rubber_stamp_pct,
            suggested_fix=f.suggested_fix,
        )
        for i, f in enumerate(raw_findings, start=1)
    ]
    return ranked, files_scanned


def diagnose_asks(
    config_dir: Path | str,
    *,
    days: int = DEFAULT_DAYS,
    repo_path: str | None = None,
    team: str | None = None,
    cwd: str | None = None,
    max_findings: int = DEFAULT_MAX_FINDINGS,
    now_ms_val: int | None = None,
    home_dir: Path | None = None,
) -> AskDiagnosisReport:
    """Run Part A (ask history) + Part B (guidance scan) completely locally."""

    days_val = _validate_days(days)
    if (
        isinstance(max_findings, bool)
        or not isinstance(max_findings, int)
        or not (1 <= max_findings <= MAX_FINDINGS_LIMIT)
    ):
        raise ValueError(f"max_findings must be an integer between 1 and {MAX_FINDINGS_LIMIT}")

    resolved_cwd = cwd if cwd is not None else os.getcwd()
    history = analyze_ask_history(
        config_dir,
        days=days_val,
        now_ms_val=now_ms_val,
        repo_path=repo_path,
        team=team,
    )
    all_findings, files_scanned = scan_guidance_poisoning(
        config_dir,
        history,
        repo_path=repo_path,
        team=team,
        cwd=resolved_cwd,
        home_dir=home_dir,
    )
    return AskDiagnosisReport(
        days=days_val,
        sessions_scanned=history.sessions_scanned,
        sessions_with_asks=history.sessions_with_asks,
        files_scanned=files_scanned,
        history=history,
        findings=all_findings[:max_findings],
        total_findings=len(all_findings),
        repo_filter=repo_path,
        team_filter=team,
    )


# ---------------------------------------------------------------------------
# Model-facing Markdown formatter (capped <= 6 KiB for guard_tool.py)
# ---------------------------------------------------------------------------


def _truncate_utf8_lines(lines: Iterable[str], max_bytes: int) -> str:
    """Join lines without exceeding ``max_bytes`` UTF-8 bytes; append truncation notice if cut."""

    notice = (
        "... [truncated to fit 6 KiB diagnostic cap; narrow with repo_path "
        "or run lop guard diagnose-asks]"
    )
    notice_bytes = len(notice.encode("utf-8")) + 1
    out: list[str] = []
    used = 0
    truncated = False

    for line in lines:
        line_bytes = len(line.encode("utf-8")) + (1 if out else 0)
        if used + line_bytes > max_bytes:
            truncated = True
            break
        out.append(line)
        used += line_bytes

    if not truncated:
        return "\n".join(out)

    while out and used + notice_bytes > max_bytes:
        popped = out.pop()
        used -= len(popped.encode("utf-8")) + (1 if out else 0)
    if len(notice.encode("utf-8")) <= max_bytes:
        out.append(notice)
    return "\n".join(out)


def format_diagnosis_markdown(
    report: AskDiagnosisReport,
    *,
    max_bytes: int = MAX_TOOL_MARKDOWN_BYTES,
    max_findings: int = DEFAULT_MAX_FINDINGS,
    max_buckets: int = 10,
) -> str:
    """Render a bounded, redacted model-facing markdown summary (<= 6 KiB)."""

    ov = report.history.overall
    lines: list[str] = [
        UNTRUSTED_DATA_HEADER,
        "",
        f"## Local Ask & Guidance Diagnostic (last {report.days}d)",
        (
            f"- Sessions scanned: {report.sessions_scanned} "
            f"({report.sessions_with_asks} with asks) | "
            f"Guidance files scanned: {report.files_scanned}"
        ),
        (
            f"- Asks: {ov.total_asks} total | {ov.legitimate_gates} legitimate gates excluded "
            f"({ov.secret_asks_excluded} secret redacted) | "
            f"{ov.non_legitimate_asks} non-legitimate | {ov.friction_asks} friction"
        ),
        (
            f"- Friction breakdown: option-0/recommended rubber-stamps {ov.rubber_stamp_pct:.1f}% "
            f"({ov.rubber_stamp_count}/{ov.single_select_answered}), passive confirms "
            f"{ov.passive_confirm_pct:.1f}% ({ov.passive_confirm_count}), pushbacks "
            f"{ov.pushback_count}, command/QA offloads {ov.command_offload_count}"
        ),
        (
            f"- Operator wait (non-legitimate answered): total "
            f"{format_human_duration_ms(ov.total_wait_ms)}, median "
            f"{format_human_duration_ms(ov.median_wait_ms)}"
        ),
    ]

    repos = report.history.sorted_repos()[:max_buckets]
    if repos:
        lines.append("")
        lines.append("### Top Repositories / Workspaces")
        for b in repos:
            lines.append(
                f"- {json.dumps(b.name, ensure_ascii=False)}: "
                f"{b.friction_asks} friction / {b.total_asks} total asks, "
                f"rubber-stamp {b.rubber_stamp_pct:.1f}%, "
                f"wait {format_human_duration_ms(b.total_wait_ms)}"
            )

    teams = report.history.sorted_teams()[:max_buckets]
    if teams:
        lines.append("")
        lines.append("### Top Teams")
        for b in teams:
            lines.append(
                f"- {json.dumps(b.name, ensure_ascii=False)}: "
                f"{b.friction_asks} friction / {b.total_asks} total asks, "
                f"rubber-stamp {b.rubber_stamp_pct:.1f}%, "
                f"wait {format_human_duration_ms(b.total_wait_ms)}"
            )

    lines.append("")
    shown_findings = report.findings[:max_findings]
    lines.append(f"### Ranked Guidance Findings ({len(shown_findings)} of {report.total_findings})")
    if not shown_findings:
        lines.append("- No poisoning instructions matched the scanned local guidance files.")
    else:
        for f in shown_findings:
            corr_q = json.dumps(f.correlated_repo_or_team, ensure_ascii=False)
            lines.append(
                f"{f.rank}. [{f.severity.upper()}] {f.file}:{f.line} "
                f"({f.surface}, {f.rule_id}, corr={corr_q}, "
                f"asks={f.correlated_asks}, rubber_stamp={f.rubber_stamp_pct:.1f}%)"
            )
            lines.append(f"   Excerpt: {json.dumps(f.redacted_excerpt, ensure_ascii=False)}")
            lines.append(f"   Fix: {f.suggested_fix}")

    lines.extend(
        [
            "",
            "### Non-Destructive Edit Checklist",
            (
                "- Remove stale human-PR-review, manual-deploy, passive-confirm, or "
                "per-step ask lines from the ranked files above."
            ),
            (
                "- Preserve explicit holds for destructive/irreversible actions, "
                "secret writes, 2FA/CAPTCHA, and unapproved C3-C5/RFC launches."
            ),
        ]
    )
    return _truncate_utf8_lines(lines, max_bytes=max_bytes)


__all__ = [
    "AskBucketStats",
    "AskDiagnosisReport",
    "AskHistorySummary",
    "DEFAULT_DAYS",
    "DEFAULT_MAX_FINDINGS",
    "MAX_DAYS",
    "MAX_EXCERPT_CHARS",
    "MAX_FINDINGS_LIMIT",
    "MAX_SCAN_BYTES",
    "MAX_SESSIONS_SCANNED",
    "MAX_TOOL_MARKDOWN_BYTES",
    "MAX_WAIT_MS",
    "MIN_DAYS",
    "PoisoningFinding",
    "SECRET_ASK_PLACEHOLDER",
    "SurfaceKind",
    "UNTRUSTED_DATA_HEADER",
    "analyze_ask_history",
    "diagnose_asks",
    "format_diagnosis_markdown",
    "format_human_duration_ms",
    "scan_guidance_poisoning",
]
