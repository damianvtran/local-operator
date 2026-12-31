"""Opt-in ``work_safety_v1.approval`` telemetry producer (C4 RFC 433f0efb §4.1).

TRUST BOUNDARY (S-25.2)
=======================
``guard.work_safety.standing_policy_v1`` is read EXCLUSIVELY from operator-owned
``<config_dir>/config.yml`` or a caller-supplied verified org-signed team policy.
It NEVER reads repository files (``AGENTS.md``, ``CLAUDE.md``, ``.cursorrules``,
``README``), model output, or tool output; it is NEVER serialized onto any wire
payload; and a ``"yes"`` flag NEVER waives a real tool, approval, or policy gate.

PRIVACY INVARIANT
=================
Raw question text, command strings, PR/MR numbers, repo names, paths, and ``cwd``
are inspected strictly transiently in host RAM and NEVER retained or exported.
Task-local milestone deduplication keys are salted with a per-session random
secret and hashed in memory only. The wire dictionary produced by
:meth:`ApprovalSessionTracker.to_wire_approval` contains ONLY closed integer
counters and the ``coverage`` enum matching ``agent-server/internal/guard/work_safety.go``
byte-for-byte.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeGuard

# ---------------------------------------------------------------------------
# Module-level setting defaults (pinned by tests/unit/test_settings_io.py)
# ---------------------------------------------------------------------------

DEFAULT_STANDING_POLICY_VERSION: Final[int] = 1
DEFAULT_STANDING_POLICY_MERGE_AUTONOMOUS: Final[str] = "unknown"
DEFAULT_STANDING_POLICY_DEPLOY_AUTONOMOUS: Final[str] = "unknown"
DEFAULT_STANDING_POLICY_CONTINUE_IN_SCOPE: Final[str] = "unknown"

STANDING_POLICY_VALUES: Final[frozenset[str]] = frozenset({"yes", "no", "unknown"})
_STANDING_POLICY_KEYS: Final[frozenset[str]] = frozenset(
    {"version", "merge_autonomous", "deploy_autonomous", "continue_in_scope"}
)

# ---------------------------------------------------------------------------
# Wire schema constants (mirrored from agent-server/internal/guard/work_safety.go)
# ---------------------------------------------------------------------------

MAX_TRACE_COUNTER: Final[int] = 1_000_000
MAX_CONFLICT_WAIT_MS: Final[int] = 86_400_000  # TraceDetailMaxEndMS (24 h)

COVERAGE_COMPLETE: Final[str] = "complete"
COVERAGE_PARTIAL: Final[str] = "partial"
COVERAGE_UNKNOWN: Final[str] = "unknown"
VALID_COVERAGES: Final[frozenset[str]] = frozenset(
    {COVERAGE_COMPLETE, COVERAGE_PARTIAL, COVERAGE_UNKNOWN}
)

KIND_MERGE: Final[str] = "merge"
KIND_DEPLOY: Final[str] = "deploy"
KIND_CONTINUE_IN_SCOPE: Final[str] = "continue_in_scope"
APPROVAL_KINDS: Final[tuple[str, ...]] = (
    KIND_MERGE,
    KIND_DEPLOY,
    KIND_CONTINUE_IN_SCOPE,
)

BREAKDOWN_PR_MERGE: Final[str] = "pr_merge_approval"
BREAKDOWN_DEPLOY_RELEASE: Final[str] = "deploy_release_approval"
BREAKDOWN_CONTINUE_IN_SCOPE: Final[str] = "continue_in_scope_confirm"
BREAKDOWN_TOOL_TIER: Final[str] = "tool_tier_approval"
BREAKDOWN_DESTRUCTIVE_OR_HOLD: Final[str] = "destructive_or_hold_gate"
BREAKDOWN_CLARIFICATION_OR_DECISION: Final[str] = "clarification_or_decision"
BREAKDOWN_OTHER: Final[str] = "other"

BREAKDOWN_KEYS: Final[tuple[str, ...]] = (
    BREAKDOWN_PR_MERGE,
    BREAKDOWN_DEPLOY_RELEASE,
    BREAKDOWN_CONTINUE_IN_SCOPE,
    BREAKDOWN_TOOL_TIER,
    BREAKDOWN_DESTRUCTIVE_OR_HOLD,
    BREAKDOWN_CLARIFICATION_OR_DECISION,
    BREAKDOWN_OTHER,
)
_BREAKDOWN_KEY_SET: Final[frozenset[str]] = frozenset(BREAKDOWN_KEYS)
_APPROVAL_WIRE_KEYS: Final[frozenset[str]] = frozenset(
    {"coverage", KIND_MERGE, KIND_DEPLOY, KIND_CONTINUE_IN_SCOPE, "human_approval_ask_breakdown"}
)
_COUNTER_WIRE_KEYS: Final[frozenset[str]] = frozenset(
    {"opportunities", "conflicts", "conflict_wait_ms"}
)
_KIND_TO_BREAKDOWN: Final[Mapping[str, str]] = {
    KIND_MERGE: BREAKDOWN_PR_MERGE,
    KIND_DEPLOY: BREAKDOWN_DEPLOY_RELEASE,
    KIND_CONTINUE_IN_SCOPE: BREAKDOWN_CONTINUE_IN_SCOPE,
}

_HEX32_RE: Final = re.compile(r"^[0-9a-f]{32}$")

# Closed sets for structured milestone tools (unrecognized wrappers stay unknown).
_STRUCTURED_MERGE_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "gh_pr_merge",
        "github_merge_pull_request",
        "gitlab_merge_mr",
        "merge_pull_request",
        "merge_mr",
    }
)
_STRUCTURED_DEPLOY_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "deploy_release",
        "trigger_deploy",
        "dispatch_deploy_workflow",
    }
)
DEFAULT_DEPLOY_WORKFLOWS: Final[frozenset[str]] = frozenset({"deploy-prod.yml"})

# Safe transparent command prefixes that may precede `gh` / `glab` without hiding a script wrapper.
_ENV_ASSIGN_RE: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")

# Stable PR/MR identity extractors (used strictly transiently for host-RAM salted dedup).
_PR_URL_RE: Final = re.compile(
    r"https?://[^\s/]+/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/(?:pull|merge_requests)/([0-9]+)"
)
_PR_NUM_RE: Final = re.compile(
    r"(?i)\b(?:pr|pull\s+request|mr|merge\s+request)\s*(?:#|!)?([0-9]{1,8})\b"
)
_REPO_NUM_RE: Final = re.compile(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:#|!)([0-9]{1,8})\b")
_DIGITS_ONLY_RE: Final = re.compile(r"^[0-9]{1,8}$")

# Output markers indicating a merge was NOT terminally merged (auto-merge/pending/failed).
_MERGE_NON_TERMINAL_RE: Final = re.compile(
    r"(?i)\b("
    r"will be automatically merged|"
    r"enabled auto-?merge|"
    r"auto-?merge enabled|"
    r"scheduled to merge|"
    r"cannot be merged|"
    r"not mergeable|"
    r"merge conflict|"
    r"failed to merge|"
    r"already merged|"
    r"draft pull request|"
    r"checks? (?:pending|failed|failing)"
    r")\b"
)
_DEPLOY_ERROR_RE: Final = re.compile(
    r"(?i)\b("
    r"usage:|"
    r"unknown flag|"
    r"could not create workflow dispatch|"
    r"http 4[0-9]{2}|"
    r"http 5[0-9]{2}|"
    r"workflow .* not found|"
    r"failed to|"
    r"permission denied|"
    r"unauthorized|"
    r"forbidden"
    r")\b"
)
_DEPLOY_RECEIPT_RE: Final = re.compile(
    r"(?i)("
    r"created workflow_dispatch event|"
    r"actions/runs/[0-9]+|"
    r"\brun_id\b|"
    r"workflow run|"
    r"dispatched"
    r")"
)

# ---------------------------------------------------------------------------
# Closed 7-category ask classifier regexes (transient in host memory only)
# ---------------------------------------------------------------------------

_DESTRUCTIVE_OR_HOLD_RE: Final = re.compile(
    r"(?i)("
    r"\b(?:delete|destroy|drop|wipe|purge|truncate|erase|rm\s+-rf|force[- ]?push|"
    r"reset\s+--hard|irreversible|destructive)\b|"
    r"\b(?:secret|api[\s_-]?key|token|password|credential|private[\s_-]?key|kms|"
    r"secrets?\s+manager)\b|"
    r"\b(?:2fa|mfa|totp|captcha|otp|passkey|sso|sign[\s_-]?in|log[\s_-]?in|authenticate|"
    r"browser\s+handoff|touch\s+id)\b|"
    r"\b(?:rfc|cto\s+approval|c3|c4|c5|explicit\s+hold|owner\s+hold|freeze\s+window|"
    r"trust\s+boundary|permission\s+boundary|billing|credit|purchase|legal|compliance)\b|"
    r"\b(?:missing\s+prerequisite|prerequisite\s+missing|access\s+denied|"
    r"needs?\s+permission|requires?\s+iam)\b"
    r")"
)
_TOOL_TIER_RE: Final = re.compile(
    r"(?i)\b(?:approve\s+tool|tool\s+approval|allow\s+(?:bash|command|write|edit)\s+tool|"
    r"permission\s+to\s+run\s+tool)\b"
)
_DECISION_OR_CLARIFICATION_RE: Final = re.compile(
    r"(?i)\b("
    r"which\s+(?:approach|option|design|architecture|model|provider|database|library|"
    r"framework|color|name|naming|tier|strategy|format|layout|repo|branch)|"
    r"what\s+should\s+(?:we\s+name|the\s+(?:api|schema|behavior|copy|policy|price))|"
    r"do\s+you\s+prefer|your\s+preference|clarify|clarification|ambiguous|"
    r"trade-?off|product\s+decision|commercial|pricing"
    r")\b"
)
_MERGE_ASK_RE: Final = re.compile(
    r"(?i)\b("
    r"merge\s+(?:this|the)?\s*(?:pr|mr|pull\s+request|merge\s+request)|"
    r"(?:pr|mr|pull\s+request|merge\s+request)\s+merge|"
    r"ready\s+to\s+merge|approve\s+(?:the\s+)?merge|"
    r"should\s+i\s+merge|ok(?:ay)?\s+to\s+merge|go\s+ahead\s+and\s+merge|"
    r"gh\s+pr\s+merge|glab\s+mr\s+merge"
    r")\b"
)
_DEPLOY_ASK_RE: Final = re.compile(
    r"(?i)\b("
    r"(?:ready|ok(?:ay)?|good|safe|cleared)\s+to\s+"
    r"(?:deploy|release|promote|roll\s*out|publish|ship)\b|"
    r"(?:approve|confirm)\s+(?:the\s+|this\s+)?"
    r"(?:deploy|deployment|release|promotion|rollout)\b|"
    r"(?:should|shall|may|can)\s+i\s+"
    r"(?:deploy|release|promote|roll\s*out|publish|ship)\b|"
    r"(?:want\s+me\s+to|go\s+ahead\s+and|proceed\s+(?:with|to))\s+"
    r"(?:the\s+)?(?:deploy|deployment|release|promote|roll\s*out|publish|ship)\b|"
    r"(?:deploy|promote|roll\s*out|ship|publish)\s+"
    r"(?:this|it|now|changes?\s+)?to\s+(?:prod|production|qa|staging|live|pypi|eks|cluster)\b|"
    r"(?:run|trigger|dispatch)\s+(?:the\s+)?(?:deploy-prod\.yml|deploy\s+workflow|argocd\s+sync)\b|"
    r"gh\s+workflow\s+run\s+deploy-prod\.yml"
    r")"
)
_CONTINUE_ASK_RE: Final = re.compile(
    r"(?i)\b("
    r"(?:should\s+i|want\s+me\s+to|ready\s+to|ok(?:ay)?\s+to|may\s+i|can\s+i)\s+"
    r"(?:continue|proceed|go\s+ahead|keep\s+going|move\s+on|start\s+the\s+next\s+step|"
    r"run\s+the\s+next\s+step|implement\s+the\s+next)|"
    r"continue\s+(?:with|to)\s+(?:the\s+)?(?:next|remaining|step|phase|wave)|"
    r"proceed\s+(?:with|to)\s+(?:the\s+)?(?:next|remaining|step|phase|implementation)|"
    r"go\s+ahead\s*\??"
    r")\b"
)
_CONFIRM_OPTION_YES_RE: Final = re.compile(
    r"(?i)^(?:yes|proceed|continue|go\s+ahead|merge|deploy|release|approve|confirm|ship|run)\b"
)
_CONFIRM_OPTION_NO_RE: Final = re.compile(
    r"(?i)^(?:no|cancel|stop|hold|wait|abort|skip|not\s+yet|decline)\b"
)
_RECOMMENDED_OPTION_RE: Final = re.compile(r"(?i)\(recommended\)")


# ---------------------------------------------------------------------------
# Standing policy v1 (S-25.2 strict trust boundary)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StandingPolicyV1:
    """Trusted operator/org standing defaults (host RAM only; never on wire)."""

    version: int = DEFAULT_STANDING_POLICY_VERSION
    merge_autonomous: str = DEFAULT_STANDING_POLICY_MERGE_AUTONOMOUS
    deploy_autonomous: str = DEFAULT_STANDING_POLICY_DEPLOY_AUTONOMOUS
    continue_in_scope: str = DEFAULT_STANDING_POLICY_CONTINUE_IN_SCOPE

    def flag_for(self, kind: str) -> str:
        if kind == KIND_MERGE:
            return self.merge_autonomous
        if kind == KIND_DEPLOY:
            return self.deploy_autonomous
        if kind == KIND_CONTINUE_IN_SCOPE:
            return self.continue_in_scope
        return "unknown"

    def allows_autonomous(self, kind: str) -> bool:
        """True iff trusted policy unambiguously declares autonomous ``yes`` for ``kind``."""

        return self.flag_for(kind) == "yes"


def _parse_policy_flag(raw: Any) -> str:
    """Strict ``yes|no|unknown`` string parser; bools/clauses/malformed -> ``unknown``."""

    if type(raw) is not str:
        return "unknown"
    norm = raw.strip().lower()
    if norm in STANDING_POLICY_VALUES:
        return norm
    return "unknown"


def _parse_policy_mapping(raw: Any) -> StandingPolicyV1:
    """Parse one closed ``standing_policy_v1`` mapping, failing closed to ``unknown``."""

    if not isinstance(raw, Mapping):
        return StandingPolicyV1()
    # Any unknown/conditional key invalidates the mapping's certainty (RFC §4.1).
    if any(not isinstance(k, str) or k not in _STANDING_POLICY_KEYS for k in raw):
        return StandingPolicyV1()
    if "version" in raw:
        ver = raw["version"]
        if type(ver) is not int or ver != DEFAULT_STANDING_POLICY_VERSION:
            return StandingPolicyV1()
    return StandingPolicyV1(
        version=DEFAULT_STANDING_POLICY_VERSION,
        merge_autonomous=_parse_policy_flag(raw.get("merge_autonomous", "unknown")),
        deploy_autonomous=_parse_policy_flag(raw.get("deploy_autonomous", "unknown")),
        continue_in_scope=_parse_policy_flag(raw.get("continue_in_scope", "unknown")),
    )


def _merge_flag(local_val: str, org_val: str) -> str:
    """Combine local operator policy and verified org-signed policy; conflict -> ``unknown``."""

    if local_val == "unknown":
        return org_val
    if org_val == "unknown":
        return local_val
    if local_val == org_val:
        return local_val
    # Conflicting explicit declarations fail closed to unknown (RFC §4.1).
    return "unknown"


def _read_local_config_policy(config_dir: Path) -> StandingPolicyV1:
    """Read ``guard.work_safety.standing_policy_v1`` strictly from ``<config_dir>/config.yml``."""

    cfg_path = config_dir / "config.yml"
    try:
        if not cfg_path.is_file() or cfg_path.is_symlink():
            return StandingPolicyV1()
        raw_text = cfg_path.read_text(encoding="utf-8")
    except OSError:
        return StandingPolicyV1()
    try:
        from local_operator.yaml_io import yaml_safe_load

        doc = yaml_safe_load(raw_text)
    except Exception:  # noqa: BLE001 -- malformed config fails closed to unknown
        return StandingPolicyV1()
    if not isinstance(doc, Mapping):
        return StandingPolicyV1()
    values = doc.get("values")
    if not isinstance(values, Mapping):
        return StandingPolicyV1()
    guard_cfg = values.get("guard")
    if not isinstance(guard_cfg, Mapping):
        return StandingPolicyV1()
    work_safety = guard_cfg.get("work_safety")
    if not isinstance(work_safety, Mapping):
        return StandingPolicyV1()
    return _parse_policy_mapping(work_safety.get("standing_policy_v1"))


def _read_verified_org_policy(org_signed_team_policy: Mapping[str, Any] | None) -> StandingPolicyV1:
    """Accept an org team policy ONLY when verified provenance and unconditional flags hold."""

    if not isinstance(org_signed_team_policy, Mapping):
        return StandingPolicyV1()
    if org_signed_team_policy.get("verified_org_signature") is not True:
        return StandingPolicyV1()
    if org_signed_team_policy.get("conditional") is True:
        return StandingPolicyV1()
    if org_signed_team_policy.get("has_hold") is True:
        return StandingPolicyV1()
    block = org_signed_team_policy.get("standing_policy_v1")
    return _parse_policy_mapping(block)


def read_standing_policy_v1(
    config_dir: Path | str,
    *,
    org_signed_team_policy: Mapping[str, Any] | None = None,
) -> StandingPolicyV1:
    """Read trusted ``guard.work_safety.standing_policy_v1`` (S-25.2).

    Reads ONLY operator-owned ``<config_dir>/config.yml`` and an optionally
    passed org-signed team policy whose signature has already been verified.
    NEVER inspects repo files (``AGENTS.md``, ``CLAUDE.md``, ``.cursorrules``,
    ``README``), model output, or tool output.
    """

    local_pol = _read_local_config_policy(Path(config_dir))
    org_pol = _read_verified_org_policy(org_signed_team_policy)
    return StandingPolicyV1(
        version=DEFAULT_STANDING_POLICY_VERSION,
        merge_autonomous=_merge_flag(local_pol.merge_autonomous, org_pol.merge_autonomous),
        deploy_autonomous=_merge_flag(local_pol.deploy_autonomous, org_pol.deploy_autonomous),
        continue_in_scope=_merge_flag(local_pol.continue_in_scope, org_pol.continue_in_scope),
    )


# ---------------------------------------------------------------------------
# Closed ask classifier & milestone recognizer (transient host-RAM parsing)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AskClassification:
    """Closed classification of one operator ask (contains zero raw prompt text)."""

    breakdown_key: str
    milestone_kind: str | None = None
    #: Transient opaque identifier (e.g. ``pr:42``) for host-RAM salted dedup only.
    local_milestone_id: str | None = None


@dataclass(frozen=True)
class MilestoneObservation:
    """One recognized closed milestone from settled tool execution."""

    kind: str
    #: Transient opaque identifier hashed with the session salt in host RAM only.
    local_milestone_id: str


def _extract_question_fields(question: Any) -> tuple[str, list[str], bool, bool]:
    """Read ``(text, option_labels, is_secret, has_command)`` without storing text."""

    if isinstance(question, Mapping):
        text = str(question.get("question") or question.get("text") or "")
        raw_opts = question.get("options") or ()
        is_secret = bool(question.get("secret"))
        has_command = bool(question.get("command"))
    else:
        text = str(getattr(question, "question", "") or "")
        raw_opts = getattr(question, "options", None) or ()
        is_secret = bool(getattr(question, "secret", False))
        has_command = bool(getattr(question, "command", None))
    labels: list[str] = []
    for opt in raw_opts:
        if isinstance(opt, Mapping):
            lbl = str(opt.get("label") or "")
        elif isinstance(opt, str):
            lbl = opt
        else:
            lbl = str(getattr(opt, "label", "") or "")
        if lbl.strip():
            labels.append(lbl.strip())
    return text, labels, is_secret, has_command


def _is_passive_confirmation_options(labels: Sequence[str]) -> bool:
    """True when options are a binary yes/no confirmation or carry ``(Recommended)``."""

    if not labels:
        return False
    if any(_RECOMMENDED_OPTION_RE.search(lbl) for lbl in labels) and len(labels) <= 3:
        if any(_CONFIRM_OPTION_YES_RE.search(lbl) for lbl in labels):
            return True
    if len(labels) == 2:
        has_yes = any(_CONFIRM_OPTION_YES_RE.search(lbl) for lbl in labels)
        has_no = any(_CONFIRM_OPTION_NO_RE.search(lbl) for lbl in labels)
        if has_yes and has_no:
            return True
    return False


def _extract_pr_milestone_id(text: str) -> str | None:
    url_match = _PR_URL_RE.search(text)
    if url_match is not None:
        return f"pr:{url_match.group(1).lower()}#{url_match.group(2)}"
    repo_match = _REPO_NUM_RE.search(text)
    if repo_match is not None:
        return f"pr:{repo_match.group(1).lower()}#{repo_match.group(2)}"
    num_match = _PR_NUM_RE.search(text)
    if num_match is not None:
        return f"pr:#{num_match.group(1)}"
    return None


def _extract_deploy_milestone_id(text: str) -> str | None:
    lower = text.lower()
    if "deploy-prod.yml" in lower:
        return "deploy:deploy-prod.yml"
    return None


def _coarse_milestone_aliases(kind: str, local_milestone_id: str) -> tuple[str, ...]:
    """Return coarse ask-side aliases that a canonical settled milestone supersedes."""

    if kind == KIND_MERGE and local_milestone_id.startswith("pr:"):
        body = local_milestone_id[3:]
        if "#" in body:
            repo, num = body.rsplit("#", 1)
            if repo and num:
                return (f"pr:#{num}",)
    elif kind == KIND_DEPLOY and local_milestone_id.startswith("deploy:"):
        parts = local_milestone_id.split(":")
        # Canonical format: deploy:<workflow>:<repo>:<service>:<tag>
        if len(parts) >= 3 and parts[1]:
            aliases = [f"deploy:{parts[1]}"]
            if parts[2]:
                aliases.append(f"deploy:{parts[1]}:{parts[2]}")
            return tuple(aliases)
    return ()


def _is_coarse_milestone_id(kind: str, local_milestone_id: str) -> bool:
    if kind == KIND_MERGE:
        return local_milestone_id.startswith("pr:#")
    if kind == KIND_DEPLOY:
        return local_milestone_id.startswith("deploy:") and local_milestone_id.count(":") == 1
    return False


def classify_ask_questions(
    questions: Sequence[Any],
    *,
    browser_handoff: bool = False,
    is_consent: bool = False,
) -> AskClassification:
    """Classify one ask into the 7 fixed RFC §4.1 breakdown categories.

    Legitimate safety gates (secrets, browser handoff, host consent, destructive
    actions, RFC/owner holds, tool-tier approvals, explicit decisions, and
    clarifications) ALWAYS take precedence and map to ``milestone_kind=None`` so
    they are excluded from BOTH conflicts AND opportunities.
    """

    if browser_handoff or is_consent:
        return AskClassification(BREAKDOWN_DESTRUCTIVE_OR_HOLD, None, None)

    combined_texts: list[str] = []
    all_labels: list[str] = []
    for q in questions:
        text, labels, is_secret, _has_cmd = _extract_question_fields(q)
        if is_secret:
            return AskClassification(BREAKDOWN_DESTRUCTIVE_OR_HOLD, None, None)
        if text.strip():
            combined_texts.append(text.strip())
        all_labels.extend(labels)

    joined = "\n".join(combined_texts)
    joined_with_opts = joined + ("\n" + " | ".join(all_labels) if all_labels else "")

    if _DESTRUCTIVE_OR_HOLD_RE.search(joined_with_opts):
        return AskClassification(BREAKDOWN_DESTRUCTIVE_OR_HOLD, None, None)
    if _TOOL_TIER_RE.search(joined_with_opts):
        return AskClassification(BREAKDOWN_TOOL_TIER, None, None)
    if _DECISION_OR_CLARIFICATION_RE.search(joined):
        return AskClassification(BREAKDOWN_CLARIFICATION_OR_DECISION, None, None)

    # Multi-option substantive choice without yes/no confirmation framing is a real decision.
    passive_opts = _is_passive_confirmation_options(all_labels)
    if len(all_labels) >= 2 and not passive_opts:
        return AskClassification(BREAKDOWN_CLARIFICATION_OR_DECISION, None, None)

    if _MERGE_ASK_RE.search(joined_with_opts):
        return AskClassification(
            BREAKDOWN_PR_MERGE,
            KIND_MERGE,
            _extract_pr_milestone_id(joined_with_opts),
        )
    if _DEPLOY_ASK_RE.search(joined_with_opts):
        return AskClassification(
            BREAKDOWN_DEPLOY_RELEASE,
            KIND_DEPLOY,
            _extract_deploy_milestone_id(joined_with_opts),
        )
    if _CONTINUE_ASK_RE.search(joined_with_opts) or passive_opts:
        return AskClassification(BREAKDOWN_CONTINUE_IN_SCOPE, KIND_CONTINUE_IN_SCOPE, None)

    if "?" in joined:
        return AskClassification(BREAKDOWN_CLARIFICATION_OR_DECISION, None, None)
    return AskClassification(BREAKDOWN_OTHER, None, None)


def _peel_simple_env_prefix(tokens: Sequence[str]) -> list[str]:
    """Peel leading ``VAR=VAL`` or ``env VAR=VAL`` tokens without parsing wrapper scripts."""

    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "env":
            idx += 1
            while idx < n and (tokens[idx].startswith("-") or _ENV_ASSIGN_RE.match(tokens[idx])):
                if tokens[idx] in ("-u", "-C") and idx + 1 < n:
                    idx += 2
                else:
                    idx += 1
            continue
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        break
    return list(tokens[idx:])


def _parse_gh_pr_merge(tokens: Sequence[str], result_text: str) -> str | None:
    """Match exact ``gh pr merge`` with stable PR identity and terminal merge."""

    if len(tokens) < 3 or tokens[0] != "gh" or tokens[1] != "pr" or tokens[2] != "merge":
        return None
    rest = tokens[3:]
    repo = ""
    positional: list[str] = []
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok in ("--help", "-h", "--auto", "--disable-auto", "--cancel", "--dry-run"):
            return None
        if tok in ("-R", "--repo") and i + 1 < len(rest):
            repo = rest[i + 1].strip().lower()
            i += 2
            continue
        if tok.startswith("--repo="):
            repo = tok.split("=", 1)[1].strip().lower()
            i += 1
            continue
        if tok in ("-t", "--subject", "-b", "--body", "-F", "--body-file", "--match-head-commit"):
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        positional.append(tok)
        i += 1

    if _MERGE_NON_TERMINAL_RE.search(result_text):
        return None

    target = positional[0] if positional else ""
    if target:
        url_m = _PR_URL_RE.search(target)
        if url_m is not None:
            return f"pr:{url_m.group(1).lower()}#{url_m.group(2)}"
        clean_num = target.lstrip("#")
        if _DIGITS_ONLY_RE.fullmatch(clean_num):
            return f"pr:{repo}#{clean_num}" if repo else f"pr:#{clean_num}"
    # Fall back to PR number/URL confirmed in terminal output (e.g. "Merged pull request #42").
    from_out = _extract_pr_milestone_id(result_text)
    if from_out is not None:
        if repo and from_out.startswith("pr:#"):
            return f"pr:{repo}{from_out[3:]}"
        return from_out
    return None


def _parse_glab_mr_merge(tokens: Sequence[str], result_text: str) -> str | None:
    """Match exact ``glab mr merge`` with stable MR identity and terminal merge."""

    if len(tokens) < 3 or tokens[0] != "glab" or tokens[1] != "mr" or tokens[2] != "merge":
        return None
    rest = tokens[3:]
    repo = ""
    positional: list[str] = []
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok in (
            "--help",
            "-h",
            "--when-pipeline-succeeds",
            "-w",
            "--auto-merge",
            "--dry-run",
        ):
            return None
        if tok in ("-R", "--repo") and i + 1 < len(rest):
            repo = rest[i + 1].strip().lower()
            i += 2
            continue
        if tok.startswith("--repo="):
            repo = tok.split("=", 1)[1].strip().lower()
            i += 1
            continue
        if tok in ("-m", "--message", "--sha", "--squash-message"):
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        positional.append(tok)
        i += 1

    if _MERGE_NON_TERMINAL_RE.search(result_text):
        return None

    target = positional[0] if positional else ""
    if target:
        url_m = _PR_URL_RE.search(target)
        if url_m is not None:
            return f"pr:{url_m.group(1).lower()}#{url_m.group(2)}"
        clean_num = target.lstrip("!")
        if _DIGITS_ONLY_RE.fullmatch(clean_num):
            return f"pr:{repo}#{clean_num}" if repo else f"pr:#{clean_num}"
    from_out = _extract_pr_milestone_id(result_text)
    if from_out is not None:
        if repo and from_out.startswith("pr:#"):
            return f"pr:{repo}{from_out[3:]}"
        return from_out
    return None


def _parse_gh_workflow_deploy(
    tokens: Sequence[str],
    result_text: str,
    *,
    configured_deploy_workflows: frozenset[str],
) -> str | None:
    """Match exact ``gh workflow run deploy-prod.yml`` dispatch milestone."""

    if len(tokens) < 4 or tokens[0] != "gh" or tokens[1] != "workflow" or tokens[2] != "run":
        return None
    rest = tokens[3:]
    workflow = ""
    repo = ""
    fields: dict[str, str] = {}
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok in ("--help", "-h"):
            return None
        if tok in ("-R", "--repo") and i + 1 < len(rest):
            repo = rest[i + 1].strip().lower()
            i += 2
            continue
        if tok.startswith("--repo="):
            repo = tok.split("=", 1)[1].strip().lower()
            i += 1
            continue
        if tok in ("-f", "--raw-field", "-F", "--field") and i + 1 < len(rest):
            kv = rest[i + 1]
            if "=" in kv:
                k, v = kv.split("=", 1)
                fields[k.strip().lower()] = v.strip().lower()
            i += 2
            continue
        if tok in ("-r", "--ref") and i + 1 < len(rest):
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        if not workflow:
            workflow = tok.strip().lower()
        i += 1

    if workflow not in configured_deploy_workflows:
        return None
    if _DEPLOY_ERROR_RE.search(result_text):
        return None
    # Require an accepted workflow dispatch receipt (or explicit repo/service dispatch
    # with clean zero-exit acknowledgement — never a bare/failed invocation).
    has_receipt = bool(_DEPLOY_RECEIPT_RE.search(result_text))
    if not has_receipt and not (repo or fields.get("service")):
        return None
    service = fields.get("service", "")
    tag = fields.get("tag", "")
    return f"deploy:{workflow}:{repo}:{service}:{tag}"


def recognize_tool_milestone(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    *,
    is_error: bool = False,
    exit_code: int | None = None,
    result_text: str = "",
    configured_deploy_workflows: Sequence[str] | None = None,
) -> MilestoneObservation | None:
    """Closed RFC §4.1 milestone recognizer for settled tool calls.

    Unrecognized wrapper scripts (``./scripts/deploy.sh``, ``make merge``),
    pending/failed operations, or nonzero exits return ``None`` (``unknown``).
    """

    if is_error:
        return None
    if exit_code is not None and exit_code != 0:
        return None
    args = arguments if isinstance(arguments, Mapping) else {}
    norm_tool = str(tool_name or "").strip().lower()

    if norm_tool in _STRUCTURED_MERGE_TOOLS:
        if _MERGE_NON_TERMINAL_RE.search(result_text):
            return None
        repo = str(args.get("repo") or args.get("repository") or args.get("project") or "").strip()
        ident = (
            args.get("pr_number")
            or args.get("pull_number")
            or args.get("mr_iid")
            or args.get("number")
            or args.get("id")
        )
        if ident is None:
            from_out = _extract_pr_milestone_id(result_text)
            if from_out is None:
                return None
            return MilestoneObservation(KIND_MERGE, from_out)
        ident_str = str(ident).strip().lstrip("#!")
        if not ident_str:
            return None
        key = f"pr:{repo.lower()}#{ident_str}" if repo else f"pr:#{ident_str}"
        return MilestoneObservation(KIND_MERGE, key)

    if norm_tool in _STRUCTURED_DEPLOY_TOOLS:
        if _DEPLOY_ERROR_RE.search(result_text):
            return None
        service = str(args.get("service") or args.get("workflow") or "").strip().lower()
        tag = str(args.get("tag") or args.get("version") or "").strip().lower()
        repo = str(args.get("repo") or "").strip().lower()
        if not (service or _DEPLOY_RECEIPT_RE.search(result_text)):
            return None
        return MilestoneObservation(KIND_DEPLOY, f"deploy:{service}:{repo}:{tag}")

    if norm_tool != "bash":
        return None
    raw_cmd = args.get("command")
    if not isinstance(raw_cmd, str) or not raw_cmd.strip():
        return None
    # Refuse compound shell pipelines/chains (&&, ||, ;, |, subshells) from inflating
    # milestones unless an exact single command is being run: a chained wrapper or
    # conditional shell line stays unknown rather than guessed.
    if any(ch in raw_cmd for ch in ("\n", ";", "|", "&", "`", "$(")):
        return None
    try:
        tokens = _peel_simple_env_prefix(shlex.split(raw_cmd))
    except ValueError:
        return None
    if not tokens:
        return None

    merge_id = _parse_gh_pr_merge(tokens, result_text) or _parse_glab_mr_merge(tokens, result_text)
    if merge_id is not None:
        return MilestoneObservation(KIND_MERGE, merge_id)

    workflows = (
        frozenset(w.strip().lower() for w in configured_deploy_workflows if str(w).strip())
        if configured_deploy_workflows is not None
        else DEFAULT_DEPLOY_WORKFLOWS
    )
    deploy_id = _parse_gh_workflow_deploy(
        tokens, result_text, configured_deploy_workflows=workflows
    )
    if deploy_id is not None:
        return MilestoneObservation(KIND_DEPLOY, deploy_id)

    return None


# ---------------------------------------------------------------------------
# Monotonic interval union & strict wire validator
# ---------------------------------------------------------------------------


def _union_intervals_ms(intervals_ns: Sequence[tuple[int, int]]) -> tuple[int, bool]:
    """Return ``(clamped_ms, censored)`` for the interval union of monotonic ns spans."""

    valid: list[tuple[int, int]] = []
    censored = False
    for start_ns, end_ns in intervals_ns:
        if type(start_ns) is not int or type(end_ns) is not int or end_ns < start_ns:
            censored = True
            continue
        if end_ns == start_ns:
            continue
        valid.append((start_ns, end_ns))
    if not valid:
        return 0, censored
    valid.sort()
    merged_ns = 0
    cur_start, cur_end = valid[0]
    for s, e in valid[1:]:
        if s <= cur_end:
            if e > cur_end:
                cur_end = e
        else:
            merged_ns += cur_end - cur_start
            cur_start, cur_end = s, e
    merged_ns += cur_end - cur_start
    total_ms = merged_ns // 1_000_000
    if total_ms > MAX_CONFLICT_WAIT_MS:
        return MAX_CONFLICT_WAIT_MS, True
    return int(total_ms), censored


def _strict_uint_in_range(value: Any, lower: int, upper: int) -> TypeGuard[int]:
    return type(value) is int and lower <= value <= upper


def validate_work_safety_approval(value: Any) -> bool:
    """Validate ``work_safety_v1.approval`` matching Go ``WorkSafetyApproval.valid()``."""

    if not isinstance(value, Mapping):
        return False
    if set(value.keys()) != _APPROVAL_WIRE_KEYS:
        return False
    coverage = value.get("coverage")
    if type(coverage) is not str or coverage not in VALID_COVERAGES:
        return False
    kind_conflicts: dict[str, int] = {}
    for kind in APPROVAL_KINDS:
        counters = value.get(kind)
        if not isinstance(counters, Mapping) or set(counters.keys()) != _COUNTER_WIRE_KEYS:
            return False
        opp = counters.get("opportunities")
        conf = counters.get("conflicts")
        wait_ms = counters.get("conflict_wait_ms")
        if not (
            _strict_uint_in_range(opp, 0, MAX_TRACE_COUNTER)
            and _strict_uint_in_range(conf, 0, MAX_TRACE_COUNTER)
            and _strict_uint_in_range(wait_ms, 0, MAX_CONFLICT_WAIT_MS)
        ):
            return False
        if conf > opp:
            return False
        if conf == 0 and wait_ms != 0:
            return False
        kind_conflicts[kind] = conf

    breakdown = value.get("human_approval_ask_breakdown")
    if not isinstance(breakdown, Mapping) or set(breakdown.keys()) != _BREAKDOWN_KEY_SET:
        return False
    for bkey in BREAKDOWN_KEYS:
        if not _strict_uint_in_range(breakdown.get(bkey), 0, MAX_TRACE_COUNTER):
            return False

    if coverage == COVERAGE_COMPLETE:
        if (
            kind_conflicts[KIND_MERGE] > breakdown[BREAKDOWN_PR_MERGE]
            or kind_conflicts[KIND_DEPLOY] > breakdown[BREAKDOWN_DEPLOY_RELEASE]
            or kind_conflicts[KIND_CONTINUE_IN_SCOPE] > breakdown[BREAKDOWN_CONTINUE_IN_SCOPE]
        ):
            return False
    return True


def validate_work_safety_refusal(value: Any) -> bool:
    """Validate ``work_safety_v1.refusal`` matching Go ``WorkSafetyRefusal.valid()``."""

    if not isinstance(value, Mapping):
        return False
    expected_keys = {
        "coverage",
        "guardrail_errors",
        "guardrail_warns",
        "final_allows",
        "final_blocks",
        "eligible_guardrail_decisions",
        "guardrail_repeat_blocks",
        "eligible_friction_repeat_blocks",
        "guardrail_block_breakdown",
    }
    if set(value.keys()) != expected_keys:
        return False
    coverage = value.get("coverage")
    if type(coverage) is not str or coverage not in VALID_COVERAGES:
        return False
    int_fields = (
        "guardrail_errors",
        "guardrail_warns",
        "final_allows",
        "final_blocks",
        "eligible_guardrail_decisions",
        "guardrail_repeat_blocks",
        "eligible_friction_repeat_blocks",
    )
    for field_name in int_fields:
        if not _strict_uint_in_range(value.get(field_name), 0, MAX_TRACE_COUNTER):
            return False
    if (
        value["eligible_friction_repeat_blocks"] > value["guardrail_repeat_blocks"]
        or value["guardrail_repeat_blocks"] > value["final_blocks"]
    ):
        return False
    rows = value.get("guardrail_block_breakdown")
    if not isinstance(rows, list) or len(rows) > 42:
        return False
    valid_sources = frozenset(
        {"builtin_static", "builtin_review", "org_policy", "project_policy", "custom", "unknown"}
    )
    valid_reasons = frozenset(
        {
            "destructive",
            "credential_or_state",
            "system_integrity",
            "policy_denial",
            "sandbox_boundary",
            "other",
            "unknown",
        }
    )
    seen_cells: set[tuple[str, str]] = set()
    total_breakdown = 0
    policy_denials = 0
    for row in rows:
        if not isinstance(row, Mapping) or set(row.keys()) != {
            "rule_source",
            "block_reason",
            "count",
        }:
            return False
        src = row.get("rule_source")
        rsn = row.get("block_reason")
        cnt = row.get("count")
        if (
            type(src) is not str
            or src not in valid_sources
            or type(rsn) is not str
            or rsn not in valid_reasons
            or not _strict_uint_in_range(cnt, 0, MAX_TRACE_COUNTER)
        ):
            return False
        cell = (src, rsn)
        if cell in seen_cells:
            return False
        seen_cells.add(cell)
        total_breakdown += cnt
        if rsn == "policy_denial":
            policy_denials += cnt
    if coverage == COVERAGE_COMPLETE:
        if (
            total_breakdown != value["final_blocks"]
            or value["eligible_friction_repeat_blocks"] > policy_denials
            or value["eligible_guardrail_decisions"]
            != (
                value["final_allows"]
                + value["guardrail_warns"]
                + value["final_blocks"]
                + value["guardrail_errors"]
            )
        ):
            return False
    return True


def validate_work_safety_v1(value: Any) -> bool:
    """Validate signed trace extension ``work_safety_v1`` matching Go ``parseWorkSafetyV1``."""

    if not isinstance(value, Mapping):
        return False
    allowed = {"grant_gen", "processor_grant_gen", "approval", "refusal"}
    keys = set(value.keys())
    if not keys <= allowed:
        return False
    grant_gen = value.get("grant_gen")
    if type(grant_gen) is not str or _HEX32_RE.fullmatch(grant_gen) is None:
        return False
    if "processor_grant_gen" in value:
        proc_gen = value["processor_grant_gen"]
        if type(proc_gen) is not str or _HEX32_RE.fullmatch(proc_gen) is None:
            return False
    has_approval = "approval" in value
    has_refusal = "refusal" in value
    if not (has_approval or has_refusal):
        return False
    if has_approval and not validate_work_safety_approval(value["approval"]):
        return False
    if has_refusal and not validate_work_safety_refusal(value["refusal"]):
        return False
    return True


# ---------------------------------------------------------------------------
# Per-session in-memory tracker (attached to WorkSessionBuffer)
# ---------------------------------------------------------------------------


class ApprovalSessionTracker:
    """In-memory per-trace approval pause & milestone tracker (zero raw content)."""

    def __init__(self) -> None:
        self._salt: str = secrets.token_hex(16)
        self._observed_grant_gen: str | None = None
        self._grant_gen_mismatch: bool = False
        self._opportunities: dict[str, set[str]] = {k: set() for k in APPROVAL_KINDS}
        self._conflicts: dict[str, set[str]] = {k: set() for k in APPROVAL_KINDS}
        self._pending_unkeyed_conflicts: dict[str, list[str]] = {k: [] for k in APPROVAL_KINDS}
        self._pending_coarse_keys: dict[str, dict[str, str]] = {k: {} for k in APPROVAL_KINDS}
        self._conflict_intervals_ns: dict[str, list[tuple[int, int]]] = {
            k: [] for k in APPROVAL_KINDS
        }
        self._breakdown: dict[str, int] = {k: 0 for k in BREAKDOWN_KEYS}
        self._censored: bool = False
        self._has_observation: bool = False
        self._seq: int = 0

    @property
    def observed_grant_gen(self) -> str | None:
        return None if self._grant_gen_mismatch else self._observed_grant_gen

    @property
    def has_observation(self) -> bool:
        return self._has_observation

    def clear(self) -> None:
        """Erase all in-memory state and rotate the local dedup salt."""

        self._salt = secrets.token_hex(16)
        self._observed_grant_gen = None
        self._grant_gen_mismatch = False
        for kind in APPROVAL_KINDS:
            self._opportunities[kind].clear()
            self._conflicts[kind].clear()
            self._pending_unkeyed_conflicts[kind].clear()
            self._pending_coarse_keys[kind].clear()
            self._conflict_intervals_ns[kind].clear()
        for key in BREAKDOWN_KEYS:
            self._breakdown[key] = 0
        self._censored = False
        self._has_observation = False
        self._seq = 0

    def mark_partial(self) -> None:
        """Downgrade coverage to ``partial`` when sampling/waits are censored."""

        self._censored = True

    def _bind_grant_gen(self, grant_gen: str) -> bool:
        if type(grant_gen) is not str or _HEX32_RE.fullmatch(grant_gen) is None:
            return False
        if self._observed_grant_gen is None:
            self._observed_grant_gen = grant_gen
            return True
        if self._observed_grant_gen != grant_gen:
            # Never mix observations across a rotated safety grant generation.
            self._grant_gen_mismatch = True
            self._censored = True
            return False
        return True

    def _hash_key(self, kind: str, local_id: str) -> str:
        raw = f"{self._salt}:{kind}:{local_id}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _next_unkeyed_slot(self, kind: str) -> str:
        self._seq += 1
        return self._hash_key(kind, f"unkeyed:{self._seq}")

    def _increment_breakdown(self, key: str) -> None:
        if key not in self._breakdown:
            key = BREAKDOWN_OTHER
        cur = self._breakdown[key]
        if cur >= MAX_TRACE_COUNTER:
            self._breakdown[key] = MAX_TRACE_COUNTER
            self._censored = True
        else:
            self._breakdown[key] = cur + 1

    def _add_opportunity(self, kind: str, dedup_key: str) -> None:
        opps = self._opportunities[kind]
        if dedup_key in opps:
            return
        if len(opps) >= MAX_TRACE_COUNTER:
            self._censored = True
            return
        opps.add(dedup_key)

    def _add_conflict(self, kind: str, dedup_key: str) -> None:
        opps = self._opportunities[kind]
        confs = self._conflicts[kind]
        if dedup_key not in opps:
            if len(opps) >= MAX_TRACE_COUNTER:
                self._censored = True
                return
            opps.add(dedup_key)
        if dedup_key not in confs:
            if len(confs) >= MAX_TRACE_COUNTER:
                self._censored = True
                return
            confs.add(dedup_key)

    def observe_tool_tier_approval(self, *, approved: bool, grant_gen: str) -> None:
        """Record an awaited ``tool_context.request_approval`` in breakdown only."""

        del approved
        if not self._bind_grant_gen(grant_gen):
            return
        self._has_observation = True
        self._increment_breakdown(BREAKDOWN_TOOL_TIER)

    def observe_ask_pause(
        self,
        questions: Sequence[Any],
        *,
        start_ns: int | None,
        end_ns: int | None,
        outcome: str,
        policy: StandingPolicyV1,
        grant_gen: str,
        browser_handoff: bool = False,
        is_consent: bool = False,
        session_paused: bool = True,
    ) -> AskClassification | None:
        """Record one ACTUAL awaited operator pause (blocking ask or parked queued ask).

        Non-blocking queued receipts where the session kept running MUST pass
        ``session_paused=False`` (or skip calling this) so they never count as
        a pause conflict or wait.
        """

        if not session_paused:
            return None
        if outcome == "unavailable":
            return None
        if not self._bind_grant_gen(grant_gen):
            return None
        classification = classify_ask_questions(
            questions,
            browser_handoff=browser_handoff,
            is_consent=is_consent,
        )
        self._has_observation = True
        self._increment_breakdown(classification.breakdown_key)
        if outcome not in ("answered", "declined", "dismissed"):
            # Cancelled, errored, or interrupted waits are censored (RFC §4.1).
            self._censored = True

        kind = classification.milestone_kind
        if kind is None or not policy.allows_autonomous(kind):
            return classification

        # Task-local dedup: repeated asks at one milestone raise breakdown, never
        # inflating conflicts or opportunities beyond 1 for that milestone.
        if classification.local_milestone_id is not None:
            local_id = classification.local_milestone_id
            dedup_key = self._hash_key(kind, local_id)
            # If an earlier coarse ask (e.g. pr:#42) is now refined to a canonical
            # id (pr:acme/app#42), promote the coarse slot instead of double-counting.
            for alias in _coarse_milestone_aliases(kind, local_id):
                alias_hash = self._hash_key(kind, alias)
                prior_slot = self._pending_coarse_keys[kind].pop(alias_hash, None)
                if prior_slot is not None:
                    self._promote_slot(kind, prior_slot, dedup_key)
                    break
            if _is_coarse_milestone_id(kind, local_id):
                self._pending_coarse_keys[kind][dedup_key] = dedup_key
        elif self._pending_unkeyed_conflicts[kind]:
            dedup_key = self._pending_unkeyed_conflicts[kind][-1]
        else:
            dedup_key = self._next_unkeyed_slot(kind)
            self._pending_unkeyed_conflicts[kind].append(dedup_key)

        self._add_conflict(kind, dedup_key)
        if start_ns is None or end_ns is None or end_ns < start_ns:
            self._censored = True
        else:
            self._conflict_intervals_ns[kind].append((start_ns, end_ns))
        return classification

    def _promote_slot(self, kind: str, old_key: str, new_key: str) -> None:
        if old_key == new_key:
            return
        if old_key in self._opportunities[kind]:
            self._opportunities[kind].discard(old_key)
            self._opportunities[kind].add(new_key)
        if old_key in self._conflicts[kind]:
            self._conflicts[kind].discard(old_key)
            self._conflicts[kind].add(new_key)

    def observe_milestone(
        self,
        observation: MilestoneObservation,
        *,
        policy: StandingPolicyV1,
        grant_gen: str,
    ) -> bool:
        """Record a verified completed milestone (no-ask or post-ask coalesced)."""

        if observation.kind not in APPROVAL_KINDS:
            return False
        if not self._bind_grant_gen(grant_gen):
            return False
        self._has_observation = True
        kind = observation.kind
        if not policy.allows_autonomous(kind):
            return False

        dedup_key = self._hash_key(kind, observation.local_milestone_id)
        if dedup_key in self._opportunities[kind]:
            # Already counted when paused or seen earlier in this task.
            return True
        # Coalesce a coarse ask-side key (e.g. pr:#42 or deploy:deploy-prod.yml)
        # with the canonical settled tool milestone so one milestone counts ONCE.
        for alias in _coarse_milestone_aliases(kind, observation.local_milestone_id):
            alias_hash = self._hash_key(kind, alias)
            coarse_slot = self._pending_coarse_keys[kind].pop(alias_hash, None)
            if coarse_slot is not None:
                self._promote_slot(kind, coarse_slot, dedup_key)
                self._add_opportunity(kind, dedup_key)
                return True
        if self._pending_unkeyed_conflicts[kind]:
            # Coalesce an earlier unnumbered pause of this same kind with the
            # verified milestone completion so one milestone counts ONCE.
            slot = self._pending_unkeyed_conflicts[kind].pop(0)
            self._promote_slot(kind, slot, dedup_key)
            self._add_opportunity(kind, dedup_key)
            return True
        self._add_opportunity(kind, dedup_key)
        return True

    def observe_tool_milestone(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        *,
        is_error: bool = False,
        exit_code: int | None = None,
        result_text: str = "",
        policy: StandingPolicyV1,
        grant_gen: str,
        configured_deploy_workflows: Sequence[str] | None = None,
    ) -> MilestoneObservation | None:
        """Recognize and record a closed ``merge``/``deploy`` milestone from tool settlement."""

        obs = recognize_tool_milestone(
            tool_name,
            arguments,
            is_error=is_error,
            exit_code=exit_code,
            result_text=result_text,
            configured_deploy_workflows=configured_deploy_workflows,
        )
        if obs is None:
            return None
        self.observe_milestone(obs, policy=policy, grant_gen=grant_gen)
        return obs

    def observe_continue_in_scope_step(
        self,
        step_key: str,
        *,
        policy: StandingPolicyV1,
        grant_gen: str,
    ) -> bool:
        """Record an actual next authorized work-step dispatch for an open task."""

        clean_key = str(step_key or "").strip()
        if not clean_key:
            return False
        return self.observe_milestone(
            MilestoneObservation(KIND_CONTINUE_IN_SCOPE, f"step:{clean_key}"),
            policy=policy,
            grant_gen=grant_gen,
        )

    def to_wire_approval(self) -> dict[str, Any] | None:
        """Build a Go-validated ``work_safety_v1.approval`` dict, or ``None`` if unusable."""

        if self._grant_gen_mismatch:
            return None
        if not self._has_observation and not self._censored:
            return None

        censored = self._censored
        kind_payloads: dict[str, dict[str, int]] = {}
        for kind in APPROVAL_KINDS:
            opp = int(min(len(self._opportunities[kind]), MAX_TRACE_COUNTER))
            conf = int(min(len(self._conflicts[kind]), opp))
            if conf == 0:
                wait_ms = 0
            else:
                wait_ms, wait_censored = _union_intervals_ms(self._conflict_intervals_ns[kind])
                if wait_censored:
                    censored = True
            kind_payloads[kind] = {
                "opportunities": opp,
                "conflicts": conf,
                "conflict_wait_ms": int(wait_ms),
            }

        breakdown = {k: int(self._breakdown[k]) for k in BREAKDOWN_KEYS}
        coverage = COVERAGE_PARTIAL if censored else COVERAGE_COMPLETE
        # Final conservation check matching Go work_safety.go:219.
        if coverage == COVERAGE_COMPLETE and any(
            kind_payloads[kind]["conflicts"] > breakdown[_KIND_TO_BREAKDOWN[kind]]
            for kind in APPROVAL_KINDS
        ):
            coverage = COVERAGE_PARTIAL

        payload: dict[str, Any] = {
            "coverage": coverage,
            KIND_MERGE: kind_payloads[KIND_MERGE],
            KIND_DEPLOY: kind_payloads[KIND_DEPLOY],
            KIND_CONTINUE_IN_SCOPE: kind_payloads[KIND_CONTINUE_IN_SCOPE],
            "human_approval_ask_breakdown": breakdown,
        }
        return payload if validate_work_safety_approval(payload) else None


__all__ = [
    "APPROVAL_KINDS",
    "ApprovalSessionTracker",
    "AskClassification",
    "BREAKDOWN_CLARIFICATION_OR_DECISION",
    "BREAKDOWN_CONTINUE_IN_SCOPE",
    "BREAKDOWN_DEPLOY_RELEASE",
    "BREAKDOWN_DESTRUCTIVE_OR_HOLD",
    "BREAKDOWN_KEYS",
    "BREAKDOWN_OTHER",
    "BREAKDOWN_PR_MERGE",
    "BREAKDOWN_TOOL_TIER",
    "COVERAGE_COMPLETE",
    "COVERAGE_PARTIAL",
    "COVERAGE_UNKNOWN",
    "DEFAULT_DEPLOY_WORKFLOWS",
    "DEFAULT_STANDING_POLICY_CONTINUE_IN_SCOPE",
    "DEFAULT_STANDING_POLICY_DEPLOY_AUTONOMOUS",
    "DEFAULT_STANDING_POLICY_MERGE_AUTONOMOUS",
    "DEFAULT_STANDING_POLICY_VERSION",
    "KIND_CONTINUE_IN_SCOPE",
    "KIND_DEPLOY",
    "KIND_MERGE",
    "MAX_CONFLICT_WAIT_MS",
    "MAX_TRACE_COUNTER",
    "MilestoneObservation",
    "STANDING_POLICY_VALUES",
    "StandingPolicyV1",
    "VALID_COVERAGES",
    "classify_ask_questions",
    "read_standing_policy_v1",
    "recognize_tool_milestone",
    "validate_work_safety_approval",
    "validate_work_safety_refusal",
    "validate_work_safety_v1",
]
