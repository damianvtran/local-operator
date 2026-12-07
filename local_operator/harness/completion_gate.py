"""Warm-cache in-session adversarial completion gate for autonomous runs.

WHY THIS EXISTS. A cold, fresh-context completion verifier pays a full cold
cache-write prefix and cannot reuse the model's warm working memory of files,
tool outputs, and intermediate checks. In autonomous multi-step runs, appending
a tiny tail audit prompt inside the *same* live session keeps 100% of the
prompt prefix warm (re-reading cached context at ~10% of input cost) while
forcing the model to:

1. Resolve any fixable defect or skipped check it was about to caveat away.
2. Run one compound programmatic verification of actual persisted deliverables
   against every explicit requirement in the original request.
3. Exit immediately with zero extra tool calls when everything is already clean.

This module is pure and domain-agnostic: it knows nothing about specific
benchmarks, applications, or task types.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

#: Minimum executed tool calls before running the warm completion audit.
#: Skips trivial 0-2 tool-call answers where an extra round-trip adds latency
#: without meaningful defect-catching value.
DEFAULT_MIN_TOOL_CALLS = 3

#: Minimum remaining wall-clock budget (seconds) required to trigger a warm audit.
DEFAULT_MIN_REMAINING_WALL_S = 90.0

#: Minimum remaining USD spend budget required to trigger a warm audit when a
#: spend cap is configured.
DEFAULT_MIN_REMAINING_USD = 0.35

#: Explicit token ceiling for :func:`build_warm_completion_audit_prompt` so the
#: tail follow-up stays ultra-concise and never bloats the cached prefix.
MAX_AUDIT_PROMPT_TOKENS = 140

# Broad, domain-agnostic patterns identifying places where an agent's draft
# completion summary admits an unresolved fixable defect, unpersisted state,
# partial edit, or skipped verification. Negative lookbehinds/lookaheads guard
# clean completions such as "no unsaved changes", "zero remaining defects",
# "still shows no errors", or "did not modify unrelated files".
_CAVEAT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Lingering visual or rendering defects.
    re.compile(
        r"\bstill\s+(?:looks?|appears?|seems?)\s+"
        r"(?:off|wrong|broken|odd|weird|misaligned|clipped|cut\s+off|truncated|"
        r"stale|outdated|blank|empty|overlapping|missing|incomplete)\b",
        re.IGNORECASE,
    ),
    # Stale retained attributes or values ("still have their ...", "still shows ...").
    re.compile(
        r"\bstill\s+(?:has|have)\s+(?:its|their)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bstill\s+(?:shows?|displays?)\b"
        r"(?!\s+(?:no|zero)\s+(?:error|issue|warning|problem|defect|failure)s?\b"
        r"|\s+all\s+(?:tests?|checks?)\s+pass(?:ing|ed)?\b)",
        re.IGNORECASE,
    ),
    # Explicitly skipped or failed edits/actions (excluding intentional restraint
    # on unrelated/other/existing artifacts).
    re.compile(
        r"\b(?:didn't|did\s+not|haven't|have\s+not|couldn't|could\s+not|"
        r"wasn't\s+able\s+to|was\s+not\s+able\s+to|unable\s+to)\s+"
        r"(?:add|update|fix|change|modify|include|apply|save|persist|finish|"
        r"complete|remove|delete|rename|configure|set|enable|disable|install|"
        r"create|format|adjust|align|render|refresh|reload|recalculate|recompute)\b"
        r"(?!\s+(?:any\s+)?(?:unrelated|other|existing)\b)",
        re.IGNORECASE,
    ),
    # Changes that failed to propagate or appear.
    re.compile(
        r"\b(?:won't|will\s+not|doesn't|does\s+not|didn't|did\s+not)\s+"
        r"(?:show\s+up|appear|render|reflect|update|save|persist|take\s+effect|apply|reload)\b",
        re.IGNORECASE,
    ),
    # Deliberately abandoned defects ("left it alone", "left them unfixed").
    re.compile(
        r"\bleft\s+(?:it|them|that|this|the\s+\w+(?:\s+\w+)?)\s+"
        r"(?:alone|unfixed|incomplete|unfinished|broken|unverified|unsaved|unpersisted|as[- ]is)\b",
        re.IGNORECASE,
    ),
    # Unpersisted / unsaved / unverified state (excluding "no/zero/nothing/without ...").
    re.compile(
        r"(?<!\bno\s)(?<!\bzero\s)(?<!\bnothing\s)(?<!\bwithout\s)"
        r"\b(?:not\s+(?:persisted|saved|committed|applied|written|synced|updated|"
        r"verified|checked|reflected)|unpersisted|unsaved)\b",
        re.IGNORECASE,
    ),
    # Partial completion / partial trimming.
    re.compile(
        r"\b(?:only\s+)?partially\s+"
        r"(?:trimmed|fixed|updated|completed|done|applied|formatted|aligned|"
        r"migrated|converted|saved|verified|resolved|addressed|implemented|rendered)\b",
        re.IGNORECASE,
    ),
    # Partial property update ("only their labels changed", "only the title updated").
    re.compile(
        r"\bonly\s+(?:their|its|the)\s+\w+\s+(?:changed|updated|(?:was|were)\s+updated)\b",
        re.IGNORECASE,
    ),
    # Skipped verification or inspection ("didn't verify", "did not scroll", "couldn't verify").
    re.compile(
        r"\b(?:didn't|did\s+not|couldn't|could\s+not|haven't|have\s+not|"
        r"wasn't\s+able\s+to|was\s+not\s+able\s+to|unable\s+to)\s+"
        r"(?:verify|check|confirm|inspect|validate|scroll|open|view|preview|"
        r"test|re-?check)\b",
        re.IGNORECASE,
    ),
    # Explicit caveat or remaining defect callouts.
    re.compile(
        r"(?<!\bno\s)(?<!\bzero\s)\b(?:remaining|unresolved|known)\s+"
        r"(?:caveat|defect|bug|issue|gap|discrepancy|artifact)s?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:one\s+(?:minor\s+)?caveat|caveat\s*:)",
        re.IGNORECASE,
    ),
)

_WHITESPACE_RE = re.compile(r"\s+")


def detect_self_reported_caveats(text: str) -> list[str]:
    """Flag phrases where an assistant draft admits unresolved fixable defects.

    Returns deduplicated normalized matches in order of detection so callers can
    both tailor the warm audit prompt and record concise telemetry.
    """
    if not text or not text.strip():
        return []
    # Normalize curly apostrophes and collapse whitespace so line breaks or
    # typographic quotes never defeat matching.
    normalized = _WHITESPACE_RE.sub(" ", text.replace("\u2019", "'").replace("\u2018", "'")).strip()
    matches: list[tuple[int, str]] = []
    for pattern in _CAVEAT_PATTERNS:
        for match in pattern.finditer(normalized):
            phrase = match.group(0).strip().lower()
            if phrase:
                matches.append((match.start(), phrase))
    matches.sort(key=lambda item: item[0])
    seen: set[str] = set()
    ordered: list[str] = []
    for _, phrase in matches:
        if phrase not in seen:
            seen.add(phrase)
            ordered.append(phrase)
    return ordered


def should_run_warm_completion_audit(
    *,
    tool_calls: int,
    remaining_wall_s: float,
    remaining_usd: float | None,
    rounds_completed: int,
    max_rounds: int,
    aborted: bool,
    last_assistant_text: str,
) -> tuple[bool, str]:
    """Decide whether to issue a warm-cache in-session completion audit turn.

    Triggers only when all budget and multi-step gates hold:
    * ``not aborted``
    * ``rounds_completed < max_rounds`` (with ``max_rounds > 0``)
    * ``tool_calls >= 3`` (skips trivial 0-2 tool-call answers)
    * ``remaining_wall_s >= 90.0``
    * ``remaining_usd is None or remaining_usd >= 0.35``

    Returns ``(should_run, reason)``.
    """
    if aborted:
        return False, "aborted"
    if max_rounds <= 0:
        return False, "disabled"
    if rounds_completed >= max_rounds:
        return False, "max-rounds-reached"
    if tool_calls < DEFAULT_MIN_TOOL_CALLS:
        return False, "trivial-task"
    if math.isnan(remaining_wall_s) or remaining_wall_s < DEFAULT_MIN_REMAINING_WALL_S:
        return False, "insufficient-wall-time"
    if remaining_usd is not None and (
        math.isnan(remaining_usd) or remaining_usd < DEFAULT_MIN_REMAINING_USD
    ):
        return False, "insufficient-usd-budget"
    if detect_self_reported_caveats(last_assistant_text):
        return True, "self-reported-caveats"
    return True, "multi-step-audit"


def build_warm_completion_audit_prompt(
    *,
    caveat_signals: Sequence[str] = (),
    has_visual_surface: bool = False,
) -> str:
    """Build an ultra-concise (<= 140 tokens) warm-cache completion audit tail prompt.

    Designed to append directly inside the live parent session with zero prefix
    invalidation so cached history is re-read rather than rewritten.
    """
    visual_clause = "; one screenshot if GUI matters" if has_visual_surface else ""
    lines = ["Completion audit:"]
    if caveat_signals:
        lines.append(
            "Your draft appears to leave unresolved defect(s)/unverified item(s) — "
            "resolve every fixable in-scope gap before concluding."
        )
    lines.extend(
        [
            (
                "1. Fix, do not caveat: fix any remaining defect, stale graphic/chart/formula/"
                "field, unpersisted state, visual artifact, or skipped requirement now instead "
                "of caveating it."
            ),
            (
                "2. Verify persisted deliverables: run ONE compound check (files, paths/formats, "
                f"values/errors, app/service state{visual_clause}) against EVERY requirement "
                "and check regressions."
            ),
            (
                "3. Exit fast if clean: if all pass cleanly, reply now with your concise summary "
                "and no tool calls; else fix failures and verify."
            ),
        ]
    )
    return "\n".join(lines)
