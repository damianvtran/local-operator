"""Warm-cache in-session adversarial completion gate for autonomous runs.

WHY THIS EXISTS. A cold, fresh-context completion verifier pays a full cold
cache-write prefix and cannot reuse the model's warm working memory of files,
tool outputs, and intermediate checks. In autonomous multi-step runs, appending
a tiny tail audit prompt inside the *same* live session keeps 100% of the
prompt prefix warm (re-reading cached context at ~10% of input cost) while
forcing the model to:

1. Run one compound programmatic verification of actual persisted deliverables
   (exact target paths/in-place updates, formats/values, live app/browser state)
   against every explicit requirement in the original request.
2. Fix any unmet requirement, partial edit, stale artifact, or skipped check
   immediately instead of caveating it, then re-verify.
3. Conclude concisely once verified clean (subsequent rounds only trigger if
   caveats still remain in the summary).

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

# Guard for patterns whose negation can include intermediate modifiers or a
# negated subject + auxiliary (e.g. "no remaining unsaved changes", "without
# any remaining unsaved work", "no items were left in local storage",
# "nothing is left in local storage", "data is not left in local storage").
_NEGATED_PREFIX_RE = re.compile(
    r"(?:\b(?:no|zero|nothing|without|not\s+any|aren't\s+any|are\s+no|is\s+no|free\s+of)\s+"
    r"(?:(?:any|remaining|other|further|lingering|pending|leftover|open)\s+)*"
    r"|\b(?:no|zero)\s+(?:\w+\s+){1,2}(?:is|are|was|were)\s+(?:still\s+)?"
    r"|\bnothing\s+(?:is|are|was|were)\s+(?:still\s+)?"
    r"|\b(?:(?:do|does|did|is|are|was|were)\s+(?:still\s+)?not"
    r"|(?:don't|doesn't|didn't|isn't|aren't|wasn't|weren't|won't|will\s+not)(?:\s+still)?)"
    r"\s+(?:still\s+)?(?:visibly\s+)?)$",
    re.IGNORECASE,
)

# Guard for passive "was/were not <verb>" or "not <verb>" statements expressing
# intentional restraint on unrelated/other/existing/optional artifacts
# (mirroring the active-voice guard below).
_RESTRAINT_SUBJECT_RE = re.compile(
    r"\b(?:unrelated|other|existing|optional)\s+(?:[\w'-]+\s+){0,3}(?:(?:is|are|was|were)\s+)?$",
    re.IGNORECASE,
)

# Broad, domain-agnostic patterns identifying places where an agent's draft
# completion summary admits an unresolved fixable defect, unpersisted state,
# partial edit, or skipped verification. Each entry is
# ``(pattern, guard_negated, guard_restraint)``: when ``guard_negated`` is
# True, matches immediately preceded by ``_NEGATED_PREFIX_RE`` are ignored;
# when ``guard_restraint`` is True, matches preceded by
# ``_RESTRAINT_SUBJECT_RE`` (such as "unrelated files were not modified") are
# ignored.
_CAVEAT_PATTERNS: tuple[tuple[re.Pattern[str], bool, bool], ...] = (
    # Lingering visual or rendering defects.
    (
        re.compile(
            r"\bstill\s+(?:looks?|appears?|seems?)\s+"
            r"(?:off|wrong|broken|odd|weird|misaligned|clipped|cut\s+off|truncated|"
            r"stale|outdated|blank|empty|overlapping|missing|incomplete|unnatural)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    (
        re.compile(
            r"\blooks?\s+(?:off|misaligned|clipped|cut\s+off|unnatural)\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    # Visual requirement reported as not visibly satisfied. Uses an explicit
    # positive visual-satisfaction allowlist (rather than an open-ended defect
    # blocklist) so defect-absence confirmations ("does not visibly overlap",
    # "is not visibly clipped/cropped/occluded/blurred/shifted/showing through")
    # never false-positive, while catching contractions, plural/past tense, and
    # "still not visibly", and guarding intentional restraint on unrelated items.
    (
        re.compile(
            r"\b(?:(?:do|does|did|is|are|was|were)\s+(?:still\s+)?not|"
            r"(?:don't|doesn't|didn't|isn't|aren't|wasn't|weren't|won't|will\s+not)"
            r"(?:\s+still)?)\s+"
            r"visibly\s+"
            r"(?:pass(?:\s+through)?|align(?:ed)?|center(?:ed)?|centre(?:d)?|match(?:ing)?|"
            r"fit(?:ting)?|appear(?:ing)?|show(?!\s+through\b)(?:\s+up)?|"
            r"render(?:ed|ing)?|reflect(?:ed|ing)?|update(?:d|ing)?|apply|applied|"
            r"connect(?:ed|ing)?|point(?:ing)?|reach(?:ing)?|touch(?:ing)?|"
            r"display(?:ed|ing)?|present|readable|legible|clear|complete|intact|"
            r"balanced|spaced|separated|grouped|contained|enclosed|seated|positioned)\b"
            r"(?!\s+(?:any\s+)?(?:unrelated|other|existing)\b)",
            re.IGNORECASE,
        ),
        False,
        True,
    ),
    # Stale, outdated, unchanged, or erroneous retained state/values. Requires an
    # explicit stale/negative indicator (or bleed-through "shows through") so
    # benign preservation claims like "still has its original permissions" or
    # "still shows the expected total" do not false-positive.
    (
        re.compile(
            r"\bstill\s+(?:shows?|displays?|has|have|contains?)\s+"
            r"(?:(?:its|their|the|an?|some)\s+)?"
            r"(?:old|previous|prior|stale|wrong|incorrect|unchanged|outdated|"
            r"unupdated|placeholder|broken|blank|empty|missing|overlapping|"
            r"erroneous|error)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    (
        re.compile(
            r"\b(?:still\s+)?shows?\s+through\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        re.compile(
            r"\b(?:stayed|stays|remained|remains)\s+"
            r"(?:stale|unchanged|unupdated|unmet|unfulfilled|unbooked|unsubmitted|"
            r"broken|outdated|incomplete|misaligned|off)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Passive admission that a target item was/were not updated or verified
    # (guarded against intentional restraint on unrelated/other/existing items).
    (
        re.compile(
            r"\b(?:was|were)\s+not\s+"
            r"(?:changed|updated|modified|saved|persisted|applied|fixed|completed|"
            r"booked|submitted|rendered|verified|checked)\b",
            re.IGNORECASE,
        ),
        False,
        True,
    ),
    # State left only in volatile/browser/local storage instead of persisted output.
    (
        re.compile(
            r"\b(?:still|left|only)\s+in\s+(?:[\w']+\s+){0,2}(?:local\s+)?storage\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    # Explicitly skipped or failed edits/actions (excluding intentional restraint
    # on unrelated/other/existing artifacts).
    (
        re.compile(
            r"\b(?:didn't|did\s+not|haven't|have\s+not|couldn't|could\s+not|"
            r"wasn't\s+able\s+to|was\s+not\s+able\s+to|unable\s+to)\s+"
            r"(?:add|update|fix|change|modify|include|apply|save|persist|finish|"
            r"complete|remove|delete|rename|configure|set|enable|disable|install|"
            r"create|format|adjust|align|render|refresh|reload|recalculate|recompute)\b"
            r"(?!\s+(?:any\s+)?(?:unrelated|other|existing)\b)",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    (
        re.compile(
            r"\b(?:i\s+)?skipped\s+(?:the|that|this|some|one|a)\s+"
            r"(?!unrelated\b|optional\b|already[- ]done\b)\w+\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Changes that failed to propagate or appear.
    (
        re.compile(
            r"\b(?:won't|will\s+not|doesn't|does\s+not|didn't|did\s+not)\s+"
            r"(?:show\s+up|appear|render|reflect|update|save|persist|take\s+effect|apply|reload)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Deliberately abandoned defects ("left it alone", "left them unfixed").
    (
        re.compile(
            r"\bleft\s+(?:it|them|that|this|the\s+\w+(?:\s+\w+)?)\s+"
            r"(?:alone|unfixed|incomplete|unfinished|broken|unverified|unsaved|"
            r"unpersisted|as[- ]is)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Unpersisted / unsaved / unverified state (guarded against negated prefixes
    # like "no remaining unsaved changes" or "without any unsaved edits", and
    # against intentional restraint like "other slides were not updated").
    (
        re.compile(
            r"\b(?:not\s+(?:persisted|saved|committed|applied|written|synced|updated|"
            r"verified|checked|reflected)|unpersisted|unsaved)\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    # Partial completion / partial trimming.
    (
        re.compile(
            r"\b(?:only\s+)?(?:partially|partly)\s+"
            r"(?:trimmed|fixed|updated|completed|done|applied|formatted|aligned|"
            r"migrated|converted|saved|verified|resolved|addressed|implemented|rendered)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Partial property update ("only their labels changed", "only the title updated").
    (
        re.compile(
            r"\bonly\s+(?:their|its|the)\s+\w+\s+(?:changed|updated|(?:was|were)\s+updated)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Skipped verification or inspection ("didn't verify", "did not scroll", "didn't compare").
    (
        re.compile(
            r"\b(?:didn't|did\s+not|couldn't|could\s+not|haven't|have\s+not|"
            r"wasn't\s+able\s+to|was\s+not\s+able\s+to|unable\s+to)\s+"
            r"(?:verify|check|confirm|inspect|validate|compare|scroll|open|view|preview|"
            r"test|re-?check)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Explicit "I never <action>" omission ("I never opened", "I also never verified").
    (
        re.compile(
            r"\bi\s+(?:also\s+)?never\s+"
            r"(?:opened|verified|checked|compared|tested|saved|updated|applied|"
            r"rendered|ran|completed|finished|persisted|submitted|booked)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Explicit caveat or remaining defect callouts.
    (
        re.compile(
            r"\b(?:remaining|unresolved|known)\s+"
            r"(?:caveat|defect|bug|issue|gap|discrepancy|artifact)s?\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        re.compile(
            r"\b(?:one\s+(?:minor\s+)?caveat|caveat\s*:)",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
)

_WHITESPACE_RE = re.compile(r"\s+")


def detect_self_reported_caveats(text: str) -> list[str]:
    """Flag phrases where an assistant draft admits unresolved fixable defects.

    Returns deduplicated normalized matches in order of detection so callers can
    both tailor the warm audit prompt and record concise telemetry.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    # Normalize curly apostrophes and collapse whitespace so line breaks or
    # typographic quotes never defeat matching.
    normalized = _WHITESPACE_RE.sub(" ", text.replace("\u2019", "'").replace("\u2018", "'")).strip()
    matches: list[tuple[int, int, str]] = []
    for pattern, guard_negated, guard_restraint in _CAVEAT_PATTERNS:
        for match in pattern.finditer(normalized):
            if guard_negated or guard_restraint:
                prefix = normalized[max(0, match.start() - 48) : match.start()]
                if guard_negated and _NEGATED_PREFIX_RE.search(prefix) is not None:
                    continue
                if guard_restraint and _RESTRAINT_SUBJECT_RE.search(prefix) is not None:
                    continue
            phrase = match.group(0).strip().lower()
            if phrase:
                matches.append((match.start(), match.end(), phrase))
    # Prefer earliest start, then longest span, and drop nested/overlapping
    # sub-matches (e.g. "looks off" inside "still looks off").
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    seen: set[str] = set()
    ordered: list[str] = []
    last_end = -1
    for start, end, phrase in matches:
        if start < last_end:
            continue
        last_end = end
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
    if rounds_completed >= 1:
        # Subsequent rounds only fire when the previous audit summary still
        # admits an unresolved caveat; clean post-audit runs exit with zero
        # extra cost.
        return False, "clean-after-audit"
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
                    "1. Verify persisted deliverables first: run ONE compound check of actual "
                    "saved outputs (exact requested paths/in-place updates, formats/values/errors, "
                    f"live app/browser state{visual_clause}) against EVERY requirement."
                ),
                (
                    "2. Fix, do not caveat: fix any unmet requirement, partial update, stale "
                    "graphic/chart/formula/field, unpersisted state, visual artifact, or wrong "
                    "filename now and re-verify instead of caveating it."
                ),
                ("3. Conclude concisely once your check confirms every requirement passes."),
            ]
        )
    else:
        lines.extend(
            [
                (
                    "1. Verify persisted deliverables directly: run ONE compound check of actual "
                    "saved outputs (exact requested paths/in-place updates, formats/values/errors, "
                    f"live app/browser state{visual_clause}) against EVERY requirement — skip "
                    "re-reading items already verified verbatim after your final edit."
                ),
                (
                    "2. Fix, do not caveat: fix any unmet requirement, partial update, stale "
                    "graphic/chart/formula/field, visual defect/overlap, unpersisted state, or "
                    "wrong filename now and re-verify instead of caveating it, then conclude "
                    "concisely."
                ),
            ]
        )
    return "\n".join(lines)
