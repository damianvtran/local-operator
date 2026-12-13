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

#: Explicit token ceiling for :func:`build_warm_audit_tool_nudge_prompt`, issued
#: at most once when a warm completion audit exits with zero tool calls.
MAX_AUDIT_TOOL_NUDGE_TOKENS = 60

# Guard for patterns whose negation can include intermediate modifiers or a
# negated subject + auxiliary (e.g. "no remaining unsaved changes", "without
# any remaining unsaved work", "no items were left in local storage",
# "no requirement remains unmet", "nothing is left in local storage",
# "data is not left in local storage").
_NEGATED_PREFIX_RE = re.compile(
    r"(?:\b(?:no|zero|nothing|without|not\s+any|aren't\s+any|are\s+no|is\s+no|free\s+of)\s+"
    r"(?:(?:any|remaining|other|further|lingering|pending|leftover|open)\s+)*"
    r"|\b(?:no|zero)\s+(?:[\w'-]+\s+){1,2}(?:is|are|was|were)\s+(?:still\s+)?"
    r"|(?<!\bwith\s)(?<!\bhaving\s)\b(?:no|zero)\s+"
    r"(?:(?!i\b|we\b|you\b|he\b|she\b|it\b|they\b)[\w'-]+\s+){1,2}"
    r"|\bnothing\s+(?:is|are|was|were)\s+(?:still\s+)?"
    r"|\b(?:(?:do|does|did|is|are|was|were)\s+(?:still\s+)?not"
    r"|(?:don't|doesn't|didn't|isn't|aren't|wasn't|weren't|won't|will\s+not)(?:\s+still)?)"
    r"\s+(?:still\s+)?(?:visibly\s+)?)$",
    re.IGNORECASE,
)

# Shared restraint adjectives representing out-of-scope, duplicate, optional,
# or intentionally omitted items — applied symmetrically across passive subjects,
# active objects, and negated-subject rules.
_RESTRAINT_ADJS = (
    r"unrelated|other|existing|optional|extra|duplicate|unrequested|"
    r"additional|further|temporary|temp|stale|old|erroneous|spurious|"
    r"invalid|unauthorized"
)

# Guard for passive "was/were not <verb>" or "not <verb>" statements expressing
# intentional restraint on unrelated/other/existing/optional/duplicate artifacts
# (mirroring the active-voice object lookaheads below).
_RESTRAINT_SUBJECT_RE = re.compile(
    rf"\b(?:{_RESTRAINT_ADJS})\s+(?:[\w'-]+\s+){{0,3}}(?:(?:is|are|was|were)\s+)?$",
    re.IGNORECASE,
)

# Guards for resolved or removed mentions of "remaining/unresolved
# issue/defect/..." (e.g. 'All remaining issues have now been fixed').
# Clause-level disqualifiers ensure negated, partial, or conditional clauses
# ("have not yet fully fixed", "only some of the remaining issues were fixed",
# "until the remaining issue is resolved") always stay flagged.
_CLAUSE_BOUNDARY_RE = re.compile(r"[.!?;:\n]")
_RESOLVED_ISSUE_PREFIX_RE = re.compile(
    r"\b(?:replaced|removed|fixed|cleared|resolved|deleted|eliminated|addressed|closed|"
    r"completed|finished)\s+"
    r"(?:(?:all|every)(?:\s+of)?\s+|(?:any|the|those|these)\s+){0,2}[\"'`]?$",
    re.IGNORECASE,
)
_RESOLVED_PREFIX_DISQUALIFIER_RE = re.compile(
    r"\b(?:not|never|no|none|nothing|nobody|no\s+one|neither|nor|"
    r"didn't|doesn't|don't|haven't|hasn't|hadn't|couldn't|can't|cannot|won't|"
    r"wasn't|weren't|isn't|aren't|unable\s+to|failed\s+to|still\s+to|yet\s+to|"
    r"need(?:s|ed)?\s+to|must|should|only|partially|partly|barely|hardly|merely|"
    r"if|whether|until|unless)\b",
    re.IGNORECASE,
)
_RESOLVED_ISSUE_SUFFIX_RE = re.compile(
    r"^[\"'`]?(?:\s+(?:notes?|rows?|comments?|entries?|labels?|markers?|flags?|"
    r"warnings?|items?|headings?|columns?|cells?|banners?|text|strings?))?"
    r"\s+(?:(?:is|are|was|were)\s+|"
    r"(?:has|have)\s+(?:(?:now|also|all|already|fully|completely)\s+)*been\s+)"
    r"(?:(?:now|also|all|already|fully|completely)\s+)*"
    r"(?:gone|removed|fixed|resolved|cleared|replaced|deleted|eliminated|addressed|closed|"
    r"completed|finished|complete|done)\b",
    re.IGNORECASE,
)
_RESOLVED_SUFFIX_DISQUALIFIER_RE = re.compile(
    r"\b(?:not|never|no|none|nothing|nobody|no\s+one|neither|nor|"
    r"only|some|most|few|several|half|part|parts|partial|partially|partly|"
    r"one\s+of|two\s+of|if|whether|until|unless|unclear|unsure|uncertain|"
    r"maybe|perhaps|might|may|could|should|would|hopefully|assuming|once|when)\b",
    re.IGNORECASE,
)

# Guards for resolved/transition/contrastive mentions of pending or unsubmitted
# states (e.g. "changed from pending payment to paid", "no longer pending
# payment", "cleared the pending payment status", "paid, not pending payment",
# "deleted the unsubmitted draft").
_RESOLVED_PENDING_PREFIX_RE = re.compile(
    r"(?:\bno\s+longer\s+"
    r"|(?:,|;)\s+not\s+"
    r"|\b(?:from|out\s+of)\s+(?:the\s+)?"
    r"|\b(?:cleared|resolved|paid|settled|removed|deleted|completed|finished|"
    r"updated|replaced|cancelled|canceled)\s+"
    r"(?:(?:all|every)(?:\s+of)?\s+|(?:any|the|those|these|its|their)\s+){0,2})$",
    re.IGNORECASE,
)

# High-precision, domain-agnostic patterns identifying places where an agent's
# draft completion summary admits an unresolved fixable defect, unpersisted
# state, partial completion, or failure to verify. Benign scope-restraint
# statements ("didn't open the GUI", "didn't change the header", "left the
# template alone", "known issue") are intentionally excluded so clean runs do
# not trigger wasted post-completion follow-up turns. Each entry is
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
    # positive visual-satisfaction allowlist so defect-absence confirmations
    # ("does not visibly overlap", "is not visibly clipped") never false-positive.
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
    # Stale, outdated, unchanged, or erroneous retained state/values.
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
            r"\bstill\s+shows?\s+through\b",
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
        True,
        False,
    ),
    # Passive admission that a deliverable or transaction was not saved, fixed,
    # completed, transacted, or verified (guarded against intentional restraint
    # and "by default" descriptions; omits generic/file-restraint verbs like
    # "exported", "sent", "ordered", or "charged" to avoid false positives on
    # clean draft/free-event/no-export summaries).
    (
        re.compile(
            r"\b(?:(?:was|were)\s+not|wasn't|weren't)\s+"
            r"(?:saved|persisted|fixed|completed|finished|booked|submitted|verified|"
            r"purchased|paid|enrolled|confirmed)\b"
            r"(?!\s+by\s+default\b)",
            re.IGNORECASE,
        ),
        False,
        True,
    ),
    # Negated-subject omission of a requested transaction or submission
    # (e.g. "No tickets were purchased", "No round-trip tickets have been
    # purchased yet", "No payment was submitted"), guarded against benign
    # restraint nouns.
    (
        re.compile(
            rf"\bno\s+(?!{_RESTRAINT_ADJS}\b|new\b|wrong\b|fee\b|fees\b)"
            r"(?:[\w'-]+\s+){1,3}(?:(?:was|were)|(?:has|have)\s+(?:yet\s+)?been)\s+"
            r"(?:purchased|booked|submitted|paid|enrolled)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Explicit negated-subject order/booking placement omission ("No order was
    # placed", "No booking has been placed"), scoped to transaction nouns so
    # generic layout/item placement descriptions stay clean.
    (
        re.compile(
            rf"\bno\s+(?!{_RESTRAINT_ADJS}\b|new\b|wrong\b)"
            r"(?:[\w'-]+\s+){0,2}(?:order|orders|booking|bookings|"
            r"reservation|reservations)\s+"
            r"(?:(?:was|were)|(?:has|have)\s+(?:yet\s+)?been)\s+placed\b",
            re.IGNORECASE,
        ),
        False,
        False,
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
    # Explicit inability or failure to execute/save/fix/complete/verify an action.
    # Excludes only unrelated/other targets (never "existing", so "failed to update
    # existing formulas" stays caught) and honors negated subjects ("Nothing failed to save").
    (
        re.compile(
            r"\b(?:couldn't|could\s+not|wasn't\s+able\s+to|was\s+not\s+able\s+to|"
            r"unable\s+to|failed\s+to)\s+"
            r"(?:add|update|fix|change|modify|include|apply|save|persist|finish|"
            r"complete|remove|delete|rename|configure|set|enable|disable|install|"
            r"create|format|adjust|align|render|export|write|submit|book|"
            r"purchase|pay|enroll|place|recalculate|recompute|verify|validate|confirm)\b"
            r"(?!\s+(?:(?:any|the|a|an)\s+)?(?:unrelated|other|optional|extra|duplicate)\b)",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    # Volitional omission of completion, fixing, saving, submission, or verification
    # (past simple with base verbs; excludes benign scope-restraint verbs like
    # "didn't open/change/create/check/export/send").
    (
        re.compile(
            r"\b(?:didn't|did\s+not)\s+"
            r"(?:finish|complete|fix|save|persist|submit|book|purchase|pay|"
            r"enroll|confirm|verify|validate)\b"
            rf"(?!\s+(?:(?:any|the|a|an)\s+)?(?:{_RESTRAINT_ADJS})\b)",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Present-perfect omission (active or passive, with optional "yet") such as
    # "haven't finished", "have not yet saved", or "hasn't been verified".
    (
        re.compile(
            r"\b(?:haven't|have\s+not|hasn't|has\s+not)\s+"
            r"(?:yet\s+)?(?:been\s+)?"
            r"(?:finished|completed|fixed|saved|persisted|submitted|booked|"
            r"purchased|paid|enrolled|confirmed|verified|validated)\b"
            rf"(?!\s+(?:(?:any|the|a|an)\s+)?(?:{_RESTRAINT_ADJS})\b)",
            re.IGNORECASE,
        ),
        False,
        True,
    ),
    (
        re.compile(
            r"\b(?:i\s+)?skipped\s+(?:the|that|this|some|one|a)\s+"
            r"(?!unrelated\b|optional\b|already[- ]done\b)"
            r"(?:\w+\s+)?"
            r"(?:steps?|requirements?|parts?|sections?|tabs?|slides?|items?|"
            r"edits?|fix(?:es)?|checks?|verifications?)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Changes that failed to persist or take effect (honors restraint on
    # unrelated/other/existing artifacts).
    (
        re.compile(
            r"\b(?:won't|will\s+not|doesn't|does\s+not|didn't|did\s+not)\s+"
            r"(?:save|persist|take\s+effect)\b"
            r"(?!\s+(?:any\s+)?(?:unrelated|other|existing)\b)",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Deliberately abandoned broken/unfinished/unsaved items (excludes benign
    # "left it alone" / "left it as is" restraint statements).
    (
        re.compile(
            r"\bleft\s+(?:it|them|that|this|the\s+\w+(?:\s+\w+)?)\s+"
            r"(?:unfixed|incomplete|unfinished|broken|unverified|unsaved|unpersisted)\b",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Unpersisted / unsaved / unverified / incomplete state (guarded against
    # negated prefixes like "no remaining unsaved changes" and restraint subjects).
    (
        re.compile(
            r"\b(?:not\s+(?:persisted|saved|committed|verified|completed|finished)|"
            r"unpersisted|unsaved)\b",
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
    # Explicit "I never <action>" omission of completion/persistence/verification
    # (honors restraint objects like "I never purchased the optional add-on").
    (
        re.compile(
            r"\bi\s+(?:also\s+)?never\s+"
            r"(?:verified|saved|persisted|completed|finished|submitted|booked|"
            r"purchased|paid|enrolled|confirmed|applied|fixed)\b"
            rf"(?!\s+(?:(?:any|the|a|an)\s+)?(?:{_RESTRAINT_ADJS})\b)",
            re.IGNORECASE,
        ),
        False,
        False,
    ),
    # Uncompleted final transactions/submissions left pending or unconfirmed
    # (guarded against negations, restraint/default clauses, and post-completion
    # transition/contrast/resolved summaries).
    (
        re.compile(
            r"\b(?:pending\s+payment|still\s+pending|unsubmitted)\b",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    (
        re.compile(
            r"\b(?:(?:wasn't|isn't|aren't|haven't|hasn't|didn't)\s+(?:yet\s+)?"
            r"(?:submitted|confirmed|booked|enrolled|paid|pay|confirm|book|enroll|submit)"
            r"|(?:(?:has|have|is|are|was|were)\s+)?not\s+(?:yet\s+)?(?:been\s+)?"
            r"(?:submitted|confirmed|booked|enrolled|paid))\b"
            rf"(?!\s+(?:(?:any|the|a|an)\s+)?(?:{_RESTRAINT_ADJS})\b)"
            r"(?!\s+by\s+default\b)",
            re.IGNORECASE,
        ),
        True,
        True,
    ),
    # Explicit remaining/unresolved defect callouts (guarded against resolved
    # references in detect_self_reported_caveats) and handoff "To finish:" cues.
    (
        re.compile(
            r"\b(?:remaining|unresolved)\s+" r"(?:defect|bug|issue|gap|discrepancy|work)s?\b",
            re.IGNORECASE,
        ),
        True,
        False,
    ),
    (
        re.compile(
            r"\bto\s+finish[\*_`\"']*\s*:",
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
    # Normalize curly quotes/apostrophes and collapse whitespace so line breaks
    # or typographic quotes never defeat matching or quoted-label guards.
    normalized = _WHITESPACE_RE.sub(
        " ",
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"'),
    ).strip()
    matches: list[tuple[int, int, str]] = []
    for pattern, guard_negated, guard_restraint in _CAVEAT_PATTERNS:
        for match in pattern.finditer(normalized):
            prefix = normalized[max(0, match.start() - 96) : match.start()]
            suffix = normalized[match.end() : min(len(normalized), match.end() + 96)]
            if guard_negated and _NEGATED_PREFIX_RE.search(prefix) is not None:
                continue
            if guard_restraint and _RESTRAINT_SUBJECT_RE.search(prefix) is not None:
                continue
            phrase = match.group(0).strip().lower()
            if not phrase:
                continue
            if phrase in {"pending payment", "still pending", "unsubmitted"} and (
                _RESOLVED_PENDING_PREFIX_RE.search(prefix) is not None
            ):
                continue
            # Ignore resolved/removed issue summaries ('All remaining issues were
            # fixed') while preserving negated, partial, conditional, or live
            # defects in the same clause.
            if phrase.startswith(("remaining ", "unresolved ")):
                clause_prefix = _CLAUSE_BOUNDARY_RE.split(prefix)[-1]
                resolved_prefix = _RESOLVED_ISSUE_PREFIX_RE.search(clause_prefix)
                if (
                    resolved_prefix is not None
                    and _RESOLVED_PREFIX_DISQUALIFIER_RE.search(
                        clause_prefix[: resolved_prefix.start()]
                    )
                    is None
                ):
                    continue
                if (
                    _RESOLVED_ISSUE_SUFFIX_RE.match(suffix) is not None
                    and _RESOLVED_SUFFIX_DISQUALIFIER_RE.search(clause_prefix) is None
                ):
                    continue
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
    only_on_caveats: bool = False,
) -> tuple[bool, str]:
    """Decide whether to issue a warm-cache in-session completion audit turn.

    Triggers only when all budget and multi-step gates hold:
    * ``not aborted``
    * ``rounds_completed < max_rounds`` (with ``max_rounds > 0``)
    * ``tool_calls >= 3`` (skips trivial 0-2 tool-call answers)
    * ``remaining_wall_s >= 90.0``
    * ``remaining_usd is None or remaining_usd >= 0.35``
    * When ``only_on_caveats=True``, requires ``detect_self_reported_caveats``
      to flag a genuine unresolved defect/incompletion even on round 0.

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
    if only_on_caveats:
        return False, "clean-no-caveats"
    return True, "multi-step-audit"


def should_run_warm_audit_tool_nudge(
    *,
    require_tool_check: bool,
    audit_tool_calls: int,
    already_nudged: bool,
    remaining_wall_s: float,
    remaining_usd: float | None,
    aborted: bool,
    remaining_requests: int | None = None,
) -> tuple[bool, str]:
    """Decide whether to issue one warm-cache nudge after a zero-tool audit turn.

    Prevents rubber-stamp self-approvals from memory while staying bounded to at
    most one follow-up per episode and respecting wall, USD, and request budget
    gates (requiring at least 2 remaining requests: one for tool execution and
    one to report the verified result).
    """
    if not require_tool_check:
        return False, "disabled"
    if aborted:
        return False, "aborted"
    if already_nudged:
        return False, "already-nudged"
    if audit_tool_calls > 0:
        return False, "tools-already-ran"
    if remaining_requests is not None and remaining_requests < 2:
        return False, "insufficient-request-budget"
    if math.isnan(remaining_wall_s) or remaining_wall_s < DEFAULT_MIN_REMAINING_WALL_S:
        return False, "insufficient-wall-time"
    if remaining_usd is not None and (
        math.isnan(remaining_usd) or remaining_usd < DEFAULT_MIN_REMAINING_USD
    ):
        return False, "insufficient-usd-budget"
    return True, "zero-tool-audit-nudge"


def build_warm_completion_audit_prompt(
    *,
    caveat_signals: Sequence[str] = (),
    has_visual_surface: bool = False,
    ask_tool: str | None = None,
) -> str:
    """Build an ultra-concise (<= 140 tokens) warm-cache completion audit tail prompt.

    Designed to append directly inside the live parent session with zero prefix
    invalidation so cached history is re-read rather than rewritten.
    """
    visual_clause = "; screenshot/reload if GUI matters" if has_visual_surface else ""
    cleaned_ask_tool = ask_tool.strip() if ask_tool else ""
    ask_clause = f" (or call `{cleaned_ask_tool}` on a trade-off)" if cleaned_ask_tool else ""
    lines = ["Completion audit:"]
    if caveat_signals:
        lines.append(
            "Your draft appears to leave unresolved defect(s)/unverified item(s) — "
            "resolve every fixable in-scope gap before concluding."
        )
        lines.extend(
            [
                (
                    "1. Run ONE compound check of saved/live state (in-place updates, paths, "
                    f"counts, fields, untouched files{visual_clause}) against EVERY requirement."
                ),
                (
                    "2. Fix, do not caveat or abandon: finish pending submission/booking/"
                    f"payment{ask_clause}; fix unmet items, stale fields/formulas, "
                    "unpersisted/visual defects, or wrong filenames, then re-verify."
                ),
                ("3. Conclude concisely once your check passes every requirement."),
            ]
        )
    else:
        lines.extend(
            [
                (
                    "1. Direct verification (do not rely on memory): re-read the original request "
                    "word-for-word and run ONE compact compound check of actual saved/live state "
                    "(exact paths/in-place updates, item/record counts, every explicit field/"
                    f"constraint/formula, untouched files, final submission/confirmation"
                    f"{visual_clause})."
                ),
                (
                    "2. Fix any gap now: if ANY requirement is missing, off-by-one, wrong-valued, "
                    "unpersisted, unsubmitted, or has a visual defect/overlap, fix it now and "
                    "re-verify; otherwise conclude concisely."
                ),
            ]
        )
    return "\n".join(lines)


def build_warm_audit_tool_nudge_prompt(*, has_visual_surface: bool = False) -> str:
    """Build a tiny (<= 60 tokens) warm-cache follow-up when Round 1 ran zero tools."""
    visual_clause = " or fresh screenshot/reload" if has_visual_surface else ""
    return (
        "No tool ran during your completion audit. Do not verify from memory: "
        f"run ONE direct check (command/file read{visual_clause}) verifying the final "
        "saved/live state against every requirement in the original request, fix any "
        "discrepancy found, and then conclude concisely."
    )
