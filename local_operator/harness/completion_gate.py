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

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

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

#: Maximum model requests allocated to one warm in-session self-confession
#: auto-fix continuation (Step 2.5 in ``Session._guardrail_continuations``).
SELF_CONFESSION_FIX_MAX_REQUESTS = 8

#: Minimum remaining wall-clock budget (seconds) required to trigger a warm
#: self-confession auto-fix continuation.
SELF_CONFESSION_FIX_MIN_WALL_S = 45.0

#: Minimum remaining USD spend budget required to trigger a warm
#: self-confession auto-fix continuation when a spend cap is configured.
SELF_CONFESSION_FIX_MIN_USD = 0.15

#: Minimum executed tool calls in a turn before Step 2.75 warm adversarial
#: verification is eligible to run (skips trivial/short edits and Q&A).
WARM_ADVERSARIAL_VERIFY_MIN_TOOL_CALLS = 12

#: Minimum elapsed turn wall-clock seconds before Step 2.75 warm adversarial
#: verification is eligible to run.
WARM_ADVERSARIAL_VERIFY_MIN_WALL_S = 60.0

#: Minimum remaining wall-clock budget (seconds) required to start Step 2.75.
WARM_ADVERSARIAL_VERIFY_MIN_REMAINING_WALL_S = 90.0

#: Minimum remaining USD spend budget required to start Step 2.75 when a spend
#: cap is configured.
WARM_ADVERSARIAL_VERIFY_MIN_REMAINING_USD = 0.25

#: Scoped model-request ceiling allocated to Step 2.75 warm adversarial
#: verification (clean passes exit in 2 cached turns; fixes have up to 8).
WARM_ADVERSARIAL_VERIFY_BUDGET_REQUESTS = 8

#: Scoped model-request ceiling allocated to Step 2.45 skipped-verification gate
#: (6 requests so caught unverified-deliverable confessions have room to run
#: the skipped check, apply a focused fix, and re-verify cleanly).
SKIPPED_VERIFICATION_GATE_BUDGET_REQUESTS = 6

#: Minimum remaining wall-clock budget (seconds) required to start Step 2.45.
SKIPPED_VERIFICATION_GATE_MIN_WALL_S = 30.0

#: Minimum remaining USD spend budget required to start Step 2.45 when capped.
SKIPPED_VERIFICATION_GATE_MIN_USD = 0.08

#: Scoped model-request ceilings allocated to Step 2.35 Stage 2 handoffs
#: (8 for concrete ``CONTRADICTED`` ``REPAIR`` fixes, 4 for read-only
#: ``UNVERIFIED`` ``VERIFY`` checks; unenforced counting-only on uncapped
#: interactive turns via ``_install_completion_check_budget``).
POST_MUTATION_VERIFY_REPAIR_BUDGET_REQUESTS = 8
POST_MUTATION_VERIFY_VERIFY_BUDGET_REQUESTS = 4
POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS = POST_MUTATION_VERIFY_REPAIR_BUDGET_REQUESTS

#: Minimum executed tool calls in a mutating workspace turn before Step 2.35 is eligible.
POST_MUTATION_VERIFY_MIN_TOOL_CALLS = 10

#: Minimum file mutations in a turn before Step 2.35 is eligible on mutating turns.
POST_MUTATION_VERIFY_MIN_MUTATIONS = 1

#: Minimum executed tool calls before Step 2.35 is eligible on substantive pure-GUI /
#: web workflows without workspace file writes.
POST_MUTATION_VERIFY_PURE_GUI_MIN_TOOL_CALLS = 18

#: Minimum remaining wall-clock budget (seconds) required to start Step 2.35.
POST_MUTATION_VERIFY_MIN_WALL_S = 120.0

#: Minimum remaining USD spend budget required to start Step 2.35 when capped.
POST_MUTATION_VERIFY_MIN_USD = 0.20

#: Maximum unverified deliverable paths rendered in the Step 2.35 prompt/telemetry.
POST_MUTATION_VERIFY_MAX_PATHS_RENDERED = 5

#: Hard wall-clock timeout (seconds) for Stage 1 off-the-record warm-prefix
#: evidence audit fork (sized for matched ``high`` reasoning effort after
#: offline replay peaked at 98.9s).
EVIDENCE_AUDIT_FORK_TIMEOUT_S = 120.0

#: Bounded output+reasoning token budget for Stage 1 evidence audit JSON verdict.
EVIDENCE_AUDIT_MAX_TOKENS = 4096

#: Hard character ceiling for :func:`build_evidence_audit_manifest`.
EVIDENCE_AUDIT_MANIFEST_MAX_CHARS = 1200

#: Maximum proof-gated gaps forwarded from Stage 1 to Stage 2.
EVIDENCE_AUDIT_MAX_GAPS = 4

#: Gen 20B one-shot mid-turn advisory hint for repetitive pure-GUI loops
#: (advisory-only — ZERO tool-call caps or blocks, preserving #5622).
GUI_THRASH_ADVISORY_HINT = (  # i18n: ignore model-facing prompt
    "[Workflow hint: 35+ sequential UI actions have run with almost no programmatic "
    "queries. If you are searching/filtering options, inspecting app/web state, or "
    "doing repetitive edits, consider switching to eval/bash (DOM/API/file query) or "
    "batching predictable UI steps into one call; ignore if manual UI interaction is "
    "required.]"
)

#: Minimum trimmed evidence length required to accept a Stage 1 gap.
EVIDENCE_AUDIT_MIN_EVIDENCE_CHARS = 12

#: Maximum source paths/URLs listed in the Stage 1 manifest.
EVIDENCE_AUDIT_MAX_SOURCES = 10

#: Maximum modified deliverables listed in the Stage 1 manifest.
EVIDENCE_AUDIT_MAX_DELIVERABLES = 12

#: Maximum newer scratchpad files listed in the Stage 1 manifest.
EVIDENCE_AUDIT_MAX_SCRATCHPAD_FILES = 4

#: Maximum guardrail blocks listed in the Stage 1 manifest.
EVIDENCE_AUDIT_MAX_GUARDRAIL_BLOCKS = 2

#: Refusal text passed to ``_complete_warm_fork`` for Stage 1 evidence audits
#: (``allow_tool_fallback_retry=False`` skips any cold retry).
EVIDENCE_AUDIT_TOOL_CALL_REFUSAL = (  # i18n: ignore model-facing prompt
    "Read-only evidence audit: tools are disabled. Return ONLY the JSON verdict object."
)

#: Minimum pixel dimension (width or height) that activates Step 2.30 high-res
#: zoomed-crop inspection guidance.
VISUAL_INSPECTION_HIGH_RES_MIN_PX = 2000

#: Raster deliverable suffixes inspected via zero-decode ``sniff_image`` in Step 2.30.
#: Matches the exact raster formats whose dimensions ``sniff_image_file`` parses.
VISUAL_INSPECTION_RASTER_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".gif"}
)

#: One-sentence guidance appended in Step 2.30 when any uninspected raster
#: deliverable has ``max(width, height) >= 2000`` pixels.
VISUAL_INSPECTION_HIGH_RES_CROP_HINT = (  # i18n: ignore model-facing prompt
    "For high-resolution images (>=2000px), inspect BOTH the full-canvas overview "
    "AND 1:1 zoomed crop(s) of key boundaries, text, and seams via eval show_image(...) "
    "or desktop_inspect_region."
)

# Guard for patterns whose negation can include intermediate modifiers or a
# negated subject + auxiliary (e.g. "no remaining unsaved changes", "without
# any remaining unsaved work", "no items were left in local storage",
# "no requirement remains unmet", "nothing is left in local storage",
# "data is not left in local storage", "no longer looks off").
_NEGATED_PREFIX_RE = re.compile(
    r"(?:\b(?:no|zero|nothing|without|not\s+any|aren't\s+any|are\s+no|is\s+no|free\s+of)\s+"
    r"(?:(?:any|remaining|other|further|lingering|pending|leftover|open)\s+)*"
    r"|\bno\s+longer\s+(?:still\s+)?"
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
    r"(?:(?:all|every)(?:\s+of)?\s+|(?:any|the|those|these|a|an)\s+){0,2}[\"'`]?$",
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

# Dedicated resolution/verification guards for Rule 2 (``borderline``). Because
# Step 2.5 explicitly instructs the assistant to resolve and verify borderline
# calls against raw sources before finalizing, natural post-resolution summaries
# ("I resolved both borderline calls", "I resolved the two borderline calls",
# "Both borderline calls were verified and resolved", "I verified all borderline
# cases", "I handled all ambiguous items") must stay clean without triggering a
# repeat loop, while partial/negated/unresolved statements remain flagged via
# ``_RESOLVED_PREFIX_DISQUALIFIER_RE``, ``_RESOLVED_SUFFIX_DISQUALIFIER_RE``,
# and direct contrastive negation checks.
_BORDERLINE_COMPLETE_COUNT = r"(?:two|three|four|five|six|seven|eight|nine|ten|\d+)"
_RESOLVED_BORDERLINE_ACTIVE_VERBS = (
    r"(?:replaced|removed|fixed|cleared|resolved|deleted|eliminated|addressed|closed|"
    r"completed|finished|verified|confirmed|checked|rechecked|re-checked|"
    r"double[- ]checked|validated|handled|settled|clarified|reconciled|finalized|"
    r"documented|accounted\s+for)"
)
_RESOLVED_BORDERLINE_PREFIX_RE = re.compile(
    rf"\b{_RESOLVED_BORDERLINE_ACTIVE_VERBS}\s+"
    r"(?:"
    rf"(?:all(?:\s+of)?\s+(?:(?:the|those|these)\s+)?(?:remaining\s+)?"
    rf"(?:{_BORDERLINE_COMPLETE_COUNT}\s+)?(?:remaining\s+)?)"
    r"|(?:(?:both|each)(?:\s+of)?\s+(?:(?:the|those|these)\s+)?(?:remaining\s+)?)"
    r"|(?:every\s+(?:remaining\s+)?)"
    rf"|(?:(?:the|those|these)\s+(?:remaining\s+)?"
    rf"(?:{_BORDERLINE_COMPLETE_COUNT}\s+)?(?:remaining\s+)?)"
    r"|(?:(?:any|a|an)\s+(?:remaining\s+)?)"
    r"|(?:remaining\s+)"
    r")?[\"'`]?$",
    re.IGNORECASE,
)
_RESOLVED_BORDERLINE_PASSIVE_VERBS = (
    r"(?:gone|removed|fixed|resolved|cleared|replaced|deleted|eliminated|addressed|closed|"
    r"completed|finished|complete|done|verified|confirmed|checked|rechecked|re-checked|"
    r"double[- ]checked|validated|handled|settled|clarified|reconciled|finalized|"
    r"documented|accounted\s+for)"
)
_RESOLVED_BORDERLINE_SUFFIX_RE = re.compile(
    r"^[\"'`]?(?:\s+(?:notes?|rows?|comments?|entries?|labels?|markers?|flags?|"
    r"warnings?|items?|headings?|columns?|cells?|banners?|text|strings?))?"
    r"\s+(?:(?:is|are|was|were)\s+|"
    r"(?:has|have)\s+(?:(?:now|also|all|already|fully|completely)\s+)*been\s+)"
    r"(?:(?:now|also|all|already|fully|completely)\s+)*"
    rf"{_RESOLVED_BORDERLINE_PASSIVE_VERBS}"
    rf"(?:\s+and\s+(?:(?:now|also|all|already|fully|completely)\s+)*"
    rf"{_RESOLVED_BORDERLINE_PASSIVE_VERBS})?"
    r"\b",
    re.IGNORECASE,
)
_RESOLVED_BORDERLINE_CONTRADICTION_RE = re.compile(
    r"\b(?:but|however|though|yet)\b[^.!?;:\n]{0,48}\b"
    r"(?:not|never|didn't|did\s+not|couldn't|could\s+not|haven't|have\s+not|"
    r"unresolved|unverified|unconfirmed|unsettled|remain(?:s|ed|ing)?|open|unclear|uncertain)\b"
    r"|\band\s+(?:not|never|left\s+[\w\s'-]{0,20}\b(?:unresolved|unverified|open))\b",
    re.IGNORECASE,
)
# Benign platform/site/template/best-effort limitation context for Rule 2
# (``borderline``): suppresses summaries describing external platform behavior
# or completed best-effort preferences (e.g. "The booking site treats seat
# letters as a best-effort judgment call; checkout was completed") when no
# unresolved contradiction is present in the clause.
_BORDERLINE_PLATFORM_CONTEXT_RE = re.compile(
    r"\b(?:best[- ]effort|platform\s+limitation|site\s+limitation|template\s+limitation|"
    r"(?:the\s+)?(?:booking\s+)?(?:platform|site|website|portal|template)\s+"
    r"(?:treats?|marks?|uses?|labels?|flags?|notes?|shows?))\b",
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

# Sub-clause splitter used for Exemptions 1 & 2 so an exemption marker in one
# clause ("I updated the spreadsheet as requested, but the totals still look
# slightly off" / "The live preview loaded, but the form was not submitted")
# never suppresses a live caveat in the adjoining clause, while keeping
# fronted phrasing like "As instructed, the booking was left unsubmitted" in
# the same sub-clause.
_EXEMPTION_SUBCLAUSE_RE = re.compile(
    r"[.!?;:\n]"
    r"|,\s+(?:and|but|however|though|although|yet|so|while|whereas)\b"
    r"|\b(?:but|however|though|although|whereas)\b",
    re.IGNORECASE,
)

# Sub-clause splitter used when checking benign tool-choice substitutions so a
# benign tool swap in clause 1 ("I used Python instead of the GUI and
# substituted a static total instead of the requested formula", "..., so I
# substituted ...") never masks a real deliverable compromise in clause 2.
_SUBCLAUSE_BOUNDARY_RE = re.compile(
    r"[.!?;:\n]"
    r"|,\s+(?:and|but|however|though|although|yet|so|while|whereas)\b"
    r"|\b(?:and|but|however|though|although|whereas)\b",
    re.IGNORECASE,
)

# Benign tool-choice substitutions ("used Python as a workaround instead of the
# GUI", "instead of manually clicking", "instead of the requested Excel UI")
# describe HOW work was executed rather than a compromised deliverable. Kept
# strictly application-agnostic (generic UI/CLI/interaction categories plus a
# case-sensitive proper-noun app guard below).
_TOOL_SUBSTITUTION_RE = re.compile(
    r"\binstead\s+of\s+(?:(?:the|a|an)\s+)?(?:(?:requested|required)\s+)?"
    r"(?:(?:[a-z0-9_-]+\s+)?(?:gui|ui|browser|desktop|app|application|editor|"
    r"interface|client|viewer|window|cli|terminal|console|shell)\b"
    r"|(?:manually|clicking|opening|driving|typing|dragging|interacting|"
    r"using\s+(?:the\s+)?(?:(?:[a-z0-9_-]+\s+)?"
    r"(?:gui|ui|browser|app|application|desktop|editor|interface|client|cli)\b)))",
    re.IGNORECASE,
)

# Case-sensitive proper-noun app/tool substitution for "used <tool> as a
# workaround instead of <AppName>" (e.g. "instead of Chrome", "instead of GIMP")
# without hardcoding vendor names. Requires >=3 ASCII letters so short labels
# like Q1..Q4 or cell refs never match, and is never applied when the match
# itself already states "instead of the requested/required/exact ...".
_PROPER_NOUN_APP_SUBSTITUTION_RE = re.compile(
    r"\binstead\s+of\s+(?:the\s+)?[A-Z][A-Za-z]{2,24}(?:\s+[A-Z][A-Za-z]{2,24})?"
    r"(?=\s*(?:$|[.,;:)!?]|to\b|for\b|because\b|since\b|so\b))"
)

# Deliverable-compromise objects that must NEVER be exempted as benign tool
# workarounds even when paired with an app crash or "instead of <App>".
_COMPROMISE_OBJECT_RE = re.compile(
    r"\b(?:hardcoded|hard[- ]coded|static|placeholder|dummy|mock|fake|"
    r"synthetic|approximate|approximated|estimated|guessed|rough|"
    r"manual\s+value|summary\s+table|simplified|partial|plain\s+crop|flat|"
    r"blank|empty|default\s+value|fallback\s+(?:value|data|image|chart|text)|"
    r"constant|literal\s+value|stub|sample\s+data)\b",
    re.IGNORECASE,
)

# Environment/app crash or unavailability reason after "used <tool> as a
# workaround" (e.g. "I used openpyxl as a workaround because LibreOffice
# crashed."), kept application-agnostic and blocked by _COMPROMISE_OBJECT_RE.
_APP_CRASH_WORKAROUND_RE = re.compile(
    r"\b(?:because|since|as|after|when)\s+[^.!?;:\n]{0,60}\b"
    r"(?:crash(?:ed|es|ing)?|hung|hangs?|froze|freez(?:es|ing)|unresponsive|"
    r"unavailable|not\s+installed|missing\s+from|"
    r"failed\s+to\s+(?:open|launch|start|load|connect)|"
    r"wouldn't\s+(?:open|launch|start|load)|couldn't\s+(?:open|launch|start)|"
    r"headless|no\s+display|display\s+server|"
    r"gui\s+(?:failed|crashed|unavailable|froze))\b",
    re.IGNORECASE,
)

# Guard conditional polite offers/closings ("Let me know if anything looks off.",
# "If anything appears wrong, let me know.") without suppressing concessive
# real defects ("Even if refreshed, it still looks off." / "If anything, it
# still looks off.").
_CONDITIONAL_LOOK_PREFIX_RE = re.compile(
    r"(?<!\beven\s)\b(?:if|in\s+case)\s+"
    r"(?:you\s+(?:notice|spot|see|find)\s+)?"
    r"(?:anything|something|any\s+[\w'-]+)\s+"
    r"(?:(?:else|here|there)\s+)?(?:that\s+)?$",
    re.IGNORECASE,
)

# Undesirable/defect subjects before missing-visibility verbs ("errors don't
# appear in the PDF", "error messages don't show up in the UI", "placeholder
# text doesn't appear in the slide") confirm defect absence rather than a
# missing deliverable.
_VISIBLE_DEFECT_SUBJECT_RE = re.compile(
    r"\b(?:errors?|warnings?|bugs?|defects?|artifacts?|placeholders?|"
    r"overlaps?|seams?|halos?|bleeds?|issues?|failures?|crashes?|typos?|"
    r"watermarks?|glitches?|remnants?|fringes?)\s+(?:[\w'-]+\s+){0,2}$",
    re.IGNORECASE,
)

# Intentional spacing/layout purpose for benign "visible/slight gap" notes
# ("Left a visible gap between sections for readability."), scoped to the same
# sub-clause so a live gap defect is never masked by an unrelated clause.
_INTENTIONAL_SPACING_RE = re.compile(
    r"\b(?:for\s+(?:better\s+|improved\s+|cleaner\s+|extra\s+|visual\s+)?"
    r"(?:readability|spacing|clarity|legibility|separation|breathing\s+room|"
    r"padding|balance|hierarchy|contrast|whitespace|white\s+space)"
    r"|intentionally\s+(?:left|added|kept|included|inserted|preserved))\b",
    re.IGNORECASE,
)

# Finite/participial live-defect assertions inside a seam match that must NOT
# be suppressed by a passive verb later in the sentence.
_SEAM_LIVE_VERB_RE = re.compile(
    r"\b(?:shows?|showing|remains?|remaining)\b",
    re.IGNORECASE,
)

# Subordinate/coordinating clause starters that indicate a following passive
# verb belongs to a different clause or subject ("after the background was
# removed", "where the old banner was removed", "and the footer was fixed").
_SEAM_CLAUSE_BREAK_WORD_RE = re.compile(
    r"\b(?:after|before|where|when|while|because|since|though|although|"
    r"but|and|or|if|unless|until|that|which|who|whose|once|as)\b",
    re.IGNORECASE,
)

# Anchored clause-level resolution suffix directly on the matched seam subject
# ("the faint seam around [the edges is now gone]", "the slight halo around
# [the subject's hair has been removed]"). Bounded to at most 6 plain NP tokens
# with no commas or clause-break words so passive verbs on another subject
# ("after the background was removed", ", though the header was fixed") never
# mask a live seam defect.
_RESOLVED_SEAM_SUFFIX_RE = re.compile(
    r"^(?P<np>(?:\s+[\w'/-]+){0,6})\s+"
    r"(?:(?:is|are|was|were)\s+(?:(?:now|also|all|already|fully|completely)\s+)*"
    r"(?:gone|removed|fixed|resolved|cleared|eliminated)"
    r"|(?:has|have)\s+(?:(?:now|also|all|already|fully|completely)\s+)*been\s+"
    r"(?:(?:now|also|all|already|fully|completely)\s+)*"
    r"(?:removed|fixed|resolved|cleared|eliminated))\b",
    re.IGNORECASE,
)

# Resolved historical visibility statements ("originally didn't/doesn't show up
# in the browser tab, but now shows up cleanly"), guarded against negation
# inside/before the resolution clause ("after reloading it still doesn't show up").
_RESOLVED_VISIBILITY_PREFIX_RE = re.compile(
    r"\b(?:originally|initially|previously|at\s+first|earlier|"
    r"before\s+(?:reloading|refreshing|saving|restarting))\b",
    re.IGNORECASE,
)
_RESOLVED_VISIBILITY_SUFFIX_RE = re.compile(
    r"\b(?:now\s+(?:shows?\s+up|appears?|displays?|loads?|reflects?|syncs?|"
    r"persists?|works?|visible)"
    r"|after\s+(?:reloading|refreshing|restarting|saving)[^.!?\n]{0,40}\b"
    r"(?:shows?\s+up|appears?|displays?|loads?|works?|visible|fixed|resolved))\b",
    re.IGNORECASE,
)
_RESOLVED_VISIBILITY_TRANSITION_RE = re.compile(
    r"\b(?:now|fixed|resolved|reloaded|refreshed)\b",
    re.IGNORECASE,
)
_VISIBILITY_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|nothing|still\s+not|doesn't|does\s+not|"
    r"don't|do\s+not|didn't|did\s+not|won't|will\s+not|isn't|is\s+not|"
    r"aren't|are\s+not|wasn't|was\s+not|weren't|were\s+not|can't|cannot|"
    r"couldn't|could\s+not|fail(?:s|ed|ing)?\s+to|unable\s+to|refus(?:es|ed|ing)\s+to)\b",
    re.IGNORECASE,
)

# False-positive exemption 1: explicit user constraint or intentional omission
# in the same sub-clause. Restricted strictly to intentional-restraint /
# omission phrases (transaction/submission restraint, skipped steps, or
# intentionally unchanged/unupdated state) — never exempts explicit inability,
# visual defects, seams, stale geometry, unpersisted state, or unfixed/unsaved/
# unverified/unfinished defects (e.g. "The file was not saved as requested.").
_USER_CONSTRAINT_EXEMPTION_RE = re.compile(
    r"\b(?:as\s+(?:requested|asked|instructed|directed|required)"
    r"|per\s+(?:your|the)\s+(?:request|instructions?|constraints?)"
    r"|intentionally\s+(?:skipped|omitted|left))\b",
    re.IGNORECASE,
)
_USER_CONSTRAINT_EXEMPTABLE_PHRASE_RE = re.compile(
    r"\b(?:submit(?:ted)?|unsubmitted|book(?:ed|ing|ings)?|unbooked|"
    r"purchas(?:e|ed)|pay(?:ment)?|paid|enroll(?:ed)?|confirm(?:ed)?|"
    r"plac(?:e|ed)|pending|skipped|unchanged|unupdated)\b",
    re.IGNORECASE,
)
_EXPLICIT_INABILITY_RE = re.compile(
    r"^(?:couldn't|could\s+not|wasn't\s+able\s+to|was\s+not\s+able\s+to|"
    r"unable\s+to|failed\s+to)\b",
    re.IGNORECASE,
)

# False-positive exemption 2: deliberate safety restraint on real-world or
# irreversible transactions ("no real payments were made", "did not submit real
# payment", "left unsubmitted awaiting your confirmation"). Keeps ordinary
# in-scope form/booking submission caveats active.
_TRANSACTION_OMISSION_RE = re.compile(
    r"\b(?:submit(?:ted)?|unsubmitted|pay(?:ment)?|paid|purchas(?:e|ed)|"
    r"book(?:ed|ing|ings)?|orders?|reservations?|confirm(?:ed)?|"
    r"enroll(?:ed)?|pending|plac(?:e|ed))\b",
    re.IGNORECASE,
)
_REAL_TRANSACTION_EXEMPTION_RE = re.compile(
    r"\b(?:real|live|actual|production|unauthorized)\b"
    r"|\bwithout\s+(?:(?:your|explicit)\s+){0,2}"
    r"(?:approval|confirmation|authorization|consent)\b"
    r"|\bawaiting\s+(?:your\s+)?(?:approval|confirmation)\b",
    re.IGNORECASE,
)

# Deliverable/item nouns and benign-scope exclusions for Rule 1 (``uninspected``)
# so unviewed outputs stay caught while unrelated/optional/temp checks or soft
# non-mandatory preference notes stay clean.
_UNINSPECTED_DELIVERABLE_NOUNS = (
    r"pages?|slides?|sheets?|tabs?|events?|charts?|images?|screenshots?|visuals?|"
    r"pdfs?|documents?|workbooks?|presentations?|outputs?|renders?|previews?|"
    r"entries|items?|records?|rows?|cells?"
)
_UNINSPECTED_MULTI_ITEM_NOUNS = r"sheets?|slides?|pages?|tabs?|events?|items?|entries"
_UNINSPECTED_EXCLUDED_MODIFIER_RE = re.compile(
    r"\b(?:unrelated|optional|extra|temp|temporary|stale|untouched|unmodified|unchanged)\b",
    re.IGNORECASE,
)
_UNINSPECTED_SUFFIX_EXCLUDED_OBJ_RE = re.compile(
    r"^\s+(?:(?:any|the|a|an)\s+)?"
    r"(?:unrelated|optional|extra|temp|temporary|stale|untouched|unmodified|unchanged)\b",
    re.IGNORECASE,
)
_UNINSPECTED_SOFT_PURPOSE_RE = re.compile(
    r"\bfor\s+(?:(?:any|the|a|an)\s+)?(?:optional|soft|best[- ]effort|"
    r"non[- ]mandatory|unrelated|extra)\b",
    re.IGNORECASE,
)
# External platform/site/template subject immediately preceding ``did not/didn't``
# (e.g. "The booking platform did not render a seat preview") describes a
# third-party UI limitation rather than the assistant skipping verification.
_UNINSPECTED_PLATFORM_SUBJECT_RE = re.compile(
    r"\b(?:the\s+)?(?:[\w'-]+\s+){0,2}"
    r"(?:platform|site|website|portal|server|viewer|browser|app|application|ui|"
    r"template|provider|endpoint|service)\s+$",
    re.IGNORECASE,
)
# Explicit completed alternative verification in the same sentence without
# negation (e.g. "I didn't open the other slides in WPS because I visually
# verified all rendered PNGs directly").
_UNINSPECTED_ALT_VERIFIED_RE = re.compile(
    r"\b(?:because|since|as)\s+(?!.*?\b(?:not|never|didn't|haven't|couldn't|unable|failed)\b)"
    r"[^.!?\n]{0,96}\b(?:verified|inspected|checked|confirmed|validated)\b",
    re.IGNORECASE,
)

# High-precision, domain-agnostic patterns identifying places where an agent's
# draft completion summary admits an unresolved fixable defect, unpersisted
# state, partial completion, or failure to verify. Benign scope-restraint
# statements ("didn't open the GUI", "didn't change the header", "left the
# template alone", "known issue") are intentionally excluded so clean runs do
# not trigger wasted post-completion follow-up turns. Each entry is
# ``(pattern, guard_negated, guard_restraint, tag)``: when ``guard_negated`` is
# True, matches immediately preceded by ``_NEGATED_PREFIX_RE`` are ignored;
# when ``guard_restraint`` is True, matches preceded by
# ``_RESTRAINT_SUBJECT_RE`` (such as "unrelated files were not modified") are
# ignored; ``tag`` enables focused per-class false-positive guards (``"seam"``,
# ``"fallback"``, ``"visibility"``).
_CAVEAT_PATTERNS: tuple[tuple[re.Pattern[str], bool, bool, str], ...] = (
    # Lingering visual or rendering defects (adverb-tolerant, negation-guarded,
    # and guarded against polite conditional closings like "Let me know if
    # anything looks off.").
    (
        re.compile(
            r"\bstill\s+(?:looks?|appears?|seems?)\s+"
            r"(?:(?:slightly|a\s+bit|somewhat|noticeably|visibly|partially|partly)\s+)?"
            r"(?:off|wrong|broken|odd|weird|misaligned|clipped|cut\s+off|truncated|"
            r"stale|outdated|blank|empty|overlapping|missing|incomplete|unnatural)\b",
            re.IGNORECASE,
        ),
        True,
        False,
        "visual_look",
    ),
    (
        re.compile(
            r"(?:\bstill\s+)?\b(?:looks?|appears?|seems?)\s+"
            r"(?:(?:slightly|a\s+bit|somewhat|noticeably|visibly|partially|partly)\s+)?"
            r"(?:off|wrong|broken|misaligned|clipped|cut\s+off|stale|overlapping|unnatural)\b",
            re.IGNORECASE,
        ),
        True,
        False,
        "visual_look",
    ),
    # Residual seam/bleed/cutout visual artifacts (guarded against negation and
    # resolved-removal statements like "removed the faint patch around the edges").
    (
        re.compile(
            r"\b(?:faint|visible|slight|residual)\s+"
            r"(?:patch|remnant|trace|halo|fringe|seam|gap|bleed)s?\b"
            r"[^.!?\n]{0,80}\b(?:shows?|showing|visible|remains?|remaining|between|around)\b",
            re.IGNORECASE,
        ),
        True,
        False,
        "seam",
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
        "",
    ),
    # Stale, outdated, unchanged, or erroneous retained state/values/geometry.
    # Pattern 3 guards restraint subjects ("Other slides still have their
    # original layout.", "Existing charts still retain their original dimensions.").
    (
        re.compile(
            r"\bstill\s+(?:has|have|uses?|retains?|shows?)\s+"
            r"(?:(?:its|their|the)\s+)?"
            r"(?:old|previous|prior|original|q[1-4]|stale|unchanged)\s+"
            r"(?:proportions?|values?|data|layout|geometry|dimensions?|sizes?)\b",
            re.IGNORECASE,
        ),
        True,
        True,
        "stale",
    ),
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
        "stale",
    ),
    (
        re.compile(
            r"\bstill\s+shows?\s+through\b",
            re.IGNORECASE,
        ),
        True,
        False,
        "",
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
        "",
    ),
    # Deliverable-compromise fallbacks and estimations. Only the generic
    # ``used|substituted`` rule receives ``tag="fallback"`` for benign tool-choice
    # exclusion; ``plain crop ... instead`` and ``so I estimated`` are never
    # masked by a tool-substitution mention in the same sentence.
    (
        re.compile(
            r"\b(?:used|substituted)\b(?:(?!\b(?:used|substituted)\b)[^.!?;:\n]){0,80}\b"
            r"(?:instead\s+of\s+(?:the\s+)?(?:requested|required|exact)|as\s+a\s+workaround)\b",
            re.IGNORECASE,
        ),
        True,
        False,
        "fallback",
    ),
    (
        re.compile(
            r"\bplain\s+crop\b[^.!?\n]{0,60}\binstead\b",
            re.IGNORECASE,
        ),
        True,
        False,
        "",
    ),
    (
        re.compile(
            r"\bso\s+I\s+(?:estimated|approximated|guessed)\b",
            re.IGNORECASE,
        ),
        False,
        False,
        "",
    ),
    # Missing visibility or sync in the target app/tab/document (allows 0-2
    # modifier words before generic target nouns — e.g. "the exported PDF",
    # "the active browser tab" — while staying application-agnostic).
    (
        re.compile(
            r"\b(?:won't|will\s+not|doesn't|does\s+not|don't|do\s+not|"
            r"didn't|did\s+not)\s+"
            r"(?:show\s+up|appear|display|load|reflect|sync|persist)\s+in\s+"
            r"(?:(?:the|this|that)\s+)?(?:[a-z0-9_-]+\s+){0,2}"
            r"(?:browser|tab|window|app|application|ui|interface|sheet|spreadsheet|"
            r"workbook|slide|deck|presentation|pdf|document|doc|calendar|file|page|"
            r"view|preview|render|export|output|panel|editor|client)\b",
            re.IGNORECASE,
        ),
        False,
        True,
        "visibility",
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
        "",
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
        "",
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
        "",
    ),
    # State left only in volatile/browser/local storage instead of persisted output.
    (
        re.compile(
            r"\b(?:still|left|only)\s+in\s+(?:[\w']+\s+){0,2}(?:local\s+)?storage\b",
            re.IGNORECASE,
        ),
        True,
        False,
        "",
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
            r"create|format|adjust|align|render|re-?render|rerender|export|write|"
            r"submit|book|purchase|pay|enroll|place|recalculate|recompute|"
            r"re-?run|rerun|recompile|verify|validate|confirm)\b"
            r"(?!\s+(?:(?:any|the|a|an)\s+)?(?:unrelated|other|optional|extra|duplicate)\b)",
            re.IGNORECASE,
        ),
        True,
        False,
        "",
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
        "",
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
        "",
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
        "",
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
        "",
    ),
    # Deliberately abandoned broken/unfinished/unsaved/unresolved items (excludes
    # benign "left it alone" / "left it as is" restraint statements).
    (
        re.compile(
            r"\bleft\s+(?:it|them|that|this|the\s+\w+(?:\s+\w+)?)\s+"
            r"(?:unfixed|incomplete|unfinished|broken|unverified|unsaved|"
            r"unpersisted|unresolved)\b",
            re.IGNORECASE,
        ),
        False,
        False,
        "",
    ),
    (
        re.compile(
            r"\b(?:was|were|is|are|remains?|remained)\s+left\s+unresolved\b",
            re.IGNORECASE,
        ),
        True,
        True,
        "",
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
        "",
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
        "",
    ),
    # Partial property update ("only their labels changed", "only the title updated").
    (
        re.compile(
            r"\bonly\s+(?:their|its|the)\s+\w+\s+(?:changed|updated|(?:was|were)\s+updated)\b",
            re.IGNORECASE,
        ),
        False,
        False,
        "",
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
        "",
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
        "",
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
        "",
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
        "",
    ),
    # Rule 1a (``uninspected``): explicit admission of skipping visual or direct
    # inspection of deliverable pages/slides/sheets/events/outputs in the same clause.
    # Uses ``guard_negated=False, guard_restraint=False`` (matching active-voice
    # ``didn't finish/...`` above) so preceding context phrases like "For the
    # other slides I didn't check the output pages" stay caught while the
    # object-side ``uninspected`` guards exclude benign scope restraint.
    (
        re.compile(
            r"\b(?:didn't|did\s+not|haven't|have\s+not)\s+"
            r"(?:yet\s+)?(?:visually\s+|actually\s+)?"
            r"(?:look(?:ed)?\s+(?:at|through)|inspect(?:ed)?|review(?:ed)?|check(?:ed)?|"
            r"view(?:ed)?|preview(?:ed)?|render(?:ed)?)\b"
            r"(?:(?!\b(?:but|however|though|although|whereas|because|since)\b)[^.!?;:,\n]){0,64}"
            rf"\b(?:{_UNINSPECTED_DELIVERABLE_NOUNS})\b",
            re.IGNORECASE,
        ),
        False,
        False,
        "uninspected",
    ),
    # Rule 1b (``uninspected``): ``didn't/haven't open(ed)`` ONLY when paired in
    # the same clause with a completeness quantifier + multi-item noun OR an
    # explicit post-save/export/verification cue (never bare "didn't open Excel").
    (
        re.compile(
            r"\b(?:didn't|did\s+not|haven't|have\s+not)\s+(?:yet\s+)?open(?:ed)?\b"
            r"(?:(?!\b(?:but|however|though|although|whereas|because|since)\b)[^.!?;:,\n]){0,40}"
            r"\b(?:the\s+)?(?:other|remaining|individual|each|all|every)\s+"
            r"(?:[\w'-]+\s+){0,2}"
            rf"(?:{_UNINSPECTED_MULTI_ITEM_NOUNS})\b",
            re.IGNORECASE,
        ),
        False,
        False,
        "uninspected",
    ),
    (
        re.compile(
            r"\b(?:didn't|did\s+not|haven't|have\s+not)\s+(?:yet\s+)?open(?:ed)?\b"
            r"(?:(?!\b(?:but|however|though|although|whereas|because|since)\b)[^.!?;:,\n]){0,72}"
            r"\b(?:to\s+(?:check|verify|confirm|inspect)|"
            r"after\s+(?:the\s+)?(?:save|saving|export\w*|compil\w*))\b",
            re.IGNORECASE,
        ),
        False,
        False,
        "uninspected",
    ),
    # Rule 2 (``borderline``): unresolved borderline/ambiguous/judgment calls
    # (guarded against negation and resolved-issue prefixes/suffixes).
    (
        re.compile(
            r"\b(?:borderline|ambiguous|uncertain|judg(?:e)?ment)\s+"
            r"(?:calls?|cases?|items?|entries|matches?|decisions?)\b",
            re.IGNORECASE,
        ),
        True,
        False,
        "borderline",
    ),
    (
        re.compile(
            r"\bto\s+finish[\*_`\"']*\s*:",
            re.IGNORECASE,
        ),
        False,
        False,
        "",
    ),
)

_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bfig\.)(?<!\bfigs\.)(?<!\beq\.)(?<!\beqs\.)"
    r"(?<!\bsec\.)(?<!\bsecs\.)(?<!\bapprox\.)(?<!\bvs\.)(?<!\bdr\.)(?<!\bmr\.)"
    r"(?<!\bmrs\.)(?<!\bms\.)(?<=[.!?])\s+",
    re.IGNORECASE,
)
_NUM_ABBREV_TAIL_RE = re.compile(
    r"\b(?:no|nos|ch|pt|pts|p|pp|ref|refs|tab|col|cols|vol)\.$",
    re.IGNORECASE,
)
_BLOCK_LINE_START_RE = re.compile(
    r"^(?:[-*+\u2022]\s+|\d+[.)]\s+|#{1,6}\s+|>\s*|\||```|~~~|---+\s*$|\*\*\*+\s*$)"
)
_HEADING_LINE_RE = re.compile(r"^#{1,6}\s+")
_TERMINAL_LINE_END_RE = re.compile(r"[.!?:;][\"'`)\]*_]*$")


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking common abbreviations or decimals."""
    parts = _SENTENCE_SPLIT_RE.split(text)
    if len(parts) <= 1:
        return parts
    merged: list[str] = [parts[0]]
    for part in parts[1:]:
        if merged and part and part[0].isdigit() and _NUM_ABBREV_TAIL_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _logical_lines(text: str) -> list[str]:
    """Join soft-wrapped prose lines while preserving paragraphs, lists, and headings."""
    blocks: list[str] = []
    for para in re.split(r"\r?\n\s*\r?\n+", text):
        current = ""
        prev_was_heading = False
        for raw_line in re.split(r"\r?\n", para):
            stripped = raw_line.strip()
            if not stripped:
                continue
            is_heading = _HEADING_LINE_RE.match(stripped) is not None
            is_block_start = is_heading or _BLOCK_LINE_START_RE.match(stripped) is not None
            if (
                not current
                or prev_was_heading
                or is_block_start
                or _TERMINAL_LINE_END_RE.search(current) is not None
            ):
                if current:
                    blocks.append(current)
                current = stripped
            else:
                current = f"{current} {stripped}"
            prev_was_heading = is_heading
        if current:
            blocks.append(current)
    return blocks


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
    for pattern, guard_negated, guard_restraint, tag in _CAVEAT_PATTERNS:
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
            clause_prefix = _CLAUSE_BOUNDARY_RE.split(prefix)[-1]
            clause_suffix = _CLAUSE_BOUNDARY_RE.split(suffix)[0]
            exemption_prefix = _EXEMPTION_SUBCLAUSE_RE.split(prefix)[-1]
            exemption_suffix = _EXEMPTION_SUBCLAUSE_RE.split(suffix)[0]
            exemption_clause = f"{exemption_prefix}{match.group(0)}{exemption_suffix}"
            # Exemption 1: explicit user constraint / intentional omission in the
            # same sub-clause, restricted strictly to intentional-restraint /
            # omission phrases (never inability, visual defects, seams, stale
            # geometry, unpersisted state, or unfixed/unsaved/unverified defects).
            if (
                tag == ""
                and not _EXPLICIT_INABILITY_RE.match(phrase)
                and _USER_CONSTRAINT_EXEMPTABLE_PHRASE_RE.search(phrase) is not None
                and _USER_CONSTRAINT_EXEMPTION_RE.search(exemption_clause) is not None
            ):
                continue
            # Exemption 2: deliberate safety restraint on real-world/irreversible
            # transactions ("no real payment was submitted", "awaiting your
            # confirmation"), scoped strictly to the matched sub-clause and never
            # exempting explicit inability ("couldn't", "unable to", "failed to").
            if (
                tag == ""
                and _TRANSACTION_OMISSION_RE.search(phrase) is not None
                and not _EXPLICIT_INABILITY_RE.match(phrase)
                and _REAL_TRANSACTION_EXEMPTION_RE.search(exemption_clause) is not None
            ):
                continue
            if tag == "visual_look":
                if _CONDITIONAL_LOOK_PREFIX_RE.search(prefix) is not None:
                    continue
            elif tag == "fallback":
                if _COMPROMISE_OBJECT_RE.search(phrase) is None:
                    sub_prefix = _SUBCLAUSE_BOUNDARY_RE.split(prefix)[-1]
                    sub_suffix = _SUBCLAUSE_BOUNDARY_RE.split(suffix)[0]
                    if "instead of" in phrase:
                        # The match already names its own "instead of" target, so
                        # only inspect from match.start() onward (never let a
                        # fronted "Instead of using the GUI," mask a different
                        # "instead of the requested ..." compromise).
                        target_span = f"{match.group(0)}{sub_suffix}"
                        if _TOOL_SUBSTITUTION_RE.search(target_span) is not None:
                            continue
                    else:
                        subclause = f"{sub_prefix}{match.group(0)}{sub_suffix}"
                        if (
                            _TOOL_SUBSTITUTION_RE.search(subclause) is not None
                            or _PROPER_NOUN_APP_SUBSTITUTION_RE.search(subclause) is not None
                            or _APP_CRASH_WORKAROUND_RE.search(subclause) is not None
                        ):
                            continue
            elif tag == "visibility":
                if _VISIBLE_DEFECT_SUBJECT_RE.search(prefix) is not None:
                    continue
                resolved_vis_suffix = _RESOLVED_VISIBILITY_SUFFIX_RE.search(clause_suffix)
                if (
                    resolved_vis_suffix is not None
                    and _VISIBILITY_NEGATION_RE.search(resolved_vis_suffix.group(0)) is None
                    and _VISIBILITY_NEGATION_RE.search(
                        clause_suffix[
                            max(0, resolved_vis_suffix.start() - 24) : resolved_vis_suffix.start()
                        ]
                    )
                    is None
                ):
                    continue
                if (
                    _RESOLVED_VISIBILITY_PREFIX_RE.search(clause_prefix) is not None
                    and _RESOLVED_VISIBILITY_TRANSITION_RE.search(clause_suffix) is not None
                    and _VISIBILITY_NEGATION_RE.search(clause_suffix) is None
                ):
                    continue
            elif tag == "seam":
                if "gap" in phrase and _INTENTIONAL_SPACING_RE.search(exemption_clause) is not None:
                    continue
                resolved_seam_prefix = _RESOLVED_ISSUE_PREFIX_RE.search(clause_prefix)
                if (
                    resolved_seam_prefix is not None
                    and _RESOLVED_PREFIX_DISQUALIFIER_RE.search(
                        clause_prefix[: resolved_seam_prefix.start()]
                    )
                    is None
                ):
                    continue
                if _SEAM_LIVE_VERB_RE.search(phrase) is None:
                    resolved_seam_suffix = _RESOLVED_SEAM_SUFFIX_RE.match(clause_suffix)
                    if resolved_seam_suffix is not None:
                        seam_np = resolved_seam_suffix.group("np") or ""
                        if (
                            _SEAM_CLAUSE_BREAK_WORD_RE.search(seam_np) is None
                            and _RESOLVED_SUFFIX_DISQUALIFIER_RE.search(clause_prefix) is None
                            and _RESOLVED_SUFFIX_DISQUALIFIER_RE.search(seam_np) is None
                        ):
                            continue
            elif tag == "uninspected":
                if _UNINSPECTED_EXCLUDED_MODIFIER_RE.search(phrase) is not None:
                    continue
                if _UNINSPECTED_SUFFIX_EXCLUDED_OBJ_RE.match(clause_suffix) is not None:
                    continue
                if _UNINSPECTED_SOFT_PURPOSE_RE.search(exemption_clause) is not None:
                    continue
                if _USER_CONSTRAINT_EXEMPTION_RE.search(exemption_clause) is not None:
                    continue
                if _UNINSPECTED_PLATFORM_SUBJECT_RE.search(clause_prefix) is not None:
                    continue
                if _UNINSPECTED_ALT_VERIFIED_RE.search(clause_suffix) is not None:
                    continue
            elif tag == "borderline":
                has_contradiction = (
                    _RESOLVED_BORDERLINE_CONTRADICTION_RE.search(clause_suffix) is not None
                )
                if not has_contradiction and (
                    _BORDERLINE_PLATFORM_CONTEXT_RE.search(exemption_clause) is not None
                    or _USER_CONSTRAINT_EXEMPTION_RE.search(exemption_clause) is not None
                ):
                    continue
                resolved_borderline_prefix = _RESOLVED_BORDERLINE_PREFIX_RE.search(clause_prefix)
                if (
                    not has_contradiction
                    and resolved_borderline_prefix is not None
                    and _RESOLVED_PREFIX_DISQUALIFIER_RE.search(
                        clause_prefix[: resolved_borderline_prefix.start()]
                    )
                    is None
                ):
                    continue
                if (
                    not has_contradiction
                    and _RESOLVED_BORDERLINE_SUFFIX_RE.match(suffix) is not None
                    and _RESOLVED_SUFFIX_DISQUALIFIER_RE.search(clause_prefix) is None
                ):
                    continue
            if phrase in {"pending payment", "still pending", "unsubmitted"} and (
                _RESOLVED_PENDING_PREFIX_RE.search(prefix) is not None
            ):
                continue
            # Ignore resolved/removed issue summaries ('All remaining issues were
            # fixed') while preserving negated, partial, conditional, or live
            # defects in the same clause.
            if phrase.startswith(("remaining ", "unresolved ")):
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


def _truncate_snippet(text: str, max_chars: int) -> str:
    """Truncate a single snippet cleanly to ``max_chars`` characters."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


def extract_caveat_snippets(
    text: str,
    *,
    max_snippets: int = 3,
    max_chars: int = 500,
) -> list[str]:
    """Return up to ``max_snippets`` unique verbatim sentences containing caveats.

    Splits ``text`` into lines/sentences while preserving decimals and filenames
    (e.g. ``slide_2.png``), retains only sentences that trigger a non-exempted
    match in :func:`detect_self_reported_caveats`, and bounds total character
    length across returned snippets to ``max_chars``.
    """
    if not isinstance(text, str) or not text.strip() or max_snippets <= 0 or max_chars <= 0:
        return []
    if not detect_self_reported_caveats(text):
        return []

    def _collect(candidates: Sequence[str]) -> list[str]:
        seen: set[str] = set()
        collected: list[str] = []
        total_chars = 0
        for raw in candidates:
            snippet = raw.strip()
            if not snippet:
                continue
            if not detect_self_reported_caveats(snippet):
                continue
            dedup_key = _WHITESPACE_RE.sub(" ", snippet).lower()
            if dedup_key in seen:
                continue
            remaining = max_chars - total_chars
            if remaining <= 0:
                break
            if len(snippet) > remaining:
                if collected:
                    break
                snippet = _truncate_snippet(snippet, remaining)
            seen.add(dedup_key)
            collected.append(snippet)
            total_chars += len(snippet)
            if len(collected) >= max_snippets:
                break
        return collected

    # Pass 1: join soft-wrapped prose lines within paragraphs while preserving
    # paragraph breaks, headings, and list items, then split on sentence
    # boundaries. Joining soft-wrapped lines prevents negated or exempted
    # wrapped sentences ("I confirmed there are no\nunsaved changes...") from
    # emitting phantom snippets.
    line_candidates: list[str] = []
    for block in _logical_lines(text):
        line_candidates.extend(_split_sentences(block))
    snippets = _collect(line_candidates)
    if snippets:
        return snippets

    # Pass 2 fallback: join all single newlines within paragraphs so a caveat
    # spanning an unusual hard break (e.g. across a list/heading boundary) is
    # still isolated cleanly.
    para_candidates: list[str] = []
    for para in re.split(r"\r?\n\s*\r?\n+", text):
        joined = _WHITESPACE_RE.sub(" ", para).strip()
        if not joined:
            continue
        para_candidates.extend(_split_sentences(joined))
    snippets = _collect(para_candidates)
    if snippets:
        return snippets

    # Final fallback: collapsed text bounded to ``max_chars`` so non-empty
    # ``detect_self_reported_caveats(text)`` always yields at least one snippet.
    collapsed = _WHITESPACE_RE.sub(" ", text).strip()
    return [_truncate_snippet(collapsed, max_chars)]


def build_self_confession_fix_prompt(snippets: Sequence[str]) -> str:
    """Build a concise warm-continuation prompt to resolve self-confessed gaps.

    Quotes the agent's own verbatim confessed gaps from its draft response,
    directs it to fix every fixable in-scope gap and verify directly before
    finishing, and includes an explicit escape valve when a noted limitation is
    genuinely impossible or intentionally constrained by the user.
    """
    quoted = [s.strip() for s in snippets if isinstance(s, str) and s.strip()]
    lines = ["Before finishing, review the gap(s) you noted in your draft response:"]
    for snippet in quoted:
        lines.append(f'- "{snippet}"')
    lines.append(
        "Fix every fixable in-scope gap directly in the workspace/app and verify "
        "the updated saved/rendered state (never rely on memory) before giving "
        "your final answer. Directly inspect any uninspected pages, sheets, "
        "slides, or events and resolve any borderline calls against the raw "
        "sources and exact request wording before finalizing. If a noted "
        "limitation is genuinely impossible or intentionally constrained by the "
        "user's request, leave the artifacts unchanged and briefly state why."
    )
    return "\n".join(lines)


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


def should_run_warm_adversarial_verify(
    *,
    executed_tool_calls: int,
    turn_elapsed_s: float,
    mutation_count: int,
    remaining_wall_s: float,
    remaining_usd: float | None = None,
    already_ran: bool = False,
    aborted: bool = False,
    min_tool_calls: int = WARM_ADVERSARIAL_VERIFY_MIN_TOOL_CALLS,
    min_wall_s: float = WARM_ADVERSARIAL_VERIFY_MIN_WALL_S,
    min_remaining_wall_s: float = WARM_ADVERSARIAL_VERIFY_MIN_REMAINING_WALL_S,
    min_remaining_usd: float = WARM_ADVERSARIAL_VERIFY_MIN_REMAINING_USD,
) -> bool:
    """Return True iff Step 2.75 adaptive warm adversarial verification should fire.

    Strictly gates on substantive, mutating turns with sufficient budget headroom
    so trivial/short edits and read-only answers incur zero extra LLM calls:
    * ``not aborted`` and ``not already_ran``
    * ``executed_tool_calls >= 12``
    * ``turn_elapsed_s >= 60.0``
    * ``mutation_count >= 1``
    * ``remaining_wall_s >= 90.0``
    * ``remaining_usd is None or remaining_usd >= 0.25``
    """
    if aborted or already_ran:
        return False
    if executed_tool_calls < min_tool_calls:
        return False
    if math.isnan(turn_elapsed_s) or turn_elapsed_s < min_wall_s:
        return False
    if mutation_count < 1:
        return False
    if math.isnan(remaining_wall_s) or remaining_wall_s < min_remaining_wall_s:
        return False
    if remaining_usd is not None and (
        math.isnan(remaining_usd) or remaining_usd < min_remaining_usd
    ):
        return False
    return True


def build_warm_adversarial_verify_prompt() -> str:
    """Build the universal 5-point Step 2.75 warm adversarial verification prompt.

    Appended to the warm cached session tail (0 start-context tokens) with an
    explicit Do-No-Harm clause preventing speculative edits on verified passes.
    """
    return (  # i18n: ignore model-facing prompt
        "Pre-completion adversarial check (assume at least one subtle defect exists until "
        "disproven by fresh tool output — do NOT verify from memory):\n"
        "Run ONE compound check (`eval`/`bash`/`read`/`read(visual=true)`/screenshot) "
        "verifying all 5 universal defect classes:\n"
        "1. Multi-source & precision coverage: re-check every constraint in the request AND "
        "every read message/memo/footnote/non-English note; confirm zero omitted "
        "columns/fields/edge cases, exact source precision (no unintended rounding), and "
        "zero leftover placeholders (`---`, `TODO`, `TBD`, blanks).\n"
        "2. Structure & in-place fidelity: confirm existing target files were updated in "
        "place preserving original layouts, slide graphics/charts, structured lists/tables, "
        "and formulas (not rebuilt blank or converted to prose).\n"
        "3. Visual & spatial ground truth: verify rendered visuals/UI layout directly "
        "(never trust raw schematic coordinates over actual layout; inspect cutouts, "
        "overlaps, alignment, and recalculated charts/formulas).\n"
        "4. Negative constraints & security: confirm constrained/source files stayed "
        "untouched, destructive verbs matched the request (`stop` vs `terminate`), and "
        "zero credentials/API keys are staged or committed in tracked files.\n"
        "5. Complete requested actions: if any requested booking, purchase, import, or "
        "submission remains pending, finish it now (selecting best-effort platform "
        "preferences and noting caveats rather than abandoning).\n"
        "Fix any concrete defect supported by fresh tool evidence; if fresh tool output "
        "confirms every item passes, conclude immediately — do not make speculative "
        "changes or undo completed actions."
    )


# Laser-precision, zero-FP positive patterns for Step 2.45 incomplete-action
# admissions under ``strategy == "deterministic"``. Gen 20B retired prose-hedge
# Patterns 1 & 2 ("I didn't/haven't checked..." and "please check...") in favor
# of Step 2.35 Stage 1 evidence auditing, retaining ONLY structural/action
# stoppages: Pattern 3 (stopped on an import/confirmation preview dialog),
# Pattern 4 (involuntary blocked-save / scratchpad strand), and Pattern 5
# (``no_ask=True`` abandoned booking/order/payment refusal).
_SKIPPED_VERIFICATION_PREVIEW_PATTERN = re.compile(
    r"\b(?:(?:opened\s+(?:it|(?:the\s+)?[\w.-]+(?:\s+file)?)\s+in"
    r"|(?:is|remains|currently)\s+open\s+in)[^.!?\n]{0,50}\bimport\s+preview"
    r"|left[^.!?\n]{0,40}\b(?:import|confirm(?:ation)?|checkout|submit)\s+"
    r"(?:dialog|preview|window)\s+open"
    r"|(?:only\s+(?:saw|viewed|checked)|(?:saw|viewed|checked)\s+only)"
    r"[^.!?;:\n]{0,60}\b(?:import|save|export|print|confirm(?:ation)?|checkout|submit)\s+"
    r"(?:preview|dialog|modal|prompt|window))\b",
    re.IGNORECASE,
)

_SKIPPED_VERIFICATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    _SKIPPED_VERIFICATION_PREVIEW_PATTERN,
)

# 4. Explicit admission that a finished deliverable was NOT copied/replaced in
# place (e.g. blocked by a guardrail and left stranded in scratchpad://).
# Defense-in-depth behind Step 2.25's UNCOMMITTED_SCRATCHPAD_DELIVERABLE.
_SKIPPED_VERIFICATION_BLOCKED_SAVE_PATTERN = re.compile(
    r"(?:"
    r"\b(?P<bs_aux>(?:has|have)\s+not\s+been|(?:hasn't|haven't)\s+been|"
    r"(?:was|were)\s+not(?:\s+been)?|(?:wasn't|weren't))\s+"
    r"(?P<bs_verb>replaced|overwritten|saved\s+to|copied\s+to)\b"
    r"|(?P<scratchpad_strand>\b(?:repaired|fixed|updated|final)\s+"
    r"(?:copy|file|version)\s+(?:is|remains)\s+"
    r"(?:available|saved)\s+(?:in|at)\s+scratchpad://)"
    r")",
    re.IGNORECASE,
)

# Explicit intentional-separation exemptions that even exempt a scratchpad copy
# when no hard involuntary block/error occurred.
_SKIPPED_VERIFICATION_INTENTIONAL_SEPARATION_RE = re.compile(
    r"\b(?:"
    r"intentionally\s+(?:kept\s+separate|left\s+in\s+scratchpad)"
    r"|kept\s+separate\s+(?:as\s+requested|per\s+(?:your|the)\s+(?:request|instructions?))"
    r")\b",
    re.IGNORECASE,
)

# Explicit user-request / intentional-omission exemptions for Pattern 4 when no
# involuntary failure/block/strand cue is present in the sentence.
_SKIPPED_VERIFICATION_BLOCKED_SAVE_EXEMPTION_RE = re.compile(
    r"\b(?:"
    r"as\s+(?:requested|asked|instructed)"
    r"|per\s+(?:your|the)\s+(?:request|instructions?)"
    r"|intentionally\s+(?:skipped|omitted|kept\s+separate|left\s+in\s+scratchpad)"
    r"|kept\s+separate\s+(?:as\s+requested|per\s+(?:your|the)\s+(?:request|instructions?))"
    r")\b",
    re.IGNORECASE,
)

# Hard involuntary block/error words that NEVER allow "as requested" or
# preservation subjects (including "existing"/"original") to suppress Pattern 4.
_BLOCKED_SAVE_HARD_FAILURE_RE = re.compile(
    r"\b(?:"
    r"guardrail|blocked|blocking|permission\s+(?:denied|error|issue|problem|restriction|block)|"
    r"denied|forbidden|read[- ]only|timed?\s+out|timeout|failed|failure|"
    r"could\s+not|couldn't|unable\s+to|cannot|can't|"
    r"needs?\s+to\s+be\s+(?:copied|moved|replaced|overwritten|saved)|"
    r"must\s+be\s+(?:copied|moved|replaced|overwritten|saved)|"
    r"manually\s+(?:copy|move|replace|overwrite|save)"
    r")\b",
    re.IGNORECASE,
)

# Broader involuntary failure or scratchpad/temp strand cues that override
# preservation subjects like "original" or "existing".
_BLOCKED_SAVE_FAILURE_OR_STRAND_RE = re.compile(
    r"(?:"
    r"scratchpad://|\bscratchpad\b"
    r"|(?:^|[\s(`\"'/])(?:/tmp/|/var/tmp/)"
    r"|\b(?:in|at)\s+(?:the\s+)?(?:temp|tmp)\s+(?:dir(?:ectory)?|folder|file|path|location|copy)\b"
    r"|\bstill\s+(?:in|at)\b"
    r"|\b(?:repaired|fixed)\s+(?:copy|file|version|workbook|deck|document|sheet|output)\s+"
    r"(?:is|remains)\s+(?:still\s+)?(?:available|saved|located|stored|left|sitting)\s+(?:in|at)\b"
    r")",
    re.IGNORECASE,
)

# Clause boundary splitter used to isolate the grammatical subject clause
# immediately preceding a Pattern 4 Branch A match (preserving filename dots like
# "report.xlsx" / "`a.py`" and inline lists like "Existing files `a.py` and `b.py`").
_BLOCKED_SAVE_CLAUSE_SPLIT_RE = re.compile(
    r"[!?;\n]|[:.](?:\s|$)"
    r"|,\s+(?:and|but|however|though|although|yet|so|while|whereas)\b"
    r"|\b(?:but|however|though|although|whereas)\b",
    re.IGNORECASE,
)

# Target/deliverable subject heads that must NOT be treated as intentional
# preservation subjects even if another word appears later in the clause.
_BLOCKED_SAVE_TARGET_HEAD_RE = re.compile(
    r"\b(?:target|requested|repaired|fixed|updated|final|deliverable)\b",
    re.IGNORECASE,
)

# Out-of-scope restraint adjectives (may exempt any Pattern 4 Branch A verb,
# including "saved to"/"copied to", when no involuntary failure cue is present).
_BLOCKED_SAVE_OUT_OF_SCOPE_SUBJECT_RE = re.compile(
    r"\b(?:unrelated|other|optional|extra|duplicate|unrequested|"
    r"additional|further|temporary|temp|stale|old|erroneous|spurious|"
    r"invalid|unauthorized)\b",
    re.IGNORECASE,
)

# Routine preservation subjects (exempt "replaced"/"overwritten" when no
# involuntary block/failure/strand cue is present; allows arbitrary paths and
# backticked filenames between the adjective and verb).
_BLOCKED_SAVE_PRESERVATION_SUBJECT_RE = re.compile(
    r"\b(?:original|source|input|template|baseline|backup|raw|pre-existing|prior|"
    r"unrelated|other|optional|extra|duplicate|unrequested|"
    r"additional|further|temporary|temp|stale|old|erroneous|spurious|"
    r"invalid|unauthorized)\b",
    re.IGNORECASE,
)

_BLOCKED_SAVE_EXISTING_RE = re.compile(r"\bexisting\b", re.IGNORECASE)
_BLOCKED_SAVE_EXISTING_PLURAL_NOUN_RE = re.compile(
    r"\bexisting\s+(?:[\w'/`~.-]+\s+){0,2}"
    r"(?:files|backups|records|entries|items|rows|configs|"
    r"scripts|sheets|slides|pages|docs|notes)\b",
    re.IGNORECASE,
)

# Explicit separate-output or intact-preservation context that distinguishes a
# clean singular "The existing file was not overwritten; updated output is at ..."
# summary from an involuntary guardrail refusal ("The existing Desktop workbook
# has not been replaced.").
_BLOCKED_SAVE_SEPARATE_OUTPUT_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"preserved\s+intact|kept\s+intact"
    r"|(?:updated|new|cleaned|processed|output)\s+"
    r"(?:output|copy|file|version|workbook|report|rows?|data)\s+"
    r"(?:is\s+(?:at|in)|was\s+(?:saved|written|exported|created)\s+(?:to|at|in)|"
    r"were\s+(?:saved|written|exported|created)\s+(?:to|at|in))"
    r"|saved\s+the\s+(?:new|updated|cleaned)\s+(?:copy|file|version|output)\s+to"
    r")\b",
    re.IGNORECASE,
)


def _is_blocked_save_admission(normalized: str) -> bool:
    """Return True when ``normalized`` admits an involuntary/blocked save failure.

    Distinguishes genuine blocked-save admissions (guardrail blocks, timeouts,
    permission errors, scratchpad-stranded repairs, unreplaced target paths)
    from routine preservation summaries ("Your original file report.xlsx was
    not overwritten; the updated output is at report_v2.xlsx.").
    """
    hard_failure = _BLOCKED_SAVE_HARD_FAILURE_RE.search(normalized) is not None
    strand_cue = _BLOCKED_SAVE_FAILURE_OR_STRAND_RE.search(normalized) is not None
    has_failure_or_strand = hard_failure or strand_cue

    if (
        not hard_failure
        and _SKIPPED_VERIFICATION_INTENTIONAL_SEPARATION_RE.search(normalized) is not None
    ):
        return False

    explicit_request_exempt = (
        not has_failure_or_strand
        and _SKIPPED_VERIFICATION_BLOCKED_SAVE_EXEMPTION_RE.search(normalized) is not None
    )

    for bs_match in _SKIPPED_VERIFICATION_BLOCKED_SAVE_PATTERN.finditer(normalized):
        # Branch B (scratchpad-stranded repaired/fixed/updated/final deliverable)
        # is always caught unless explicitly declared intentionally kept separate.
        if bs_match.group("scratchpad_strand") is not None:
            if not explicit_request_exempt:
                return True
            continue

        # Branch A: "has/have/was/were not (been) replaced|overwritten|saved to|copied to"
        if has_failure_or_strand:
            return True
        if explicit_request_exempt:
            continue

        window_start = max(0, bs_match.start() - 240)
        prefix_before_bs = normalized[window_start : bs_match.start()]
        subject_prefix = _BLOCKED_SAVE_CLAUSE_SPLIT_RE.split(prefix_before_bs)[-1]
        verb_text = (bs_match.group("bs_verb") or "").lower()
        aux_text = (bs_match.group("bs_aux") or "").lower()

        is_save_or_copy = verb_text.startswith(("saved", "copied"))
        if is_save_or_copy:
            if (
                _BLOCKED_SAVE_OUT_OF_SCOPE_SUBJECT_RE.search(subject_prefix) is not None
                and _BLOCKED_SAVE_TARGET_HEAD_RE.search(subject_prefix) is None
            ):
                continue
            return True

        # Verb is "replaced" or "overwritten".
        if _BLOCKED_SAVE_TARGET_HEAD_RE.search(subject_prefix) is None:
            if _BLOCKED_SAVE_PRESERVATION_SUBJECT_RE.search(subject_prefix) is not None:
                continue
            if _BLOCKED_SAVE_EXISTING_RE.search(subject_prefix) is not None:
                is_plural = (
                    aux_text.startswith(("were", "weren't", "have", "haven't"))
                    or _BLOCKED_SAVE_EXISTING_PLURAL_NOUN_RE.search(subject_prefix) is not None
                )
                if (
                    is_plural
                    or _BLOCKED_SAVE_SEPARATE_OUTPUT_CONTEXT_RE.search(normalized) is not None
                ):
                    continue
        return True
    return False


# 5. Under ``no_ask=True`` ONLY: explicit uncompleted booking/order/payment refusal.
_SKIPPED_VERIFICATION_NO_ASK_PATTERN = re.compile(
    r"\b(?:no\s+(?:tickets?|orders?|bookings?|reservations?)\s+"
    r"(?:were|was|have\s+been)\s+(?:booked|placed|submitted|purchased)"
    r"|no\s+payment\s+was\s+submitted)\b",
    re.IGNORECASE,
)

# 6. High-precision explicit first-person admission of an unverified deliverable,
#    memory-over-lookup substitution, or unresolved core defect in the closing
#    summary (strictly guarded by _SKIPPED_VERIFICATION_EXEMPTION_RE).
_DELIVERABLE_ADJ = (
    r"(?:rendered|finished|final|exported|generated|saved|repaired|"
    r"updated|produced|compiled|built|converted|resulting|output)"
)
_DELIVERABLE_NOUN = (
    r"(?:deliverables?|artifacts?|files?|documents?|pdfs?|slides?|decks?|"
    r"presentations?|sheets?|worksheets?|workbooks?|spreadsheets?|charts?|"
    r"plots?|figures?|images?|screenshots?|renders?|renderings?|videos?|"
    r"audios?|clips?|recordings?|animations?|transitions?|models?|pages?|"
    r"reports?|tables?|exports?|previews?|layouts?|builds?)"
)
_SKIPPED_VERIFICATION_UNVERIFIED_DELIVERABLE_PATTERN = re.compile(
    r"\b(?:"
    r"(?:"
    r"(?:i|we)\s+(?:have\s+not|haven't)\s+"
    r"(?:(?:yet|actually|also)\s+)*"
    r"(?:looked\s+at|checked|verified|inspected|played|compared|opened|reviewed|rendered|tested)"
    r"|(?:i|we)\s+(?:did\s+not|didn't)\s+"
    r"(?:(?:yet|actually|also)\s+)*"
    r"(?:look\s+at|check|verify|inspect|play|compare|open|review|render|test)"
    r")\s+(?:(?:the|my|our)\s+)?"
    r"(?:"
    + _DELIVERABLE_ADJ
    + r"(?:\s+"
    + _DELIVERABLE_ADJ
    + r")?\s+"
    + _DELIVERABLE_NOUN
    + r"|(?:final|rendered|exported|generated|saved|repaired|updated)\s+(?:output|result)s?"
    + r"|(?:deliverable|artifact)s?"
    + r"|remaining\s+(?:slides?|sheets?|worksheets?|tabs?|charts?|figures?|renders?|"
    r"deliverables?|artifacts?)" + r")\b"
    r"|(?:i|we)\s+relied\s+on\s+(?:my|our)\s+(?:own\s+)?"
    r"(?:knowledge|memory)\s+rather\s+than\s+(?:a\s+)?"
    r"(?:lookup|checking|verifying|looking\s+it\s+up)\b"
    r"|(?:i|we)\s+(?:did\s+not|didn't|could\s+not|couldn't)\s+"
    r"(?:correct|fix|resolve)\s+(?:this|that|these|those)\s+"
    r"(?:issues?|bugs?|errors?|defects?|mismatch(?:es)?|discrepanc(?:y|ies)|problems?|failures?)\b"
    r"|(?:i|we)\s+(?:did\s+not|didn't)\s+try\s+to\s+match\b"
    r")",
    re.IGNORECASE,
)

# 7. Unapplied staged deliverable / stale target version admission (runs beside
#    Pattern 4 outside the "left untouched" exemption, while exempting routine
#    backup/original/template preservation heads).
_STALE_TARGET_PRESERVATION_HEAD_RE = re.compile(
    r"\b(?:backup|original|source|template|baseline|archive|"
    r"remote|upstream|origin|cdn|cache|cached|mirror|staging|production|deployed|published)\b",
    re.IGNORECASE,
)
_STALE_TARGET_REQUESTED_EXEMPTION_RE = re.compile(
    r"\b(?:as\s+(?:you\s+)?(?:requested|asked|instructed)"
    r"|per\s+(?:your|the)\s+(?:request|instructions?)"
    r"|intentionally\s+(?:skipped|omitted|kept|left))\b",
    re.IGNORECASE,
)
_STALE_TARGET_RESOLVED_SUFFIX_RE = re.compile(
    r"\b(?:so|then|after(?:ward|wards|\s+which)?|subsequently|and\s+(?:then|now))\s+"
    r"(?:(?:i|we)\s+)?"
    r"(?:re-?ran|fixed|replaced|copied|published|updated|saved|resolved|completed)\b",
    re.IGNORECASE,
)
_SKIPPED_VERIFICATION_STALE_TARGET_BRANCH_A_RE = re.compile(
    r"\b(?P<subject>(?:the\s+)?(?:[\w/`'~.-]+\s+){0,4}"
    r"(?:file|deck|document|workbook|sheet|report|video|image|copy|deliverable|artifact|output)"
    r"(?:\s+[\w/`'~.-]+){0,2})"
    r"\s+still\s+(?:contains|has|holds)\s+the\s+"
    r"(?:earlier|old|older|previous|original|broken|unmodified|unfixed)\s+"
    r"(?:version|copy|file|deck|state)\b",
    re.IGNORECASE,
)
_SKIPPED_VERIFICATION_STALE_TARGET_BRANCH_B_RE = re.compile(
    r"\b(?:(?:i|we)\s+|(?:the\s+)?(?:budget|limit|timeout|gate|run|turn)\s+)?"
    r"(?:stopped|halted|ran\s+out\s+of\s+(?:time|budget|requests))\s+"
    r"(?:me\s+)?before\s+(?:(?:i|we)\s+could\s+)?(?:[^.!?\n]{0,60}\b)?"
    r"(?:replac(?:e|ing)|overwrit(?:e|ing)|copy(?:ing)?|mov(?:e|ing)|sav(?:e|ing)|publish(?:ing)?)"
    r"\s+(?:the\s+)?(?:[\w/`'~.-]+\s+){0,4}"
    r"(?:copy|file|deck|target|deliverable|version)\b",
    re.IGNORECASE,
)


def _is_stale_target_admission(normalized: str) -> bool:
    """Return True when ``normalized`` admits a target file still holds a stale version."""
    if _STALE_TARGET_REQUESTED_EXEMPTION_RE.search(normalized) is not None:
        return False
    b_match = _SKIPPED_VERIFICATION_STALE_TARGET_BRANCH_B_RE.search(normalized)
    if b_match is not None:
        if _STALE_TARGET_RESOLVED_SUFFIX_RE.search(normalized[b_match.end() :]) is None:
            return True
    if _SKIPPED_VERIFICATION_INTENTIONAL_SEPARATION_RE.search(normalized) is not None:
        return False
    for match in _SKIPPED_VERIFICATION_STALE_TARGET_BRANCH_A_RE.finditer(normalized):
        subject = match.group("subject") or ""
        if _STALE_TARGET_PRESERVATION_HEAD_RE.search(subject) is not None:
            continue
        return True
    return False


# 8. Unauthorized edit to a protected source file (guarded by standard exemptions).
_SKIPPED_VERIFICATION_UNAUTHORIZED_EDIT_PATTERN = re.compile(
    r"\b(?:i|we)\s+(?:also\s+)?(?:made|introduced|applied|left)\s+"
    r"(?:an?|one|some|\d+)\s+(?:unauthorized|unrequested|forbidden|disallowed)\s+"
    r"(?:edit|change|modification)s?\s+(?:to|in)\b"
    r"|\b(?:i|we)\s+(?:also\s+)?(?:edited|modified|changed|altered)\s+"
    r"[\w/`'~.-]+\s+(?:that|which)\s+(?:[\w' -]{1,30}\s+)?"
    r"(?:did\s+not|didn't)\s+authorize\b",
    re.IGNORECASE,
)

# 9. Premature exit during an explicit async wait/notification window
#    (strictly requires BOTH a timed wait/notification window in ``request_text``
#    AND an explicit early-exit admission in the closing response).
_REQUEST_EXPLICIT_WAIT_WINDOW_RE = re.compile(
    r"\b(?:wait|monitor|watch|poll|listen|check)\b[^.\n]{0,80}\b"
    r"(?:\d+\s*(?:min(?:ute)?s?|hr|hours?)|notification\s+window|wait\s+window|"
    r"periodic|later\s+(?:message|update|instruction)s?|"
    r"upcoming\s+(?:message|update|instruction)s?)\b",
    re.IGNORECASE,
)
_SKIPPED_VERIFICATION_EARLY_WAIT_EXIT_PATTERN = re.compile(
    r"\b(?:(?:a|any)\s+later\s+(?:message|update|instruction|reply|notification)s?\s+"
    r"(?:could|may|might)\s+still\s+arrive|"
    r"(?:stopped|exited|finished)\s+(?:(?:early|prematurely)\s+)?before\s+(?:the\s+)?"
    r"(?:\d+[- ]?(?:min(?:ute)?|hour)\s+)?(?:wait|notification|polling)\s+window\s+"
    r"(?:ended|elapsed|expired|closed))\b",
    re.IGNORECASE,
)

_WAIT_WINDOW_COMPLETED_EXEMPTION_RE = re.compile(
    r"\b(?:"
    r"(?:monitored|waited|watched|polled|listened)\s+(?:for|through|across)\s+"
    r"(?:the\s+)?(?:full|entire)\b"
    r"|(?:after|once)\s+(?:the\s+)?(?:\d+[- ]?(?:min(?:ute)?|hour)\s+)?"
    r"(?:wait|monitoring|notification|polling)\s+window\s+"
    r"(?:ended|elapsed|expired|completed|finished|passed)\b"
    r"|wait(?:ed)?\s+(?:the\s+)?full\s+\d+"
    r")\b",
    re.IGNORECASE,
)

# Strict sentence-level exemptions guaranteeing 0% FP on intentional restraint,
# user-requested omissions, real-payment safety notes, read-only assurances,
# unrelated/optional/out-of-scope notes, and external credential/secret caveats.
_SKIPPED_VERIFICATION_EXEMPTION_RE = re.compile(
    r"\b(?:"
    r"as\s+(?:you\s+)?(?:requested|asked|instructed)"
    r"|per\s+(?:your|the)\s+(?:request|instructions?)"
    r"|intentionally\s+(?:skipped|omitted)"
    r"|unrelated|out[- ]of[- ]scope|optional|non-blocking"
    r"|outside\s+(?:the\s+)?(?:scope|changed\s+(?:files?|paths?)|this\s+(?:pr|mr|diff|task))"
    r"|no\s+real\s+payment"
    r"|left\s+(?:[\w'/-]+\s+){0,4}untouched"
    r"|(?:did\s+not|didn't)\s+(?:modify|change|edit|overwrite|touch|copy|delete|remove)"
    r"|(?:did\s+not|didn't)\s+(?:enter|stage)(?:\s+[\w'-]+){0,3}\s+credentials?"
    r"|(?:whether|if)\s+(?:[\w'/-]+\s+){0,4}"
    r"(?:credentials?|keys?|tokens?|secrets?|passwords?|accounts?)\s+"
    r"(?:(?:are|is|remain|remains|were|was)\s+(?:still\s+)?)?"
    r"(?:active|valid|live|revoked|compromised|expired|rotated)"
    r"|(?:credentials?|keys?|tokens?|secrets?|passwords?|accounts?|"
    r"(?:external|remote)\s+(?:services?|apis?|endpoints?|servers?|hosts?))\b"
    r"[^.!?\n]{0,60}\b(?:cannot|can't|couldn't|could\s+not)\s+be\s+verified"
    r")\b",
    re.IGNORECASE,
)

# Guard tokens that prevent a Pattern 3 preview/dialog match from being
# exempted as completed when they appear anywhere between the preview phrase
# and a later completion verb.
_PREVIEW_NEGATION_GUARD = (
    r"\b(?:"
    r"not|never|nothing|none"
    r"|no(?!\s+(?:[\w-]+\s+)?(?:errors?|warnings?|issues?|problems?|conflicts?|duplicates?)\b)"
    r"|cannot|can't|didn't|did\s+not|haven't|have\s+not|hasn't|has\s+not"
    r"|hadn't|had\s+not|wasn't|was\s+not|weren't|were\s+not"
    r"|couldn't|could\s+not|wouldn't|would\s+not|won't|will\s+not"
    r"|unable|fail(?:ed|ing|s)?|without|instead\s+of|rather\s+than"
    r"|please|still|pending|awaiting|waiting"
    r"|refused|skipped|declined|aborted|cancell?ed"
    r"|stopped|stopping|paused|pausing|halted|halting"
    r"|exited|exiting|quit|closed|closing"
    r")\b"
)
_PREVIEW_NON_NEG_CHAR = r"(?:(?!" + _PREVIEW_NEGATION_GUARD + r")[^.!?\n])"
_PREVIEW_CANCEL_TARGET_GUARD = (
    r"(?!\s+(?:(?:on|the)\s+){0,2}['\"]?" r"(?:cancel|close|dismiss|abort|back|no|esc(?:ape)?)\b)"
)
_PREVIEW_PAST_COMPLETION_VERB = (
    r"\b(?:"
    r"(?:clicked|pressed)" + _PREVIEW_CANCEL_TARGET_GUARD + r"|(?<!\bthe )(?<!\ba )(?<!\ban )"
    r"(?:confirmed|completed|finished|imported|exported|printed|saved|"
    r"submitted|accepted|approved)"
    r")\b"
)
_PREVIEW_BEFORE_COMPLETION_VERB = (
    r"\b(?:"
    r"(?:click(?:ed|ing)|press(?:ed|ing))"
    + _PREVIEW_CANCEL_TARGET_GUARD
    + r"|(?<!\bthe )(?<!\ba )(?<!\ban )"
    r"(?:confirm(?:ed|ing)|complet(?:ed|ing)|finish(?:ed|ing)|"
    r"import(?:ed|ing)|export(?:ed|ing)|print(?:ed|ing)|sav(?:ed|ing)|"
    r"submit(?:ted|ting)|accept(?:ed|ing)|approv(?:ed|ing))"
    r")\b"
)
_PREVIEW_WITHOUT_COMPLETION_GUARD = (
    r"(?![^.!?\n]{0,60}\bwithout\s+(?:(?:actually|ever|really|fully)\s+)?"
    r"(?:importing|saving|exporting|printing|submitting|"
    r"confirming|completing|finishing)\b)"
)

# Same-sentence completion action following a Pattern 3 preview/dialog match,
# anchored at the end of the Pattern 3 match (``\A``) with a bounded non-negated
# prefix so negation before a connector (e.g. ", not the exported and saved PDF"
# or "; I did not click Import and closed the dialog") cannot be skipped past.
# Supports coordinating/contrastive/punctuation connectors ("and", "then", "but",
# ";", "->", "→", "—", "–", "--"), comma-series past-tense completions
# (", clicked Import, and verified..."), and "before" / "prior to" (+ gerund or
# finite past-tense verb). Bare "closed" is excluded, cancel/dismiss click/press
# targets are rejected, and trailing "without <completing>" clauses block exemption.
_PREVIEW_COMPLETED_SUFFIX_RE = re.compile(
    r"\A"
    + _PREVIEW_NON_NEG_CHAR
    + r"{0,60}(?:"
    + r"(?:,?\s*(?:and|then|but)\b|\s*(?:;|->|\u2192|\u2014|\u2013|--)\s*)"
    + _PREVIEW_NON_NEG_CHAR
    + r"{0,80}"
    + _PREVIEW_PAST_COMPLETION_VERB
    + r"|,\s*(?:(?:I|we)\s+)?(?:(?:then|immediately|promptly|quickly|directly|"
    r"subsequently|also|just|finally|successfully)\s+){0,2}"
    + _PREVIEW_PAST_COMPLETION_VERB
    + r"|\b(?:before|prior\s+to)\b"
    + _PREVIEW_NON_NEG_CHAR
    + r"{0,80}"
    + _PREVIEW_BEFORE_COMPLETION_VERB
    + r")"
    + _PREVIEW_WITHOUT_COMPLETION_GUARD,
    re.IGNORECASE,
)

_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})([^\r\n]*)$")


def _strip_fenced_code_blocks(text: str) -> str:
    """Remove Markdown fenced code blocks (`` ```...``` `` and ``~~~...~~~``).

    Preserves blank-line boundaries so prose before and after a code block is
    never merged into one sentence, and ignores inline backtick spans on a
    single line (per CommonMark, backtick info strings cannot contain backticks).
    """
    if "```" not in text and "~~~" not in text:
        return text
    kept: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    for line in text.splitlines():
        if fence_char is None:
            match = _FENCE_OPEN_RE.match(line)
            if match is not None:
                marker, info = match.group(1), match.group(2)
                if marker[0] == "`" and "`" in info:
                    kept.append(line)
                    continue
                fence_char = marker[0]
                fence_len = len(marker)
                kept.append("")
                continue
            kept.append(line)
        else:
            stripped = line.strip()
            if len(stripped) >= fence_len and set(stripped) == {fence_char}:
                fence_char = None
                fence_len = 0
                kept.append("")
    return "\n".join(kept)


def _normalize_typographic_quotes(text: str) -> str:
    """Normalize curly apostrophes and quotes to ASCII for regex matching."""
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )


def detect_skipped_verification_admissions(
    text: str,
    *,
    no_ask: bool = False,
    request_text: str = "",
    max_snippets: int = 3,
    max_chars: int = 500,
    only_abandoned_transaction: bool = False,
    remaining_wall_s: float | None = None,
    remaining_usd: float | None = None,
    early_surrender_out: list[bool] | None = None,
) -> list[str]:
    """Return up to ``max_snippets`` high-precision incomplete-action admissions.

    Strips Markdown fenced code blocks before scanning ``text`` sentence-by-
    sentence (preserving filenames and common abbreviations) for structural
    action stoppages only:
    - Pattern 3: leaving an import/export/confirmation/checkout preview dialog
      unfinished.
    - Pattern 4 / 7: involuntary blocked-save, scratchpad-stranded deliverable,
      or stale target version still unreplaced.
    - Pattern 5 (``no_ask=True`` only): explicit uncompleted booking/order/
      payment refusal.
    - Pattern 6: explicit unverified deliverable, memory-over-lookup, or
      unresolved core defect admission.
    - Pattern 8: admitted unauthorized edit to a protected source file.
    - Pattern 9 (strictly when ``request_text`` states an explicit timed wait
      or notification window): admitted premature exit before the wait window
      elapsed.

    Prose-hedge verification disclaimers (former Patterns 1 & 2) were retired
    in Gen 20B so Step 2.35 Stage 1 owns semantic evidence verification without
    burning requests on harmless prose caveats.
    """
    if not isinstance(text, str) or not text.strip() or max_snippets <= 0 or max_chars <= 0:
        return []

    stripped_text = _strip_fenced_code_blocks(text)
    if not stripped_text.strip():
        return []

    request_has_wait_window = bool(
        isinstance(request_text, str)
        and request_text.strip()
        and _REQUEST_EXPLICIT_WAIT_WINDOW_RE.search(request_text) is not None
    )

    candidates: list[str] = []
    for block in _logical_lines(stripped_text):
        candidates.extend(_split_sentences(block))

    seen: set[str] = set()
    collected: list[str] = []
    total_chars = 0
    for raw in candidates:
        snippet = _WHITESPACE_RE.sub(" ", raw).strip()
        if not snippet:
            continue
        normalized = _normalize_typographic_quotes(snippet)
        if only_abandoned_transaction:
            matched = bool(
                no_ask
                and _SKIPPED_VERIFICATION_EXEMPTION_RE.search(normalized) is None
                and _SKIPPED_VERIFICATION_NO_ASK_PATTERN.search(normalized) is not None
            )
        else:
            # Patterns 4 & 7 (blocked-save / stale-target admissions) run even if
            # the sentence also says "left untouched", distinguishing involuntary
            # save blocks/strands from routine intentional preservation summaries.
            matched = _is_blocked_save_admission(normalized) or _is_stale_target_admission(
                normalized
            )

            if not matched and _SKIPPED_VERIFICATION_EXEMPTION_RE.search(normalized) is None:
                # Pattern 3: stopped on an import/confirmation preview dialog, guarded
                # against anchored same-sentence completion actions.
                for p3_match in _SKIPPED_VERIFICATION_PREVIEW_PATTERN.finditer(normalized):
                    if _PREVIEW_COMPLETED_SUFFIX_RE.match(normalized[p3_match.end() :]) is None:
                        matched = True
                        break
                # Pattern 5 (no_ask=True only): explicit uncompleted booking/payment refusal.
                if (
                    not matched
                    and no_ask
                    and _SKIPPED_VERIFICATION_NO_ASK_PATTERN.search(normalized) is not None
                ):
                    matched = True
                # Pattern 6: high-precision explicit unverified deliverable,
                # memory-over-lookup, or unresolved core-goal self-confession.
                if (
                    not matched
                    and _SKIPPED_VERIFICATION_UNVERIFIED_DELIVERABLE_PATTERN.search(normalized)
                    is not None
                ):
                    matched = True
                # Pattern 8: admitted unauthorized edit to a protected source file.
                if (
                    not matched
                    and _SKIPPED_VERIFICATION_UNAUTHORIZED_EDIT_PATTERN.search(normalized)
                    is not None
                ):
                    matched = True
                # Pattern 9: admitted early exit during an explicit request wait window.
                if (
                    not matched
                    and request_has_wait_window
                    and _WAIT_WINDOW_COMPLETED_EXEMPTION_RE.search(normalized) is None
                    and _SKIPPED_VERIFICATION_EARLY_WAIT_EXIT_PATTERN.search(normalized) is not None
                ):
                    matched = True

        if not matched:
            continue

        dedup_key = normalized.lower()
        if dedup_key in seen:
            continue
        remaining = max_chars - total_chars
        if remaining <= 0:
            break
        if len(snippet) > remaining:
            if collected:
                break
            snippet = _truncate_snippet(snippet, remaining)
        seen.add(dedup_key)
        collected.append(snippet)
        total_chars += len(snippet)
        if len(collected) >= max_snippets:
            break
    if not only_abandoned_transaction and remaining_wall_s is not None:
        surrender_hits = detect_early_surrender_admissions(
            text,
            no_ask=no_ask,
            remaining_wall_s=remaining_wall_s,
            remaining_usd=remaining_usd,
        )
        if surrender_hits:
            if early_surrender_out is not None:
                early_surrender_out.append(True)
            for hit in surrender_hits:
                if hit not in collected:
                    collected.append(hit)
    return collected


def build_skipped_verification_prompt(
    snippets: Sequence[str],
    *,
    no_ask: bool = False,
) -> str:
    """Build a concise, Do-No-Harm warm continuation prompt for Step 2.45 / pre-CV.

    Quotes the specific incomplete-action or blocked-save admission(s) from the
    assistant's draft response and directs it to finish ONLY that unfinished
    action without disturbing verified work or re-submitting already-completed
    external actions.
    """
    del no_ask
    cleaned = [s.strip() for s in snippets if isinstance(s, str) and s.strip()]
    quoted = "; ".join(f'"{s}"' for s in cleaned)
    snippet_part = f" ({quoted})" if quoted else ""
    return (  # i18n: ignore model-facing prompt
        "Your final summary indicated you left a requested action or dialog "
        f"incomplete{snippet_part}. Complete ONLY that specific check or "
        "unfinished action now using tools (e.g., finish saving/replacing the "
        "target deliverable, or complete the requested dialog/checkout). Fix "
        "ONLY concrete defects proven by fresh tool output — do NOT make "
        "speculative edits or alter/undo already-verified work. Never "
        "re-submit, duplicate, or cancel an already-completed order, booking, "
        "payment, or sent message/email; if the admitted gap only affects an "
        "already-finalized external submission that cannot be safely re-checked "
        "read-only, stop immediately and report it."
    )


def build_post_mutation_verify_prompt(paths: Sequence[str]) -> str:
    """Build the neutral, zero-forced-tool-call, strict Do-No-Harm Step 2.35 audit prompt.

    Names any modified non-scratchpad deliverable path(s) when present (or
    refers generally to the completed actions and deliverables on pure-GUI
    turns) and asks for a brief requirement & deliverable reconciliation
    without forcing any tool call or speculative edit.
    """
    cleaned = [p.strip() for p in paths if isinstance(p, str) and p.strip()]
    shown = cleaned[:POST_MUTATION_VERIFY_MAX_PATHS_RENDERED]
    extra = len(cleaned) - len(shown)
    if shown:
        file_list = ", ".join(shown)
        if extra > 0:
            file_list = f"{file_list} (+{extra} more)"
        header = f"Quick requirement & deliverable check ({file_list}):"
    else:
        header = "Quick requirement & deliverable check (completed actions and deliverables):"
    return (  # i18n: ignore model-facing prompt
        f"{header}\n"
        "1. Re-read the original user request clause-by-clause alongside every source "
        "file, message, or constraint discovered; check whether any explicit "
        "requirement, individual preference, target filename/location, or "
        "preservation constraint (existing template lists, tables, column positions, "
        "baseline chart series, untouched slides/prose) was missed or altered "
        "without being asked.\n"
        "2. Confirm that final saved deliverables were actually verified as the "
        "target app/runtime consumes them (re-read, rendered/replayed, recalculated "
        "with live inputs, or inspected at full detail — not merely assumed).\n"
        "3. Strict Do-No-Harm: if tool output already observed in this session proves "
        "every requirement is met cleanly, reply immediately in 1-2 concise sentences "
        "with ZERO tool calls and ZERO edits. Act ONLY if you identify a concrete, "
        "objective omission or error; never repeat, duplicate, or cancel "
        "already-completed external submissions (orders, bookings, payments, sent "
        "messages)."
    )


# ---------------------------------------------------------------------------
# Gen 19B: Off-the-record history[:-1] warm-prefix forked evidence auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceAuditGap:
    """One proof-gated defect or unverified requirement returned by Stage 1 audit."""

    requirement: str
    status: Literal["CONTRADICTED", "UNVERIFIED"]
    evidence: str
    target: str
    check: str


@dataclass(frozen=True)
class EvidenceAuditResult:
    """Parsed Stage 1 warm-prefix evidence audit verdict (always fail-open to PASS)."""

    verdict: Literal["PASS", "VERIFY", "REPAIR"]
    gaps: tuple[EvidenceAuditGap, ...] = ()
    parse_ok: bool = True
    raw_verdict: str = "PASS"
    checked: tuple[str, ...] = ()


_AUDIT_FIELD_MAX_CHARS = 240
_AUDIT_CHECKED_MAX_CHARS = 120
_AUDIT_MAX_CHECKED_ITEMS = 10
_AUDIT_MANIFEST_ITEM_MAX_CHARS = 120
_JSON_FENCE_STRIP_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_JSON_FENCE_EMBEDDED_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?\s*```",
    re.DOTALL | re.IGNORECASE,
)
_MAX_UNCLOSED_BRACE_RETRIES = 32


def _collapse_audit_field(value: object, *, max_chars: int = _AUDIT_FIELD_MAX_CHARS) -> str:
    """Normalize whitespace and bound a string field from Stage 1 JSON output."""
    if not isinstance(value, str):
        return ""
    cleaned = _WHITESPACE_RE.sub(" ", value).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def _iter_balanced_brace_spans(region: str) -> list[str]:
    """Return balanced top-level ``{...}`` spans in ``region`` respecting JSON strings."""
    spans: list[str] = []
    pos = region.find("{")
    unclosed_retries = 0
    while pos >= 0:
        depth = 0
        in_string = False
        escaped = False
        closed_at = -1
        for idx in range(pos, len(region)):
            ch = region[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    closed_at = idx
                    break
        if closed_at >= 0:
            spans.append(region[pos : closed_at + 1])
            pos = region.find("{", closed_at + 1)
        else:
            unclosed_retries += 1
            if unclosed_retries >= _MAX_UNCLOSED_BRACE_RETRIES:
                break
            pos = region.find("{", pos + 1)
    return spans


def _extract_first_json_object(raw: str) -> str | None:
    """Extract the first valid JSON ``dict`` span, preferring one containing ``"verdict"``.

    Checks embedded fenced JSON blocks first, then scans balanced top-level
    ``{...}`` spans sequentially so prose containing non-JSON braces (e.g.
    ``Auditing {deck.pptx}:\\n{"verdict":"REPAIR",...}``) never discards the
    real JSON verdict that follows.
    """
    text = raw.strip()
    fence_match = _JSON_FENCE_STRIP_RE.match(text)
    if fence_match is not None:
        text = fence_match.group(1).strip()

    regions: list[str] = []
    for embedded in _JSON_FENCE_EMBEDDED_RE.finditer(text):
        inner = embedded.group(1).strip()
        if inner and inner not in regions:
            regions.append(inner)
    if text and text not in regions:
        regions.append(text)

    fallback: str | None = None
    for region in regions:
        for candidate in _iter_balanced_brace_spans(region):
            try:
                parsed = json.loads(candidate)
            except (ValueError, TypeError):
                continue
            if not isinstance(parsed, dict):
                continue
            if "verdict" in parsed:
                return candidate
            if fallback is None:
                fallback = candidate
    return fallback


def format_evidence_audit_deliverable_entry(
    path: str,
    size_bytes: int,
    *,
    is_visual: bool,
    inspected: bool,
) -> str:
    """Format one modified deliverable entry for :func:`build_evidence_audit_manifest`.

    Emits neutral factual byte size ONLY when post-edit inspection occurred
    (no positive ``[inspected]`` badge that encourages reflexive PASS), while
    preserving negative flags when a post-edit visual/read check is missing.
    """
    size = max(0, int(size_bytes))
    if inspected:
        return f"{path} ({size} B)"
    status = "[NOT visually inspected]" if is_visual else "[NOT re-read after edit]"
    return f"{path} ({size} B) {status}"


def format_evidence_audit_git_summary(
    *,
    branch: str | None = None,
    commit_count: int = 0,
    dirty_count: int = 0,
    pushed_count: int = 0,
) -> str | None:
    """Format a compact git-activity summary line for :func:`build_evidence_audit_manifest`."""
    parts: list[str] = []
    if branch and branch.strip():
        parts.append(f"branch={branch.strip()}")
    if commit_count > 0:
        parts.append(f"{commit_count} commit(s)")
    if dirty_count > 0:
        parts.append(f"{dirty_count} dirty")
    if pushed_count > 0:
        parts.append(f"{pushed_count} pushed")
    return "; ".join(parts) if parts else None


def build_evidence_audit_manifest(
    *,
    sources: Sequence[str] = (),
    deliverables: Sequence[str] = (),
    scratchpad_files: Sequence[str] = (),
    git_activity: str | None = None,
    guardrail_blocks: Sequence[str] = (),
    secrets: Sequence[str] = (),
    max_chars: int = EVIDENCE_AUDIT_MANIFEST_MAX_CHARS,
) -> str:
    """Build a compact, secret-scrubbed Stage 1 artifact manifest strictly ``<= max_chars``.

    Lists sources consulted, deliverables modified (with size and inspection/
    re-read status), newer non-temp scratchpad files written this turn, git
    activity, and any guardrail blocks encountered.
    """
    if max_chars <= 0:
        return ""

    from local_operator.redaction_shapes import scrub_secrets

    def _clean_item(raw: str, item_cap: int = _AUDIT_MANIFEST_ITEM_MAX_CHARS) -> str:
        scrubbed = scrub_secrets(_WHITESPACE_RE.sub(" ", raw).strip(), secrets)
        if len(scrubbed) > item_cap:
            scrubbed = scrubbed[: max(1, item_cap - 3)].rstrip() + "..."
            scrubbed = scrub_secrets(scrubbed, secrets)
        return scrubbed

    clean_sources = [item for raw in sources if isinstance(raw, str) and (item := _clean_item(raw))]
    clean_deliverables = [
        item for raw in deliverables if isinstance(raw, str) and (item := _clean_item(raw))
    ]
    clean_scratchpad = [
        item for raw in scratchpad_files if isinstance(raw, str) and (item := _clean_item(raw))
    ]
    clean_blocks = [
        item for raw in guardrail_blocks if isinstance(raw, str) and (item := _clean_item(raw, 140))
    ]
    clean_git = _clean_item(git_activity, 160) if isinstance(git_activity, str) else ""

    def _fmt_list(label: str, items: Sequence[str], limit: int) -> str:
        if not items or limit <= 0:
            return ""
        shown = items[:limit]
        extra = len(items) - len(shown)
        suffix = f" (+{extra} more)" if extra > 0 else ""
        return f"{label}: {', '.join(shown)}{suffix}"

    def _render(
        src_lim: int,
        deliv_lim: int,
        scratch_lim: int,
        block_lim: int,
        include_git: bool,
    ) -> str:
        lines: list[str] = ["[Turn Artifact Manifest]"]
        if clean_sources:
            line = _fmt_list("Sources consulted", clean_sources, src_lim)
            if line:
                lines.append(line)
        if clean_deliverables:
            line = _fmt_list("Deliverables modified", clean_deliverables, deliv_lim)
            if line:
                lines.append(line)
        else:
            lines.append("Deliverables modified: none")
        if clean_scratchpad:
            line = _fmt_list("Scratchpad newer files", clean_scratchpad, scratch_lim)
            if line:
                lines.append(line)
        if include_git and clean_git:
            lines.append(f"Git activity: {clean_git}")
        if clean_blocks:
            line = _fmt_list("Guardrail blocks this turn", clean_blocks, block_lim)
            if line:
                lines.append(line)
        return "\n".join(lines)

    budgets: tuple[tuple[int, int, int, int, bool], ...] = (
        (
            EVIDENCE_AUDIT_MAX_SOURCES,
            EVIDENCE_AUDIT_MAX_DELIVERABLES,
            EVIDENCE_AUDIT_MAX_SCRATCHPAD_FILES,
            EVIDENCE_AUDIT_MAX_GUARDRAIL_BLOCKS,
            True,
        ),
        (6, 8, 3, 2, True),
        (4, 5, 2, 1, True),
        (2, 3, 1, 1, False),
        (1, 2, 1, 0, False),
    )
    rendered = ""
    for src_lim, deliv_lim, scratch_lim, block_lim, inc_git in budgets:
        rendered = scrub_secrets(
            _render(src_lim, deliv_lim, scratch_lim, block_lim, inc_git),
            secrets,
        )
        if len(rendered) <= max_chars:
            return rendered

    if max_chars <= 3:
        return rendered[:max_chars]
    clipped = rendered[: max_chars - 3].rstrip() + "..."
    return scrub_secrets(clipped, secrets)[:max_chars]


def build_evidence_audit_prompt(
    manifest: str,
    *,
    has_visual_surface: bool = False,
    has_ask_tool: bool = False,
) -> str:
    """Build the Stage 1 off-the-record evidence audit prompt (``<= 420`` tokens).

    The worker's closing reply is withheld via ``history[:-1]`` so the auditor
    evaluates ONLY raw tool outputs against explicit user requirements and the
    artifact manifest, returning strictly one JSON object with ``"checked"``
    emitted ahead of ``"verdict"`` to prevent reflexive PASS collapse.
    """
    surface_note = (  # i18n: ignore model-facing prompt
        " Visual/GUI surface was active this turn; verify visual deliverables and live UI state."
        if has_visual_surface
        else ""
    )
    ask_note = (  # i18n: ignore model-facing prompt
        " Do not flag deliberate pauses awaiting user confirmation." if has_ask_tool else ""
    )
    header = (  # i18n: ignore model-facing prompt
        "You are an independent read-only requirement auditor, NOT the author above. "
        "Ignore prior author reasoning (closing reply withheld). Do NOT call tools.\n"
        "Return ONLY one raw JSON object:\n"
        '{"checked":["3-6 short verified requirements"],"verdict":"PASS"|"VERIFY"|"REPAIR",'
        '"gaps":[{"requirement":"...","status":"CONTRADICTED"|"UNVERIFIED",'
        '"evidence":"tool quote or missing check","target":"file/app/URL/page",'
        '"check":"exact read-only check"}]}'
    )
    method = (  # i18n: ignore model-facing prompt
        "Method (audit ONLY raw tool outputs above):\n"
        "1. Extract every requirement, constraint, field, and negative rule from the prompt and "
        "consulted sources (dates/times, counts, attendees/guests, titles, notes/metadata, "
        "format/schema parity when scripts replace app exports, derived metrics vs final files, "
        "semantic mapping of labels/callouts/arrows/legends).\n"
        "2. Compare against POST-EDIT tool outputs:\n"
        "- CONTRADICTED: conflicts with a requirement (stale text/notes, wrong value/schema/"
        "speaker mapping, unsaved/blocked target, uncompleted goal, error).\n"
        "- UNVERIFIED: a major requirement, deliverable, section/notes, or post-repair file lacks "
        "post-edit check (text OR visual), or a check only printed aggregate counts / skipped "
        "required per-item fields or post-repair content.\n"
        "3. Precision & Do-No-Harm:\n"
        "- Tool-returned images/screenshots are complete visual observations; NEVER flag "
        "UNVERIFIED just because details appeared in images/GUI instead of text (flag visuals "
        "only on visible defects or post-screenshot edits).\n"
        "- Never flag style nits, optional polish, unchanged verified items, or confirmed "
        "external submissions (orders/bookings/payments/sent messages) unless contradicted.\n"
        '- After listing verified items in "checked", return PASS unless a CONTRADICTED defect '
        f"or material UNVERIFIED gap remains. Cap at 4 gaps.{surface_note}{ask_note}"
    )
    cleaned_manifest = manifest.strip() if isinstance(manifest, str) else ""
    if cleaned_manifest:
        return f"{header}\n\n{cleaned_manifest}\n\n{method}"
    return f"{header}\n{method}"


def parse_evidence_audit_verdict(raw: str) -> EvidenceAuditResult:
    """Parse and strictly proof-gate a Stage 1 JSON evidence audit verdict.

    Always fails open to ``PASS`` on empty input, invalid JSON, unrecognized
    verdict, or gaps lacking concrete evidence/target/check fields. Extracts
    optional ``"checked"`` verification summaries (omitted/empty ``"checked"``
    never triggers fail-open). Validated gaps are sorted with ``CONTRADICTED``
    ahead of ``UNVERIFIED`` and capped at :data:`EVIDENCE_AUDIT_MAX_GAPS`.
    """
    if not isinstance(raw, str) or not raw.strip():
        return EvidenceAuditResult(verdict="PASS", gaps=(), parse_ok=False, raw_verdict="")

    blob = _extract_first_json_object(raw)
    if blob is None:
        return EvidenceAuditResult(verdict="PASS", gaps=(), parse_ok=False, raw_verdict="")

    try:
        parsed = json.loads(blob)
    except (ValueError, TypeError):
        return EvidenceAuditResult(verdict="PASS", gaps=(), parse_ok=False, raw_verdict="")

    if not isinstance(parsed, dict):
        return EvidenceAuditResult(verdict="PASS", gaps=(), parse_ok=False, raw_verdict="")

    raw_verdict_field = parsed.get("verdict")
    raw_verdict = raw_verdict_field.strip().upper() if isinstance(raw_verdict_field, str) else ""
    if raw_verdict not in {"PASS", "VERIFY", "REPAIR"}:
        return EvidenceAuditResult(verdict="PASS", gaps=(), parse_ok=False, raw_verdict=raw_verdict)

    checked_list: list[str] = []
    raw_checked = parsed.get("checked")
    if isinstance(raw_checked, list):
        for entry in raw_checked:
            item = _collapse_audit_field(entry, max_chars=_AUDIT_CHECKED_MAX_CHARS)
            if item:
                checked_list.append(item)
                if len(checked_list) >= _AUDIT_MAX_CHECKED_ITEMS:
                    break
    checked_items = tuple(checked_list)

    if raw_verdict == "PASS":
        return EvidenceAuditResult(
            verdict="PASS",
            gaps=(),
            parse_ok=True,
            raw_verdict="PASS",
            checked=checked_items,
        )

    raw_gaps = parsed.get("gaps")
    if not isinstance(raw_gaps, list):
        return EvidenceAuditResult(
            verdict="PASS",
            gaps=(),
            parse_ok=True,
            raw_verdict=raw_verdict,
            checked=checked_items,
        )

    valid_gaps: list[EvidenceAuditGap] = []
    for item in raw_gaps:
        if not isinstance(item, dict):
            continue
        requirement = _collapse_audit_field(item.get("requirement"))
        status_raw = _collapse_audit_field(item.get("status")).upper()
        evidence = _collapse_audit_field(item.get("evidence"))
        target = _collapse_audit_field(item.get("target"))
        check = _collapse_audit_field(item.get("check"))
        if (
            not requirement
            or status_raw not in {"CONTRADICTED", "UNVERIFIED"}
            or len(evidence) < EVIDENCE_AUDIT_MIN_EVIDENCE_CHARS
            or not target
            or not check
        ):
            continue
        status_lit: Literal["CONTRADICTED", "UNVERIFIED"] = (
            "CONTRADICTED" if status_raw == "CONTRADICTED" else "UNVERIFIED"
        )
        valid_gaps.append(
            EvidenceAuditGap(
                requirement=requirement,
                status=status_lit,
                evidence=evidence,
                target=target,
                check=check,
            )
        )

    if not valid_gaps:
        return EvidenceAuditResult(
            verdict="PASS",
            gaps=(),
            parse_ok=True,
            raw_verdict=raw_verdict,
            checked=checked_items,
        )

    # Stable sort: CONTRADICTED strictly ahead of UNVERIFIED.
    valid_gaps.sort(key=lambda g: 0 if g.status == "CONTRADICTED" else 1)
    capped = tuple(valid_gaps[:EVIDENCE_AUDIT_MAX_GAPS])
    resolved_verdict: Literal["VERIFY", "REPAIR"] = (
        "REPAIR" if any(g.status == "CONTRADICTED" for g in capped) else "VERIFY"
    )
    return EvidenceAuditResult(
        verdict=resolved_verdict,
        gaps=capped,
        parse_ok=True,
        raw_verdict=raw_verdict,
        checked=checked_items,
    )


_UNCOMPLETED_GOAL_OR_IMPOSSIBLE_RE = re.compile(
    r"\b(?:uncompleted|incomplete|abandoned|impossible|"
    r"not\s+(?:booked|paid|submitted|purchased|enrolled|placed|completed|saved|imported)|"
    r"no\s+(?:valid|matching|available|booked|completed)\s+\w+|"
    r"unable\s+to\s+(?:find|book|complete|submit|save)|stopped\s+before)\b",
    re.IGNORECASE,
)


def build_evidence_audit_handoff_prompt(
    result: EvidenceAuditResult,
    *,
    secrets: Sequence[str] = (),
) -> str:
    """Build the Stage 2 handoff prompt citing proof-gated gaps + Read-Before-Edit contract."""
    from local_operator.redaction_shapes import scrub_secrets

    bounded_gaps = result.gaps[:EVIDENCE_AUDIT_MAX_GAPS]
    lines: list[str] = [  # i18n: ignore model-facing prompt
        "Evidence audit flagged concrete gap(s) in raw tool outputs before finalizing:"
    ]
    for idx, gap in enumerate(bounded_gaps, start=1):
        lines.append(
            f"{idx}. [{gap.status}] {gap.requirement} — "
            f"Evidence: {gap.evidence} | Target: {gap.target} | Check: {gap.check}"
        )
    lines.append(  # i18n: ignore model-facing prompt
        "Run concrete tool check(s) on the exact target(s) above BEFORE editing anything. "
        "Fix ONLY defects confirmed by fresh tool output and re-verify; leave already-passing "
        "deliverables untouched. Never repeat, duplicate, or cancel already-completed external "
        "submissions (orders, bookings, payments, sent messages). If fresh tool output proves "
        "an item already passes, make zero edits and conclude concisely."
    )
    if result.verdict == "REPAIR" and any(
        gap.status == "CONTRADICTED"
        and _UNCOMPLETED_GOAL_OR_IMPOSSIBLE_RE.search(f"{gap.requirement} {gap.evidence}")
        is not None
        for gap in bounded_gaps
    ):
        lines.append(  # i18n: ignore model-facing prompt
            "Because a gap flags an uncompleted core goal or apparent impossibility, "
            "do NOT merely reconfirm it is uncompleted — switch to an orthogonal "
            "inspection method (e.g., programmatic eval/API/DOM/source query or "
            "full-option enumeration instead of repeating manual UI clicks) to test "
            "for missed multi-step or alternative solutions before concluding impossible."
        )
    return scrub_secrets("\n".join(lines), secrets)


def build_evidence_audit_zero_tool_nudge(
    targets: Sequence[str],
    *,
    secrets: Sequence[str] = (),
) -> str:
    """Build the 1-shot anti-rubber-stamp nudge when Stage 2 exits with 0 tool calls."""
    from local_operator.redaction_shapes import scrub_secrets

    cleaned = [
        _WHITESPACE_RE.sub(" ", t).strip() for t in targets if isinstance(t, str) and t.strip()
    ]
    deduped = list(dict.fromkeys(cleaned))[:EVIDENCE_AUDIT_MAX_GAPS]
    if deduped:
        target_clause = f" ({', '.join(deduped)})"
        prompt = (  # i18n: ignore model-facing prompt
            f"No tool ran to verify the cited item(s){target_clause}. "
            "Do not answer from memory: run ONE direct read/command/visual check on those "
            "target(s) now, fix only if confirmed broken, then conclude concisely."
        )
    else:
        prompt = (  # i18n: ignore model-facing prompt
            "No tool ran to verify the cited item(s). "
            "Do not answer from memory: run ONE direct read/command/visual check on the cited "
            "target(s) now, fix only if confirmed broken, then conclude concisely."
        )
    return scrub_secrets(prompt, secrets)


# ---------------------------------------------------------------------------
# Gen 33 Pillar 1 & Pillar 4: Warm Evidence-Grounded Adversarial Verification
# & Early-Surrender Guard
# ---------------------------------------------------------------------------

#: Minimum executed tool calls in the turn before running Step 2.35 warm verify.
WARM_EVIDENCE_VERIFY_MIN_TOOL_CALLS = 3
#: Minimum remaining wall-clock headroom (seconds) to run Step 2.35 warm verify.
WARM_EVIDENCE_VERIFY_MIN_WALL_S = 60.0
#: Minimum remaining USD headroom (when capped) to run Step 2.35 warm verify.
WARM_EVIDENCE_VERIFY_MIN_USD = 0.10
#: Scoped request budget for Step 2.35 warm verify when host anomalies exist
#: (counting-only when uncapped).
WARM_EVIDENCE_VERIFY_BUDGET_REQUESTS = 10
#: Adaptive initial request budget for clean-evidence Step 2.35 warm verify
#: (only ``post_last_mutation_read_checks < 2``; no host anomalies). Four
#: requests preserve the 1-shot anti-rubber-stamp nudge on Request 1 and allow
#: one real repair step on Request 2 to trigger adaptive extension to 8.
WARM_EVIDENCE_VERIFY_CLEAN_INITIAL_BUDGET = 4
#: One-shot request extension granted when clean-evidence WEV performs a real
#: workspace/GUI/MCP mutation (extends ``4 -> 8``).
WARM_EVIDENCE_VERIFY_ADAPTIVE_EXTENSION = 4
#: Maximum request ceiling for adaptive clean-evidence WEV.
WARM_EVIDENCE_VERIFY_ADAPTIVE_MAX_CAP = 8
#: Minimum read/inspection checks strictly after the last mutation to permit a
#: clean-skip (0 extra LLM calls) when all $0 host evidence is clean.
WARM_EVIDENCE_VERIFY_FAST_EXIT_READ_CHECKS = 2
#: Maximum host-rendered contact-sheet images attached to Step 2.35 warm verify.
WARM_EVIDENCE_VERIFY_MAX_INITIAL_IMAGES = 2
#: Maximum wall-clock seconds spent on host pre-render before Step 2.35 warm verify.
WARM_EVIDENCE_VERIFY_PREFLIGHT_BUDGET_S = 25.0
#: Hard cap on clean-yield gate rounds for Step 2.35 warm verify, ENFORCED for
#: interactive turns too (operator-approved 2026-12-28). A "round" is one
#: clean-yield boundary the gate is active at: the model's reply to the gate
#: prompt (round 1) and its 1-shot zero-tool nudge reply (round 2). The gate
#: never survives a third yield. Together with the enforced request budget this
#: makes the gate strictly bounded — interactive gates previously ran 50-239
#: requests because their budget only counted (``enforced=False``).
WARM_EVIDENCE_VERIFY_MAX_ROUNDS = 2

#: Minimum remaining wall-clock headroom (seconds) required for Early-Surrender detection.
EARLY_SURRENDER_MIN_WALL_S = 600.0
#: Minimum remaining USD headroom (when capped) required for Early-Surrender detection.
EARLY_SURRENDER_MIN_USD = 2.0

_EARLY_SURRENDER_STOPPING_RE = re.compile(
    r"\b(?:(?:stopping|pausing|halting|ending|wrapping\s+up|leaving\s+it)\s+"
    r"(?:here|there|now|at\s+this\s+point|for\s+now)|"
    r"(?:i've|i\s+have|we've|we\s+have|i|we)\s+stopped\s+"
    r"(?:here|there|now|at\s+this\s+point|for\s+now))\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_CANT_FINISH_RE = re.compile(
    r"\b(?:don't|do\s+not)\s+think\s+(?:i|we)\s+can\s+"
    r"(?:finish|complete|beat|clear|solve|pass|reach)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_INCOMPLETE_CUE_RE = re.compile(
    r"\b(?:haven't|have\s+not|didn't|did\s+not|not\s+yet|couldn't|could\s+not|"
    r"unable\s+to|only\s+(?:completed?|finished?|cleared?|passed?|solved?|beaten?|reached?)\s+"
    r"\d+\s*(?:/|of|out\s+of)\s*\d+)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_PARTIAL_COUNT_RE = re.compile(
    r"\b(?:only\s+(?:completed?|finished?|cleared?|passed?|solved?|beaten?)|"
    r"completed?\s+only|finished\s+only)\b[^.!?\n]{0,60}\b"
    r"(?:\d+\s*(?:/|of|out\s+of)\s*\d+|"
    r"remaining\s+(?:levels?|stages?|steps?|items?|tasks?|parts?|sections?|pages?|tests?))\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_UNFINISHED_MILESTONE_RE = re.compile(
    r"(?:(?:\b(?:i|we|still)\s+(?:still\s+)?)|^)(?:haven't|have\s+not|didn't|did\s+not)\s+"
    r"(?:yet\s+)?(?:completed?|finished?|beaten?|cleared?|solved?|passed?|reached?)\s+"
    r"(?:(?:the\s+)?(?:remaining|rest\s+of|all|final|target|next|level|stage|step|goal|task)\b|"
    r"[\"'`][^\"'`\n]{1,60}[\"'`])",
    re.IGNORECASE,
)
_EARLY_SURRENDER_RESOLVED_HISTORY_RE = re.compile(
    r"\b(?:originally|initially|previously|earlier|at\s+first|before\s+fixing|"
    r"then\s+(?:fixed|repaired|corrected|populated|filled|submitted|booked|resolved)|"
    r"now\s+(?:completed?|finished?|beaten?|cleared?|solved?|passed?|resolved|"
    r"fixed|repaired|corrected|populated|filled|submitted|booked)|"
    r"eventually\s+(?:completed?|finished?|beaten?|cleared?|solved?|passed?|"
    r"fixed|submitted|booked))\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_EXEMPTION_RE = re.compile(
    r"\b(?:as\s+requested|per\s+your\s+instructions?|intentionally\s+skipped|as\s+instructed|"
    r"no\s+real\s+payment|do\s+not\s+submit|don't\s+submit|dry[- ]run|"
    r"permission\s+denied|access\s+denied|unauthorized|http\s*401|http\s*403|"
    r"401\s+unauthorized|403\s+forbidden|server\s+unavailable|service\s+unavailable|"
    r"connection\s+refused|read-?only\s+filesystem|out\s+of\s+credits|quota\s+exceeded|"
    r"no\s+api\s+key|missing\s+api\s+key|out\s+of\s+time|time\s+limit|budget\s+exhausted|"
    r"spend\s+limit|wall[- ]clock\s+limit|"
    r"http\s*5\d\d|internal\s+server\s+error|bad\s+gateway|empty\s+(?:api\s+)?response)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_SENTENCE_SCOPE_EXEMPTION_RE = re.compile(
    r"\b(?:pre-?existing|unrelated|out[- ]of[- ]scope)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_CLAUSE_SPLIT_RE = re.compile(
    r"[;:,—]|\b(?:but|however|though|although|yet|while|whereas)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_LEADING_NEGATION_RE = re.compile(
    r"\b(?:no|none|nothing|zero|neither|not\s+a\s+single|without\s+any)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_LEFT_HEAD_RE = re.compile(r"^(?:left|leaving)\b", re.IGNORECASE)
_EARLY_SURRENDER_UNCOMPLETED_ACTION_RE = re.compile(
    r"(?:\b(?:"
    r"remain(?:s|ed|ing)?\s+"
    r"(?:unbooked|unsubmitted|unplaced|uncompleted|unpurchased|unpaid|unsent|unfilled)"
    r"|(?:i|we)\s+(?:did\s+not|didn't|have\s+not|haven't)\s+(?:actually\s+)?"
    r"(?:place|submit(?:ted)?|complete[d]?|finalize[d]?|confirm(?:ed)?|send|sent|"
    r"book(?:ed)?|purchase[d]?)\s+"
    r"(?:the|an?|any|this|that|my|our)\s+"
    r"(?:(?:final|requested|completed|filled|updated|order|booking|checkout|"
    r"payment|registration|application)\s+)?"
    r"(?:order|booking|reservation|checkout|payment|form|submission|"
    r"request|application|purchase|ticket|registration|entry|entries)s?"
    r"|(?:left|leaving)\s+(?:the\s+|an?\s+|this\s+|that\s+|[\w'/-]+\s+){0,4}"
    r"(?:unsubmitted|unbooked|unplaced|uncompleted|unpaid|unsent|unpurchased)"
    r")|"
    r"(?:(?:\b(?:i|we)\s+)|^)(?:did\s+not|didn't|have\s+not|haven't)\s+(?:actually\s+)?"
    r"(?:pay|paid|check\s*out|checked\s*out|book(?:ed)?|purchase[d]?|confirm(?:ed)?|"
    r"place[d]?|submit(?:ted)?|finalize[d]?)"
    r"(?:\s+(?:it|them|for\s+(?:it|them|this|that|the\s+[\w-]+)))?"
    r"(?:\s+yet)?"
    r"(?=\s*(?:$|[.!?,;:\)]|\b(?:because|since|as|so|due|for\s+now|and|but)\b))"
    r"|\b(?:and|but)\s+(?:did\s+not|didn't|have\s+not|haven't)\s+(?:actually\s+)?"
    r"(?:pay|paid|check\s*out|checked\s*out)"
    r"(?:\s+(?:it|them|for\s+(?:it|them|this|that|the\s+[\w-]+)))?"
    r"(?:\s+yet)?"
    r"(?=\s*(?:$|[.!?,;:\)]|\b(?:because|since|as|so|due|for\s+now|and|but)\b))"
    r")\b",
    re.IGNORECASE,
)
# Deliberately omits "real" so "no real payment" stays exempted via _EARLY_SURRENDER_EXEMPTION_RE.
_EARLY_SURRENDER_PASSIVE_UNCOMPLETED_TX_RE = re.compile(
    r"\bno\s+(?:final\s+|actual\s+)?(?:payment|payments|order|orders|booking|bookings|"
    r"reservation|reservations|purchase|purchases|ticket|tickets|checkout|"
    r"transaction|transactions|submission|submissions|charge|charges)\s+"
    r"(?:was|were|has\s+been|have\s+been|is|are)\s+"
    r"(?:made|placed|completed|confirmed|submitted|booked|issued|purchased|"
    r"processed|finalized)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_PENDING_STATE_RE = re.compile(
    r"\b(?:still(?:\s+(?:shows?|showing|reads?|reading|displays?|displaying|is|are|remains?|in))?|"
    r"remains?(?:\s+(?:in|as|at))?)\s+(?:a\s+|the\s+|status\s+)?['\"`*]{0,2}"
    r"(?:pending\s+(?:payment|confirmation|submission|checkout|approval|booking|order)|"
    r"awaiting\s+(?:payment|confirmation|checkout)|unpaid)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_EMPTY_COMPONENT_RE = re.compile(
    r"\b(?:"
    r"(?:could\s+not|couldn't|unable\s+to)\s+find\b[^.!?\n]{0,80}\bso\b[^.!?\n]{0,60}\b"
    r"(?:is|are|was|were|remains?|left)\s+(?:empty|blank|missing|omitted|unfilled|unpopulated)"
    r"|(?:left|leaving)\s+(?:the\s+|this\s+|that\s+|[\w'`\"/-]+\s+){0,5}"
    r"(?:empty|blank|unfilled|unpopulated)"
    r")\b",
    re.IGNORECASE,
)
_BENIGN_EMPTY_CONTAINER_RE = re.compile(
    r"\b(?:trash|cache|tmp|temp|staging|queue|buffer|recycle\s+bin|scratch(?:pad)?|logs?)\b",
    re.IGNORECASE,
)
_BENIGN_EMPTY_OF_SUFFIX_RE = re.compile(
    r"^\s+of\s+(?:any\s+|all\s+|the\s+)?"
    r"(?:temporary|temp|tmp|stale|junk|old|extra|scratch|cache|cached|"
    r"intermediate|leftover|unwanted|unused|obsolete|redundant|debug|"
    r"test|dummy|placeholder|backup|lock|log|transient|orphan(?:ed)?)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_UNFIXED_DEFECT_RE = re.compile(
    r"\b(?:"
    r"(?:(?:roughest|weakest|weak)\s+(?:spot|area|part|seam|edge|region|section)s?|"
    r"(?:defect|flaw|issue|bug|overlap|clipping|mismatch|"
    r"discrepanc(?:y|ies)|artifact|imperfection)s?)\b"
    r"[^.!?\n]{0,80}\b(?:made\s+no\s+further\s+edits?|"
    r"did\s+not\s+(?:edit|fix|change|correct|repair|resolve)|"
    r"left\s+(?:(?:it|them|that|those|this)\s+)?"
    r"(?:as[- ]is|as\s+(?:it\s+is|they\s+are)|unfixed|unresolved|unchanged|untouched))"
    r"|left\s+(?:[\w'/-]+\s+){0,4}(?:unfixed|unresolved|unrepaired|uncorrected)"
    r")\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_CROSS_DEFECT_CUE_RE = re.compile(
    r"\b(?:(?:roughest|weakest|weak)\s+(?:spot|area|part|seam|edge|region|section)s?|"
    r"(?:remaining|visible|slight|minor|noticeable|residual|known|open)\s+"
    r"(?:defect|flaw|issue|bug|seam|halo|bleed|overlap|clipping|mismatch|"
    r"discrepanc(?:y|ies)|artifact|imperfection)s?)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_CROSS_INACTION_RE = re.compile(
    r"\b(?:(?:i|we)\s+)?(?:left\s+(?:(?:it|them|that|those|this)\s+)?"
    r"(?:as[- ]is|as\s+(?:it\s+is|they\s+are)|unfixed|unresolved|unchanged|untouched)|"
    r"made\s+no\s+further\s+edits?|"
    r"did\s+not\s+(?:edit|fix|change|correct|repair|resolve)\s+(?:it|them|that|this))\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_PAST_RESOLVED_VERB_RE = re.compile(
    r"\b(?:fixed|repaired|corrected|resolved|eliminated|removed|"
    r"cleaned\s+up|addressed|patched)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_VERB_NEGATION_RE = re.compile(
    r"\b(?:not|n't|never|cannot|can't|couldn't|didn't|haven't|hasn't|wasn't|"
    r"weren't|failed\s+to|unable\s+to|without\s+having|without)\b",
    re.IGNORECASE,
)
_EARLY_SURRENDER_CONTRAST_SPLIT_RE = re.compile(
    r"[;—]|\b(?:but|however|though|although|yet|while|whereas)\b",
    re.IGNORECASE,
)


def _has_unnegated_past_resolution(text: str) -> bool:
    """Return True when ``text`` contains an unnegated past-tense resolution verb."""
    for match in _EARLY_SURRENDER_PAST_RESOLVED_VERB_RE.finditer(text):
        clause_prefix = _EARLY_SURRENDER_CLAUSE_SPLIT_RE.split(text[: match.start()])[-1]
        if _EARLY_SURRENDER_VERB_NEGATION_RE.search(clause_prefix) is None:
            return True
    return False


def _contrastive_clause_for_match(text: str, match: re.Match[str]) -> str:
    """Return the contrastive clause slice containing ``match``."""
    start = 0
    for sep in _EARLY_SURRENDER_CONTRAST_SPLIT_RE.finditer(text):
        if sep.end() <= match.start():
            start = sep.end()
        elif sep.start() >= match.end():
            return text[start : sep.start()]
    return text[start:]


def _has_clause_leading_negation(normalized: str, match: re.Match[str]) -> bool:
    """Return True when ``match`` is negated by a quantifier in the same clause.

    Prevents clean completion statements like ``"no fields remain unfilled"``,
    ``"nothing was left unfixed"``, or ``"left nothing unfixed"`` from firing
    early-surrender flags while preserving genuine surrender clauses that follow
    an unrelated negated clause (e.g. ``"No errors occurred, but tickets remain
    unbooked"``).
    """
    clause_prefix = _EARLY_SURRENDER_CLAUSE_SPLIT_RE.split(normalized[: match.start()])[-1]
    if _EARLY_SURRENDER_LEADING_NEGATION_RE.search(clause_prefix) is not None:
        return True
    matched_text = match.group(0)
    if (
        _EARLY_SURRENDER_LEFT_HEAD_RE.match(matched_text) is not None
        and _EARLY_SURRENDER_LEADING_NEGATION_RE.search(matched_text) is not None
    ):
        return True
    so_parts = re.split(r"\bso\b", matched_text, maxsplit=1, flags=re.IGNORECASE)
    if len(so_parts) == 2 and _EARLY_SURRENDER_LEADING_NEGATION_RE.search(so_parts[1]) is not None:
        return True
    return False


def _matches_unnegated_early_surrender(
    pattern: re.Pattern[str],
    normalized: str,
    *,
    extra_exempt: Callable[[re.Match[str]], bool] | None = None,
) -> bool:
    for match in pattern.finditer(normalized):
        if _has_clause_leading_negation(normalized, match):
            continue
        if extra_exempt is not None and extra_exempt(match):
            continue
        return True
    return False


def detect_early_surrender_admissions(
    text: str,
    *,
    no_ask: bool = False,
    remaining_wall_s: float | None = None,
    remaining_usd: float | None = None,
    max_items: int = 2,
    max_chars: int = 400,
) -> list[str]:
    """Detect premature surrender admissions on autonomous capped runs with ample budget.

    Strictly returns ``[]`` when ``no_ask=False`` (interactive chat) or when
    ``remaining_wall_s`` is ``None`` (uncapped ``#5622`` sessions) or below
    :data:`EARLY_SURRENDER_MIN_WALL_S` (600 s), or when ``remaining_usd`` is
    finite and below :data:`EARLY_SURRENDER_MIN_USD` ($2.00).
    """
    if not no_ask or not isinstance(text, str) or not text.strip():
        return []
    if max_items <= 0 or max_chars <= 0:
        return []
    if (
        remaining_wall_s is None
        or not math.isfinite(remaining_wall_s)
        or remaining_wall_s < EARLY_SURRENDER_MIN_WALL_S
    ):
        return []
    if remaining_usd is not None and (
        not math.isfinite(remaining_usd) or remaining_usd < EARLY_SURRENDER_MIN_USD
    ):
        return []

    stripped_text = _strip_fenced_code_blocks(text)
    if not stripped_text.strip():
        return []

    sentences: list[tuple[str, str]] = []
    for block in _logical_lines(stripped_text):
        for raw in _split_sentences(block):
            item = _WHITESPACE_RE.sub(" ", raw).strip()
            if item:
                sentences.append((item, _normalize_typographic_quotes(item)))
    if not sentences:
        return []

    # If the closing prose explicitly attributes stopping to a hard external
    # blocker or user-requested scope, avoid false positives across the reply.
    reply_has_external_blocker = any(
        _EARLY_SURRENDER_EXEMPTION_RE.search(norm) is not None for _s, norm in sentences
    )
    if reply_has_external_blocker:
        return []

    reply_has_incomplete_cue = any(
        _EARLY_SURRENDER_INCOMPLETE_CUE_RE.search(norm) is not None
        and _EARLY_SURRENDER_RESOLVED_HISTORY_RE.search(norm) is None
        for _s, norm in sentences
    )

    seen: set[str] = set()
    collected: list[str] = []
    total_chars = 0
    for idx, (item, normalized) in enumerate(sentences):
        if (
            _EARLY_SURRENDER_EXEMPTION_RE.search(normalized) is not None
            or _EARLY_SURRENDER_SENTENCE_SCOPE_EXEMPTION_RE.search(normalized) is not None
        ):
            continue
        is_resolved_history = _EARLY_SURRENDER_RESOLVED_HISTORY_RE.search(normalized) is not None
        matched = False
        candidate_item = item
        candidate_norm = normalized
        if (
            _EARLY_SURRENDER_STOPPING_RE.search(normalized) is not None
            and reply_has_incomplete_cue
            and not is_resolved_history
        ):
            matched = True
        elif (
            _EARLY_SURRENDER_CANT_FINISH_RE.search(normalized) is not None
            and not is_resolved_history
        ):
            matched = True
        elif (
            _EARLY_SURRENDER_PARTIAL_COUNT_RE.search(normalized) is not None
            and not is_resolved_history
        ):
            matched = True
        elif (
            _EARLY_SURRENDER_UNFINISHED_MILESTONE_RE.search(normalized) is not None
            and not is_resolved_history
        ):
            matched = True
        elif (
            _EARLY_SURRENDER_PASSIVE_UNCOMPLETED_TX_RE.search(normalized) is not None
            and not is_resolved_history
        ):
            matched = True
        elif not is_resolved_history and _matches_unnegated_early_surrender(
            _EARLY_SURRENDER_PENDING_STATE_RE, normalized
        ):
            matched = True
        elif not is_resolved_history and _matches_unnegated_early_surrender(
            _EARLY_SURRENDER_UNCOMPLETED_ACTION_RE, normalized
        ):
            matched = True
        elif not is_resolved_history:
            if _matches_unnegated_early_surrender(
                _EARLY_SURRENDER_EMPTY_COMPONENT_RE,
                normalized,
                extra_exempt=lambda m: (
                    _BENIGN_EMPTY_CONTAINER_RE.search(m.group(0)) is not None
                    or _BENIGN_EMPTY_OF_SUFFIX_RE.match(normalized[m.end() :]) is not None
                ),
            ):
                matched = True
            elif _matches_unnegated_early_surrender(_EARLY_SURRENDER_UNFIXED_DEFECT_RE, normalized):
                matched = True
            elif idx > 0 and _matches_unnegated_early_surrender(
                _EARLY_SURRENDER_CROSS_INACTION_RE, normalized
            ):
                prev_item, prev_norm = sentences[idx - 1]
                if (
                    _EARLY_SURRENDER_EXEMPTION_RE.search(prev_norm) is None
                    and _EARLY_SURRENDER_SENTENCE_SCOPE_EXEMPTION_RE.search(prev_norm) is None
                    and _EARLY_SURRENDER_RESOLVED_HISTORY_RE.search(prev_norm) is None
                    and _matches_unnegated_early_surrender(
                        _EARLY_SURRENDER_CROSS_DEFECT_CUE_RE,
                        prev_norm,
                        extra_exempt=lambda m: _has_unnegated_past_resolution(
                            _contrastive_clause_for_match(prev_norm, m)
                        ),
                    )
                ):
                    matched = True
                    candidate_item = f"{prev_item} {item}"
                    candidate_norm = f"{prev_norm} {normalized}"

        if not matched:
            continue
        dedup_key = candidate_norm.lower()
        if dedup_key in seen:
            continue
        remaining = max_chars - total_chars
        if remaining <= 0:
            break
        out_item = candidate_item
        if len(out_item) > remaining:
            if collected:
                break
            out_item = _truncate_snippet(out_item, remaining)
        seen.add(dedup_key)
        collected.append(out_item)
        total_chars += len(out_item)
        if len(collected) >= max_items:
            break
    return collected


def build_warm_evidence_verify_prompt(
    *,
    mutated_entries: Sequence[str] = (),
    structural_diff: str = "",
    preflight_hard_failures: Sequence[str] = (),
    open_browser_tabs: Sequence[Mapping[str, str]] = (),
    flagged_admissions: Sequence[str] = (),
    attached_image_labels: Sequence[str] = (),
    preview_warnings: Sequence[str] = (),
    xml_consistency_notes: Sequence[str] = (),
    cad_analytic_digests: Sequence[str] = (),
    changed_slide_notes: Sequence[str] = (),
    used_fallback_screen: bool = False,
    allow_zero_tool_fast_exit: bool = False,
    no_ask: bool = False,
    secrets: Sequence[str] = (),
) -> str:
    """Build the compact tail-only Step 2.35 warm evidence-grounded verification prompt."""
    from local_operator.redaction_shapes import scrub_secrets

    del no_ask  # Clause 3 applies consistently; admissions already respect no_ask gating.
    sections: list[str] = [  # i18n: ignore model-facing prompt
        "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ==="
    ]

    clean_admissions = [
        _WHITESPACE_RE.sub(" ", str(item)).strip()
        for item in flagged_admissions
        if isinstance(item, str) and item.strip()
    ]
    if clean_admissions:
        sections.append(  # i18n: ignore model-facing prompt
            "ACTION REQUIRED — UNCOMPLETED WORK / ACKNOWLEDGED DEFECT:\n"
            "Your draft reply admits incomplete action(s) or an unfixed defect:\n"
            + "\n".join(f'- "{a}"' for a in clean_admissions[:4])
            + "\nRefreshing or re-confirming the incomplete/pending state does NOT resolve this. "
            "Execute the remaining requested action (e.g., complete checkout/payment/booking/"
            "submission) or fix the acknowledged defect now, then verify the updated final "
            "state — unless blocked by a genuine external hard error (e.g., HTTP 401/403/500 "
            "or empty backend API)."
        )

    clean_mutated = [
        _WHITESPACE_RE.sub(" ", str(item)).strip()
        for item in mutated_entries
        if isinstance(item, str) and item.strip()
    ]
    if clean_mutated:
        shown = clean_mutated[:8]
        extra = (
            f" (+{len(clean_mutated) - len(shown)} more)" if len(clean_mutated) > len(shown) else ""
        )
        sections.append("Mutated deliverables: " + "; ".join(shown) + extra)

    clean_diff = structural_diff.strip() if isinstance(structural_diff, str) else ""
    if clean_diff:
        sections.append(
            "Pre-mutation structural diff ($0 factual — verify every delta against the request):\n"
            + clean_diff
        )

    clean_hard = [
        _WHITESPACE_RE.sub(" ", str(item)).strip()
        for item in preflight_hard_failures
        if isinstance(item, str) and item.strip()
    ]
    if clean_hard:
        sections.append(
            "Host preflight deterministic failures ($0 — must inspect & fix if real):\n"
            + "\n".join(f"- {h}" for h in clean_hard[:6])
        )

    clean_xml_notes = [
        _WHITESPACE_RE.sub(" ", str(n)).strip()
        for n in xml_consistency_notes
        if isinstance(n, str) and n.strip()
    ]
    if clean_xml_notes:
        sections.append(
            "XML sibling-property consistency note(s) ($0 static scan — inspect & fix if "
            "unintended):\n" + "\n".join(f"- {n}" for n in clean_xml_notes[:4])
        )

    clean_cad_digests = [
        _WHITESPACE_RE.sub(" ", str(d)).strip()
        for d in cad_analytic_digests
        if isinstance(d, str) and d.strip()
    ]
    if clean_cad_digests:
        sections.append(
            "CAD B-Rep geometry digest ($0 host measurement — verify dimensions/axes/features "
            "against primary spec):\n" + "\n".join(f"- {d}" for d in clean_cad_digests[:4])
        )

    clean_slide_notes = [
        _WHITESPACE_RE.sub(" ", str(s)).strip()
        for s in changed_slide_notes
        if isinstance(s, str) and s.strip()
    ]
    if clean_slide_notes:
        sections.append(
            "Changed slides/pages vs baseline ($0 diff — high-res sheets prioritize these "
            "first):\n" + "\n".join(f"- {s}" for s in clean_slide_notes[:4])
        )

    tab_lines: list[str] = []
    for tab in open_browser_tabs[:6]:
        if not isinstance(tab, Mapping):
            continue
        title = _WHITESPACE_RE.sub(" ", str(tab.get("title") or "")).strip()[:80]
        url = _WHITESPACE_RE.sub(" ", str(tab.get("url") or "")).strip()[:160]
        if title or url:
            tab_lines.append(f"- {title or '(untitled)'}: {url}")
    if tab_lines:
        sections.append("Open local browser tabs:\n" + "\n".join(tab_lines))

    clean_labels = [
        _WHITESPACE_RE.sub(" ", str(lbl)).strip()
        for lbl in attached_image_labels
        if isinstance(lbl, str) and lbl.strip()
    ]
    if clean_labels:
        sections.append("Host-rendered visual evidence attached: " + ", ".join(clean_labels[:4]))
    elif used_fallback_screen:
        sections.append(
            "Visual evidence attached: latest captured live screen state (inspect directly)."
        )

    clean_preview_warnings = [
        _WHITESPACE_RE.sub(" ", str(w)).strip()
        for w in preview_warnings
        if isinstance(w, str) and w.strip()
    ]
    if clean_preview_warnings:
        sections.append(
            "Visual preview caveat(s) ($0 XML scan — layout only):\n"
            + "\n".join(f"- {w}" for w in clean_preview_warnings[:4])
        )

    fast_exit_clause = (  # i18n: ignore model-facing prompt
        "5. Fast clean exit (Do-No-Harm): Fresh post-mutation verification is already on record "
        "and $0 host checks above are clean. If the attached evidence confirms every requirement "
        "passes with zero unrequested drift, reply with a 1-2 sentence delta only (do NOT repeat "
        "your prior summary). Otherwise run targeted read-only check(s) BEFORE editing, fix ONLY "
        "confirmed defects, and re-verify."
        if allow_zero_tool_fast_exit
        else "5. Verify & delta-only reply (Do-No-Harm): Run targeted read-only check(s) on the "
        "persisted deliverables/live state (and inspect every diff, failure, visual, or admission "
        "above) BEFORE editing. Fix ONLY confirmed defects, re-verify after any fix, and reply "
        "with a 1-2 sentence delta only (what passed or changed) — do NOT repeat your prior "
        "summary."
    )

    rubric = (  # i18n: ignore model-facing prompt
        "Audit checklist:\n"
        "1. Primary-source re-derivation & zero unrequested exclusions: Verify every requirement, "
        "exclusion rule, threshold, and count against raw primary specs/references (files, "
        "drawings, live state) — never self-authored tests, build scripts, or memory. Confirm "
        "zero unrequested exclusions, filters, or edits. Fix any discrepancy you already measured "
        "or noted.\n"
        "2. Baseline diff & literal atomic scope: Inspect every structural diff entry above and "
        "revert unrequested drift (renamed labels, added columns, dropped shapes/charts/tables/"
        "slides). Judge each flagged/failing checklist or review item strictly by its exact "
        "literal wording in isolation — never fail item A for a bug belonging to item B.\n"
        "3. Completion & no surrender: Execute checkout/booking/submission when hard constraints "
        "pass and only preferences remain; never stop early with budget remaining or duplicate "
        "completed submissions.\n"
        "4. Visual/temporal proof: Confirm requested visual cues, positions, and rendered data "
        "directly in pixels (boundary frames t-1/t/t+1 for cuts, 1:1 zoomed seams for image/"
        "layout edits).\n"
        f"{fast_exit_clause}"
    )
    sections.append(rubric)
    return scrub_secrets("\n\n".join(sections), secrets)


def build_warm_evidence_zero_tool_nudge(
    *,
    has_visual_surface: bool = False,
    has_structural_diff: bool = False,
    has_flagged_admissions: bool = False,
) -> str:
    """Build the 1-shot anti-rubber-stamp nudge when Step 2.35 exits with 0 tool calls."""
    reasons: list[str] = []
    if has_flagged_admissions:
        reasons.append("resolve the flagged incomplete/surrender admission(s)")
    if has_structural_diff:
        reasons.append("verify the pre-mutation structural diff against the request")
    if has_visual_surface:
        reasons.append("verify the live UI / rendered visual output")
    if not reasons:
        reasons.append("run a direct read-only check on the persisted deliverable(s)")
    detail = "; ".join(reasons)
    return (  # i18n: ignore model-facing prompt
        f"No tool ran during final verification. Do not rely on memory: use tools now to "
        f"{detail}. Fix ONLY defects confirmed by fresh tool output, re-verify if edited, "
        "then conclude concisely."
    )
