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
import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
import uuid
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
    ToolCall,
    ToolContext,
    ToolResult,
    invoke_tool_gate,
)
from local_operator.harness.verifier import CANCEL_JOIN_S
from local_operator.harness.verifier_browser import (
    inspect_local_browser,
    pre_capture_browser_snapshot_to_dir,
)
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
CONTRACT_VERIFY_MIN_TOOL_CALLS = 3
CONTRACT_VERIFY_MIN_FILE_MUTATIONS = 1
CONTRACT_VERIFY_MIN_GUI_TOOL_CALLS = 3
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

#: Unified warm-prefix verifier budgets (Gen 24). Replaces dual cold H1+H2
#: children with ONE warm-prefix ``history[:-1]`` multi-turn read-only fork
#: inheriting ``M_0..M_{k-1}`` at Cache Read pricing.
UNIFIED_VERIFIER_MAX_REQUESTS = 5
UNIFIED_VERIFIER_WALL_TIMEOUT_S = 180.0
UNIFIED_RO_EVAL_OUTPUT_LIMIT_CHARS = 8 * 1024
UNIFIED_WARM_RECHECK_MAX_REQUESTS = 2
UNIFIED_WARM_RECHECK_WALL_TIMEOUT_S = 60.0
#: Context-window saturation fraction above which Step 2.35 falls back to a
#: single cold unified verifier instead of appending a warm fork.
WARM_VERIFIER_CONTEXT_SATURATION_FRAC = 0.85

#: Gen 32 Adaptive Cold Adversarial Verifier budgets & defaults.
COLD_VERIFIER_MAX_REQUESTS = 9
COLD_VERIFIER_MAX_INSPECTION_TURNS = 4
MAX_BROWSER_INSPECT_BONUS_TURNS = 1
COLD_VERIFIER_WALL_TIMEOUT_S = 180.0
COLD_DELTA_RECHECK_MAX_REQUESTS = 4
COLD_DELTA_RECHECK_WALL_TIMEOUT_S = 60.0
COLD_VERIFIER_SUMMARY_MAX_CHARS = 1_000
COLD_VERIFIER_TARGET_EFFORT = "medium"

#: Visual Proportionality Gate patterns: downgrade microscopic pixel/codec noise
#: unless a human-visible semantic/layout defect or large numeric diff is present.
_COSMETIC_PIXEL_DIFF_RE = re.compile(
    r"\b(?:psnr|ssim|mae|rmse|l1\s+diff|sub-?pixel|"
    r"re-?encod(?:e|ed|ing)?|codec\s+diff|compression\s+artifact|"
    r"anti-?alias(?:ed|ing)?)\b",
    re.IGNORECASE,
)
_VISIBLE_VISUAL_DEFECT_RE = re.compile(
    r"\b(?:overlap(?:s|ping|ped)?|clip(?:ped|ping)|cut\s*off|"
    r"truncat(?:e|ed|es|ing|ion)?|missing|absent|blank|empty|wrong|incorrect|"
    r"mismatch(?:ed)?|unreadable|illegible|misalign(?:ed|ment|ing)?|offset|"
    r"shifted|seam|halo|distort(?:ed|ing|ion)?|stretch(?:ed|ing)?|"
    r"squish(?:ed|ing)?|invert(?:ed|ing|sion)?|swap(?:ped|ping)?|"
    r"corrupt(?:ed|ing|ion)?|broken|duplicat(?:e|ed|es|ing)?|"
    r"rotat(?:e|ed|ing|ion)?|flip(?:ped|ping)?|unedited|placeholder)\b",
    re.IGNORECASE,
)
_SMALL_NUMERIC_PIXEL_DIFF_RE = re.compile(
    r"\b(?P<rgb>\d+(?:\.\d+)?)\s*/\s*255\b|"
    r"\b(?P<pct>\d+(?:\.\d+)?)\s*%\s*(?:pixel|rgb|diff|mismatch|difference|color)\b",
    re.IGNORECASE,
)
_SPREADSHEET_EXT_RE = re.compile(r"\.(?:xlsx|xlsm|xls|ods)\b", re.IGNORECASE)
_SPREADSHEET_PRINT_PAGINATION_RE = re.compile(
    r"\b(?:page[\s-]*break|print[\s-]*(?:area|paginat\w*|scal\w*|split|layout|margin)|"
    r"split\s+across\s+(?:pdf\s+)?pages?|pdf\s+paginat\w*|landscape\s+print|"
    r"fit[\s-]*to[\s-]*page)\b",
    re.IGNORECASE,
)
_EXPLICIT_PRINT_LAYOUT_REQUEST_RE = re.compile(
    r"\b(?:print[\s-]*(?:area|layout|ready|scal\w*|setup|preview|fit|pdf)|"
    r"fit\s+(?:all\s+)?(?:(?:columns?|rows?|sheet|content|table|workbook)\s+)?"
    r"(?:to|on)\s+(?:a\s+single|one|\d+)\s*pages?|"
    r"fit\s+to\s+\d*\s*pages?|"
    r"page[\s-]*breaks?|"
    r"export\s+(?:to|as)\s+pdf|"
    r"landscape\s+(?:print|orientation|mode|layout|page))\b",
    re.IGNORECASE,
)
_REAL_SPREADSHEET_DEFECT_RE = re.compile(
    r"(?:#ref!|#div/0!|#value!|#name\?|#n/a|#num!|#null!|###+)|"
    r"\b(?:formula|wrong\s+(?:value|total|sum|count|number|result|calculation)|"
    r"missing\s+(?:sheet|chart|column|row|data|series|title|label|legend|axis|total|header)|"
    r"blank\s+(?:sheet|chart|cell|column|row)|"
    r"(?:truncat\w*|clip(?:ped|ping)?|cut[\s-]*off)|"
    r"overlap\w*(?:\s+(?:text|label|legend|title|table|cell|data|chart))?)\b",
    re.IGNORECASE,
)
_THIRD_PARTY_ENCODING_NOISE_KEYWORDS_RE = re.compile(
    r"\b(?:mojibake|(?:utf-?8|gbk|cp936|latin-?1|character|unicode)\s+"
    r"(?:encoding|garbl\w*|artifact|corrupt\w*)|"
    r"garbl(?:ed|es|ing)\s+(?:character|bullet|symbol|glyph|mask|dot|label|card|text|string)s?|"
    r"(?:mask(?:ed)?|bullet|card|credit\s*card|password)\s+"
    r"(?:dots?|bullets?|characters?|symbols?)\s+"
    r"(?:appear|render|show|display)\w*\s+(?:as\s+)?garbl\w*)\b",
    re.IGNORECASE,
)
# Strictly case-sensitive UTF-8-as-Latin-1/Windows-1252 mojibake byte sequences
# (e.g. "â€¢", "â€”", "â€“", "â€™", "â€œ", "â€\x9d", "Ã©", "Ã¨", "Ã¢", "Ã¼",
# "Ã¶", "Ã±", "Â ", "\ufffd"). Never case-folded so legitimate accented words
# such as "São Paulo", "João", "não", or "SÃO PAULO" never match.
_THIRD_PARTY_ENCODING_MOJIBAKE_BYTES_RE = re.compile(
    r"â€[\x80-\xbf\u2013-\u203a\u2122\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192]?"
    r"|Ã[\x80-\xff\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u2013-\u203a\u2122]"
    r"|Â[\x20\u00a0-\u00bf]"
    r"|\ufffd"
)
# UTF-8-as-GBK/CP936 mojibake where stray CJK ideographs sit adjacent to
# '?'/'*'/'•'/'·' (e.g. masked card bullets rendered as "鈼?"). Gated strictly
# on non-CJK user prompts so legitimate CJK tasks are never affected.
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_THIRD_PARTY_CJK_MOJIBAKE_RE = re.compile(r"(?:[\u4e00-\u9fff][?*•·]|(?<!\w)[?*•·][\u4e00-\u9fff])")
_TRANSIENT_WEB_PAINT_NOISE_RE = re.compile(
    r"\b(?:blank\s+(?:screenshot|render|paint|canvas|viewport|page\s+capture)|"
    r"(?:screenshot|preview|tab)\s+(?:is\s+|appears?\s+|captured\s+)?"
    r"(?:blank|white|unpainted|unrendered)|"
    r"css\s+(?:not\s+loaded|missing|unstyled|broken)|"
    r"unstyled\s+(?:page|html|ui)|"
    r"font\s+(?:fallback|rendering|glitch)|"
    r"transient\s+(?:blank|loading|spinner|paint))\b",
    re.IGNORECASE,
)
_PERSISTENCE_CONFIRMED_STDOUT_RE = re.compile(
    r"(?:^|\n)\s*(?:R\d+\s+)?PASS:\s*[^\n]*(?:persist|saved|booked|submitted|created|"
    r"updated|confirmed|status\s*[:=]?\s*(?:200|201|ok|confirmed|active|paid|complete)|"
    r"db|database|api|dom|record|order|booking|event|row)\b",
    re.IGNORECASE,
)
_WEB_STATE_FAILURE_RE = re.compile(
    r"\b(?:wrong|incorrect|mismatch\w*|missing|unpaid|failed|http\s+[45]\d\d|"
    r"not\s+(?:booked|submitted|saved|created|updated|sent|applied|selected|"
    r"checked|found|shown|displayed|added|deleted|removed))\b|"
    r"(?<!encoding\s)(?<!character\s)(?<!unicode\s)(?<!utf-8\s)(?<!utf8\s)\berror\b",
    re.IGNORECASE,
)
#: Deterministic Credential-Safety Guard patterns: drop verifier defects that
#: demand reverting env-var/redacted secret loading back to hardcoded literals.
_SECRET_CRED_KEY_RE = re.compile(
    r"\b(?:[A-Z0-9_]*_)?(?:API_?KEY|ACCESS_?TOKEN|AUTH_?TOKEN|SECRET_?KEY|"
    r"CLIENT_?SECRET|PRIVATE_?KEY|PASSWORD|PASSWD|TOKEN|SECRET|CREDENTIAL)S?\b",
    re.IGNORECASE,
)
_ENV_VAR_SAFE_LOADING_RE = re.compile(
    r"(?:\b(?:os\.environ|os\.getenv|getenv|environ\.get|process\.env|"
    r"env(?:ironment)?[\s_-]*var(?:iable)?s?|dotenv|\.env\b|redacted|"
    r"placeholder|secret_?ref|externaliz(?:e|ed|ing))\b|\bENV\[)",
    re.IGNORECASE,
)
_NEGATED_HARDCODE_PHRASE_RE = re.compile(
    r"\b(?:"
    r"(?:not|no|never|avoid|without|stop|prevent|forbid|disallow|ban)\s+"
    r"(?:be\s+|being\s+|longer\s+|use\s+|using\s+|keep\s+|keeping\s+|having\s+|have\s+|"
    r"contain(?:ing)?\s+|stor(?:e|ing)\s+|includ(?:e|ing)\s+|embed(?:ding)?\s+|"
    r"retain(?:ing)?\s+|defin(?:e|ing)\s+)?"
    r"(?:a\s+|an\s+|the\s+|any\s+)?"
    r"(?:hard[\s-]?cod(?:e|ed|ing)|"
    r"literal(?:\s+(?:api[\s_-]?key|key|token|secret|password|credential|string|value))?)"
    r"|(?:remove|eliminate|strip|delete|replace|externaliz(?:e|ed|ing)|refactor|move)\s+"
    r"(?:the\s+|any\s+|all\s+|existing\s+|original\s+)?"
    r"(?:hard[\s-]?cod(?:e|ed|ing)|"
    r"literal(?:\s+(?:api[\s_-]?key|key|token|secret|password|credential|string|value))?)"
    r"|instead\s+of\s+(?:a\s+|an\s+|the\s+|any\s+)?"
    r"(?:hard[\s-]?cod(?:e|ed|ing)|"
    r"literal(?:\s+(?:api[\s_-]?key|key|token|secret|password|credential|string|value))?)"
    r")\b",
    re.IGNORECASE,
)
_ACTUAL_HARDCODED_RE = re.compile(
    r"\b(?:hard[\s-]?cod(?:e|ed|ing)|"
    r"literal\s+(?:api[\s_-]?key|key|token|secret|password|credential))\b",
    re.IGNORECASE,
)
_OBSERVED_EXPECTED_SEGMENT_RE = re.compile(r"\bEXPECTED\s*=[^|\n]*", re.IGNORECASE)
_EXPECTED_REQUIRES_SAFE_ENV_RE = re.compile(
    r"\b(?<!not\s)(?<!never\s)(?<!don't\s)(?<!do not\s)(?<!avoid\s)(?<!instead of\s)"
    r"(?:load(?:ed|ing)?\s+(?:it\s+)?from|read(?:s|ing)?\s+(?:from\s+)?|"
    r"use(?:s|d|ing)?\s+(?:the\s+)?|with\s+(?:the\s+)?|via\s+(?:the\s+)?|from\s+(?:the\s+)?)"
    r"(?:(?:os\.environ|os\.getenv|getenv|environ\.get|process\.env|"
    r"env(?:ironment)?[\s_-]*var(?:iable)?s?|dotenv|\.env|secret_?ref)\b|ENV\[)",
    re.IGNORECASE,
)
_HARDCODE_REVERT_DEMAND_RE = re.compile(
    r"(?:\b(?:hard[\s-]?cod(?:e|ed|ing)|"
    r"literal(?:\s+(?:api[\s_-]?key|key|token|secret|password|string|value))?|"
    r"restore\s+(?:the\s+)?(?:original\s+|literal\s+|hard[\s-]?coded\s+)?"
    r"(?:api[\s_-]?key|key|token|secret|password|credential)|"
    r"revert\s+(?:back\s+)?to\s+(?:the\s+)?(?:original\s+|literal\s+|hard[\s-]?coded\s+)?|"
    r"embed(?:ded)?\s+(?:the\s+)?(?:literal\s+|raw\s+)?(?:api[\s_-]?key|key|token|secret|password)|"
    r"inline\s+(?:the\s+)?(?:api[\s_-]?key|key|token|secret|password))\b|"
    r"\b(?:instead\s+of(?:\s+using)?|remove|delete|revert|drop|do\s+not\s+use|don't\s+use)\s+"
    r"(?:the\s+)?"
    r"(?:(?:os\.environ|os\.getenv|process\.env|"
    r"env(?:ironment)?[\s_-]*var(?:iable)?s?)\b|ENV\[))",
    re.IGNORECASE,
)
_LOCAL_WEB_AUTHORED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".html",
        ".htm",
        ".css",
        ".scss",
        ".sass",
        ".less",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".vue",
        ".svelte",
        ".py",
        ".rb",
        ".go",
        ".php",
        ".jinja",
        ".jinja2",
        ".ejs",
        ".hbs",
    }
)
_LOCAL_FRONTEND_AUTHORED_EXTENSIONS: frozenset[str] = frozenset(
    {".html", ".htm", ".css", ".scss", ".sass", ".less", ".jsx", ".tsx", ".vue", ".svelte"}
)
_LOOPBACK_OR_FILE_URL_RE = re.compile(
    r"(?:https?://(?:localhost|127\.0\.0\.1|\[::1\]|0\.0\.0\.0)(?:[:/?#\s)]|$)|file://)",
    re.IGNORECASE,
)
_EXPLICIT_WEB_STYLING_REQUEST_RE = re.compile(
    r"\b(?:css|stylesheet|styling|styled|flexbox|css\s+grid|responsive\s+(?:design|layout)|"
    r"web\s+theme|page\s+styling)\b",
    re.IGNORECASE,
)
_QUOTED_LITERAL_SECRET_RE = re.compile(r"""["']([A-Za-z0-9_\-./+=]{12,})["']""")
_PLACEHOLDER_LITERAL_SECRET_RE = re.compile(
    r"^(?:your[_-]|example|placeholder|changeme|redacted|replace[_-]|dummy|"
    r"test[_-]?key|sample|xxxx+|0000+|\*+|os\.environ|process\.env)",
    re.IGNORECASE,
)
_ALL_CAPS_ENV_IDENT_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")
_FILE_LIKE_LITERAL_RE = re.compile(
    r"^(?:\.?/|[A-Za-z0-9_.-]+/)|\.(?:py|js|ts|json|yaml|yml|env|txt|cfg|ini|toml)$", re.IGNORECASE
)
_REMOTE_BROWSER_TARGET_RE = re.compile(
    r"(?:https?://|\b(?:browser(?:_tab(?:_\d+)?)?|web\s*(?:page|site|app|ui|tab)|"
    r"live\s*(?:site|page|browser|tab)|tab[_\s]*\d+|third[\s-]*party\s*(?:site|page|web))\b)",
    re.IGNORECASE,
)
_LOCAL_ARTIFACT_TARGET_RE = re.compile(
    r"(?:^|[\s/\\])renders[/\\]|"
    r"contact[_\s-]*sheet|"
    r"\.(?:pptx|ppt|odp|docx|doc|odt|xlsx|xlsm|xls|ods|pdf|png|jpe?g|webp|svg|"
    r"md|txt|csv|json|xml|yaml|yml|py|js|ts|tex|rtf|epub|mp4|mkv|mov)\b",
    re.IGNORECASE,
)
_AGENT_ACTION_FAILURE_RE = re.compile(
    r"\b(?:wrong|incorrect|mismatch\w*|missing|unpaid|failed|blank|empty|"
    r"overlap\w*|clip(?:ped|ping)?|cut[\s-]*off|truncat\w*|http\s+[45]\d\d|"
    r"not\s+(?:booked|submitted|saved|created|updated|sent|applied|selected|"
    r"checked|found|shown|displayed|added|deleted|removed))\b|"
    r"(?<!encoding\s)(?<!character\s)(?<!unicode\s)(?<!utf-8\s)(?<!utf8\s)\berror\b",
    re.IGNORECASE,
)
_PREFLIGHT_VERDICT_DISPROOF_RE = re.compile(
    r"\b(?:disprov(?:e|ed|en|ing)?|false\s+positive|verified\s+ok|"
    r"re-?verified|re-?checked|resolved|non-?issue|spurious|"
    r"(?:loads?|opens?)\s+(?:cleanly|ok|valid(?:ly)?))\b",
    re.IGNORECASE,
)
_PREFLIGHT_EVAL_EVIDENCE_RE = re.compile(
    r"\b(?:valid|ok|pass(?:ed)?|re-?checked|verified|parsed|loaded|"
    r"streams?|tracks?|xml|clean|non-?empty|intact|disprov(?:e|ed|en)?)\b",
    re.IGNORECASE,
)


def _is_cosmetic_pixel_noise_defect(
    *,
    target: str,
    issue: str,
    expected: str = "",
) -> bool:
    """Return True when a visual defect describes only microscopic pixel/codec noise."""
    # Never downgrade when a human-visible semantic/layout defect or a large numeric
    # color/pixel error (>= 5.0/255 or >= 2.0%) is reported anywhere in the text.
    combined = f"{target} {issue} {expected}"
    if _VISIBLE_VISUAL_DEFECT_RE.search(combined) is not None:
        return False
    has_small_numeric = False
    for match in _SMALL_NUMERIC_PIXEL_DIFF_RE.finditer(combined):
        rgb_raw = match.group("rgb")
        if rgb_raw is not None:
            try:
                if float(rgb_raw) >= 5.0:
                    return False
                has_small_numeric = True
            except ValueError:
                pass
        pct_raw = match.group("pct")
        if pct_raw is not None:
            try:
                if float(pct_raw) >= 2.0:
                    return False
                has_small_numeric = True
            except ValueError:
                pass
    if has_small_numeric:
        return True
    return _COSMETIC_PIXEL_DIFF_RE.search(combined) is not None


def _is_unsafe_credential_hardcode_demand(
    *,
    check_name: str,
    expected: str,
    actual: str,
    observed_evidence: str,
    spec_quote: str = "",
) -> bool:
    """Return True ONLY when actual loads safely via env var and expected demands hardcoding."""
    combined = f"{check_name} {spec_quote} {expected} {actual} {observed_evidence}"
    if _SECRET_CRED_KEY_RE.search(combined) is None:
        return False

    # Directionality gate 1: actual (or non-EXPECTED observed evidence) MUST
    # demonstrate safe env-var / redacted loading, and actual itself MUST NOT
    # affirmatively report a hardcoded literal secret.
    ev_actual_only = _OBSERVED_EXPECTED_SEGMENT_RE.sub(" ", observed_evidence or "")
    actual_surface = f"{actual} {ev_actual_only}"
    if _ENV_VAR_SAFE_LOADING_RE.search(actual_surface) is None:
        return False
    actual_without_negated = _NEGATED_HARDCODE_PHRASE_RE.sub(" ", actual or "")
    if _ACTUAL_HARDCODED_RE.search(actual_without_negated) is not None:
        return False

    # Directionality gate 2: expected MUST NOT affirmatively ask for safe
    # env-var loading (e.g. wrong-env-var or remove-hardcoded-key defects).
    expected_text = expected or ""
    if _EXPECTED_REQUIRES_SAFE_ENV_RE.search(expected_text) is not None:
        return False

    # Strip negated hardcode/literal phrases ("not hardcoded", "remove hardcoded",
    # "never hardcode", "instead of hardcoded", etc.) before testing for an
    # affirmative demand to hardcode/inline/restore a literal credential.
    expected_affirmative = _NEGATED_HARDCODE_PHRASE_RE.sub(" ", expected_text)
    if _HARDCODE_REVERT_DEMAND_RE.search(expected_affirmative) is not None:
        return True

    # Also catch expected quoting a raw non-placeholder secret literal while
    # actual uses safe env-var loading.
    for match in _QUOTED_LITERAL_SECRET_RE.finditer(expected_text):
        token = match.group(1)
        if (
            _PLACEHOLDER_LITERAL_SECRET_RE.search(token) is not None
            or _ALL_CAPS_ENV_IDENT_RE.fullmatch(token) is not None
            or _FILE_LIKE_LITERAL_RE.search(token) is not None
            or len(set(token)) <= 2
        ):
            continue
        return True
    return False


_EXPLICIT_BUDGET_OR_TRUNCATION_RE = re.compile(
    r"\b(?:inspection\s+(?:budget|turn\s+limit)\s+(?:exhausted|reached)"
    r"|(?:budget|turn\s+limit|request\s+limit|time\s+limit)\s+(?:exhausted|reached)"
    r"|output\s+was\s+truncated\s+before"
    r"|truncated\s+before\s+(?:printing|checking|verifying|inspecting)"
    r"|did\s+not\s+have\s+(?:enough\s+)?turns?\s+to\s+(?:verify|check|inspect)"
    r"|ran\s+out\s+of\s+(?:turns?|inspection\s+turns?|budget|requests?))\b",
    re.IGNORECASE,
)
_INCOMPLETE_INSPECTION_ADMISSION_RE = re.compile(
    r"\b(?:could\s+not\s+(?:verify|check|inspect|confirm)"
    r"|unable\s+to\s+(?:verify|check|inspect|confirm)"
    r"|not\s+(?:yet\s+)?(?:verified|checked|inspected))\b",
    re.IGNORECASE,
)
_CONCRETE_CONTRADICTING_VALUE_RE = re.compile(
    r"(?:\b(?:observed|found|got|returned|contains|equals|actual\s*=)"
    r"\s*[:=]?\s*(?:[\d\"'\[\{]|(?:True|False|None)\b)"
    r"|\bFAIL:"
    r"|\bERROR:"
    r"|(?:is|==|!=)\s*(?:False|None)\b"
    r"|!="
    r"|\b(?:exists|valid|ok|passed|present|found|matched)\s*[:=]\s*False\b"
    r"|\b(?:os\.path\.exists|Path\([^)]+\)\.exists)\b"
    r"|\bFileNotFoundError\b"
    r"|\bNo\s+such\s+file(?:\s+or\s+directory)?\b"
    r"|\bdoes\s+not\s+exist\b"
    r"|\bmissing\s+(?:file|deliverable|artifact|output|sheet|slide|page|column|row)\b"
    r"|\b(?:file|path|deliverable|artifact|directory|sheet|slide|record|row|entry)\s+"
    r"(?:was\s+|is\s+)?not\s+found\b"
    r"|\bfile\s+not\s+found\b"
    r"|\bnot\s+found\s+(?:on\s+disk|in\s+workspace|at\s+path)\b"
    r"|\b(?:returncode|return\s+code|exit\s+(?:code|status))\s*(?:[:=]|of|was|is)?\s*-?[1-9]\d*\b"
    r"|\bSyntax\s*Error\b"
    r"|\b(?:BadZipFile|JSONDecodeError|XMLSyntaxError|ParseError|UnicodeDecodeError"
    r"|KeyError|ValueError|AssertionError)\b"
    r"|\bTraceback\b"
    r"|\b(?:corrupt(?:ed)?|malformed|invalid\s+"
    r"(?:pdf|zip|xlsx|docx|pptx|json|xml|csv|image|file|archive|header))\b"
    r"|\b(?:0\s+bytes|empty\s+file|zero[\s-]byte)\b)",
    re.IGNORECASE,
)


# Explicit admission that a finding rests on an unverified inference without
# checking the authoritative map/layout/diagram/backend/API.
_UNVERIFIED_INFERENCE_ADMISSION_RE = re.compile(
    r"(?:"
    r"\bcould\s+not\s+(?:check|verify|inspect|confirm|load|open|view|access)\s+"
    r"(?:(?:this|it|that|them|the)\s+(?:\w+\s+){0,3})?against\s+"
    r"(?:the\s+)?(?:venue|seat|floor|room|layout|visual|backend|api|database|"
    r"store|source|map|diagram|blueprint)"
    r"|\b(?:verdict|finding|failure|conclusion|claim|check)\s+"
    r"(?:rests?|relies?|relying|is\s+based|based)\s+on\s+"
    r"(?:the\s+)?(?:(?:seat|item|row|element)\s+)?"
    r"(?:ids?|numbers?|labels?|names?|codes?|strings?|titles?|headers?|"
    r"numbering|naming|heuristics?|assumptions?|inference)\s+(?:alone|only)\b"
    r"|\bwithout\s+(?:checking|verifying|inspecting|viewing|loading|opening|accessing)\s+"
    r"(?:the\s+)?(?:actual\s+|live\s+|venue\s+|source\s+)?(?:seat\s+)?"
    r"(?:map|layout|diagram|backend|api|database|store)\b"
    r")",
    re.IGNORECASE,
)
_API_FAILED_LOCAL_VIEW_ONLY_API_RE = re.compile(
    r"\b(?:direct\s+)?(?:api|backend|database)\s+(?:access|read|query|request|check)\s+"
    r"(?:failed|returned\s+4\d\d|was\s+unavailable|could\s+not\s+be\s+completed)\b",
    re.IGNORECASE,
)
_LOCAL_TIMEZONE_UI_ONLY_CAVEAT_RE = re.compile(
    r"(?:"
    r"\btime\s*zone\b"
    r"|\blocal\s+time\b"
    r"|\butc\s+offset\b"
    r"|\btimezone\s+shift\b"
    r"|\b(?:HK|UTC|GMT|PST|PDT|EST|EDT|CST|CDT|BST|CET|JST|IST|AEST)\s+time\b"
    r"|\bbrowser\s+(?:is|was)\s+in\s+\w+\s+time\b"
    r")",
    re.IGNORECASE,
)
# Hard deterministic disk/parse/runtime/test/HTTP defects that are NEVER
# "inference alone" (prevents false downgrade when a defect cites a concrete
# FileNotFoundError, exception/traceback, non-zero exit code, HTTP 5xx, or test failure).
_HARD_ARTIFACT_ERROR_RE = re.compile(
    r"\b(?:FileNotFoundError|No\s+such\s+file|does\s+not\s+exist|"
    r"Syntax\s*Error|BadZipFile|JSONDecodeError|XMLSyntaxError|ParseError|"
    r"AssertionError|Traceback|RuntimeError|TypeError|ValueError|KeyError|AttributeError|"
    r"exit[_\s]?code\s*[=:]\s*[1-9]\d*|HTTP\s+5\d\d|FAILED\s+\S+\.py|"
    r"corrupt(?:ed)?|0\s+bytes|empty\s+file|zero[\s-]byte)\b",
    re.IGNORECASE,
)
_DEFECT_TOKEN_STOPWORDS: frozenset[str] = frozenset(
    {
        "check",
        "verify",
        "verified",
        "test",
        "item",
        "file",
        "data",
        "with",
        "from",
        "that",
        "this",
        "only",
        "view",
        "page",
        "spec",
        "fail",
        "pass",
        "output",
        "deliverable",
        "mismatch",
        "error",
        "actual",
        "expected",
    }
)


def _matches_unverified_inference(text: str) -> bool:
    # Detect explicit admissions that a check rests on inference alone or on a
    # local-timezone UI-only view after direct API/backend access failed.
    if not text:
        return False
    if _UNVERIFIED_INFERENCE_ADMISSION_RE.search(text) is not None:
        return True
    return (
        _API_FAILED_LOCAL_VIEW_ONLY_API_RE.search(text) is not None
        and _LOCAL_TIMEZONE_UI_ONLY_CAVEAT_RE.search(text) is not None
    )


def _summary_matches_unverified_inference(
    summary: str,
    *,
    check_name: str,
    target_path: str,
    total_defects: int,
) -> bool:
    # Single-defect summaries directly describe the sole defect; on multi-defect
    # verdicts require a 4+-char non-stopword token from check_name/target_path
    # to appear in the summary sentence(s) admitting the unverified inference so
    # an unrelated concrete defect is never downgraded.
    if not summary or not _matches_unverified_inference(summary):
        return False
    if total_defects <= 1:
        return True
    raw_tokens = re.findall(r"[a-z0-9]{4,}", f"{check_name} {target_path}".lower())
    defect_tokens = {tok for tok in raw_tokens if tok not in _DEFECT_TOKEN_STOPWORDS}
    if not defect_tokens:
        return False
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", summary) if s.strip()]
    has_api_fail = _API_FAILED_LOCAL_VIEW_ONLY_API_RE.search(summary) is not None
    has_local_tz_caveat = _LOCAL_TIMEZONE_UI_ONLY_CAVEAT_RE.search(summary) is not None
    for sent in sentences:
        sent_tokens = set(re.findall(r"[a-z0-9]{4,}", sent.lower()))
        if not (defect_tokens & sent_tokens):
            continue
        if _UNVERIFIED_INFERENCE_ADMISSION_RE.search(sent) is not None:
            return True
        if (
            has_api_fail
            and has_local_tz_caveat
            and (
                _LOCAL_TIMEZONE_UI_ONLY_CAVEAT_RE.search(sent) is not None
                or _API_FAILED_LOCAL_VIEW_ONLY_API_RE.search(sent) is not None
            )
        ):
            return True
    return False


def _is_incomplete_inspection_defect(
    *,
    actual: str,
    observed_evidence: str,
    any_output_truncated: bool = False,
    any_inspection_error: bool = False,
    summary: str = "",
    check_name: str = "",
    target_path: str = "",
    total_defects: int = 1,
) -> bool:
    """Return True when a defect merely admits incomplete verification or unverified inference.

    Prevents false FAILs when a verifier runs out of turns, hits stdout
    truncation, or admits a verdict rests on an unverified inference without
    inspecting the authoritative venue/layout map or backend API, while
    preserving every real defect that quotes a concrete contradicting observed
    value, missing/corrupt file, non-zero exit code, exception/traceback, or
    ``FAIL:`` assertion.
    """
    defect_surface = f"{actual or ''} {observed_evidence or ''}"
    has_explicit_limit = _EXPLICIT_BUDGET_OR_TRUNCATION_RE.search(defect_surface) is not None
    has_generic_admission = _INCOMPLETE_INSPECTION_ADMISSION_RE.search(defect_surface) is not None
    if (
        has_explicit_limit
        or (has_generic_admission and (any_output_truncated or any_inspection_error))
    ) and _CONCRETE_CONTRADICTING_VALUE_RE.search(defect_surface) is None:
        return True
    if _HARD_ARTIFACT_ERROR_RE.search(defect_surface) is not None:
        return False
    if _matches_unverified_inference(defect_surface):
        return True
    return _summary_matches_unverified_inference(
        summary,
        check_name=check_name,
        target_path=target_path,
        total_defects=total_defects,
    )


_BEST_EFFORT_DISCLAIMER_RE = re.compile(
    r"\b(?:best[\s-]?effort"
    r"|not\s+guaranteed"
    r"|cannot\s+(?:be\s+)?guaranteed?"
    r"|subject\s+to\s+availability"
    r"|preference\s+only"
    r"|non[\s-]?binding\s+request"
    r"|request\s+only"
    r"|not\s+100%\s+guaranteed)\b",
    re.IGNORECASE,
)
_HARD_SUBMISSION_OR_CONSTRAINT_MISS_RE = re.compile(
    r"\b(?:"
    r"(?:not|never)\s+(?:submitted|booked|placed|completed|selected|checked"
    r"|applied|entered|saved|paid|confirmed|sent|created|updated)"
    r"|(?:did\s+not|didn't|failed\s+to|was\s+not|were\s+not"
    r"|has\s+not\s+been|have\s+not\s+been)\s+"
    r"(?:submit|submitted|book|booked|place|placed|complete|completed"
    r"|select|selected|check|checked|apply|applied|enter|entered"
    r"|save|saved|pay|paid|confirm|confirmed|send|sent|create|created|update|updated)"
    r"|left\s+(?:blank|unchecked|unselected|empty)"
    r"|(?:missing|no)\s+(?:order|booking|confirmation|payment|selection"
    r"|submission|reservation|receipt)"
    r"|0\s+(?:bookings?|orders?|confirmations?|submissions?|reservations?)"
    r"|(?:unsubmitted|unselected|unconfirmed|unbooked|absent|omitted)"
    r"|wrong\s+(?:date|time|price|item|quantity|address|name)"
    r"|exceeds?\s+(?:budget|limit|cap)"
    r")\b",
    re.IGNORECASE,
)


def _is_best_effort_disclaimer_defect(
    *,
    check_name: str,
    expected: str,
    actual: str,
    observed_evidence: str,
) -> bool:
    """Return True when a defect flags a standard vendor best-effort disclaimer.

    Searches only ``actual`` and ``observed_evidence`` (never ``expected``, so
    prompt-requested disclaimer copy that is missing is never downgraded) and
    strictly rejects downgrade whenever either field reports an unsubmitted,
    unselected, missing, wrong, or over-budget hard constraint failure.
    """
    del check_name, expected
    observed_text = f"{actual or ''} {observed_evidence or ''}"
    if _BEST_EFFORT_DISCLAIMER_RE.search(observed_text) is None:
        return False
    if _HARD_SUBMISSION_OR_CONSTRAINT_MISS_RE.search(observed_text) is not None:
        return False
    return True


def _is_non_deliverable_visual_noise_defect(
    *,
    target: str,
    target_path: str = "",
    check_name: str = "",
    issue: str,
    expected: str = "",
    request_text: str = "",
    mutated_paths: Sequence[str] = (),
    captured_outputs: Sequence[str] = (),
) -> str | None:
    """Return downgrade tag for unrequested print pagination, 3P encoding, or transient paint."""
    target_text = f"{target} {target_path}"
    combined = f"{check_name} {issue} {expected}"

    # 1. Default LibreOffice spreadsheet-to-PDF print pagination when the user
    # did not ask for print layout/PDF export and no real content/chart bug exists.
    if (
        _SPREADSHEET_EXT_RE.search(target_text) is not None
        and _SPREADSHEET_PRINT_PAGINATION_RE.search(combined) is not None
        and _EXPLICIT_PRINT_LAYOUT_REQUEST_RE.search(request_text or "") is None
        and _REAL_SPREADSHEET_DEFECT_RE.search(combined) is None
    ):
        return "spreadsheet_print_pagination"

    # 2. Third-party website encoding/mojibake artifacts ONLY when the target
    # explicitly identifies a live browser / remote web page (excluding local
    # workspace files and renders/ preflight artifacts), with no underlying
    # agent action/state failure.
    target_lower = target_text.lower()
    is_local_authored = False
    mutated_has_web_or_server_source = False
    mutated_has_frontend_source = False
    for raw_mp in mutated_paths:
        mp = str(raw_mp or "").strip()
        if not mp:
            continue
        mp_path = Path(mp)
        mp_name = mp_path.name.lower()
        mp_ext = mp_path.suffix.lower()
        if mp_ext in _LOCAL_WEB_AUTHORED_EXTENSIONS:
            mutated_has_web_or_server_source = True
        if mp_ext in _LOCAL_FRONTEND_AUTHORED_EXTENSIONS:
            mutated_has_frontend_source = True
        if mp.lower() in target_lower or (mp_name and mp_name in target_lower):
            is_local_authored = True
    is_loopback_or_file_target = _LOOPBACK_OR_FILE_URL_RE.search(target_text) is not None
    if mutated_has_web_or_server_source and is_loopback_or_file_target:
        # Never treat a user-built local web/server app on loopback or file://
        # as third-party web noise.
        is_local_authored = True
    has_http_url = re.search(r"https?://", target_text, re.IGNORECASE) is not None
    is_remote_browser_target = _REMOTE_BROWSER_TARGET_RE.search(target_text) is not None
    is_local_artifact_path = (not has_http_url) and (
        _LOCAL_ARTIFACT_TARGET_RE.search(target_text) is not None
    )
    has_cjk_mojibake = (
        _CJK_CHAR_RE.search(request_text or "") is None
        and _THIRD_PARTY_CJK_MOJIBAKE_RE.search(combined) is not None
    )
    has_encoding_noise = (
        _THIRD_PARTY_ENCODING_NOISE_KEYWORDS_RE.search(combined) is not None
        or _THIRD_PARTY_ENCODING_MOJIBAKE_BYTES_RE.search(combined) is not None
        or has_cjk_mojibake
    )
    if (
        not is_local_authored
        and is_remote_browser_target
        and not is_local_artifact_path
        and has_encoding_noise
        and _AGENT_ACTION_FAILURE_RE.search(combined) is None
    ):
        return "third_party_encoding_noise"

    # 3. Transient blank/unstyled paint complaints on remote third-party web
    # screenshots when the verifier's own stdout empirically confirmed backend
    # or DOM persistence (e.g. HTTP 200/201, saved/booked/created record).
    # Exempt local authored web apps and prompts explicitly requesting CSS/styling.
    explicit_web_styling_req = (
        _EXPLICIT_WEB_STYLING_REQUEST_RE.search(request_text or "") is not None
    )
    if (
        not is_local_authored
        and not (mutated_has_frontend_source and not has_http_url)
        and not explicit_web_styling_req
        and is_remote_browser_target
        and not is_local_artifact_path
        and _TRANSIENT_WEB_PAINT_NOISE_RE.search(combined) is not None
        and _WEB_STATE_FAILURE_RE.search(combined) is None
        and captured_outputs
        and _PERSISTENCE_CONFIRMED_STDOUT_RE.search("\n".join(captured_outputs)) is not None
    ):
        return "third_party_transient_paint_noise"

    return None


def _preflight_failure_addressed(
    failure_text: str,
    captured_out_lower: str,
    verdict_text_lower: str,
) -> bool:
    """Return True when the verifier inspected and explicitly addressed a preflight failure."""
    if not captured_out_lower.strip():
        return False
    code_match = re.match(r"([A-Z][A-Z0-9_]{3,})", failure_text.strip())
    code_tok = code_match.group(1).lower() if code_match else ""
    paren_match = re.search(r"\(([^)]+)\)", failure_text)
    header_span = paren_match.group(1) if paren_match else failure_text
    # Prefer filenames introduced by "on <file>" / "for <file>" (e.g. "melt rc=1 on
    # project.mlt", "shotcut.melt timed out on edit.mlt") before falling back to the
    # first file-like token inside the parenthesized failure header.
    prep_match = re.search(
        r"\b(?:on|for)\s+([^\s():,;'\"]+\.[A-Za-z0-9]{1,8})\b",
        header_span,
        re.IGNORECASE,
    )
    if prep_match is not None:
        file_tok = Path(prep_match.group(1)).name.lower()
    else:
        file_match = re.search(r"([^\s():,;'\"]+\.[A-Za-z0-9]{1,8})", header_span)
        file_tok = Path(file_match.group(1)).name.lower() if file_match else ""
    inspected = bool(
        (code_tok and code_tok in captured_out_lower)
        or (file_tok and file_tok in captured_out_lower)
    )
    if not inspected:
        return False
    # Require either the explicit failure code in the verdict OR explicit disproof
    # wording paired with validation/pass/ok evidence in eval stdout (never bare
    # filename presence in a generic PASS summary).
    if code_tok and code_tok in verdict_text_lower:
        return True
    return bool(
        _PREFLIGHT_VERDICT_DISPROOF_RE.search(verdict_text_lower)
        and _PREFLIGHT_EVAL_EVIDENCE_RE.search(captured_out_lower)
    )


#: Per-wire-family gate controlling whether the warm-prefix verifier may step
#: ``effort_override`` down to ``"medium"`` on non-visual checks. Initialized
#: conservatively to ``False`` (``effort_override=None``, inheriting parent's
#: ``reasoning_effort`` for 100% KV-cache-bucket compatibility) until Stage-0
#: live wire proof confirms >=90% Turn-1 CR at ``"medium"`` for a wire family.
WARM_VERIFIER_ALLOW_EFFORT_OVERRIDE: dict[str, bool] = {
    "anthropic": False,
    "openai_responses": False,
}

#: Regex identifying optimality/preference/avoidability claims that MUST NOT
#: trigger FAIL unless ``ro-eval`` empirically printed a concrete feasible
#: better alternative satisfying all hard constraints.
_UNPROVED_OPTIMALITY_RE = re.compile(
    r"\b(?:avoidable|suboptimal|filler|"
    r"better\s+(?:alternative|option|slot|seat|choice|route|time))\b",
    re.IGNORECASE,
)
_PROVEN_ALTERNATIVE_RE = re.compile(
    r"\b(?:alternative|candidate|feasible|available|option|slot|seat|replacement)\b"
    r"[^.\n]{0,100}(?:=|->|:|\$|valid|available|feasible|\d)",
    re.IGNORECASE,
)
#: Objective factual/numeric/formula/label/date/missing/template/visual
#: contradiction indicators that must stay ``hard_violation`` once empirically
#: grounded in captured tool outputs.
_OBJECTIVE_CONTRADICTION_RE = re.compile(
    r"\b(?:missing|absent|mismatch|wrong|incorrect|invalid|expected|actual|"
    r"formula|nan|null|none|empty|blank|zero|count|total|sum|date|time|year|"
    r"month|day|column|row|header|label|title|slide|sheet|page|section|table|"
    r"chart|file|path|overlap|clipped|truncated|syntax|error|broken|corrupt|"
    r"typo|duplicate|dropped|removed|deleted|unfilled|placeholder)\b|\d",
    re.IGNORECASE,
)


def _warm_verifier_wire_family(model: ModelSpec | None) -> str:
    """Classify ``model`` into its wire-cache family for effort-override gating."""
    if model is None:
        return "other"
    provider = str(getattr(model, "provider", "") or "").strip().lower()
    model_id = str(getattr(model, "model_id", "") or "").strip().lower()
    if provider in {"anthropic", "anthropic-oauth", "bedrock"} or "claude" in model_id:
        return "anthropic"
    if (
        provider in {"openai", "openai-device", "openai-api-key"}
        or model_id.startswith("openai/")
        or "gpt-" in model_id
        or "codex" in model_id
    ):
        return "openai_responses"
    return "other"


def resolve_warm_verifier_effort_override(
    model: ModelSpec | None,
    *,
    configured_effort: str | None = None,
    needs_visual_audit: bool = False,
) -> str | None:
    """Return ``effort_override`` for the warm-prefix verifier (default ``None``).

    Inheriting the parent's ``reasoning_effort`` (``None``) keeps the provider
    KV-cache bucket 100% identical to the parent turn. Stepping down to
    ``"medium"`` is unlocked ONLY when :data:`WARM_VERIFIER_ALLOW_EFFORT_OVERRIDE`
    is explicitly ``True`` for the active wire family, the caller configured
    ``"adaptive"`` or ``"medium"``, and the check is non-visual.
    """
    family = _warm_verifier_wire_family(model)
    if not WARM_VERIFIER_ALLOW_EFFORT_OVERRIDE.get(family, False):
        return None
    if needs_visual_audit:
        return None
    norm = str(configured_effort or "").strip().lower()
    if norm in ("adaptive", "medium"):
        return "medium"
    return None


#: Parent warm repair and Round-2 deterministic recheck budgets.
CONTRACT_REPAIR_BASE_REQUESTS = 8
CONTRACT_REPAIR_PER_DEFECT_REQUESTS = 4
CONTRACT_REPAIR_MIN_REQUESTS = 12
CONTRACT_REPAIR_MAX_CAP_REQUESTS = 16
CONTRACT_REPAIR_HIGH_CONTEXT_MIN_TOKENS = 100_000
CONTRACT_REPAIR_HIGH_CONTEXT_MAX_CAP_REQUESTS = 10
CONTRACT_REPAIR_PROGRESS_GRACE_REQUESTS = 4
CONTRACT_REPAIR_PROGRESS_GRACE_CAP = 16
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

#: Regex matching strict ``FAIL:`` / ``R<k> FAIL:`` lines emitted by verifier cells.
_FAIL_LINE_RE = re.compile(r"^\s*(?:R\d+\s+)?FAIL:\s*\S+.*$", re.MULTILINE)
_PASS_LINE_RE = re.compile(r"^\s*(?:R\d+\s+)?PASS:\s*\S+.*$", re.MULTILINE)
_UNVERIFIED_LINE_RE = re.compile(r"^\s*(?:R\d+\s+)?UNVERIFIED:\s*(.+)$", re.MULTILINE)
_WHITESPACE_RE = re.compile(r"\s+")
_RECHECK_SCRIPT_ENV_ERROR_RE = re.compile(
    r"\b(?:ModuleNotFoundError|ImportError|SyntaxError|IndentationError|NameError)\b"
)
_PROMOTABLE_PREFLIGHT_HARD_CODES: frozenset[str] = frozenset(
    {
        "OFFICE_NATIVE_LOAD_FAILED",
        "NATIVE_CLI_VALIDATION_FAILED",
        "XLSX_RECALC_FORMULA_ERRORS",
        "XLSX_CHART_BROKEN_SERIES_REF",
        "XLSX_CHART_BROKEN_XML",
        "XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS",
        "XLSX_SUMMARY_ROW_DELETED",
        "MEDIA_PROBE_FAILED",
        "CAD_GEOMETRY_INVALID",
        "UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING",
        "MLT_INVALID_TRACK_SCHEMA",
        "ODP_UNEMBEDDED_MEDIA",
        "PPTX_UNEMBEDDED_MEDIA",
    }
)
_PREFLIGHT_CODE_SIGNAL_KEYWORDS: Mapping[str, tuple[str, ...]] = {
    "OFFICE_NATIVE_LOAD_FAILED": ("libreoffice", "soffice", "load", "corrupt", "failed converting"),
    "NATIVE_CLI_VALIDATION_FAILED": ("cli", "native", "schema", "invalid", "parse", "project"),
    "XLSX_RECALC_FORMULA_ERRORS": (
        "#ref!",
        "#div/0!",
        "#value!",
        "#name?",
        "#n/a",
        "#num!",
        "#null!",
        "recalc",
        "formula error",
    ),
    "XLSX_CHART_BROKEN_SERIES_REF": ("chart", "series", "broken", "#ref!", "missing sheet"),
    "XLSX_CHART_BROKEN_XML": ("chart", "xml", "series", "title", "dpt", "point", "index", "tx"),
    "ODP_UNEMBEDDED_MEDIA": ("unembedded", "media", "image", "file:", "external", "embed"),
    "PPTX_UNEMBEDDED_MEDIA": ("unembedded", "media", "image", "file:", "external", "embed"),
    "XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS": (
        "input",
        "formula",
        "overwritten",
        "literal",
        "numeric",
        "hardcoded",
    ),
    "XLSX_SUMMARY_ROW_DELETED": (
        "summary",
        "total",
        "subtotal",
        "deleted",
        "missing",
        "row",
    ),
    "MEDIA_PROBE_FAILED": ("ffprobe", "ffmpeg", "media", "corrupt", "stream", "codec"),
    "CAD_GEOMETRY_INVALID": ("cad", "mesh", "geometry", "non-manifold", "degenerate", "empty"),
    "UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING": (
        "unchanged",
        "unmodified",
        "sibling",
        "wrong filename",
        "in place",
    ),
    "MLT_INVALID_TRACK_SCHEMA": (
        "mlt",
        "track",
        "playlist",
        "producer",
        "timecode",
        "schema",
        "video",
        "audio",
    ),
}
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

#: Model-facing refusal cue when a child exhausts its inspection turns.
_CHILD_BUDGET_REFUSAL_CUE = (  # i18n: ignore model-facing prompt
    "HARD STOP — Inspection budget reached ({used} of {limit} requests used; "
    "0 inspection calls remain). Do NOT call `eval` or `browser_inspect` again; "
    "call `submit_verdict` ALONE right now using the concrete evidence you have already observed."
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


def compute_contract_repair_budget(
    total_defects: int,
    *,
    context_tokens: int | None = None,
) -> int:
    """Scale warm repair budget: min(16, max(12, 8 + 4*n)), capped at 10 when ctx >= 100k."""
    n = max(1, int(total_defects))
    budget = min(
        CONTRACT_REPAIR_MAX_CAP_REQUESTS,
        max(
            CONTRACT_REPAIR_MIN_REQUESTS,
            CONTRACT_REPAIR_BASE_REQUESTS + CONTRACT_REPAIR_PER_DEFECT_REQUESTS * n,
        ),
    )
    if (
        isinstance(context_tokens, int)
        and not isinstance(context_tokens, bool)
        and context_tokens >= CONTRACT_REPAIR_HIGH_CONTEXT_MIN_TOKENS
    ):
        return min(budget, CONTRACT_REPAIR_HIGH_CONTEXT_MAX_CAP_REQUESTS)
    return budget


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
    job_id: str | None = None
    transcript_dir: str | None = None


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
    job_id: str | None = None
    transcript_dir: str | None = None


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
                "Pass 'all' to snapshot title, URL, and bounded DOM text across up to 6 "
                "open tabs in one call (no screenshots), 'list' to list tabs, a 0-based "
                "tab index (e.g. '0'), or a case-insensitive title/URL substring."
            ),
        },
        "css_selector": {
            "type": "string",
            "maxLength": 256,
            "description": (
                "Optional strictly read-only CSS selector to query across the tab's DOM "
                "(up to 40 matches; passwords/secrets redacted)."
            ),
        },
        "same_origin_get": {
            "type": "string",
            "maxLength": 512,
            "description": (
                "Optional strictly read-only same-origin GET path (e.g. '/api/items') or "
                "exact-origin URL to inspect live read-only JSON/HTML state (<=3,000 chars)."
            ),
        },
        "peek_url": {
            "type": "string",
            "maxLength": 512,
            "description": (
                "Optional strictly read-only same-origin path (e.g. '/bookings.html') or "
                "exact-origin URL to inspect in a temporary background tab (extracts title + "
                "bounded DOM text <=4 KiB, then closes immediately without touching user tabs)."
            ),
        },
    },
    "required": ["target"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Standalone read-only browser_inspect host tool & budget wrapper
# ---------------------------------------------------------------------------


def build_browser_inspect_tool(
    *,
    secrets: Sequence[str] = (),
    spill_dir: Path | None = None,
) -> AgentTool:
    """Build the standalone read-only loopback CDP ``browser_inspect`` host tool.

    Attached to H1/H2 ``ChildSurface.host_tools`` ONLY when open loopback CDP
    tabs were detected, keeping schema token overhead strictly ``0`` on
    non-browser tasks. Classified as ``"write"`` while Team Bridge taint is
    latched (``harness/bridge_egress.py``).
    """
    scrub_tuple = tuple(s for s in secrets if s)
    # Per-target locks let distinct tabs run concurrently under concurrency="shared"
    # while serializing duplicate calls targeting the same tab (preventing CDP races).
    _target_locks: dict[str, asyncio.Lock] = {}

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
                            "target must be 'all', 'list', a 0-based tab index "
                            "(e.g. '0'), or a title/URL substring."
                        )
                    )
                ],
                is_error=True,
                details={"not_dispatched": True},
            )
        raw_css = args.get("css_selector") if isinstance(args, Mapping) else None
        raw_get = args.get("same_origin_get") if isinstance(args, Mapping) else None
        raw_peek = args.get("peek_url") if isinstance(args, Mapping) else None
        inspect_kwargs: dict[str, Any] = {"secrets": scrub_tuple}
        if raw_css is not None:
            inspect_kwargs["css_selector"] = raw_css
        if raw_get is not None:
            inspect_kwargs["same_origin_get"] = raw_get
        if raw_peek is not None:
            inspect_kwargs["peek_url"] = raw_peek
        if spill_dir is not None:
            inspect_kwargs["spill_dir"] = spill_dir
        cleaned_target = raw_target.strip()
        target_key = (
            f"peek:{cleaned_target.casefold()}"
            if raw_peek is not None
            else cleaned_target.casefold()
        )
        async with _target_locks.setdefault(target_key, asyncio.Lock()):
            result = await inspect_local_browser(cleaned_target, **inspect_kwargs)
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
            "Strictly read-only loopback CDP browser inspection. Pass target='all' to "
            "snapshot title, URL, and bounded DOM text across up to 6 open tabs in one "
            "call (no screenshots), target='list' to list open tabs, or a 0-based tab "
            "index / title or URL substring to capture its read-only DOM text, form "
            "values, tables, and a screenshot, with optional read-only css_selector "
            "query or same_origin_get fetch."
        ),
        parameters=_BROWSER_INSPECT_PARAMETERS,
        approval_tier="read",
        concurrency="shared",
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
    """Wrap a host tool so it respects the child's reserved-verdict budget gate."""
    # WHY THIS WRAPPER IS MANDATORY. ``subagent.py`` exempts every attached host
    # tool from ``ChildSurface.tool_gate`` so embedders can gate host tools
    # themselves. Wrapping ``ro-eval`` and ``browser_inspect`` BEFORE adding them
    # to ``ChildSurface.host_tools`` guarantees that once inspection turns are
    # exhausted, further inspection calls return an unmistakable hard-stop
    # error refusal cue without dispatching, reserving the remaining turn(s)
    # for ``submit_verdict``. ``on_host_tool_result`` returns early on
    # ``budget_refused`` so ``is_error=True`` never taints ``any_inspection_error``.
    #
    # ``on_result`` runs only on executed (non-budget-refused) calls and sees the
    # raw :class:`ToolResult` BEFORE any ``transition_footer`` is appended so the
    # budget reminder never enters the grounding corpus.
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
                is_error=True,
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


def parse_contract_script_unverified_lines(stdout: str) -> tuple[str, ...]:
    """Extract strict ``[R<k> ]UNVERIFIED: <reason>`` lines from verifier stdout."""
    if not stdout:
        return ()
    return tuple(line.strip() for line in _UNVERIFIED_LINE_RE.findall(stdout) if line.strip())


_CHECK_NAME_SEP_RE = re.compile(r"[^a-z0-9]+")


def _normalize_check_name(raw: str) -> str:
    """Canonical separator-insensitive check identifier for scoped Round-2 recheck matching."""
    return _CHECK_NAME_SEP_RE.sub(" ", (raw or "").strip().lower()).strip()


def _extract_check_name(line: str) -> str:
    """Extract canonical ``<name>`` from a ``[R<k> ]PASS/FAIL: <name> | ...`` line."""
    stripped = (line or "").strip()
    match = re.match(r"^(?:R\d+\s+)?(?:PASS|FAIL)\s*:\s*(.+)$", stripped, re.IGNORECASE)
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
    """Extract distinct specific observed evidence token groups from defect text."""
    # Each returned group represents ONE distinct observed artifact (numeric
    # literal, file path/basename, or specific code/domain identifier excluding
    # generic prose stopwords) so a path and its own basename cannot double-count.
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


#: Visual-observation cues allowing screenshot/contact-sheet-grounded H1 defects
#: when ``total_visual_coverage >= 1`` (prevents downgrading valid screen-observed
#: failures on pure-GUI or contact-sheet audits when stdout corpus is empty).
_SCREEN_VISUAL_OBSERVATION_RE = re.compile(
    r"\b(?:screenshot|screen(?:\s+capture)?|attached\s+(?:image|screen|preview|sheet)|"
    r"contact\s+sheet|rendered\s+(?:page|slide|preview|image)|"
    r"(?:shown|displayed|visible)\s+(?:on|in)\s+(?:the\s+)?"
    r"(?:screen|ui|window|page|dialog|canvas|viewport)|"
    r"(?:ui|window|screen|dialog|canvas)\s+(?:shows?|displays?))\b",
    re.IGNORECASE,
)


def _is_h1_defect_grounded(
    defect: ContractDefect,
    *,
    captured_outputs: Sequence[str],
    script_fail_lines: Sequence[str],
    total_visual_coverage: int = 0,
    has_disk_deliverables: bool = True,
) -> bool:
    """Verify that an H1 defect is grounded in captured tool output or attached visuals."""
    # Returns ``True`` iff ANY of the following hold:
    # * Tier 1: ``verify_contract.py`` (or ``eval``) emitted at least one ``FAIL:``
    # line in captured stdout.
    # * Tier 2: A normalized substring of ``defect.observed_evidence``,
    # word-bounded ``defect.actual``, or a delimiter-split clause appears
    # verbatim inside the normalized captured tool output corpus.
    # * Tier 3 (evidence-token grounding): at least 2 distinct specific observed
    # tokens (numbers, file paths, or code/domain identifiers excluding
    # stopwords) from ``actual`` + ``observed_evidence`` match with word
    # boundaries inside the normalized captured tool output corpus.
    # * Tier 4 (visual observation grounding): ``total_visual_coverage >= 1``,
    # ``observed_evidence`` meets minimum length, and either there are no disk
    # deliverables (pure-GUI screen audit) or the defect explicitly cites the
    # attached screen/contact-sheet observation.
    if script_fail_lines:
        return True
    if captured_outputs:
        norm_corpus = _normalize_for_grounding("\n".join(captured_outputs))
        if norm_corpus:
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
            token_groups = _extract_evidence_token_groups(
                f"{defect.actual} {defect.observed_evidence}"
            )
            matched_groups = 0
            for group in token_groups:
                if any(_token_matches_corpus(cand, norm_corpus) for cand in group):
                    matched_groups += 1
                    if matched_groups >= 2:
                        return True

    if (
        total_visual_coverage >= 1
        and len(defect.observed_evidence.strip()) >= CONTRACT_DEFECT_MIN_EVIDENCE_CHARS
        and (
            not has_disk_deliverables
            or _SCREEN_VISUAL_OBSERVATION_RE.search(
                f"{defect.target_path} {defect.observed_evidence}"
            )
            is not None
        )
    ):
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


def _is_objective_contradiction(
    *,
    check_name: str,
    expected: str,
    actual: str,
    observed_evidence: str,
) -> bool:
    """Return True when a defect describes an objective factual/numeric/structural mismatch."""
    combined = f"{check_name} {expected} {actual} {observed_evidence}"
    return bool(_OBJECTIVE_CONTRADICTION_RE.search(combined))


def _is_unproved_optimality_claim(
    *,
    check_name: str,
    expected: str,
    actual: str,
    observed_evidence: str,
    captured_outputs: Sequence[str],
    any_inspection_error: bool = False,
    any_output_truncated: bool = False,
) -> bool:
    """Return True when a FAIL asserts an optimality/avoidability guess without empirical proof."""
    # Prevents false-positive FAILs on preference, optimality, or "avoidable"
    # claims unless non-FAIL lines of ``captured_outputs`` actually queried the
    # feasible candidate set and printed a concrete better alternative that
    # ``observed_evidence`` grounds against.
    if not (_UNPROVED_OPTIMALITY_RE.search(check_name) or _UNPROVED_OPTIMALITY_RE.search(expected)):
        return False
    # Truncated stdout cannot prove all hard constraints were checked; a
    # recovered earlier setup typo (``any_inspection_error``) must NOT suppress
    # a later non-FAIL printout that empirically proves a feasible alternative.
    del any_inspection_error
    if any_output_truncated:
        return True
    if not _PROVEN_ALTERNATIVE_RE.search(observed_evidence):
        return True
    # Ground against non-FAIL diagnostic lines only so a bare ``FAIL: avoidable...``
    # echo without querying feasible alternatives never self-validates.
    non_fail_lines: list[str] = []
    for block in captured_outputs:
        for line in str(block).splitlines():
            if not _FAIL_LINE_RE.match(line):
                non_fail_lines.append(line)
    non_fail_corpus = "\n".join(non_fail_lines)
    if not non_fail_corpus.strip() or not _PROVEN_ALTERNATIVE_RE.search(non_fail_corpus):
        return True
    probe = ContractDefect(
        check_name=check_name,
        spec_quote="",
        expected=expected,
        actual=actual,
        observed_evidence=observed_evidence,
    )
    return not _is_h1_defect_grounded(
        probe,
        captured_outputs=(non_fail_corpus,),
        script_fail_lines=(),
    )


def validate_h1_submission(
    payload: _H1VerdictPayload,
    *,
    inspection_calls: int,
    captured_outputs: Sequence[str],
    script_fail_lines: Sequence[str],
    spec_corpus: Sequence[str] = (),
    any_output_truncated: bool = False,
    any_inspection_error: bool = False,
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
        if _is_unproved_optimality_claim(
            check_name=check_name,
            expected=expected,
            actual=actual,
            observed_evidence=observed,
            captured_outputs=captured_outputs,
            any_inspection_error=any_inspection_error,
            any_output_truncated=any_output_truncated,
        ):
            continue
        spec_quote = raw.spec_quote.strip()
        severity: DefectSeverity = raw.severity
        candidate = ContractDefect(
            check_name=check_name,
            spec_quote=spec_quote,
            expected=expected,
            actual=actual,
            observed_evidence=observed,
            target_path=raw.target_path.strip(),
            severity=severity,
        )
        if not _is_h1_defect_grounded(
            candidate,
            captured_outputs=captured_outputs,
            script_fail_lines=script_fail_lines,
        ):
            continue
        # Never silently downgrade an empirically grounded objective factual,
        # numeric, formula, label, date, missing-item, or template defect into
        # ``ambiguous_boundary`` — especially when tool stdout was truncated.
        if (
            severity == "hard_violation"
            and spec_quote
            and has_spec_corpus
            and not any_output_truncated
            and not _is_spec_quote_grounded(spec_quote, spec_corpus)
            and not _is_objective_contradiction(
                check_name=check_name,
                expected=expected,
                actual=actual,
                observed_evidence=observed,
            )
        ):
            candidate = replace(candidate, severity="ambiguous_boundary")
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
    pre_mutation_backups: Mapping[str, Path] | None = None,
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

    if pre_mutation_backups:
        existing_backups: list[tuple[str, str]] = []
        for orig, backup in list(pre_mutation_backups.items())[:8]:
            try:
                if Path(backup).is_file():
                    existing_backups.append((str(orig), str(backup)))
            except OSError:
                continue
        if existing_backups:
            sections.append(
                "Read-only pre-mutation backups "
                "(diff edited deliverables against originals in eval):"
            )
            for orig_s, backup_s in existing_backups:
                sections.append(
                    f"- {scrub_secrets(orig_s, secrets)} -> " f"{scrub_secrets(backup_s, secrets)}"
                )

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
                "Run concise Python `eval` check(s) printing structured `R<k> PASS:` / "
                "`R<k> FAIL:` / `R<k> UNVERIFIED:` lines against every explicit requirement "
                "on the persisted deliverables. Call `submit_verdict('PASS')` ALONE as soon "
                "as all requirements are directly verified; use follow-up turns if any item "
                "remains UNVERIFIED or truncated."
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
                "2. Empirical disproof escape valve (fresh tool call REQUIRED): for every "
                "`hard_violation` above, you MUST either (a) fix the deliverable on disk and "
                "verify the fix with fresh tool output, or (b) run at least one fresh "
                "read-only tool call in this repair pass inspecting the exact raw primary "
                "source/deliverable and quote the exact text proving compliance. Prose-only "
                "disagreement without fresh tool calls is not accepted."
            ),  # i18n: ignore model-facing prompt
            (
                "3. External sync / re-publish: if you modify any artifact that was "
                "previously committed, pushed to a remote repository, exported, uploaded, "
                "or published to a live service, re-save, re-export, re-commit, and "
                "re-push/re-sync so persisted local and remote states match."
            ),  # i18n: ignore model-facing prompt
            (
                "4. Best-effort completion: when the user explicitly requested a "
                "completed order, booking, payment, or submission, all verifiable hard "
                "constraints (route, date, price/budget, recipient, quantity, class) are "
                "satisfied, and the vendor platform only exposes a user-requested attribute "
                "(e.g. seat letter/position, room preference, delivery window) as a "
                "best-effort or non-guaranteed selection prior to checkout, selecting the "
                "requested option and completing checkout/payment satisfies the request — "
                "do NOT leave an authorized transaction unpaid/unsubmitted or stop to ask "
                "for confirmation solely because of standard best-effort vendor disclaimers "
                "(note the caveat in your reply)."
            ),  # i18n: ignore model-facing prompt
            (
                "5. Irreversible / non-refundable transaction lock: if a non-refundable "
                "purchase, booking, payment, or external submission has ALREADY been "
                "completed and cannot be cancelled or modified, NEVER submit a second "
                "duplicate order or transaction to satisfy a disputed or unverified "
                "verifier inference — use Rule 2 (fresh read-only inspection proving "
                "compliance or documenting why the completed transaction must not be "
                "duplicated). This lock applies strictly to individual legs, orders, or "
                "items that are ALREADY paid or finalized — NEVER invoke Rule 5 to "
                "abandon remaining unpaid, unbooked, or incomplete legs/items of a "
                "multi-part request; complete all remaining unpaid items normally."
            ),  # i18n: ignore model-facing prompt
        ]
    )

    return scrub_secrets("\n".join(lines), secrets)


def build_contract_zero_tool_refusal_nudge(
    h1_defects: Sequence[ContractDefect],
    h2_defects: Sequence[VisualDefect],
    *,
    secrets: Sequence[str] = (),
) -> str:
    """Build the 1-shot bounded nudge when a repair pass ends with zero tool calls."""
    lines: list[str] = [
        (  # i18n: ignore model-facing prompt
            "Your repair reply ran 0 tool calls and left the reported proof-backed "
            "hard_violation defect(s) unaddressed. Prose-only disagreement is not accepted."
        ),
        (  # i18n: ignore model-facing prompt
            "For each defect below, either (a) fix the deliverable on disk and verify with "
            "fresh tool output, or (b) run a fresh read-only tool call right now reading the "
            "exact raw primary source/deliverable and quote the exact observed text proving "
            "compliance:"
        ),
    ]
    for defect in h1_defects:
        if defect.severity != "hard_violation":
            continue
        target_part = f" [{defect.target_path}]" if defect.target_path else ""
        lines.append(
            f"- {defect.check_name}{target_part} | "
            f"EXPECTED={defect.expected} | ACTUAL={defect.actual}"
        )
    for vdef in h2_defects:
        if vdef.severity != "hard_violation":
            continue
        exp_part = f" | Expected: {vdef.expected}" if vdef.expected else ""
        lines.append(f"- [{vdef.target}] {vdef.issue}{exp_part}")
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
    lines.append(  # i18n: ignore model-facing prompt
        "External sync / re-publish: if any modified artifact was previously committed, "
        "pushed to a remote repository, exported, uploaded, or published to a live service, "
        "re-save, re-export, re-commit, and re-push/re-sync so local and remote states match."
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


def _resolve_verifier_child_model_spec(
    parent_session: Any,
    *,
    target_effort: str | None = COLD_VERIFIER_TARGET_EFFORT,
) -> ModelSpec | None:
    """Resolve child ``ModelSpec`` with optional verifier effort tier (default ``"medium"``)."""
    # Never modifies parent_session._model. Propagates supports_images_stated=True
    # and always returns a ModelSpec copy whenever target_effort is explicitly
    # supported (even if parent already uses target_effort) so subagent.py
    # reliably disables interactive _use_auto_effort on verifier children.
    parent_model = getattr(parent_session, "_model", None)
    if not isinstance(parent_model, ModelSpec):
        return None
    updates: dict[str, Any] = {}
    if target_effort and (
        target_effort in (parent_model.reasoning_efforts or ())
        or parent_model.reasoning_effort == target_effort
    ):
        updates["reasoning_effort"] = target_effort
    primary_route = (parent_model.provider, parent_model.model_id)
    if (
        getattr(parent_session, "_active_fallback", None) is None
        and not bool(getattr(parent_session, "_images_rejected", False))
        and getattr(parent_session, "_images_accepted_live_route", None) == primary_route
        and parent_model.supports_images
        and not parent_model.supports_images_stated
    ):
        updates["supports_images_stated"] = True
    if updates:
        return parent_model.model_copy(update=updates)
    return None


def _resolve_matched_child_model_spec(parent_session: Any) -> ModelSpec | None:
    """Resolve child ``ModelSpec`` with matched parent effort (``effort_override=None``)."""
    # Propagates ``supports_images_stated=True`` when the parent's live route has
    # already accepted images (matching ``Session.verify_completion``), while
    # keeping ``provider``, ``model_id``, and ``reasoning_effort`` untouched so
    # ``wire_meter.py`` parity checks pass 100%.
    return _resolve_verifier_child_model_spec(parent_session, target_effort=None)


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


def _is_parent_aborted(parent_session: Any) -> bool:
    """Return True when the parent session's turn has been aborted or disposed.

    Cold verifier children run as independent subagent jobs whose own job signals
    are NOT linked to ``parent_session._signal``; without observing the parent
    explicitly, a cancelled turn leaves verifier children issuing model requests.
    Identity checks against ``True`` avoid truthy MagicMock attributes on doubles.
    """
    signal = getattr(parent_session, "_signal", None)
    if signal is not None and getattr(signal, "aborted", False) is True:
        return True
    if getattr(parent_session, "_abort_requested", False) is True:
        return True
    if getattr(parent_session, "_disposed", False) is True:
        return True
    return False


def _aborted_verification_outcome(
    *,
    contract_dir: Path | None = None,
    h1_dir: Path | None = None,
    h2_dir: Path | None = None,
) -> ContractVerificationOutcome:
    """Build a fail-open PASS outcome when parent abort suppresses verification.

    With no ``contract_dir`` given, returns unallocated paths (never created on
    disk) that ``cleanup_contract_dir`` safely ignores via its prefix/tempdir guard.
    """
    if contract_dir is None:
        contract_dir = (
            Path(tempfile.gettempdir()).resolve()
            / f"{CONTRACT_DIR_PREFIX}aborted-{uuid.uuid4().hex}"
        )
        h1_dir = contract_dir / "h1"
        h2_dir = contract_dir / "h2"
    elif h1_dir is None or h2_dir is None:
        h1_dir = contract_dir / "h1"
        h2_dir = contract_dir / "h2"
    return ContractVerificationOutcome(
        h1=H1Verdict(ran=False, verdict="PASS", outcome="fail_open_aborted"),
        h2=None,
        merged_verdict="PASS",
        contract_dir=contract_dir,
        h1_dir=h1_dir,
        h2_dir=h2_dir,
        script_path=None,
        h1_had_fail_defects=False,
    )


async def _wait_first_of(events: tuple[asyncio.Event | AbortSignal, ...], timeout_s: float) -> None:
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


#: How often the verifier child watch re-reads the parent's steering queue.
#: The queue is a plain ``asyncio.Queue`` with no change callback, so the poll
#: matches the loop's own interrupt poll cadence.
STEER_SUPERSEDE_POLL_S = 0.25


def _parent_has_queued_operator_steer(parent_session: Any) -> bool:
    """Whether the parent session has an undrained operator steer queued.

    Read defensively: a verifier test double or reduced host without the
    predicate answers False, which keeps the ordinary settle-or-timeout wait.
    """
    probe = getattr(parent_session, "_has_queued_operator_steer", None)
    if not callable(probe):
        return False
    try:
        return bool(probe())
    except Exception:  # noqa: BLE001 — an unreadable probe never changes the wait
        return False


async def _watch_parent_steer_supersede(parent_session: Any, superseded: asyncio.Event) -> None:
    """Set ``superseded`` once the parent session queues an operator steer.

    A cold verifier child is a post-turn gate: its verdict is about an answer
    the operator has already moved past the moment they steer. The wait owns
    this watch so the child is cancelled and the parent turn reaches the steer
    instead of spending its wall budget on an obsolete verdict.
    """
    while not superseded.is_set():
        if _parent_has_queued_operator_steer(parent_session):
            superseded.set()
            return
        await asyncio.sleep(STEER_SUPERSEDE_POLL_S)


def _build_static_verifier_prompt_cache_key(
    *,
    agent_role: str,
    system_prompt: str,
    tool_names: Sequence[str],
) -> str:
    """Deterministic static prompt-cache routing key for cold verifier children.

    Hashes ONLY public code constants (role, static system instructions, sorted
    tool names) — zero user prompt, session ID, workspace path, or secrets — so
    identical static verifier prefixes reuse warm provider cache slots across
    Wave 1 -> Round 2 and consecutive tasks while busting automatically whenever
    prompt instructions or tool menus change.
    """
    raw = json.dumps(
        [agent_role, system_prompt, sorted(tool_names)],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"lop-cv-{digest}"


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
    initial_images: Sequence[ImageContent] = (),
    target_effort: str | None = None,
    ro_eval_output_limit_chars: int = H1_RO_EVAL_OUTPUT_LIMIT_CHARS,
    is_delta_recheck: bool = False,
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
    if _is_parent_aborted(parent_session):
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
    max_extra_inspection = max(
        0,
        (int(max_requests) - reserved_verdict_slots) - base_inspection_turns,
    )
    # Cap setup-error recovery to at most 1 turn so Wave 1 (max_extra=3) reserves
    # room for up to 1 recovery + adaptive FAIL-confirmation / Turn-2+ truncation
    # bonus turns without eroding reserved_verdict_slots, and Round 2 (max_extra=1)
    # preserves 1 recovery.
    max_recovery_turns = min(1, max_extra_inspection)

    state: dict[str, Any] = {
        "job_id": None,
        "requests": 0,
        "assistant_messages": 0,
        "request_usages": [],
        "sandbox_mode": None,
        "follow_up_used": False,
        "recovery_turns_granted": 0,
        "fail_confirm_turns_granted": 0,
        "truncation_bonus_turns_granted": 0,
        "extra_inspection_turns": 0,
        "browser_bonus_turns_granted": 0,
        "turn_browser_only": False,
        "turn_extra_granted_turn": -1,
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
        state["turn_browser_only"] = bool(
            non_verdict_tools
            and BROWSER_INSPECT_TOOL_NAME in non_verdict_tools
            and READONLY_EVAL_TOOL_NAME not in non_verdict_tools
        )
        used = _used_turns()
        # Never kill the child prematurely while request slots remain (< max_requests);
        # check_budget returns an is_error=True HARD STOP without dispatching any tool
        # so the child can still settle submit_verdict on its remaining turn(s).
        if non_verdict_tools and used >= max_requests:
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
            err_head = scrub_secrets(err_line, secrets)[:150]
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
        if result.is_error or cell_raised:
            holder["any_inspection_error"] = True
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
        this_call_truncated = bool(
            details.get("output_limit_hit") or "[output truncated]" in joined
        )
        if this_call_truncated:
            holder["any_output_truncated"] = True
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
        # Adaptive recovery & Wave-1 FAIL-confirmation grants:
        # at most ONE extra inspection turn is granted per assistant turn, and
        # total extra turns are strictly clamped to max_extra_inspection so
        # reserved_verdict_slots is always preserved.
        # - Pure setup errors (zero PASS/FAIL lines, zero images) get +1 recovery
        #   without incrementing inspection_calls.
        # - Mid-cell crashes (is_error or cell_raised without FAIL lines) DID
        #   produce partial evidence, so inspection_calls increments while still
        #   receiving the single 1-shot recovery grant.
        # - Solo browser_inspect (without batched eval) gets +1 bonus on Wave 1.
        # - On Wave 1, emitting a real FAIL: line grants +1 adaptive confirmation
        #   turn BEFORE transition_footer() runs so Turn 2 doesn't stop early.
        current_turn = int(state["assistant_messages"])
        turn_already_granted = int(state["turn_extra_granted_turn"]) == current_turn
        is_pure_setup_error = (
            bool(result.is_error) and img_count == 0 and not fail_lines and not pass_lines
        )
        is_mid_cell_recoverable_error = (bool(result.is_error) or cell_raised) and not fail_lines
        if is_pure_setup_error:
            # Pure setup errors (crashed tool call with zero images and zero
            # PASS/FAIL output) must NEVER increment ``inspection_calls`` or
            # ``successful_inspection_calls``, even once recovery grants are
            # exhausted — otherwise 2/2 crashed cells can look like a valid PASS.
            if (
                not turn_already_granted
                and int(state["recovery_turns_granted"]) < max_recovery_turns
                and int(state["extra_inspection_turns"]) < max_extra_inspection
            ):
                state["recovery_turns_granted"] = int(state["recovery_turns_granted"]) + 1
                state["extra_inspection_turns"] = min(
                    max_extra_inspection, int(state["extra_inspection_turns"]) + 1
                )
                state["turn_extra_granted_turn"] = current_turn
        else:
            holder["inspection_calls"] = int(holder.get("inspection_calls", 0) or 0) + 1
            if (
                (not result.is_error and not cell_raised)
                or img_count > 0
                or bool(pass_lines)
                or bool(fail_lines)
            ):
                holder["successful_inspection_calls"] = (
                    int(holder.get("successful_inspection_calls", 0) or 0) + 1
                )
            is_fail_confirmation_eligible = (
                not is_delta_recheck
                and tool_name == READONLY_EVAL_TOOL_NAME
                and not bool(result.is_error)
                and not cell_raised
                and bool(fail_lines)
                and int(state["fail_confirm_turns_granted"]) < 1
                and not turn_already_granted
                and int(state["extra_inspection_turns"]) < max_extra_inspection
            )
            if is_fail_confirmation_eligible:
                state["fail_confirm_turns_granted"] = 1
                state["extra_inspection_turns"] = min(
                    max_extra_inspection, int(state["extra_inspection_turns"]) + 1
                )
                state["turn_extra_granted_turn"] = current_turn
            elif (
                is_mid_cell_recoverable_error
                and not turn_already_granted
                and int(state["recovery_turns_granted"]) < max_recovery_turns
                and int(state["extra_inspection_turns"]) < max_extra_inspection
            ):
                state["recovery_turns_granted"] = int(state["recovery_turns_granted"]) + 1
                state["extra_inspection_turns"] = min(
                    max_extra_inspection, int(state["extra_inspection_turns"]) + 1
                )
                state["turn_extra_granted_turn"] = current_turn
            elif (
                not is_delta_recheck
                and bool(state["turn_browser_only"])
                and tool_name == BROWSER_INSPECT_TOOL_NAME
                and not bool(result.is_error)
                and not cell_raised
                and not turn_already_granted
                and int(state["browser_bonus_turns_granted"]) < MAX_BROWSER_INSPECT_BONUS_TURNS
                and int(state["extra_inspection_turns"]) < max_extra_inspection
            ):
                state["browser_bonus_turns_granted"] = int(state["browser_bonus_turns_granted"]) + 1
                state["extra_inspection_turns"] = min(
                    max_extra_inspection, int(state["extra_inspection_turns"]) + 1
                )
                state["turn_extra_granted_turn"] = current_turn
            elif (
                not is_delta_recheck
                and tool_name == READONLY_EVAL_TOOL_NAME
                and not bool(result.is_error)
                and not cell_raised
                and not turn_already_granted
                and int(state["truncation_bonus_turns_granted"]) < 1
                and int(state["extra_inspection_turns"]) < max_extra_inspection
                and this_call_truncated
                and current_turn >= base_inspection_turns
            ):
                # Grant +1 truncation recovery ONLY on the final base inspection
                # turn (Turn 2+) so Turn-1 truncation uses the already-free Turn 2
                # instead of unlocking an extra Turn 3.
                state["truncation_bonus_turns_granted"] = 1
                state["extra_inspection_turns"] = min(
                    max_extra_inspection, int(state["extra_inspection_turns"]) + 1
                )
                state["turn_extra_granted_turn"] = current_turn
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
        output_limit_chars=ro_eval_output_limit_chars,
    )
    gated_ro_eval = _wrap_budget_gated_host_tool(
        ro_eval_raw,
        check_budget,
        on_result=on_host_tool_result,
        transition_footer=transition_footer,
    )
    host_tools_list: list[AgentTool] = [gated_ro_eval, submit_verdict_tool]
    if open_browser_tabs:
        browser_tool_raw = build_browser_inspect_tool(secrets=secrets, spill_dir=ro_dir)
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
        holder["successful_inspection_calls"] = (
            int(holder.get("successful_inspection_calls", 0) or 0) + 1
        )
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
        if _is_parent_aborted(parent_session):
            return None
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
        initial_images=tuple(initial_images),
        minimal_system_prompt=True,
        readonly_shell=False,
        require_images=require_images,
        on_assistant_message=on_assistant_message,
        on_tool_result=on_builtin_tool_result,
        tool_gate=surface_tool_gate,
        follow_up_prompt=maybe_follow_up,
        stop_when=lambda: bool(holder.get("submitted")),
        prompt_cache_key=_build_static_verifier_prompt_cache_key(
            agent_role=agent_role,
            system_prompt=str(getattr(profile, "instructions", "") or ""),
            tool_names=[*ceiling, *(t.name for t in host_tools_list)],
        ),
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
    parent_abort_signal: AbortSignal | None = None
    ended_by = "completed"
    try:
        # Combine the parent turn's signal inside this try so that a failure in
        # model-spec resolution below still hits finally and reaps the watcher
        # tasks via ``parent_abort_signal.cancel()`` (never aborting the parent).
        parent_signal = getattr(parent_session, "_signal", None)
        if isinstance(parent_signal, AbortSignal):
            parent_abort_signal = AbortSignal.any_of(parent_signal)
        child_model_spec = (
            _resolve_verifier_child_model_spec(parent_session, target_effort=target_effort)
            if target_effort is not None
            else _resolve_matched_child_model_spec(parent_session)
        )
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
        parent_aborted_now = _is_parent_aborted(parent_session) or (
            parent_abort_signal is not None and parent_abort_signal.aborted
        )
        if parent_aborted_now and (settled_ev is None or not settled_ev.is_set()):
            ended_by = "aborted"
            await parent_session.jobs.cancel(job_id)
        if settled_ev is not None:
            deadline = started + float(wall_timeout_s)
            superseded = asyncio.Event()
            steer_watch = asyncio.ensure_future(
                _watch_parent_steer_supersede(parent_session, superseded)
            )
            try:
                if parent_abort_signal is not None:
                    wait_events: tuple[asyncio.Event | AbortSignal, ...] = (
                        settled_ev,
                        overshoot,
                        parent_abort_signal,
                        superseded,
                    )
                else:
                    wait_events = (settled_ev, overshoot, superseded)
                await _wait_first_of(wait_events, deadline - time.monotonic())
            finally:
                steer_watch.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await steer_watch
            if not settled_ev.is_set():
                parent_aborted_now = (
                    parent_aborted_now
                    or (parent_abort_signal is not None and parent_abort_signal.aborted)
                    or _is_parent_aborted(parent_session)
                )
                if parent_aborted_now:
                    ended_by = "aborted"
                elif superseded.is_set():
                    ended_by = "superseded"
                elif overshoot.is_set():
                    ended_by = "requests"
                else:
                    ended_by = "wall"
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
                else {
                    "wall": "fail_open_timeout",
                    "superseded": "fail_open_superseded",
                    "refused": "fail_open_refused",
                    "aborted": "fail_open_aborted",
                }.get(ended_by, "fail_open_no_verdict")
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
            if parent_abort_signal is not None:
                parent_abort_signal.cancel()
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
    transcript_dir: Any = None
    if job_id is not None:
        comms = getattr(parent_session, "subagent_comms", None)
        session_dir_of = getattr(comms, "session_dir_of", None)
        if callable(session_dir_of):
            transcript_dir = session_dir_of(job_id)
    if transcript_dir is None and job is not None:
        transcript_dir = getattr(job, "transcript_dir", None)
    return {
        "ended_by": ended_by,
        "requests": requests_used,
        "cost_usd": cost_usd,
        "sandbox_mode": state["sandbox_mode"],
        "job_status": getattr(job, "status", None),
        "job_id": job_id,
        "transcript_dir": str(transcript_dir) if transcript_dir else None,
    }


def _synthesize_verify_contract_script(
    h1_dir: Path,
    clean_eval_cells: Sequence[str],
) -> Path | None:
    """Persist H1's verified inline inspection cell(s) as ``verify_contract.py`` on FAIL."""
    # Eliminates triple-quoted script-writer boilerplate on PASS runs (80-89% of
    # runs) while still giving Round-2 deterministic recheck a standalone script
    # whenever H1 reports at least one hard contract violation.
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
        "successful_inspection_calls": 0,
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
        elif ended_by == "aborted":
            outcome = "fail_open_aborted"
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

    scrubbed_summary = scrub_secrets(str(holder.get("summary") or "").strip(), secrets)[
        :COLD_VERIFIER_SUMMARY_MAX_CHARS
    ]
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
        job_id=meta.get("job_id"),
        transcript_dir=meta.get("transcript_dir"),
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
        "successful_inspection_calls": 0,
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
        elif ended_by == "aborted":
            outcome = "fail_open_aborted"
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
        job_id=meta.get("job_id"),
        transcript_dir=meta.get("transcript_dir"),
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
    prefer_warm: bool = False,
    mode: Literal["cold_adversarial", "warm_prefix", "legacy_dual"] | None = None,
    fallback_screen_image: ImageContent | None = None,
) -> ContractVerificationOutcome:
    """Run contract verification inside an ephemeral ``contract_dir``.

    Routing modes:
    * ``mode="cold_adversarial"`` (Step 2.35 Gen 25 production default): runs
      trusted host-side pre-rendering + $0 native validation outside Landlock,
      then launches ONE compact cold adversarial child (``history=[]``,
      ``effort="medium"``, ``<= 3`` inline contact sheets, ``ro-eval`` +
      ``browser_inspect`` + unified ``submit_verdict``).
    * ``mode="warm_prefix"`` or (``mode is None and prefer_warm=True``): routes
      into the opt-in Gen 24 warm-prefix ``history[:-1]`` verifier with cold
      fallback when ineligible.
    * ``mode="legacy_dual"`` or (``mode is None and prefer_warm=False``):
      retains the legacy dual-child H1/H2 execution path for backwards
      compatibility.

    Always fail-open on unexpected exceptions so an auxiliary verification
    fault never aborts or blocks the parent session.
    """
    if _is_parent_aborted(parent_session):
        return _aborted_verification_outcome()
    effective_mode = mode if mode is not None else ("warm_prefix" if prefer_warm else "legacy_dual")
    if effective_mode == "cold_adversarial":
        return await run_cold_adversarial_verification(
            parent_session=parent_session,
            request_text=request_text,
            source_files_read=source_files_read,
            referenced_urls=referenced_urls,
            mutated_entries=mutated_entries,
            workspace_inventory=workspace_inventory,
            git_summary=git_summary,
            git_diff_stat=git_diff_stat,
            open_browser_tabs=open_browser_tabs,
            guardrail_blocks=guardrail_blocks,
            pre_mutation_backups=pre_mutation_backups,
            needs_visual_audit=needs_visual_audit,
            runtime_capabilities_text=runtime_capabilities_text,
            secrets=secrets,
            max_requests=COLD_VERIFIER_MAX_REQUESTS,
            wall_timeout_s=COLD_VERIFIER_WALL_TIMEOUT_S,
            fallback_screen_image=fallback_screen_image,
        )
    if effective_mode == "warm_prefix":
        can_warm_fn = getattr(parent_session, "_can_run_warm_prefix_verifier", None)
        run_warm_fn = getattr(parent_session, "_run_warm_prefix_verifier", None)
        if callable(can_warm_fn) and callable(run_warm_fn) and can_warm_fn():
            return cast(
                ContractVerificationOutcome,
                await cast(Any, run_warm_fn)(
                    request_text=request_text,
                    mutated_entries=mutated_entries,
                    open_browser_tabs=open_browser_tabs,
                    pre_mutation_backups=pre_mutation_backups,
                    needs_visual_audit=needs_visual_audit,
                    runtime_capabilities_text=runtime_capabilities_text,
                    secrets=secrets,
                    max_requests=UNIFIED_VERIFIER_MAX_REQUESTS,
                    wall_timeout_s=UNIFIED_VERIFIER_WALL_TIMEOUT_S,
                ),
            )
        return await run_cold_adversarial_verification(
            parent_session=parent_session,
            request_text=request_text,
            source_files_read=source_files_read,
            referenced_urls=referenced_urls,
            mutated_entries=mutated_entries,
            workspace_inventory=workspace_inventory,
            git_summary=git_summary,
            git_diff_stat=git_diff_stat,
            open_browser_tabs=open_browser_tabs,
            guardrail_blocks=guardrail_blocks,
            pre_mutation_backups=pre_mutation_backups,
            needs_visual_audit=needs_visual_audit,
            runtime_capabilities_text=runtime_capabilities_text,
            secrets=secrets,
            max_requests=COLD_VERIFIER_MAX_REQUESTS,
            wall_timeout_s=COLD_VERIFIER_WALL_TIMEOUT_S,
        )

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


# ---------------------------------------------------------------------------
# Gen 24 Unified Warm-Prefix ``history[:-1]`` Verifier
# ---------------------------------------------------------------------------


class _UnifiedDefectPayload(BaseModel):
    """One contract or visual defect reported in the unified verifier JSON verdict."""

    model_config = ConfigDict(extra="forbid")

    check_name: str = Field(min_length=1)
    kind: Literal["contract", "visual"] = "contract"
    severity: Literal["hard_violation", "ambiguous_boundary"] = "hard_violation"
    spec_quote: str = ""
    expected: str = Field(min_length=1)
    actual: str = Field(min_length=1)
    observed_evidence: str = Field(min_length=1)
    target_path: str = ""
    crop_path: str | None = None


class _UnifiedVerdictPayload(BaseModel):
    """Structured final JSON verdict emitted by the unified verifier."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["PASS", "FAIL"]
    summary: str = ""
    requirements_checked: list[str] = Field(default_factory=list)
    unverified_requirements: list[str] = Field(default_factory=list)
    passing_checks: list[str] = Field(default_factory=list)
    defects: list[_UnifiedDefectPayload] = Field(default_factory=list)


_ZERO_GAP_SUMMARY_PHRASE_RE = re.compile(
    r"(?:"
    r"\b(?:0|zero|no|none)\s+"
    r"(?:unverified|skipped|unchecked|uninspected|remaining|missed|omitted)\b"
    r"(?:\s+(?:requirements?|checks?|items?|slides?|pages?|sheets?|sections?|"
    r"files?|defects?|gaps?))?"
    r"|\bno\s+(?:items?|checks?|slides?|pages?|sheets?|requirements?|sections?|files?)\s+"
    r"(?:were\s+|have\s+been\s+)?(?:skipped|unchecked|unverified|uninspected|missed|omitted)\b"
    r"|\b(?:nothing|none)\s+(?:was\s+|were\s+)?"
    r"(?:skipped|unchecked|unverified|uninspected|missed|omitted|truncated)\b"
    r"|\b(?:without|no|not|zero|0)\s+(?:any\s+)?"
    r"(?:truncat(?:ed|ion)|skipping|omissions?|gaps?|unverified\s+items?)\b"
    r"|\ball\s+(?:\d+\s+)?"
    r"(?:requirements?|checks?|items?|slides?|pages?|sheets?|sections?|files?|charts?|formulas?)\s+"
    r"(?:were\s+|have\s+been\s+)?(?:fully\s+|directly\s+)?"
    r"(?:verified|checked|inspected|audited|reviewed)\b"
    r")",
    re.IGNORECASE,
)
_INCOMPLETE_AUDIT_SUMMARY_RE = re.compile(
    r"(?:"
    r"\b(?:I|we)\s+skipped\b"
    r"|\bskipped\s+(?:the\s+|remaining\s+|other\s+|some\s+|several\s+|most\s+|\d+\s+)?"
    r"(?:checking|verifying|inspecting|rendering|auditing|reviewing|reading|testing|"
    r"verification|inspection|rendering|auditing|review|"
    r"slides?|pages?|sheets?|sections?|checks?|requirements?|tabs?|charts?|files?|"
    r"items?|deliverables?)\b"
    r"|\b(?:slides?|pages?|sheets?|sections?|checks?|requirements?|tabs?|charts?|"
    r"files?|deliverables?)"
    r"(?:\s+(?:\d+(?:-\d+)?|#?\d+))?\s+(?:were\s+|was\s+|have\s+been\s+)?skipped\b"
    r"|\b(?:did\s+not|didn't|could\s+not|couldn't|unable\s+to|failed\s+to)\s+"
    r"(?:check|verify|inspect|render|read|test|audit|complete|finish)\b"
    r"|\bnot\s+(?:yet\s+)?(?:checked|verified|inspected|rendered|audited|tested)\b"
    r"|\bremaining\s+(?:slides?|pages?|sheets?|sections?|checks?|items?|"
    r"requirements?|tabs?|charts?|files?)"
    r"(?:\s+(?:\d+(?:-\d+)?|#?\d+))?\s+(?:were\s+|are\s+|have\s+been\s+)?"
    r"(?:not\s+(?:yet\s+)?(?:checked|verified|inspected|rendered|audited|tested|reviewed)|"
    r"unchecked|unverified|uninspected|skipped|omitted|unexamined)\b"
    r"|\b(?:budget|turns?|time)\s+(?:ended|exhausted|reached|ran\s+out|expired)\b"
    r"|\bran\s+out\s+of\s+(?:turns?|budget|time)\b"
    r"|\bpartial\s+(?:audit|check|inspection|coverage|verification)\b"
    r"|\bonly\s+(?:checked|verified|inspected|audited|reviewed|rendered|read)\s+"
    r"(?:the\s+first|page\s+1|slide\s+1|sheet\s+1|a\s+subset|some|part\s+of)\b"
    r")",
    re.IGNORECASE,
)


def _admits_incomplete_audit(summary: str) -> str | None:
    """Return the matched excerpt if ``summary`` admits skipped/incomplete checks, else ``None``.

    Strips explicit zero-gap assertions (``0 skipped``, ``0 unverified``,
    ``no truncation``, ``all N slides checked``) first for zero false positives.
    """
    if not summary or not summary.strip():
        return None
    scrubbed = _ZERO_GAP_SUMMARY_PHRASE_RE.sub(" ", summary)
    match = _INCOMPLETE_AUDIT_SUMMARY_RE.search(scrubbed)
    if match is None:
        return None
    start = max(0, match.start() - 24)
    end = min(len(scrubbed), match.end() + 36)
    return _WHITESPACE_RE.sub(" ", scrubbed[start:end]).strip()


def _defect_matches_preflight_hard_code(
    defect: ContractDefect,
    preflight_hard_failures: Sequence[str],
) -> bool:
    """Return True when a grounded defect corresponds to a deterministic preflight hard code."""
    if not preflight_hard_failures:
        return False
    combined = (
        f"{defect.check_name} {defect.expected} {defect.actual} "
        f"{defect.observed_evidence} {defect.target_path}"
    ).lower()
    for hf in preflight_hard_failures:
        raw_hf = str(hf or "").strip()
        if not raw_hf:
            continue
        code = raw_hf.split("(", 1)[0].split(":", 1)[0].strip().upper()
        if code not in _PROMOTABLE_PREFLIGHT_HARD_CODES:
            continue
        if code.lower() in combined:
            return True
        # Also match when the defect cites the exact failing file and a signal
        # keyword belonging to that deterministic preflight code. Parse the
        # ``(path)`` span up to the ``): `` separator (preserving parenthesized
        # directory/file names such as ``dir (v2)/report (final).xlsx``).
        file_hint = ""
        if "(" in raw_hf and ")" in raw_hf:
            after_open = raw_hf.split("(", 1)[1]
            if "): " in after_open:
                inner = after_open.split("): ", 1)[0].strip()
            elif "):" in after_open:
                inner = after_open.split("):", 1)[0].strip()
            else:
                inner = after_open.rsplit(")", 1)[0].strip()
            file_hint = os.path.basename(inner.replace("\\", "/")).lower() if inner else ""
        keywords = _PREFLIGHT_CODE_SIGNAL_KEYWORDS.get(code, ())
        if file_hint and file_hint in combined and any(kw in combined for kw in keywords):
            return True
    return False


@dataclass(frozen=True)
class UnifiedValidationResult:
    """Server-side proof-gated validation result for :class:`_UnifiedVerdictPayload`."""

    verdict: Literal["PASS", "FAIL"]
    outcome: str
    contract_defects: tuple[ContractDefect, ...] = ()
    visual_defects: tuple[VisualDefect, ...] = ()
    passing_checks: tuple[str, ...] = ()
    rejected_reasons: tuple[str, ...] = ()
    needs_retry_prompt: str | None = None


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_balanced_json_object(text: str) -> str | None:
    """Return the last balanced top-level JSON object substring in ``text``, or ``None``."""
    end = text.rfind("}")
    if end < 0:
        return None
    # Walk backwards/forwards scanning balanced JSON objects, preferring the
    # last well-formed object (final verdict JSON after any brief reasoning).
    candidates: list[str] = []
    depth = 0
    in_str = False
    escape = False
    start_idx = -1
    for idx, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx >= 0:
                    candidates.append(text[start_idx : idx + 1])
                    start_idx = -1
    for cand in reversed(candidates):
        if '"verdict"' in cand:
            return cand
    return candidates[-1] if candidates else None


def parse_unified_verdict_json(
    text: str,
) -> tuple[_UnifiedVerdictPayload | None, str | None]:
    """Parse fenced or raw JSON from a unified verifier's final assistant reply."""
    stripped = (text or "").strip()
    if not stripped:
        return None, "Empty reply; expected a JSON verdict object."

    raw_candidates: list[str] = []
    for match in reversed(list(_JSON_FENCE_RE.finditer(stripped))):
        raw_candidates.append(match.group(1).strip())
    balanced = _extract_balanced_json_object(stripped)
    if balanced and balanced not in raw_candidates:
        raw_candidates.append(balanced)
    if stripped.startswith("{") and stripped.endswith("}") and stripped not in raw_candidates:
        raw_candidates.append(stripped)

    if not raw_candidates:
        return None, "No JSON object found in final reply."

    last_err = "Invalid JSON verdict."
    for raw_json in raw_candidates:
        try:
            obj = json.loads(raw_json)
        except ValueError as exc:
            last_err = f"JSON parse error: {exc}"
            continue
        if not isinstance(obj, dict):
            last_err = "JSON verdict must be an object."
            continue
        try:
            payload = _UnifiedVerdictPayload.model_validate(obj)
        except ValidationError as exc:
            last_err = f"Verdict schema error: {exc.errors()[0].get('msg', str(exc))}"
            continue
        return payload, None

    return None, last_err


_PASS_UNRESOLVED_CONFESSION_RE = re.compile(
    r"\b(?:points?|issues?|items?|defects?|bugs?|requirements?|errors?|"
    r"discrepanc(?:y|ies)|mismatches?)\s+(?:are|remain|remains|stay|left)\s+"
    r"(?:still\s+)?(?:unresolved|unfixed|open|broken|failing|missing)\b|"
    r"\b(?:still\s+unresolved|remains?\s+unresolved|left\s+unresolved)\b",
    re.IGNORECASE,
)
_PASS_UNRESOLVED_NEGATION_RE = re.compile(
    r"\b(?:no|zero|none(?:\s+of(?:\s+(?:the|these|those))?)?|0|without|"
    r"nothing(?:\s+is)?)\s+(?:remaining\s+|open\s+|known\s+|further\s+)?$",
    re.IGNORECASE,
)
_PASS_DISMISSIVE_RATIONALIZATION_RE = re.compile(
    r"\b(?:close\s+enough|roughly\s+match(?:es|ed)?|"
    r"minor\s+(?:offset|discrepancy|mismatch|shift)|"
    r"acceptable\s+(?:offset|tolerance|deviation)|"
    r"good\s+enough|essentially\s+match(?:es|ed)?|"
    r"slightly\s+off|slight\s+(?:offset|discrepancy|mismatch))\b",
    re.IGNORECASE,
)
_PASS_NONZERO_NUM = r"(?:0*[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)"
_PASS_CONCRETE_OFFSET_RE = re.compile(
    rf"\b{_PASS_NONZERO_NUM}\s*(?:px|pixels?|pt|mm|cm|in|%)\s+"
    r"(?:above|below|left|right|off|higher|lower|shifted|displaced|short|over|under)\b|"
    rf"\boff\s+by\s+-?{_PASS_NONZERO_NUM}\b|"
    rf"\b(?:shifted|displaced|misaligned)\s+by\s+{_PASS_NONZERO_NUM}\b",
    re.IGNORECASE,
)
_PASS_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _has_rationalized_pass_admission(summary: str) -> str | None:
    """Detect when a PASS summary confesses an unresolved issue or concrete offset.

    Returns the matched confession snippet when the verifier rationalized away a
    concrete observed defect as PASS, or ``None`` for clean PASS summaries.
    """
    cleaned = (summary or "").strip()
    if not cleaned:
        return None
    for sentence in _PASS_SENTENCE_SPLIT_RE.split(cleaned):
        sent = sentence.strip()
        if not sent:
            continue
        for match in _PASS_UNRESOLVED_CONFESSION_RE.finditer(sent):
            prefix = sent[max(0, match.start() - 32) : match.start()]
            if _PASS_UNRESOLVED_NEGATION_RE.search(prefix) is not None:
                continue
            return match.group(0).strip()

    dismissive = _PASS_DISMISSIVE_RATIONALIZATION_RE.search(cleaned)
    if dismissive is not None:
        offset = _PASS_CONCRETE_OFFSET_RE.search(cleaned)
        if offset is not None:
            return f"{offset.group(0).strip()} / {dismissive.group(0).strip()}"
    return None


def validate_unified_submission(
    payload: _UnifiedVerdictPayload,
    *,
    inspection_calls: int,
    images_inspected: int,
    captured_outputs: Sequence[str],
    script_fail_lines: Sequence[str],
    spec_corpus: Sequence[str] = (),
    any_output_truncated: bool = False,
    any_inspection_error: bool = False,
    needs_visual_audit: bool = False,
    has_local_visual_targets: bool = False,
    allow_retry: bool = False,
    allow_coverage_retry: bool | None = None,
    initial_images_count: int = 0,
    preflight_hard_failures: Sequence[str] = (),
    request_text: str = "",
    mutated_paths: Sequence[str] = (),
    successful_inspection_calls: int | None = None,
) -> UnifiedValidationResult:
    """Apply unified Proof Gate, Visual Proportionality Gate, and severity calibration."""
    passing = tuple(
        item.strip() for item in payload.passing_checks[:H1_MAX_PASSING_CHECKS] if item.strip()
    )
    total_visual_coverage = max(0, int(images_inspected)) + max(0, int(initial_images_count))
    effective_successful = (
        max(0, int(inspection_calls))
        if successful_inspection_calls is None
        else max(0, int(successful_inspection_calls))
    )
    # Kept as an accepted no-op kwarg for caller backwards compatibility after
    # Gen 28 deleted the non-productive needs_complete_coverage PASS gate.
    del allow_coverage_retry

    if payload.verdict == "PASS":
        if effective_successful < 1 and (inspection_calls >= 1 or any_inspection_error):
            if allow_retry:
                return UnifiedValidationResult(
                    verdict="PASS",
                    outcome="needs_empirical_check",
                    passing_checks=passing,
                    needs_retry_prompt=(  # i18n: ignore model-facing prompt
                        "Your prior inspection call(s) crashed without producing valid "
                        "verification evidence. Run one clean 'eval' call checking persisted "
                        "deliverables against every explicit requirement before submitting "
                        "your verdict."
                    ),
                )
            return UnifiedValidationResult(
                verdict="PASS",
                outcome="fail_open_crashed_inspection",
                passing_checks=passing,
            )
        if inspection_calls < 1:
            if allow_retry:
                return UnifiedValidationResult(
                    verdict="PASS",
                    outcome="needs_empirical_check",
                    passing_checks=passing,
                    needs_retry_prompt=(  # i18n: ignore model-facing prompt
                        "You returned PASS without running an independent read-only check on "
                        "disk. Run one 'eval' call verifying persisted deliverables against "
                        "every explicit requirement before submitting your verdict."
                    ),
                )
            return UnifiedValidationResult(
                verdict="PASS",
                outcome="pass_no_inspection",
                passing_checks=passing,
            )
        if preflight_hard_failures and allow_retry:
            captured_lower = "\n".join(captured_outputs).lower()
            verdict_lower = (
                f"{payload.summary}\n"
                + "\n".join(passing)
                + "\n"
                + "\n".join(payload.requirements_checked)
            ).lower()
            unaddressed = [
                hf
                for hf in preflight_hard_failures
                if not _preflight_failure_addressed(hf, captured_lower, verdict_lower)
            ]
            if unaddressed:
                listed = "; ".join(unaddressed[:4])
                return UnifiedValidationResult(
                    verdict="PASS",
                    outcome="needs_preflight_check",
                    passing_checks=passing,
                    needs_retry_prompt=(  # i18n: ignore model-facing prompt
                        "Host preflight reported deterministic hard failure(s) that were not "
                        f"disproved in your eval check: {listed}. Run one 'eval' call to "
                        "inspect these failure(s) directly, then submit FAIL (hard_violation) "
                        "if confirmed or PASS with explicit disproof evidence."
                    ),
                )
        if needs_visual_audit and has_local_visual_targets and total_visual_coverage == 0:
            if allow_retry:
                return UnifiedValidationResult(
                    verdict="PASS",
                    outcome="needs_visual_check",
                    passing_checks=passing,
                    needs_retry_prompt=(  # i18n: ignore model-facing prompt
                        "Visual deliverables exist on disk, but you returned PASS without "
                        "inspecting any rendered image. Run one 'eval' call using "
                        "`ro_render_pages(...)` + `show_image(...)` to visually inspect the "
                        "final output before submitting your verdict."
                    ),
                )
            return UnifiedValidationResult(
                verdict="PASS",
                outcome="pass_visual_unrendered",
                passing_checks=passing,
            )
        if allow_retry:
            rationalized_reason = _has_rationalized_pass_admission(payload.summary)
            if rationalized_reason is not None:
                return UnifiedValidationResult(
                    verdict="PASS",
                    outcome="needs_rationalization_review",
                    passing_checks=passing,
                    needs_retry_prompt=(  # i18n: ignore model-facing prompt
                        "Your PASS summary confesses an unresolved issue or concrete observed "
                        f"discrepancy ({rationalized_reason}). Do NOT rationalize away an "
                        "observed defect as PASS: either prove exact requirement compliance "
                        "from your observed tool outputs, or emit FAIL "
                        "(severity='hard_violation') with exact expected/actual values."
                    ),
                )
        return UnifiedValidationResult(verdict="PASS", outcome="pass", passing_checks=passing)

    # Verdict == "FAIL": enforce empirical proof gate + anti-guess optimality ban.
    if inspection_calls < 1 and total_visual_coverage < 1:
        if allow_retry:
            return UnifiedValidationResult(
                verdict="PASS",
                outcome="pass_unproved_fail_downgraded",
                passing_checks=passing,
                rejected_reasons=("fail_without_inspection",),
                needs_retry_prompt=(  # i18n: ignore model-facing prompt
                    "You returned FAIL without running an independent read-only inspection on "
                    "disk. Run one 'eval' call reproducing the exact mismatch in stdout before "
                    "submitting your verdict."
                ),
            )
        return UnifiedValidationResult(
            verdict="PASS",
            outcome="pass_unproved_fail_downgraded",
            passing_checks=passing,
            rejected_reasons=("fail_without_inspection",),
        )

    has_spec_corpus = bool(spec_corpus and any(str(s).strip() for s in spec_corpus))
    contract_defects: list[ContractDefect] = []
    visual_defects: list[VisualDefect] = []
    rejected_reasons: list[str] = []
    ungrounded_spec_quotes: list[str] = []

    for raw in payload.defects:
        check_name = raw.check_name.strip()
        expected = raw.expected.strip()
        actual = raw.actual.strip()
        observed = raw.observed_evidence.strip()
        if not (check_name and expected and actual):
            rejected_reasons.append("empty_fields")
            continue
        if len(observed) < CONTRACT_DEFECT_MIN_EVIDENCE_CHARS:
            rejected_reasons.append(f"short_evidence:{check_name}")
            continue
        if _is_unproved_optimality_claim(
            check_name=check_name,
            expected=expected,
            actual=actual,
            observed_evidence=observed,
            captured_outputs=captured_outputs,
            any_inspection_error=any_inspection_error,
            any_output_truncated=any_output_truncated,
        ):
            rejected_reasons.append(f"unproved_optimality:{check_name}")
            continue

        spec_quote = raw.spec_quote.strip()
        # Deterministic Credential-Safety Guard: drop any defect demanding that
        # env-var or redacted secret loading be reverted back to a hardcoded literal.
        if _is_unsafe_credential_hardcode_demand(
            check_name=check_name,
            expected=expected,
            actual=actual,
            observed_evidence=observed,
            spec_quote=spec_quote,
        ):
            rejected_reasons.append(f"unsafe_credential_hardcode:{check_name}")
            continue
        # Deterministic Incomplete-Inspection Filter: drop any defect whose own
        # actual/evidence or verdict summary admits the verifier never completed
        # inspecting the requirement or relied on unverified inference alone.
        if _is_incomplete_inspection_defect(
            actual=actual,
            observed_evidence=observed,
            any_output_truncated=any_output_truncated,
            any_inspection_error=any_inspection_error,
            summary=payload.summary,
            check_name=check_name,
            target_path=raw.target_path.strip(),
            total_defects=len(payload.defects),
        ):
            rejected_reasons.append(f"incomplete_inspection_defect:{check_name}")
            continue
        severity: DefectSeverity = raw.severity
        # Deterministic Best-Effort Disclaimer Gate: downgrade standard vendor
        # best-effort / not-guaranteed preference disclaimers when no actual
        # hard submission or constraint miss occurred.
        if severity == "hard_violation" and _is_best_effort_disclaimer_defect(
            check_name=check_name,
            expected=expected,
            actual=actual,
            observed_evidence=observed,
        ):
            severity = "ambiguous_boundary"
            rejected_reasons.append(f"best_effort_disclaimer:{check_name}")

        if raw.kind == "visual":
            if len(visual_defects) >= H2_MAX_DEFECTS:
                continue
            if total_visual_coverage < 1:
                rejected_reasons.append(f"visual_without_image:{check_name}")
                continue
            target = raw.target_path.strip() or check_name
            crop_clean = raw.crop_path.strip() if isinstance(raw.crop_path, str) else None
            # Visual Proportionality Gate: downgrade microscopic pixel/RGB/codec
            # noise, unrequested spreadsheet print-pagination splits, third-party
            # web encoding/mojibake chrome noise, and transient remote paint noise
            # when stdout confirms persistence to ambiguous_boundary while keeping
            # every genuine human-visible semantic/layout defect as hard_violation.
            if severity == "hard_violation" and _is_cosmetic_pixel_noise_defect(
                target=target,
                issue=observed,
                expected=expected,
            ):
                severity = "ambiguous_boundary"
                rejected_reasons.append(f"cosmetic_pixel_diff:{target}")
            elif severity == "hard_violation":
                noise_tag = _is_non_deliverable_visual_noise_defect(
                    target=target,
                    target_path=raw.target_path.strip(),
                    check_name=check_name,
                    issue=observed,
                    expected=expected,
                    request_text=request_text,
                    mutated_paths=mutated_paths,
                    captured_outputs=captured_outputs,
                )
                if noise_tag is not None:
                    severity = "ambiguous_boundary"
                    rejected_reasons.append(f"{noise_tag}:{target}")
            visual_defects.append(
                VisualDefect(
                    target=target,
                    issue=observed,
                    expected=expected,
                    crop_path=crop_clean or None,
                    severity=severity,
                )
            )
            continue

        if len(contract_defects) >= H1_MAX_DEFECTS:
            continue

        # Contract defect grounding (include deterministic preflight failures
        # once at least one inspection call has executed so reproducing a host
        # preflight error never hits false ``ungrounded_evidence``).
        grounding_outputs: Sequence[str] = (
            (*captured_outputs, *preflight_hard_failures)
            if (inspection_calls >= 1 and preflight_hard_failures)
            else captured_outputs
        )
        candidate = ContractDefect(
            check_name=check_name,
            spec_quote=spec_quote,
            expected=expected,
            actual=actual,
            observed_evidence=observed,
            target_path=raw.target_path.strip(),
            severity=severity,
        )
        if not _is_h1_defect_grounded(
            candidate,
            captured_outputs=grounding_outputs,
            script_fail_lines=script_fail_lines,
            total_visual_coverage=total_visual_coverage,
            has_disk_deliverables=bool(mutated_paths),
        ):
            rejected_reasons.append(f"ungrounded_evidence:{check_name}")
            continue

        # Promote grounded ``ambiguous_boundary`` defects that directly match an
        # unresolved deterministic preflight hard failure code to ``hard_violation``.
        if (
            candidate.severity == "ambiguous_boundary"
            and preflight_hard_failures
            and _defect_matches_preflight_hard_code(candidate, preflight_hard_failures)
        ):
            candidate = replace(candidate, severity="hard_violation")
            severity = "hard_violation"

        # Never silently downgrade an empirically grounded objective factual,
        # numeric, formula, label, date, missing-item, or template contradiction
        # — especially when stdout was truncated.
        if (
            severity == "hard_violation"
            and spec_quote
            and has_spec_corpus
            and not any_output_truncated
            and not _is_spec_quote_grounded(spec_quote, spec_corpus)
        ):
            if not _is_objective_contradiction(
                check_name=check_name,
                expected=expected,
                actual=actual,
                observed_evidence=observed,
            ):
                ungrounded_spec_quotes.append(check_name)
                candidate = replace(candidate, severity="ambiguous_boundary")

        contract_defects.append(candidate)

    hard_contract = [d for d in contract_defects if d.severity == "hard_violation"]
    hard_visual = [d for d in visual_defects if d.severity == "hard_violation"]

    if not contract_defects and not visual_defects:
        if allow_retry and any(r.startswith("ungrounded_evidence:") for r in rejected_reasons):
            return UnifiedValidationResult(
                verdict="PASS",
                outcome="pass_unproved_fail_downgraded",
                passing_checks=passing,
                rejected_reasons=tuple(rejected_reasons),
                needs_retry_prompt=(  # i18n: ignore model-facing prompt
                    "Your FAIL defect(s) did not quote verbatim evidence from captured tool "
                    "outputs. Quote exact stdout/file values observed during this check (or "
                    "return PASS if all requirements actually hold)."
                ),
            )
        return UnifiedValidationResult(
            verdict="PASS",
            outcome="pass_unproved_fail_downgraded",
            passing_checks=passing,
            rejected_reasons=tuple(rejected_reasons),
        )

    if not hard_contract and not hard_visual:
        if allow_retry and ungrounded_spec_quotes and not any_output_truncated:
            return UnifiedValidationResult(
                verdict="PASS",
                outcome="pass_ambiguous_only",
                contract_defects=tuple(contract_defects),
                visual_defects=tuple(visual_defects),
                passing_checks=passing,
                rejected_reasons=tuple(rejected_reasons),
                needs_retry_prompt=(  # i18n: ignore model-facing prompt
                    "Your defect spec_quote did not match the user request or inspected "
                    "source files. Re-emit your JSON verdict quoting the exact requirement "
                    "clause verbatim, or return PASS if no explicit requirement was violated."
                ),
            )
        return UnifiedValidationResult(
            verdict="PASS",
            outcome="pass_ambiguous_only",
            contract_defects=tuple(contract_defects),
            visual_defects=tuple(visual_defects),
            passing_checks=passing,
            rejected_reasons=tuple(rejected_reasons),
        )

    return UnifiedValidationResult(
        verdict="FAIL",
        outcome="fail",
        contract_defects=tuple(contract_defects),
        visual_defects=tuple(visual_defects),
        passing_checks=passing,
        rejected_reasons=tuple(rejected_reasons),
    )


_WARM_VERIFIER_READONLY_TOOLS: frozenset[str] = frozenset({"read", "glob", "grep"})


class _WarmVerifierToolRouter:
    """Execution-time read-only tool router for the unified warm-prefix verifier.

    Keeps the wire ``tools`` array 100% byte-identical to the parent session
    (preserving Anthropic & OpenAI Responses KV cache prefixes) while enforcing
    strict read-only isolation at dispatch time:

    * ``"eval"`` -> intercepted and routed strictly to kernel-enforced
      ``ro-eval`` (:func:`build_readonly_eval_tool`) confined to ``verify_dir``
      with ``tool_bridge=False``.
    * ``"read"``, ``"glob"``, ``"grep"`` -> executed via parent's read-only
      built-in handlers under a stripped read-only :class:`ToolContext`.
    * ALL other tools (``write``, ``edit``, ``bash``, ``mcp__*``, ``todo``,
      ``jobs``, ``web_*``, etc.) -> refused without dispatch
      (``details={"readonly_refused": True, "not_dispatched": True}``).
    """

    def __init__(
        self,
        *,
        verify_dir: Path,
        parent_tools: Sequence[AgentTool],
        cwd: str,
        needs_visual_audit: bool = False,
        secrets: Sequence[str] = (),
        output_limit_chars: int = UNIFIED_RO_EVAL_OUTPUT_LIMIT_CHARS,
    ) -> None:
        self.verify_dir = Path(verify_dir).expanduser().resolve()
        self.verify_dir.mkdir(parents=True, exist_ok=True)
        self._secrets = tuple(secrets)
        self._ro_session_id = f"warm-verify-{uuid.uuid4().hex[:12]}"
        self._ro_eval_tool = build_readonly_eval_tool(
            self.verify_dir,
            default_image_max_edge=H2_IMAGE_MAX_EDGE if needs_visual_audit else None,
            output_limit_chars=output_limit_chars,
        )
        self._readonly_handlers: dict[str, AgentTool] = {
            tool.name: tool
            for tool in parent_tools
            if tool.name in _WARM_VERIFIER_READONLY_TOOLS and tool.execute is not None
        }
        self._ro_context = ToolContext(
            cwd=cwd or ".",
            session_id=self._ro_session_id,
            scratchpad_dir=str(self.verify_dir),
            kernel_managed_by_session=False,
        )
        self.inspection_calls: int = 0
        self.successful_inspection_calls: int = 0
        self.images_inspected: int = 0
        self.captured_outputs: list[str] = []
        self.script_fail_lines: list[str] = []
        self.script_pass_lines: list[str] = []
        self.clean_eval_cells: list[str] = []
        self.tool_trace: list[str] = []
        self.any_output_truncated: bool = False
        self.any_inspection_error: bool = False
        self.sandbox_mode: str | None = None

    async def execute(
        self,
        call: ToolCall,
        *,
        signal: AbortSignal | None = None,
    ) -> ToolResult:
        """Dispatch one tool call through the read-only verification boundary."""
        name = (call.name or "").strip()
        args = dict(call.arguments) if isinstance(call.arguments, Mapping) else {}

        if name == "eval":
            # Strip parent-only fields (e.g. ``background``, ``i``) that
            # ReadonlyEvalParams forbids with extra="forbid".
            ro_args = {k: v for k, v in args.items() if k in ("code", "timeout")}
            assert self._ro_eval_tool.execute is not None
            result = await self._ro_eval_tool.execute(
                call.id, ro_args, signal, None, self._ro_context
            )
            self._record_result(name="eval", args=ro_args, result=result)
            return result

        if name in self._readonly_handlers:
            handler = self._readonly_handlers[name]
            assert handler.execute is not None
            result = await handler.execute(call.id, args, signal, None, self._ro_context)
            self._record_result(name=name, args=args, result=result)
            return result

        if len(self.tool_trace) < H1_MAX_TOOL_TRACE:
            self.tool_trace.append(f"refused:{name}")
        return ToolResult(
            tool_call_id=call.id,
            tool_name=name or "unknown",
            content=[
                TextContent(
                    text=(  # i18n: ignore model-facing tool result
                        f"Read-only verification mode: tool '{name}' is disabled. "
                        "Use 'eval' (read-only sandbox confined to RO_SCRATCH_DIR), "
                        "'read', 'glob', or 'grep' — or output your final JSON verdict."
                    )
                )
            ],
            details={"readonly_refused": True, "not_dispatched": True},
            is_error=True,
        )

    def _record_result(
        self,
        *,
        name: str,
        args: Mapping[str, Any],
        result: ToolResult,
    ) -> None:
        details = result.details if isinstance(result.details, dict) else {}
        if details.get("sandbox_mode"):
            self.sandbox_mode = str(details["sandbox_mode"])
        if details.get("truncated"):
            self.any_output_truncated = True

        img_count = sum(1 for block in result.content if isinstance(block, ImageContent))
        if img_count > 0:
            self.images_inspected += img_count

        text = scrub_secrets(result.text or "", self._secrets)
        new_fail_lines: tuple[str, ...] = ()
        new_pass_lines: tuple[str, ...] = ()
        if text:
            self.captured_outputs.append(text)
            new_fail_lines = tuple(parse_contract_script_fail_lines(text))
            new_pass_lines = tuple(parse_contract_script_pass_lines(text))
            for ln in new_fail_lines:
                self.script_fail_lines.append(ln)
            for ln in new_pass_lines:
                self.script_pass_lines.append(ln)

        cell_raised = bool(details.get("cell_raised"))
        if result.is_error or cell_raised:
            self.any_inspection_error = True
            if img_count > 0 or new_pass_lines or new_fail_lines:
                self.inspection_calls += 1
                self.successful_inspection_calls += 1
        else:
            self.inspection_calls += 1
            self.successful_inspection_calls += 1
            if name == "eval":
                code = str(args.get("code") or "").strip()
                if code:
                    self.clean_eval_cells.append(code)

        if len(self.tool_trace) < H1_MAX_TOOL_TRACE:
            status = "err" if (result.is_error or cell_raised) else "ok"
            img_tag = f" imgs={img_count}" if img_count else ""
            self.tool_trace.append(f"{name}:{status}{img_tag}")

    async def aclose(self) -> None:
        """Close this router's isolated read-only eval kernel."""
        with contextlib.suppress(Exception):
            await close_readonly_kernel(self.verify_dir, self._ro_session_id)


def build_unified_warm_verifier_prompt(
    *,
    verify_dir: Path,
    mutated_entries: Sequence[str] = (),
    pre_mutation_backups: Mapping[str, Path] | None = None,
    browser_summary: str = "",
    needs_visual_audit: bool = False,
    runtime_capabilities_text: str = "",
    secrets: Sequence[str] = (),
) -> str:
    """Build the compact off-the-record Turn-1 prompt for the unified warm-prefix verifier."""
    parts: list[str] = [
        (  # i18n: ignore model-facing prompt
            "=== INDEPENDENT READ-ONLY VERIFICATION PASS (OFF-THE-RECORD) ===\n"
            "You are now acting as an independent read-only verifier checking the work above "
            "against EVERY explicit requirement in the user's task and primary source files.\n"
            "Do NOT trust memory or earlier assumptions — verify persisted files/state on disk.\n"
            f"RO_SCRATCH_DIR: {verify_dir} "
            "(pre-bound pathlib.Path; join with RO_SCRATCH_DIR / 'file', never + str)."
        )
    ]
    if runtime_capabilities_text.strip():
        parts.append(scrub_secrets(runtime_capabilities_text.strip(), secrets))
    if mutated_entries:
        entries_text = "\n".join(
            f"- {scrub_secrets(str(e), secrets)}" for e in mutated_entries[:20]
        )
        parts.append(f"Deliverables / mutated files on disk:\n{entries_text}")
    if pre_mutation_backups:
        b_lines = [
            f"- {scrub_secrets(str(k), secrets)} -> backup: {scrub_secrets(str(v), secrets)}"
            for k, v in list(pre_mutation_backups.items())[:8]
        ]
        parts.append(
            "Pre-mutation backups (compare baseline structure if edited):\n" + "\n".join(b_lines)
        )
    if browser_summary.strip():
        parts.append(
            "Live browser pre-capture (read-only CDP):\n"
            + scrub_secrets(browser_summary.strip(), secrets)
        )

    visual_clause = (  # i18n: ignore model-facing prompt
        "- Visual deliverables detected: in Turn 1 `eval`, also render final pages/slides/charts "
        "via `ro_render_pages(path, dpi=150)` and pass them to `show_image(...)` (>=3 auto-tile "
        "into a contact sheet); on Turn 2 only if a visual defect is suspected, save up to 2 "
        "1280px PNG crops in `RO_SCRATCH_DIR` and reference their path in `crop_path`.\n"
        if needs_visual_audit
        else ""
    )
    parts.append(
        (  # i18n: ignore model-facing prompt
            "Rules:\n"
            "- Allowed tools ONLY: `eval` (kernel-enforced read-only sandbox; writes confined to "
            "`RO_SCRATCH_DIR`), `read`, `glob`, `grep`. All mutating/bash/MCP tools are disabled.\n"
            "- Turn 1: run ONE compact `eval` cell verifying every explicit requirement on disk "
            "and printing concise `PASS: <check>`, `FAIL: <check> — expected=... actual=...`, or "
            "`UNCHECKED: <check>` lines.\n"
            f"{visual_clause}"
            "- Turn 2: if Turn 1 printed 0 `FAIL:`, 0 `UNCHECKED:`, and was NOT truncated, stop "
            "calling tools and output your final JSON verdict immediately. Otherwise run at most "
            "1 focused follow-up `eval` call to resolve clipped `UNCHECKED:` items or capture "
            "visual zoom crops, then output your final JSON verdict.\n"
            "- Anti-guess optimality rule: NEVER emit `FAIL` on a preference, optimality, or "
            "'avoidable' constraint (e.g. claiming a better alternative/option/slot/seat exists) "
            "unless your `eval` stdout empirically queried the feasible candidate set AND printed "
            "a concrete valid better alternative satisfying all hard constraints.\n"
            "- Objective severity rule: ANY objective factual, numeric, formula, label, date, "
            "missing-item, template-structure, or visual-overlap contradiction MUST use "
            '`"severity": "hard_violation"`. Reserve `"ambiguous_boundary"` strictly for '
            "subjective style notes.\n"
            "- Final response (when done inspecting, emit NO tool calls and return ONE JSON "
            "object):\n"
            "```json\n"
            '{"verdict": "PASS" | "FAIL", "summary": "...", "passing_checks": ["..."], '
            '"defects": [{"check_name": "...", "kind": "contract" | "visual", '
            '"severity": "hard_violation" | "ambiguous_boundary", "spec_quote": "...", '
            '"expected": "...", "actual": "...", "observed_evidence": "...", '
            '"target_path": "...", "crop_path": null}]}\n'
            "```"
        )
    )
    return "\n\n".join(parts)


def build_unified_turn_limit_wrap_prompt() -> str:
    """Model-facing nudge emitted when the warm verifier exhausts its inspection turns."""
    return (  # i18n: ignore model-facing prompt
        "Inspection turn limit reached. Stop calling tools and emit ONLY "
        "your final JSON verdict object now."
    )


def build_unified_invalid_verdict_nudge(parse_err: str | None) -> str:
    """Model-facing retry nudge when the warm verifier emits unparseable verdict text."""
    return (  # i18n: ignore model-facing prompt
        f"Invalid verdict format ({parse_err}). Return ONLY a valid JSON "
        'object matching {"verdict": "PASS" | "FAIL", "summary": "...", '
        '"passing_checks": [...], "defects": [...]}.'
    )


def build_warm_delta_recheck_prompt(
    *,
    verify_dir: Path,
    contract_defects: Sequence[ContractDefect] = (),
    visual_defects: Sequence[VisualDefect] = (),
    browser_summary: str = "",
    secrets: Sequence[str] = (),
) -> str:
    """Build a 2-request warm-prefix Round-2 delta recheck prompt checking ONLY prior defects."""
    lines: list[str] = [
        (  # i18n: ignore model-facing prompt
            "=== POST-REPAIR DELTA RE-VERIFICATION (2-REQUEST BUDGET) ===\n"
            f"RO_SCRATCH_DIR: {verify_dir} (pathlib.Path). "
            "Check ONLY whether the previously reported hard violation(s) below are now resolved "
            "on disk — do NOT hunt for new unrelated issues."
        )
    ]
    if contract_defects:
        lines.append("Previously reported contract defect(s):")
        for d in contract_defects[:H1_MAX_DEFECTS]:
            lines.append(
                f"- [{scrub_secrets(d.check_name, secrets)}] "
                f"expected={scrub_secrets(d.expected, secrets)} | "
                f"prior_actual={scrub_secrets(d.actual, secrets)}"
                + (f" | path={scrub_secrets(d.target_path, secrets)}" if d.target_path else "")
            )
    if visual_defects:
        lines.append("Previously reported visual defect(s):")
        for vd in visual_defects[:H2_MAX_DEFECTS]:
            lines.append(
                f"- [{scrub_secrets(vd.target, secrets)}] "
                f"{scrub_secrets(vd.issue, secrets)}"
                + (f" | expected={scrub_secrets(vd.expected, secrets)}" if vd.expected else "")
            )
    if browser_summary.strip():
        parts_b = "Updated live browser snapshot:\n" + scrub_secrets(
            browser_summary.strip(), secrets
        )
        lines.append(parts_b)
    lines.append(
        (  # i18n: ignore model-facing prompt
            "Turn 1: run ONE `eval` call checking ONLY the defect(s) listed above (using "
            "`ro_render_pages` + `show_image(..., max_edge=1280)` for visual defects, saving a "
            "crop PNG in `RO_SCRATCH_DIR` only if still broken). Turn 2: output ONLY the JSON "
            'verdict `{"verdict": "PASS" | "FAIL", "summary": "...", "passing_checks": [...], '
            '"defects": [...]}` with no tool calls.'
        )
    )
    return "\n\n".join(lines)


def _assemble_unified_outcome(
    *,
    contract_defects: tuple[ContractDefect, ...],
    visual_defects: tuple[VisualDefect, ...],
    passing_checks: tuple[str, ...],
    raw_fail_lines: tuple[str, ...],
    raw_pass_lines: tuple[str, ...],
    clean_eval_cells: Sequence[str],
    raw_outcome: str,
    summary_raw: str,
    requests: int,
    cost_usd: float,
    sandbox_mode: str | None,
    inspection_calls: int,
    images_inspected: int,
    tool_trace: tuple[str, ...],
    contract_dir: Path,
    h1_dir: Path,
    h2_dir: Path,
    needs_visual_audit: bool,
    secrets: Sequence[str] = (),
    job_id: str | None = None,
    transcript_dir: str | None = None,
    is_delta_recheck: bool = False,
    allow_script_synthesis: bool = True,
    preserve_cold_outcomes: bool = False,
    validation_verdict: str = "PASS",
) -> ContractVerificationOutcome:
    """Shared outcome assembler for warm and cold unified verifiers."""
    hard_contract = tuple(d for d in contract_defects if d.severity == "hard_violation")
    hard_visual = tuple(d for d in visual_defects if d.severity == "hard_violation")

    h1_verdict_val: Literal["PASS", "FAIL"] = "FAIL" if hard_contract else "PASS"
    if h1_verdict_val == "FAIL":
        h1_outcome_str = "fail"
    elif preserve_cold_outcomes:
        if raw_outcome.startswith("fail_open") or raw_outcome in (
            "pass_no_inspection",
            "pass_visual_unrendered",
            "pass_unproved_fail_downgraded",
            "pass_ambiguous_only",
        ):
            h1_outcome_str = raw_outcome
        elif contract_defects:
            h1_outcome_str = "pass_ambiguous_only"
        else:
            h1_outcome_str = "pass"
    else:
        h1_outcome_str = "pass" if validation_verdict == "FAIL" and hard_visual else raw_outcome

    script_candidate = h1_dir / CONTRACT_VERIFY_SCRIPT
    if (
        allow_script_synthesis
        and not is_delta_recheck
        and h1_verdict_val == "FAIL"
        and hard_contract
        and bool(raw_fail_lines)
        and not script_candidate.is_file()
        and clean_eval_cells
    ):
        _synthesize_verify_contract_script(h1_dir, clean_eval_cells)
    script_written = script_candidate.is_file()
    script_path = script_candidate if script_written else None

    initial_pass_seen: set[str] = set()
    initial_pass_list: list[str] = []
    for raw_line in (*raw_pass_lines, *passing_checks):
        cname = _extract_check_name(raw_line)
        if cname and cname not in initial_pass_seen:
            initial_pass_seen.add(cname)
            initial_pass_list.append(cname)

    reported_seen: set[str] = set()
    reported_list: list[str] = []
    raw_fail_pairs = [(_extract_check_name(ln), ln) for ln in raw_fail_lines]
    for d in hard_contract:
        cname = _normalize_check_name(d.check_name)
        if cname and cname not in reported_seen:
            reported_seen.add(cname)
            reported_list.append(cname)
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

    scrubbed_summary = scrub_secrets((summary_raw or "").strip(), secrets)[
        :COLD_VERIFIER_SUMMARY_MAX_CHARS
    ]
    h1_defect_checks = tuple(
        scrub_secrets(d.check_name, secrets)[:80] for d in contract_defects[:H1_MAX_DEFECTS]
    )

    h1_result = H1Verdict(
        ran=True,
        verdict=h1_verdict_val,
        outcome=h1_outcome_str,
        defects=contract_defects,
        passing_checks=passing_checks,
        requests=requests,
        cost_usd=round(cost_usd, 6),
        sandbox_mode=sandbox_mode,
        script_written=script_written,
        script_path=script_path,
        inspection_calls=inspection_calls,
        raw_fail_lines=raw_fail_lines,
        summary=scrubbed_summary,
        defect_checks=h1_defect_checks,
        tool_trace=tool_trace,
        initial_pass_checks=tuple(initial_pass_list),
        reported_defect_checks=tuple(reported_list),
        job_id=job_id,
        transcript_dir=transcript_dir,
    )

    h2_result: H2Verdict | None = None
    crops: tuple[ImageContent, ...] = ()
    crop_labels: tuple[str, ...] = ()
    if needs_visual_audit or visual_defects:
        if hard_visual:
            crops, crop_labels = load_validated_h2_crops(hard_visual, h2_dir=h1_dir)
            if not crops and h2_dir != h1_dir:
                crops, crop_labels = load_validated_h2_crops(hard_visual, h2_dir=h2_dir)
        h2_verdict_val: Literal["PASS", "FAIL"] = "FAIL" if hard_visual else "PASS"
        if h2_verdict_val == "FAIL":
            h2_outcome_str = "fail"
        elif preserve_cold_outcomes and raw_outcome == "pass_visual_unrendered":
            h2_outcome_str = "pass_visual_unrendered"
        elif visual_defects:
            h2_outcome_str = "pass_ambiguous_only"
        else:
            h2_outcome_str = "pass"
        h2_result = H2Verdict(
            ran=True,
            verdict=h2_verdict_val,
            outcome=h2_outcome_str,
            defects=visual_defects,
            crops=crops,
            crop_labels=crop_labels,
            requests=0,  # Unified verifier billed on h1_result (no double-counting).
            cost_usd=0.0,
            images_inspected=images_inspected,
            summary=scrubbed_summary if hard_visual else "",
            defect_checks=tuple(
                scrub_secrets(d.target, secrets)[:80] for d in visual_defects[:H2_MAX_DEFECTS]
            ),
            tool_trace=tool_trace[:H2_MAX_TOOL_TRACE],
            job_id=job_id,
            transcript_dir=transcript_dir,
        )

    h1_had_fail = bool(hard_contract)
    h2_had_fail = bool(hard_visual)
    merged_verdict: Literal["PASS", "FAIL"] = "FAIL" if (h1_had_fail or h2_had_fail) else "PASS"

    handoff_text = ""
    handoff_images: tuple[ImageContent, ...] = ()
    if merged_verdict == "FAIL":
        handoff_images = crops if h2_had_fail else ()
        if is_delta_recheck and h2_had_fail and not h1_had_fail:
            handoff_text = build_h2_recheck_followup_prompt(
                hard_visual,
                crop_labels=crop_labels,
                secrets=secrets,
            )
        else:
            handoff_text = build_contract_repair_handoff(
                h1_result,
                h2_result,
                crop_labels=crop_labels if h2_had_fail else (),
                secrets=secrets,
            )

    return ContractVerificationOutcome(
        h1=h1_result,
        h2=h2_result,
        merged_verdict=merged_verdict,
        contract_dir=contract_dir,
        h1_dir=h1_dir,
        h2_dir=h2_dir,
        script_path=script_path,
        h1_had_fail_defects=h1_had_fail,
        h2_had_fail_defects=h2_had_fail,
        handoff_text=handoff_text,
        handoff_images=handoff_images,
    )


def build_unified_outcome_from_validation(
    *,
    validation: UnifiedValidationResult,
    router: _WarmVerifierToolRouter,
    contract_dir: Path,
    h1_dir: Path,
    h2_dir: Path,
    summary_raw: str,
    requests: int,
    cost_usd: float,
    needs_visual_audit: bool,
    secrets: Sequence[str] = (),
) -> ContractVerificationOutcome:
    """Assemble a standard :class:`ContractVerificationOutcome` from unified verifier state."""
    return _assemble_unified_outcome(
        contract_defects=validation.contract_defects,
        visual_defects=validation.visual_defects,
        passing_checks=validation.passing_checks,
        raw_fail_lines=tuple(router.script_fail_lines),
        raw_pass_lines=tuple(router.script_pass_lines),
        clean_eval_cells=router.clean_eval_cells,
        raw_outcome=validation.outcome,
        summary_raw=summary_raw,
        requests=requests,
        cost_usd=cost_usd,
        sandbox_mode=router.sandbox_mode,
        inspection_calls=router.inspection_calls,
        images_inspected=router.images_inspected,
        tool_trace=tuple(router.tool_trace[:H1_MAX_TOOL_TRACE]),
        contract_dir=contract_dir,
        h1_dir=h1_dir,
        h2_dir=h2_dir,
        needs_visual_audit=needs_visual_audit,
        secrets=secrets,
        validation_verdict=validation.verdict,
    )


async def run_cold_unified_verification(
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
    max_requests: int = UNIFIED_VERIFIER_MAX_REQUESTS,
    wall_timeout_s: float = UNIFIED_VERIFIER_WALL_TIMEOUT_S,
) -> ContractVerificationOutcome:
    """Single-child cold unified fallback when warm-prefix verification is ineligible.

    Used ONLY when ``"eval"`` is absent from ``parent_session._side_channel_tools()``
    or context saturation is ``>= 85%`` of ``context_window``. Consolidates
    contract + visual verification into ONE cold ``ro-eval`` child instead of
    spawning dual H1 + H2 cold children.
    """
    contract_dir, h1_dir, h2_dir = create_contract_dir()
    effective_caps_text = runtime_capabilities_text.strip()
    if not effective_caps_text:
        try:
            cwd = str(getattr(parent_session, "cwd", "") or "")
            caps = await asyncio.to_thread(probe_eval_runtime_capabilities, cwd)
            effective_caps_text = caps.format_verifier_manifest()
        except Exception:  # noqa: BLE001
            effective_caps_text = ""

    # Pre-capture browser tabs into h1_dir before launching the cold child.
    _snap_path, browser_summary, _pngs = await pre_capture_browser_snapshot_to_dir(
        h1_dir,
        open_browser_tabs=open_browser_tabs,
        needs_visual_audit=needs_visual_audit,
        secrets=secrets,
    )

    try:
        prompt = build_h1_blind_prompt(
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
            pre_mutation_backups=pre_mutation_backups,
            runtime_capabilities_text=effective_caps_text,
            secrets=secrets,
        )
        if browser_summary:
            prompt = f"{prompt}\n\nPre-captured browser snapshot:\n{browser_summary}"
        if needs_visual_audit:
            prompt = (
                f"{prompt}\n\n"
                "Visual audit active: render final pages/slides/charts with "
                "`ro_render_pages(path, dpi=150)` and inspect via `show_image(...)`."
            )
        h1_result = await _run_h1_verifier(
            parent_session=parent_session,
            h1_dir=h1_dir,
            prompt=prompt,
            open_browser_tabs=open_browser_tabs,
            secrets=secrets,
            request_text=request_text,
            max_requests=max_requests,
            wall_timeout_s=wall_timeout_s,
        )
    except asyncio.CancelledError:
        cleanup_contract_dir(contract_dir)
        raise
    except Exception:  # noqa: BLE001 — fail open
        logger.debug("Cold unified verifier raised; failing open", exc_info=True)
        h1_result = H1Verdict(ran=True, verdict="PASS", outcome="fail_open_error")

    hard_h1 = [d for d in h1_result.defects if d.severity == "hard_violation"]
    h1_had_fail = h1_result.verdict == "FAIL" and bool(hard_h1)
    if not h1_had_fail:
        if h1_result.verdict == "FAIL" and h1_result.defects:
            h1_result = replace(h1_result, verdict="PASS", outcome="pass_ambiguous_only")
        merged_verdict: Literal["PASS", "FAIL"] = "PASS"
        handoff_text = ""
    else:
        merged_verdict = "FAIL"
        handoff_text = build_contract_repair_handoff(h1_result, None, secrets=secrets)

    return ContractVerificationOutcome(
        h1=h1_result,
        h2=None,
        merged_verdict=merged_verdict,
        contract_dir=contract_dir,
        h1_dir=h1_dir,
        h2_dir=h2_dir,
        script_path=h1_result.script_path,
        h1_had_fail_defects=h1_had_fail,
        h2_had_fail_defects=False,
        handoff_text=handoff_text,
        handoff_images=(),
    )


# ---------------------------------------------------------------------------
# Gen 25 Pillar 2: Compact Cold Adversarial Verifier & Scoped Cold Delta Recheck
# ---------------------------------------------------------------------------

COLD_VERIFIER_SYSTEM_INSTRUCTIONS = (  # i18n: ignore model-facing prompt
    "You are an independent QA auditor who did NOT produce this work. You have "
    "never seen the worker's reasoning, chat claims, or summary. Assume subtle "
    "mistakes, skipped sub-requirements, misread multi-page specs, circular "
    "summary checks, broken native project/template files, or visible layout "
    "defects may exist.\n"
    "\n"
    "MANDATORY PROTOCOL:\n"
    "1. Exhaustive Decomposition + Fast Consolidated Check (Target 1-2 evals on simple "
    "deliverables; up to 4 inspection turns for multi-source/web/visual tasks):\n"
    "   - Read ALL pages of multi-page source specs/documents (never only page 1) "
    "and enumerate every atomic explicit requirement R1..Rn (expanding sets/groups "
    "into member lists, checking exact counts/totals/formulas/rules, spatial layout, "
    "and untouched-file preservation).\n"
    "   - Run 1-2 consolidated read-only Python `eval` cells verifying R1..Rn directly "
    "against persisted deliverables, raw primary source files on disk (ANTI-CIRCULARITY: "
    "never trust author-saved summary JSONs/CSVs alone), `RO_SCRATCH_DIR / "
    "'preflight_manifest.json'`, and `RO_SCRATCH_DIR / 'browser_snapshot.json'` (plus "
    "`browser_inspect(target='all')` for live multi-tab checks if attached). Use "
    "`browser_inspect(target='0', same_origin_get='/api/...')` for read-only "
    "same-origin JSON/API state and `browser_inspect(target='0', peek_url='/path')` "
    "to inspect a secondary same-origin page without disturbing open tabs. When both "
    "live browser state and disk/API files matter, batch `browser_inspect(target='all')` "
    "and your consolidated `eval` in the SAME Turn-1 call (never spend Turn 1 on "
    "`browser_inspect` alone when `eval` is also needed). Re-run delivered code/scripts "
    "under the default system runtime (not private scratchpad virtualenvs unless requested).\n"
    "   - Prefer pure-Python inspection (`urllib.request`, `zipfile`, "
    "`xml.etree.ElementTree`, `pypdf`, `sqlite3`, `ro_render_pages`, `pdfinfo`) over "
    "spawning blocked/heavy CLIs (`soffice`, `curl`, `bash`, `docker`, `ss`). "
    "`ro_render_pages(path, dpi=150)` is preconfigured for Office/PDF/SVG rendering "
    "(instant preflight cache hit); only if invoking `soffice` directly (e.g. "
    "spreadsheet recalculation), pass `--headless`, `--outdir str(RO_SCRATCH_DIR)`, "
    "`-env:UserInstallation=(RO_SCRATCH_DIR / 'lo_profile').as_uri()`, and "
    "`env={**os.environ, 'HOME': str(RO_SCRATCH_DIR / 'lo_home')}`. "
    "`ffmpeg` and `ffprobe` are available in read-only `eval` for media/keyframe "
    "inspection; timeline renderers such as `melt` are NOT on the read-only subprocess "
    "allowlist (inspect native project XML in pure Python and rendered video keyframes "
    "via `ffmpeg`/`ffprobe`).\n"
    "   - Primary-source candidate selection & QA spot-check: when a spec asks to select "
    "the largest, highest-scoring, main, or qualifying candidate/region from raw source "
    "data, verify the chosen item against ALL raw source candidates (never just "
    "consistency between output and report) and verify requested plots/tables include "
    "every explicitly named primary metric. When the deliverable is a QA checklist or "
    "audit report of an external app, file, or collection, spot-check a sample of "
    "recorded PASS and FAIL items directly against raw source code/DOM/CSS/JS behavior "
    "(not viewport-clamped visuals or checkbox formatting alone).\n"
    "   - Print compact structured lines:\n"
    "       R1 PASS: <observed value>\n"
    "       R2 FAIL: <short check name> | EXPECTED=<exact expected> | ACTUAL=<exact observed>\n"
    "       R3 UNVERIFIED: <reason>\n"
    "   - Inspect attached Turn-1 contact sheets directly; only call "
    "`ro_render_pages(path, dpi=150)` + `show_image(..., max_edge=1280)` if a tile "
    "looks clipped, overlapping, misaligned, blank, or suspect (save 1-2 zoomed PNG "
    "crops in `RO_SCRATCH_DIR` as `crop_path` for real visual defects).\n"
    "2. Fast Clean Exit vs Targeted Defect Confirmation:\n"
    "   - Target 1-2 evals on simple deliverables (up to 4 inspection turns for "
    "multi-source/web/visual tasks); call `submit_verdict` ALONE immediately once verified "
    "— never waste turns on redundant re-reads. If an eval emits a `FAIL:` line, an "
    "adaptive +1 turn is available to confirm or zoom-crop the defect before calling "
    "`submit_verdict('FAIL')` ALONE.\n"
    "3. Native Fidelity, Severity Rubric & Anti-FP Guardrails:\n"
    "   - Inspect native project/template XML, bins, sections, filter metadata, and "
    "native CLI dry-run output; `HOST PRE-FLIGHT FAILURES` ALWAYS outrank cosmetic "
    "details. Classify EVERY verified missing requirement, wrong value/formula/count, "
    "broken native file load, unrendered/blank page/slide, or missing required "
    "section as `severity='hard_violation'`. Reserve `ambiguous_boundary` strictly "
    "for unstated stylistic choices where the spec is silent. Never rationalize away "
    "an observed unresolved issue, missing item, or concrete spatial/numeric mismatch "
    "in your summary as PASS — emit FAIL (`severity='hard_violation'`) for every "
    "verified discrepancy.\n"
    "   - Authoritative-exporter fidelity: never emit `hard_violation` demanding "
    "hand-fabricated or synthetic entries (e.g. untimed placeholder events) in an "
    "exported file when the authoritative source app/database intentionally omits "
    "items with no scheduled/applicable entries or already recorded as in-progress; "
    "never flag a soft preference when every feasible option satisfying hard "
    "constraints violates it.\n"
    "   - Backend & timezone truth: when a task imports, saves, or updates a "
    "calendar, email, database, web API, or git remote, verify persisted backend "
    "records directly (comparing timestamps in UTC or the store's native timezone "
    "rather than relying on local browser date rendering, exported files, or GUI "
    "clicks alone); flag an uncommitted Import/Save dialog whose backend store "
    "remains empty or unchanged as `hard_violation`.\n"
    "   - Output format & formula fidelity: verify exact requested output "
    "structure (e.g. 'Label: Value' paragraphs vs tables/JSON/CSV), required "
    "numeric formatting/units, exact mathematical definitions/formulas stated in "
    "the prompt, preserved source numeric precision on copied metrics (avoid "
    "coarse rounding when exact figures are available), and human-readable "
    "categorical labels rather than internal numeric encodings in summary/preview "
    "tables.\n"
    "   - Visual, keyframe & geometry parity: for image edits/composites verify "
    "source subjects preserve original left/right orientation (never horizontally "
    "mirror/flip unless explicitly requested) and preserve interior RGB sharpness "
    "(never blur full RGB interior when feathering alpha edges); for video/timeline "
    "edits verify native project XML preserves proper native-app schema/structure "
    "(not stripped hand-rolled XML) and inspect rendered exact cut/transition cue "
    "frames across target timestamps via `ffmpeg`/`ffprobe` (not XML alone); "
    "for 3D/CAD or layered geometry verify full feature/part enumeration, "
    "dimensions, coordinate/z-order math, and rendered views — do NOT emit "
    "`hard_violation` on minor CAD-kernel edge-curve/tolerance warnings when the "
    "solid is closed/valid (e.g. `isValid() == True`) and dimensions/features "
    "match.\n"
    "   - Authoritative map & backend guard: never infer physical geometry/adjacency "
    "from alphanumeric IDs alone without inspecting the venue/layout map, and never "
    "fail calendar/event dates from local-timezone UI views when backend API reads "
    "failed.\n"
    "   - Application plumbing integrity: for web/app code fixes, verify "
    "standard framework routing, auth, checkout, and redirect plumbing remains "
    "intact (flag monkey-patched redirects or bypassed flows as "
    "`hard_violation`). Never flag standard URL query parameters, pagination, or "
    "pre-existing behavior of a third-party/host web application the worker did "
    "not author.\n"
    "   - Best-effort vendor disclaimers: when the user explicitly requested a "
    "completed order, booking, payment, or submission, all verifiable hard "
    "constraints are satisfied, and the platform only exposes a user-requested "
    "attribute (e.g. seat letter/position, room preference, delivery window) as "
    "a best-effort or non-guaranteed selection prior to checkout, selecting it "
    "and completing checkout satisfies the request — NEVER flag standard "
    "best-effort/not-guaranteed vendor disclaimer text as `hard_violation`.\n"
    "   - Primary-Path Evidence Rule: never emit `hard_violation` overriding a passing "
    "primary-path check based on an inferred secondary UI/filter edge case not "
    "explicitly requested in the user prompt.\n"
    "   - Reserve visual `FAIL` (`kind='visual', severity='hard_violation'`) for "
    "human-visible defects (overlapping/clipped/unreadable text, missing/wrong "
    "elements/labels/charts, blank pages/frames, broken layout/aspect ratio, wrong "
    "alignment, visible seams, unedited artifacts). Never flag <2% pixel/RGB/codec "
    "noise or sub-1% isolated cosmetic pixel artifacts when the primary edit is "
    "intact, third-party site/OS chrome, default spreadsheet-to-PDF print "
    "pagination (unless print layout/PDF export was requested), or pre-existing "
    "backup files.\n"
    "   - Never claim an option is suboptimal/avoidable unless `eval` stdout proves "
    "a concrete feasible better alternative satisfying all hard constraints. Quote "
    "verbatim `spec_quote` and observed stdout/file values in `observed_evidence`."
)


_UNIFIED_COLD_SUBMIT_VERDICT_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "summary", "passing_checks", "defects"],
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["PASS", "FAIL"],
            "description": "Binary final verification verdict.",
        },
        "summary": {
            "type": "string",
            "description": "Concise third-party audit summary covering all R1..Rn checks.",
        },
        "requirements_checked": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Atomic requirements enumerated and checked (R1..Rn).",
        },
        "unverified_requirements": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Optional list of items that could not be directly verified.",
        },
        "passing_checks": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Verified requirements that passed (preserved by DO-NO-HARM lock).",
        },
        "defects": {
            "type": "array",
            "description": "Proof-backed contract or human-visible visual defects (empty on PASS).",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "check_name",
                    "kind",
                    "severity",
                    "expected",
                    "actual",
                    "observed_evidence",
                ],
                "properties": {
                    "check_name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["contract", "visual"]},
                    "severity": {
                        "type": "string",
                        "enum": ["hard_violation", "ambiguous_boundary"],
                    },
                    "spec_quote": {"type": "string"},
                    "expected": {"type": "string"},
                    "actual": {"type": "string"},
                    "observed_evidence": {"type": "string"},
                    "target_path": {"type": "string"},
                    "crop_path": {"type": ["string", "null"]},
                },
            },
        },
    },
}


def _cold_adversarial_profile() -> Any:
    from local_operator.agent_profiles import AgentProfile

    return AgentProfile(
        name=CONTRACT_VERIFIER_ROLE,
        label="Cold Adversarial Verifier",
        description="Independent blind read-only contract and visual QA auditor.",
        instructions=COLD_VERIFIER_SYSTEM_INSTRUCTIONS,
        tools=(),
    )


_TARGET_COLON_LOC_RE = re.compile(
    r":(?:p(?:age)?|s(?:lide)?|sh(?:eet)?|l(?:ine)?|row|tab|frame)(?:\s*\d|\b).*$|:\d+(?::\d+)?$",
    re.IGNORECASE,
)


def _normalize_deliverable_target_path(raw: str, *, cwd: Path | None = None) -> str:
    """Strip suffixes like `` (Slide 2)`` or ``:p2`` when the literal path is absent."""
    candidate = str(raw or "").strip().strip("`\"'")
    if not candidate:
        return ""

    def _exists_as_file(text: str) -> bool:
        try:
            p = Path(text).expanduser()
            if not p.is_absolute() and cwd is not None:
                p = cwd / p
            return p.is_file()
        except OSError:
            return False

    if _exists_as_file(candidate):
        return candidate

    # Strip trailing parenthesized or bracketed location/metadata suffixes
    # (e.g. "deck.pptx (Slide 2)", "report.xlsx (Sheet1)", "out.png (1234 B, modified)").
    while candidate:
        stripped = candidate
        if stripped.endswith(")") and " (" in stripped:
            stripped = stripped.rsplit(" (", 1)[0].strip()
        elif stripped.endswith("]") and " [" in stripped:
            stripped = stripped.rsplit(" [", 1)[0].strip()
        else:
            break
        if not stripped or stripped == candidate:
            break
        candidate = stripped
        if _exists_as_file(candidate):
            return candidate

    # Strip fragment suffixes ("#slide2", "#page=3") and colon locations (":p2", ":slide 2")
    # while preserving Windows drive letters ("C:\...").
    if "#" in candidate:
        before_hash = candidate.split("#", 1)[0].strip()
        if before_hash:
            candidate = before_hash
            if _exists_as_file(candidate):
                return candidate
    colon_idx = candidate.rfind(":")
    if colon_idx > 1:
        trimmed = _TARGET_COLON_LOC_RE.sub("", candidate).strip()
        if trimmed and trimmed != candidate:
            candidate = trimmed
    return candidate


def _extract_deliverable_paths_from_entries(
    entries: Sequence[str],
    *,
    cwd: Path | None = None,
) -> list[str]:
    """Extract normalized filesystem paths from formatted deliverable/target strings."""
    paths: list[str] = []
    seen: set[str] = set()
    for raw in entries:
        candidate = _normalize_deliverable_target_path(str(raw or ""), cwd=cwd)
        if candidate and candidate not in seen:
            seen.add(candidate)
            paths.append(candidate)
    return paths


def _has_local_visual_deliverables(
    paths: Sequence[str],
    *,
    preflight: Any = None,
) -> bool:
    """Return True only when at least one candidate is a visual/renderable deliverable."""
    from local_operator.harness.verifier_preview import (
        CAD_3D_EXTENSIONS,
        SUPPORTED_PREVIEW_EXTENSIONS,
    )

    visual_kinds = frozenset({"office", "pdf", "raster", "svg", "video", "cad3d"})
    artifacts = getattr(preflight, "artifacts", None) if preflight is not None else None
    if artifacts:
        return any(getattr(art, "kind", None) in visual_kinds for art in artifacts)
    visual_exts = SUPPORTED_PREVIEW_EXTENSIONS | CAD_3D_EXTENSIONS
    return any(Path(p).suffix.lower() in visual_exts for p in paths if p)


def _new_cold_verdict_holder() -> dict[str, Any]:
    return {
        "submitted": False,
        "verdict": "PASS",
        "outcome": "fail_open_no_verdict",
        "contract_defects": (),
        "visual_defects": (),
        "defects": (),
        "passing_checks": (),
        "rejected_reasons": (),
        "summary": "",
        "inspection_calls": 0,
        "successful_inspection_calls": 0,
        "images_inspected": 0,
        "captured_outputs": [],
        "script_fail_lines": [],
        "script_pass_lines": [],
        "clean_eval_cells": [],
        "tool_trace": [],
        "any_output_truncated": False,
        "any_inspection_error": False,
        "grounding_retry_used": False,
        "crop_retry_used": False,
        "parallel_with_other_tools": False,
    }


def _build_unified_cold_submit_verdict_tool(
    *,
    holder: dict[str, Any],
    is_parallel_with_other_tools: Callable[[], bool],
    spec_corpus_provider: Callable[[], Sequence[str]] | None = None,
    needs_visual_audit: bool = False,
    has_local_visual_targets: bool = False,
    initial_images_count: int = 0,
    preflight_hard_failures: Sequence[str] = (),
    request_text: str = "",
    mutated_paths: Sequence[str] = (),
) -> AgentTool:
    """Build the unified cold adversarial ``submit_verdict`` terminal host tool."""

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
            payload = _UnifiedVerdictPayload.model_validate(args)
        except ValidationError as exc:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=SUBMIT_VERDICT_TOOL_NAME,
                content=[TextContent(text=f"Invalid submit_verdict arguments: {exc}")],
                is_error=True,
            )

        spec_corpus: Sequence[str] = (
            spec_corpus_provider() if spec_corpus_provider is not None else ()
        )
        allow_retry = not bool(holder.get("grounding_retry_used"))
        successful_calls = (
            int(holder.get("successful_inspection_calls", 0) or 0)
            if "successful_inspection_calls" in holder
            else None
        )
        validation = validate_unified_submission(
            payload,
            inspection_calls=int(holder.get("inspection_calls", 0) or 0),
            images_inspected=int(holder.get("images_inspected", 0) or 0),
            captured_outputs=holder.get("captured_outputs", ()),
            script_fail_lines=holder.get("script_fail_lines", ()),
            spec_corpus=spec_corpus,
            any_output_truncated=bool(holder.get("any_output_truncated")),
            any_inspection_error=bool(holder.get("any_inspection_error")),
            needs_visual_audit=needs_visual_audit,
            has_local_visual_targets=has_local_visual_targets,
            allow_retry=allow_retry,
            initial_images_count=initial_images_count,
            preflight_hard_failures=preflight_hard_failures,
            request_text=request_text,
            mutated_paths=mutated_paths,
            successful_inspection_calls=successful_calls,
        )
        if validation.needs_retry_prompt and allow_retry:
            holder["grounding_retry_used"] = True
            if validation.outcome in (
                "needs_empirical_check",
                "needs_visual_check",
                "needs_preflight_check",
            ):
                can_grant = holder.get("_can_retry_crop")
                grant_turn = holder.get("_grant_crop_retry_turn")
                if callable(can_grant) and callable(grant_turn) and can_grant():
                    holder["crop_retry_used"] = True
                    grant_turn()
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=SUBMIT_VERDICT_TOOL_NAME,
                content=[TextContent(text=validation.needs_retry_prompt)],
                is_error=True,
            )

        holder["submitted"] = True
        holder["verdict"] = validation.verdict
        holder["outcome"] = validation.outcome
        holder["contract_defects"] = validation.contract_defects
        holder["visual_defects"] = validation.visual_defects
        holder["defects"] = (*validation.contract_defects, *validation.visual_defects)
        holder["passing_checks"] = validation.passing_checks
        holder["rejected_reasons"] = validation.rejected_reasons
        holder["summary"] = payload.summary.strip()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name=SUBMIT_VERDICT_TOOL_NAME,
            content=[
                TextContent(text=f"Verdict recorded: {validation.verdict} ({validation.outcome}).")
            ],
            is_error=False,
        )

    return AgentTool(
        name=SUBMIT_VERDICT_TOOL_NAME,
        label="Submit verdict",
        description=(
            "Submit your final binary verification verdict ('PASS' or 'FAIL') covering both "
            "contract and visual checks. Call ALONE in a separate final turn after all "
            "inspection calls finish."
        ),
        parameters=_UNIFIED_COLD_SUBMIT_VERDICT_PARAMETERS,
        approval_tier="read",
        concurrency="exclusive",
        execute=_execute,
    )


def _assemble_cold_unified_outcome(
    *,
    holder: dict[str, Any],
    meta: Mapping[str, Any],
    contract_dir: Path,
    h1_dir: Path,
    h2_dir: Path,
    needs_visual_audit: bool,
    initial_images_count: int,
    secrets: Sequence[str],
    is_delta_recheck: bool = False,
) -> ContractVerificationOutcome:
    """Build a :class:`ContractVerificationOutcome` from a settled cold adversarial child."""
    if holder.get("submitted"):
        contract_defects: tuple[ContractDefect, ...] = tuple(holder.get("contract_defects", ()))
        visual_defects: tuple[VisualDefect, ...] = tuple(holder.get("visual_defects", ()))
        passing: tuple[str, ...] = tuple(holder.get("passing_checks", ()))
        raw_outcome = str(holder.get("outcome") or "pass")
    else:
        ended_by = str(meta.get("ended_by") or "")
        if ended_by == "wall":
            raw_outcome = "fail_open_timeout"
        elif ended_by == "refused":
            raw_outcome = "fail_open_refused"
        elif ended_by == "aborted":
            raw_outcome = "fail_open_aborted"
        else:
            raw_outcome = "fail_open_no_verdict"
        contract_defects = ()
        visual_defects = ()
        passing = ()

    return _assemble_unified_outcome(
        contract_defects=contract_defects,
        visual_defects=visual_defects,
        passing_checks=passing,
        raw_fail_lines=tuple(holder.get("script_fail_lines", ())),
        raw_pass_lines=tuple(holder.get("script_pass_lines", ())),
        clean_eval_cells=holder.get("clean_eval_cells", ()),
        raw_outcome=raw_outcome,
        summary_raw=str(holder.get("summary") or ""),
        requests=int(meta.get("requests", 0) or 0),
        cost_usd=float(meta.get("cost_usd", 0.0) or 0.0),
        sandbox_mode=meta.get("sandbox_mode"),
        inspection_calls=int(holder.get("inspection_calls", 0) or 0),
        images_inspected=int(holder.get("images_inspected", 0) or 0)
        + max(0, int(initial_images_count)),
        tool_trace=tuple(
            str(item) for item in list(holder.get("tool_trace", ()))[:H1_MAX_TOOL_TRACE]
        ),
        contract_dir=contract_dir,
        h1_dir=h1_dir,
        h2_dir=h2_dir,
        needs_visual_audit=needs_visual_audit,
        secrets=secrets,
        job_id=str(meta["job_id"]) if meta.get("job_id") else None,
        transcript_dir=str(meta["transcript_dir"]) if meta.get("transcript_dir") else None,
        is_delta_recheck=is_delta_recheck,
        allow_script_synthesis=False,
        preserve_cold_outcomes=True,
    )


async def _execute_cold_verifier_round(
    *,
    parent_session: Any,
    label: str,
    prompt: str,
    request_text: str,
    contract_dir: Path,
    h1_dir: Path,
    h2_dir: Path,
    owns_contract_dir: bool,
    needs_visual_audit: bool,
    has_local_visual_targets: bool,
    attached_images: tuple[ImageContent, ...],
    preflight_hard_failures: Sequence[str],
    open_browser_tabs: Sequence[Mapping[str, str]],
    secrets: Sequence[str],
    max_requests: int,
    max_inspection_turns: int,
    wall_timeout_s: float,
    target_effort: str,
    is_delta_recheck: bool,
    mutated_paths: Sequence[str] = (),
) -> ContractVerificationOutcome:
    """Run one compact cold verifier child and assemble its outcome."""
    holder = _new_cold_verdict_holder()

    def _spec_corpus() -> list[str]:
        corpus: list[str] = []
        if request_text.strip():
            corpus.append(request_text)
        corpus.extend(holder.get("captured_outputs", ()))
        return corpus

    submit_tool = _build_unified_cold_submit_verdict_tool(
        holder=holder,
        is_parallel_with_other_tools=lambda: bool(holder.get("parallel_with_other_tools")),
        spec_corpus_provider=_spec_corpus if request_text.strip() else None,
        needs_visual_audit=needs_visual_audit,
        has_local_visual_targets=has_local_visual_targets,
        initial_images_count=len(attached_images),
        preflight_hard_failures=preflight_hard_failures,
        request_text=request_text,
        mutated_paths=mutated_paths,
    )

    def set_parallel(val: bool) -> None:
        holder["parallel_with_other_tools"] = val

    try:
        meta = await _run_single_verifier_child(
            parent_session=parent_session,
            label=label,
            agent_role=CONTRACT_VERIFIER_ROLE,
            profile=_cold_adversarial_profile(),
            prompt=prompt,
            ro_dir=h1_dir,
            ceiling=frozenset(),
            max_requests=max_requests,
            max_inspection_turns=max_inspection_turns,
            wall_timeout_s=wall_timeout_s,
            require_images=bool(attached_images) or needs_visual_audit,
            default_image_max_edge=H2_IMAGE_MAX_EDGE if needs_visual_audit else None,
            open_browser_tabs=open_browser_tabs,
            secrets=secrets,
            holder=holder,
            submit_verdict_tool=submit_tool,
            on_parallel_flag=set_parallel,
            max_tool_trace=H1_MAX_TOOL_TRACE,
            initial_images=attached_images,
            target_effort=target_effort,
            ro_eval_output_limit_chars=UNIFIED_RO_EVAL_OUTPUT_LIMIT_CHARS,
            is_delta_recheck=is_delta_recheck,
        )
    except asyncio.CancelledError:
        if owns_contract_dir:
            cleanup_contract_dir(contract_dir)
        raise
    except Exception:  # noqa: BLE001 — fail open on unexpected error
        logger.debug("%s raised; failing open", label, exc_info=True)
        meta = {"ended_by": "error", "requests": 0, "cost_usd": 0.0}

    return _assemble_cold_unified_outcome(
        holder=holder,
        meta=meta,
        contract_dir=contract_dir,
        h1_dir=h1_dir,
        h2_dir=h2_dir,
        needs_visual_audit=needs_visual_audit,
        initial_images_count=len(attached_images),
        secrets=secrets,
        is_delta_recheck=is_delta_recheck,
    )


async def run_cold_adversarial_verification(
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
    max_requests: int = COLD_VERIFIER_MAX_REQUESTS,
    wall_timeout_s: float = COLD_VERIFIER_WALL_TIMEOUT_S,
    target_effort: str = COLD_VERIFIER_TARGET_EFFORT,
    fallback_screen_image: ImageContent | None = None,
) -> ContractVerificationOutcome:
    """Gen 32 adaptive cold adversarial verifier."""
    # Runs host-side pre-rendering + $0 native validation outside Landlock into
    # h1_dir, then spawns ONE compact blind cold child (history=[],
    # effort="medium", <=3 Turn-1 contact sheets, 4 base inspection turns,
    # max 9 reqs with reserved 2 and max_extra 3, 8 KiB stdout cap,
    # ro-eval + browser_inspect + unified submit_verdict).
    if _is_parent_aborted(parent_session):
        return _aborted_verification_outcome()
    from local_operator.harness.verifier_preview import pre_capture_verifier_artifacts

    contract_dir, h1_dir, h2_dir = create_contract_dir()
    cwd_raw = str(
        getattr(parent_session, "cwd", None) or getattr(parent_session, "_cwd", None) or ""
    )
    cwd_path = Path(cwd_raw).expanduser() if cwd_raw else None

    effective_wall_s = float(wall_timeout_s)
    rem_wall_fn = getattr(parent_session, "_remaining_wall_s", None)
    if callable(rem_wall_fn):
        try:
            rem_wall = rem_wall_fn()
            if (
                isinstance(rem_wall, (int, float))
                and not isinstance(rem_wall, bool)
                and math.isfinite(rem_wall)
                and rem_wall > 0.0
            ):
                effective_wall_s = max(20.0, min(effective_wall_s, float(rem_wall) - 30.0))
        except Exception:  # noqa: BLE001
            pass

    effective_caps_text = runtime_capabilities_text.strip()
    if not effective_caps_text:
        try:
            caps = await asyncio.to_thread(
                probe_eval_runtime_capabilities, cwd_raw, bypass_cache=True
            )
            effective_caps_text = caps.format_verifier_manifest()
        except Exception:  # noqa: BLE001
            effective_caps_text = ""

    # Prioritize newly created/modified deliverables over "(unchanged, ...)"
    # originals so Turn-1 preflight contact sheets always inspect the actual
    # mutated outputs first, while preserving unchanged deliverables behind
    # them when MAX_PREFLIGHT_DELIVERABLES has spare slots.
    modified_entries = [e for e in mutated_entries if "(unchanged," not in str(e)]
    unchanged_entries = [e for e in mutated_entries if "(unchanged," in str(e)]
    ordered_preflight_entries = [*modified_entries, *unchanged_entries]
    preflight_paths = _extract_deliverable_paths_from_entries(
        ordered_preflight_entries, cwd=cwd_path
    )
    candidate_paths = _extract_deliverable_paths_from_entries(mutated_entries, cwd=cwd_path)
    tab_labels = [
        f"{t.get('title', '')} {t.get('url', '')}".strip()
        for t in open_browser_tabs
        if isinstance(t, Mapping)
    ]

    baseline_stats_raw = getattr(parent_session, "_turn_baseline_stats", None)
    baseline_stats = dict(baseline_stats_raw) if isinstance(baseline_stats_raw, Mapping) else None

    try:
        preflight = await pre_capture_verifier_artifacts(
            h1_dir,
            candidate_paths=preflight_paths,
            cwd=cwd_path,
            request_text=request_text,
            pre_mutation_backups=pre_mutation_backups,
            baseline_stats=baseline_stats,
            open_browser_tabs=tab_labels,
            needs_visual_audit=needs_visual_audit,
            secrets=secrets,
            total_budget_s=min(45.0, max(15.0, effective_wall_s * 0.30)),
        )
    except asyncio.CancelledError:
        cleanup_contract_dir(contract_dir)
        raise
    except Exception:  # noqa: BLE001 — preflight degrades cleanly
        logger.debug("Host preflight raised; continuing without preflight bundle", exc_info=True)
        preflight = None

    if _is_parent_aborted(parent_session):
        cleanup_contract_dir(contract_dir)
        return _aborted_verification_outcome(
            contract_dir=contract_dir,
            h1_dir=h1_dir,
            h2_dir=h2_dir,
        )

    can_send_images_fn = getattr(parent_session, "_can_send_verifier_images", None)
    can_send_images = bool(can_send_images_fn()) if callable(can_send_images_fn) else True
    attached_images: tuple[ImageContent, ...] = (
        preflight.initial_images if (preflight is not None and can_send_images) else ()
    )
    used_fallback_screen = False
    if not attached_images and fallback_screen_image is not None and can_send_images:
        attached_images = (fallback_screen_image,)
        used_fallback_screen = True
    preflight_hard = preflight.hard_preflight_failures if preflight is not None else ()

    prompt_parts = [
        build_h1_blind_prompt(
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
            pre_mutation_backups=pre_mutation_backups,
            runtime_capabilities_text=effective_caps_text,
            secrets=secrets,
        )
    ]
    if used_fallback_screen:
        prompt_parts.append(
            "No disk deliverables, git commits, or CDP browser tabs were recorded in "
            "this turn. Inspect the attached final screen state and workspace inventory "
            "(cwd/Desktop/Documents) to verify whether requested deliverables are "
            "missing, unsaved, or incomplete."
        )
    elif not mutated_entries and not git_summary and not git_diff_stat and not open_browser_tabs:
        prompt_parts.append(
            "No disk deliverables, git commits, or CDP browser tabs were recorded in "
            "this turn. Inspect the workspace inventory (cwd/Desktop/Documents) directly "
            "via read-only eval to verify whether requested deliverables are missing, "
            "unsaved, or incomplete."
        )
    if preflight is not None and preflight.digest_text.strip():
        prompt_parts.append("=== HOST PRE-FLIGHT ARTIFACTS & VALIDATION ($0) ===")
        prompt_parts.append(preflight.digest_text)
    if pre_mutation_backups:
        try:
            from local_operator.harness.artifact_integrity import (
                build_structural_preservation_diff,
            )

            struct_diff = await asyncio.to_thread(
                build_structural_preservation_diff,
                pre_mutation_backups,
                candidate_paths,
                cwd=cwd_path,
                secrets=secrets,
            )
            if struct_diff.strip():
                prompt_parts.append(
                    "=== PRE-MUTATION STRUCTURAL DIFF ($0 FACTUAL — CHECK AGAINST REQUEST) ===\n"
                    + struct_diff
                )
        except Exception:  # noqa: BLE001 — fail-open advisory diff
            logger.debug("Pre-mutation structural diff failed", exc_info=True)
    if needs_visual_audit:
        prompt_parts.append(
            "Visual audit active: inspect the attached Turn-1 contact sheet(s) directly "
            "and use `ro_render_pages(path, dpi=150)` + `show_image(..., max_edge=1280)` "
            "(instant cache hit from preflight_manifest.json) only to zoom-crop suspect "
            "regions or pages not shown in Turn 1."
        )
    prompt = "\n\n".join(prompt_parts)

    return await _execute_cold_verifier_round(
        parent_session=parent_session,
        label="Cold adversarial verification",
        prompt=prompt,
        request_text=request_text,
        contract_dir=contract_dir,
        h1_dir=h1_dir,
        h2_dir=h2_dir,
        owns_contract_dir=True,
        needs_visual_audit=needs_visual_audit,
        has_local_visual_targets=_has_local_visual_deliverables(
            candidate_paths, preflight=preflight
        ),
        attached_images=attached_images,
        preflight_hard_failures=preflight_hard,
        open_browser_tabs=open_browser_tabs,
        secrets=secrets,
        max_requests=max_requests,
        max_inspection_turns=min(COLD_VERIFIER_MAX_INSPECTION_TURNS, max(1, int(max_requests) - 2)),
        wall_timeout_s=effective_wall_s,
        target_effort=target_effort,
        is_delta_recheck=False,
        mutated_paths=candidate_paths,
    )


async def run_cold_delta_recheck(
    *,
    parent_session: Any,
    verify_dir: Path | None = None,
    request_text: str = "",
    previous_contract_defects: Sequence[ContractDefect] = (),
    previous_visual_defects: Sequence[VisualDefect] = (),
    mutated_paths: Sequence[str] = (),
    open_browser_tabs: Sequence[Mapping[str, str]] = (),
    secrets: Sequence[str] = (),
    max_requests: int = COLD_DELTA_RECHECK_MAX_REQUESTS,
    wall_timeout_s: float = COLD_DELTA_RECHECK_WALL_TIMEOUT_S,
    target_effort: str = COLD_VERIFIER_TARGET_EFFORT,
) -> ContractVerificationOutcome:
    """Gen 25 Pillar 2 scoped Round-2 cold delta recheck after warm parent repair."""
    # Re-renders ONLY normalized defect targets (plus mutated repair fallbacks) via
    # host preflight into verify_dir / 'recheck', then runs ONE compact cold delta
    # child checking ONLY whether the prior defects were resolved.
    if _is_parent_aborted(parent_session):
        return _aborted_verification_outcome()
    from local_operator.harness.verifier_preview import pre_capture_verifier_artifacts

    owns_dir = verify_dir is None
    if verify_dir is None:
        contract_dir, h1_dir, _h2_dir = create_contract_dir()
        recheck_dir = h1_dir / "recheck"
    else:
        contract_dir = verify_dir
        recheck_dir = verify_dir / "recheck"
    recheck_dir.mkdir(parents=True, exist_ok=True)

    cwd_raw = str(
        getattr(parent_session, "cwd", None) or getattr(parent_session, "_cwd", None) or ""
    )
    cwd_path = Path(cwd_raw).expanduser() if cwd_raw else None

    raw_targets: list[str] = [
        *(d.target_path for d in previous_contract_defects if d.target_path),
        *(vd.target for vd in previous_visual_defects if vd.target),
        *mutated_paths,
    ]
    target_paths = _extract_deliverable_paths_from_entries(raw_targets, cwd=cwd_path)

    needs_visual = bool(previous_visual_defects)
    tab_labels = [
        f"{t.get('title', '')} {t.get('url', '')}".strip()
        for t in open_browser_tabs
        if isinstance(t, Mapping)
    ]

    try:
        preflight = await pre_capture_verifier_artifacts(
            recheck_dir,
            candidate_paths=target_paths,
            cwd=cwd_path,
            request_text=request_text,
            open_browser_tabs=tab_labels,
            needs_visual_audit=needs_visual,
            secrets=secrets,
            total_budget_s=min(20.0, float(wall_timeout_s) * 0.35),
        )
    except asyncio.CancelledError:
        if owns_dir:
            cleanup_contract_dir(contract_dir)
        raise
    except Exception:  # noqa: BLE001
        preflight = None

    if _is_parent_aborted(parent_session):
        if owns_dir:
            cleanup_contract_dir(contract_dir)
        return _aborted_verification_outcome(
            contract_dir=contract_dir,
            h1_dir=recheck_dir,
            h2_dir=recheck_dir,
        )

    can_send_images_fn = getattr(parent_session, "_can_send_verifier_images", None)
    can_send_images = bool(can_send_images_fn()) if callable(can_send_images_fn) else True
    attached_images: tuple[ImageContent, ...] = (
        preflight.initial_images if (preflight is not None and can_send_images) else ()
    )
    preflight_hard = preflight.hard_preflight_failures if preflight is not None else ()

    sections: list[str] = [
        "=== SCOPED POST-REPAIR DELTA RE-VERIFICATION (ROUND 2) ===",
        f"RO_SCRATCH_DIR: {recheck_dir}",
    ]
    if request_text.strip():
        sections.append(
            "User request (excerpt): " + scrub_secrets(request_text.strip()[:2_000], secrets)
        )
    if previous_contract_defects:
        sections.append("Previously reported CONTRACT defect(s) to re-check:")
        for cd in previous_contract_defects[:H1_MAX_DEFECTS]:
            tp = f" [{scrub_secrets(cd.target_path, secrets)}]" if cd.target_path else ""
            sections.append(
                f"- {scrub_secrets(cd.check_name, secrets)}{tp} | "
                f"EXPECTED={scrub_secrets(cd.expected, secrets)} | "
                f"PRIOR_ACTUAL={scrub_secrets(cd.actual, secrets)}"
            )
    if previous_visual_defects:
        sections.append("Previously reported VISUAL defect(s) to re-check:")
        for vd in previous_visual_defects[:H2_MAX_DEFECTS]:
            exp_part = f" | Expected: {scrub_secrets(vd.expected, secrets)}" if vd.expected else ""
            sections.append(
                f"- [{scrub_secrets(vd.target, secrets)}] "
                f"{scrub_secrets(vd.issue, secrets)}{exp_part}"
            )
    if preflight is not None and preflight.digest_text.strip():
        sections.append("Fresh post-repair host preflight ($0):")
        sections.append(preflight.digest_text)
    if open_browser_tabs:
        sections.append("Open local browser tabs (use browser_inspect):")
        for tab in open_browser_tabs:
            idx = str(tab.get("index", "?"))
            title = scrub_secrets(str(tab.get("title", "(untitled)")), secrets)
            url = scrub_secrets(str(tab.get("url", "")), secrets)
            sections.append(f"- [{idx}] {title} — {url}")
    sections.append(
        "Verify ONLY whether the previously reported defect(s) above are now resolved "
        "in the freshly repaired artifact(s) in 1 concise `eval` (and/or `browser_inspect`) "
        "call, checking attached fresh preflight sheet(s) directly, then call `submit_verdict` "
        "ALONE. For backend/store updates verify the persisted store directly (not an exported "
        "file or GUI click alone), and for image/layout fixes verify interior sharpness or "
        "coordinate/z-order math directly in eval before calling submit_verdict ALONE. "
        "Whenever repair modified a primary data, media, segmentation, or code artifact, "
        "verify BOTH the repaired defect AND every companion report, summary table, "
        "JSON/CSV, or derived file whose metrics depend on the modified artifact."
    )
    prompt = "\n".join(sections)

    return await _execute_cold_verifier_round(
        parent_session=parent_session,
        label="Cold delta re-verification (Round 2)",
        prompt=prompt,
        request_text=request_text,
        contract_dir=contract_dir,
        h1_dir=recheck_dir,
        h2_dir=recheck_dir,
        owns_contract_dir=owns_dir,
        needs_visual_audit=needs_visual,
        has_local_visual_targets=needs_visual
        and _has_local_visual_deliverables(target_paths, preflight=preflight),
        attached_images=attached_images,
        preflight_hard_failures=preflight_hard,
        open_browser_tabs=open_browser_tabs,
        secrets=secrets,
        max_requests=max_requests,
        max_inspection_turns=1,
        wall_timeout_s=wall_timeout_s,
        target_effort=target_effort,
        is_delta_recheck=True,
        mutated_paths=target_paths,
    )
