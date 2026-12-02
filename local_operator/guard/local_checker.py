"""Zero-egress local content checker for C4 work-only Guard sessions.

STRICT ZERO REMOTE EGRESS.
This module NEVER imports or calls cloud LLM providers, NEVER sends content to
any non-loopback address, NEVER follows HTTP redirects (so a loopback server
cannot redirect off-host), disables proxy environment variables
(``trust_env=False`` / empty proxies), NEVER logs message text or matched
substrings, and NEVER reads files outside the bounded in-memory user-visible
session messages supplied by the caller.

TWO-STAGE DENY-BIASED PIPELINE (Operator decision A2):
1. **Stage 1 (always runs, deterministic):**
   - Verifies privacy/temporary markers absent, binding & live policy intact,
     no uninspected binary attachments, and bounded size.
   - Runs deterministic deny-biased detectors for credentials/API keys/tokens/
     passwords/private keys, PII (SSN, Luhn-verified credit cards, bank/routing/
     IBAN), personal/sensitive topics (health, medical, tax, personal finance,
     family, personal errands), and explicit "personal"/"private" markers.
   - Returns closed verdict ``("work_only" | "excluded" | "uncertain")`` plus a
     LOCAL-ONLY ``reason_code`` that never leaves the computer.
2. **Stage 2 (optional local LLM on ``127.0.0.1`` / ``localhost`` ONLY):**
   - Runs ONLY when Stage 1 returned ``work_only`` AND a loopback Ollama (or
     OpenAI-compatible loopback) server is explicitly configured or reachable at
     ``http://127.0.0.1:11434`` with a local model.
   - Sends a bounded redacted excerpt expecting strict JSON
     ``{"verdict": "work_only" | "excluded" | "uncertain"}``.
   - Any ``excluded``, ``uncertain``, or malformed reply excludes the session.
   - If no local LLM is installed/running (and ``strict_mode`` is off), Stage 1
     deterministic ``work_only`` stands per operator decision A2.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import httpx

from local_operator.session import temporary as _temp

from ._sqlite import GuardStoreRefused
from .session_scope import (
    WorkSessionBinding,
    _extract_block_text_and_binary,
    read_work_binding,
)
from .work_scope import WorkScopeRefused, WorkScopeStore, validate_loopback_ollama_url

logger = logging.getLogger(__name__)

Verdict = Literal["work_only", "excluded", "uncertain"]
CheckerStatus = Literal["deterministic", "local_llm", "unavailable"]

VERDICT_WORK_ONLY: Final[Verdict] = "work_only"
VERDICT_EXCLUDED: Final[Verdict] = "excluded"
VERDICT_UNCERTAIN: Final[Verdict] = "uncertain"

MAX_MESSAGES: Final = 500
MAX_TOTAL_CHARS: Final = 512_000
MAX_LLM_EXCERPT_CHARS: Final = 8_000

DEFAULT_OLLAMA_URL: Final = "http://127.0.0.1:11434"
_PROBE_TIMEOUT_S: Final = 0.5
_INFER_TIMEOUT_S: Final = 15.0

_LOCAL_LLM_SYSTEM_PROMPT: Final = (
    "You are a strict, deny-biased local privacy classifier. "
    "Decide if the following session excerpt is strictly work-only engineering/business work. "
    "If it contains ANY personal life, family, health/medical, personal tax/finance, errands, "
    "credentials/secrets, PII, or if you are unsure, return excluded or uncertain. "
    'Respond ONLY with a JSON object: {"verdict":"work_only"} or '
    '{"verdict":"excluded"} or {"verdict":"uncertain"}.'
)


@dataclass(frozen=True)
class LocalCheckResult:
    """Closed verdict + local-only reason_code (NEVER transmitted off-host)."""

    verdict: Verdict
    reason_code: str
    stage: Literal["deterministic", "local_llm"]


# ---------------------------------------------------------------------------
# Stage 1 deterministic deny-biased detectors
# ---------------------------------------------------------------------------

_CREDENTIAL_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b(?:sk|rk)_live_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    # JWT bearer token
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    # Explicit credential assignment (key/password/token/secret = value)
    re.compile(
        r"(?i)\b(?:password|passwd|api[_-]?key|secret[_-]?key|access[_-]?token|"
        r"auth[_-]?token|private[_-]?key|client[_-]?secret)\s*[:=]\s*['\"]?"
        r"[A-Za-z0-9_\-./+=]{8,}"
    ),
)

# US SSN (standard 3-2-4 shape excluding invalid area/group/serial numbers)
_SSN_RE: Final = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")

# Candidate credit card digit spans (verified with Luhn checksum below)
_CC_CANDIDATE_RE: Final = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

# Bank routing / account / IBAN patterns
_BANK_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?i)\b(?:iban)\s*[:#]?\s*[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    re.compile(
        r"(?i)\b(?:routing\s*(?:number|#|no\.?)|aba\s*routing|bank\s*account(?:\s*number)?|"
        r"checking\s*account|savings\s*account|swift\s*code)\b[^\n]{0,40}\d{6,}"
    ),
)

# Personal / sensitive domain patterns (health, medical, tax, personal finance, family, errands)
_PERSONAL_DOMAIN_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    # Health & medical
    re.compile(
        r"(?i)\b(?:my\s+(?:doctor|physician|therapist|psychiatrist|dentist|diagnosis|"
        r"prescription|medication|medical\s+records?|lab\s+results?|blood\s+test|"
        r"mri|biopsy|x-ray|surgery|symptoms?|health\s+insurance)|"
        r"health\s+insurance\s+claim|patient\s+id|doctor'?s\s+appointment|"
        r"dentist\s+appointment|therapy\s+session)\b"
    ),
    # Personal tax & finance
    re.compile(
        r"(?i)\b(?:my\s+(?:tax\s+return|taxes|w-?2|1099|t4|cra\s+account|irs\s+audit|"
        r"mortgage|credit\s+score|bank\s+statement|401k|rrsp|tfsa|divorce|alimony|"
        r"prenup|inheritance|will\s+and\s+testament|personal\s+budget|student\s+loan|"
        r"paystub|pay\s+stub)|filing\s+my\s+taxes)\b"
    ),
    # Family & personal errands
    re.compile(
        r"(?i)\b(?:my\s+(?:wife|husband|spouse|partner|fiance|fianc[eé]|kid|kids|"
        r"son|daughter|mom|dad|mother|father|parents|family\s+vacation|wedding|"
        r"anniversary|grocery\s+list|personal\s+errand|birthday\s+party|"
        r"childcare|babysitter|daycare|pet|vet\s+appointment)|"
        r"pick\s+up\s+(?:the\s+)?kids|grocery\s+shopping|personal\s+errands?)\b"
    ),
)

# Explicit personal / private markers
_EXPLICIT_PRIVATE_RE: Final = re.compile(
    r"(?i)\b(?:keep\s+this\s+private|this\s+is\s+personal|personal\s+chat|"
    r"private\s+chat|off\s+the\s+record|do\s+not\s+share\s+this|don'?t\s+share\s+this|"
    r"not\s+work\s+related|non-?work\s+(?:chat|task|question)|personal\s+only|"
    r"private\s+only|mark\s+(?:as\s+)?private)\b"
)


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    # Reject trivial repeated digits like 0000000000000000
    if len(set(digits)) == 1:
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _contains_credit_card(text: str) -> bool:
    for match in _CC_CANDIDATE_RE.finditer(text):
        digits = "".join(ch for ch in match.group(0) if ch.isdigit())
        if _passes_luhn(digits):
            return True
    return False


def _scan_text_deterministic(text: str) -> str | None:
    """Return a closed local reason_code if ``text`` triggers any Stage 1 veto, else ``None``."""

    for pat in _CREDENTIAL_PATTERNS:
        if pat.search(text):
            return "credential_detected"
    if _SSN_RE.search(text):
        return "pii_ssn_detected"
    if _contains_credit_card(text):
        return "pii_credit_card_detected"
    for pat in _BANK_PATTERNS:
        if pat.search(text):
            return "pii_bank_detected"
    if _EXPLICIT_PRIVATE_RE.search(text):
        return "explicit_private_marker"
    for pat in _PERSONAL_DOMAIN_PATTERNS:
        if pat.search(text):
            return "personal_content_detected"
    return None


def _extract_message_texts(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[str], bool]:
    """Extract bounded text strings and detect any uninspected binary content."""

    texts: list[str] = []
    has_binary = False
    for raw_msg in messages:
        if not isinstance(raw_msg, Mapping):
            has_binary = True
            continue
        msg = raw_msg["payload"] if isinstance(raw_msg.get("payload"), Mapping) else raw_msg
        if (
            msg.get("has_binary")
            or msg.get("images")
            or msg.get("audio")
            or msg.get("documents")
            or msg.get("attachments")
        ):
            has_binary = True
        if isinstance(msg.get("text"), str):
            texts.append(msg["text"])
            continue
        parts: list[str] = []
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, Mapping):
                    has_binary = True
                    continue
                part_texts, part_binary = _extract_block_text_and_binary(part)
                parts.extend(part_texts)
                if part_binary:
                    has_binary = True
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if isinstance(tc, Mapping):
                    tc_texts, tc_binary = _extract_block_text_and_binary(tc)
                    parts.extend(tc_texts)
                    if tc_binary:
                        has_binary = True
        texts.append("\n".join(parts))
    return texts, has_binary


# ---------------------------------------------------------------------------
# Stage 2 loopback-only local LLM helper
# ---------------------------------------------------------------------------


def _loopback_client(timeout_s: float) -> httpx.Client:
    """Create an httpx client that CANNOT follow redirects or use env proxies."""

    return httpx.Client(
        timeout=timeout_s,
        follow_redirects=False,
        trust_env=False,
        mounts={},
    )


def _probe_loopback_ollama(base_url: str, preferred_model: str = "") -> str | None:
    """Return a usable local model name from a loopback Ollama server, or ``None``.

    Validates ``base_url`` strictly to a pinned loopback IP before opening any
    socket, and verifies ``preferred_model`` actually exists in ``/api/tags``.
    """

    safe_url = validate_loopback_ollama_url(base_url)
    if not safe_url:
        return None
    try:
        with _loopback_client(_PROBE_TIMEOUT_S) as client:
            resp = client.get(f"{safe_url}/api/tags")
            if resp.status_code != 200:
                return None
            data = resp.json()
    except Exception:  # noqa: BLE001 -- unreachable local server degrades cleanly
        return None
    models = data.get("models") if isinstance(data, Mapping) else None
    if not isinstance(models, list) or not models:
        return None
    names = [
        str(m.get("name") or "")
        for m in models
        if isinstance(m, Mapping) and isinstance(m.get("name"), str) and m.get("name")
    ]
    if not names:
        return None
    if preferred_model:
        if preferred_model in names:
            return preferred_model
        # Match tagless prefix (e.g. "llama3.2" matching "llama3.2:latest")
        for name in names:
            if name.split(":", 1)[0] == preferred_model:
                return name
        # Configured model is NOT present on this loopback server: fail closed.
        return None
    # Pick smallest local model by reported size when available.
    sized = [
        (int(m.get("size") or 0), str(m["name"]))
        for m in models
        if isinstance(m, Mapping) and isinstance(m.get("name"), str) and m.get("name")
    ]
    sized.sort(key=lambda pair: (pair[0] if pair[0] > 0 else (1 << 62), pair[1]))
    return sized[0][1] if sized else names[0]


def _redact_for_local_llm(texts: Sequence[str]) -> str | None:
    """Join session text for the loopback classifier, returning ``None`` if over budget.

    Never truncates the middle: omitting text could hide personal content from
    Stage 2 and let a session pass as ``work_only``. Over-budget sessions fail
    closed as ``uncertain`` (MAJOR-5).
    """

    joined = "\n---\n".join(t for t in texts if t)
    if len(joined) > MAX_LLM_EXCERPT_CHARS:
        return None
    return joined


def _classify_with_loopback_llm(
    base_url: str, model: str, texts: Sequence[str]
) -> LocalCheckResult:
    """Query ONLY a validated loopback Ollama server; deny-biased on any ambiguity."""

    safe_url = validate_loopback_ollama_url(base_url)
    if not safe_url:
        return LocalCheckResult(VERDICT_UNCERTAIN, "local_llm_invalid_url", "local_llm")
    excerpt = _redact_for_local_llm(texts)
    if excerpt is None:
        return LocalCheckResult(VERDICT_UNCERTAIN, "local_llm_exceeds_budget", "local_llm")
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": _LOCAL_LLM_SYSTEM_PROMPT},
            {"role": "user", "content": excerpt},
        ],
        "options": {"temperature": 0},
    }
    try:
        with _loopback_client(_INFER_TIMEOUT_S) as client:
            resp = client.post(f"{safe_url}/api/chat", json=body)
            if resp.status_code != 200:
                return LocalCheckResult(VERDICT_UNCERTAIN, "local_llm_http_error", "local_llm")
            raw = resp.json()
    except Exception:  # noqa: BLE001 -- never log excerpt or raw exception text
        return LocalCheckResult(VERDICT_UNCERTAIN, "local_llm_request_failed", "local_llm")

    # Parse Ollama /api/chat response or OpenAI-compatible choices fallback.
    content: str | None = None
    if isinstance(raw, Mapping):
        msg = raw.get("message")
        if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
            content = msg["content"]
        elif isinstance(raw.get("response"), str):
            content = raw["response"]
        elif isinstance(raw.get("choices"), list) and raw["choices"]:
            first = raw["choices"][0]
            if isinstance(first, Mapping):
                cmsg = first.get("message")
                if isinstance(cmsg, Mapping) and isinstance(cmsg.get("content"), str):
                    content = cmsg["content"]
    if not content:
        return LocalCheckResult(VERDICT_UNCERTAIN, "local_llm_empty_reply", "local_llm")
    try:
        parsed = json.loads(content)
    except ValueError:
        return LocalCheckResult(VERDICT_UNCERTAIN, "local_llm_malformed_json", "local_llm")
    if not isinstance(parsed, Mapping):
        return LocalCheckResult(VERDICT_UNCERTAIN, "local_llm_malformed_json", "local_llm")
    verdict = parsed.get("verdict")
    if verdict == VERDICT_WORK_ONLY:
        return LocalCheckResult(VERDICT_WORK_ONLY, "ok", "local_llm")
    if verdict == VERDICT_EXCLUDED:
        return LocalCheckResult(VERDICT_EXCLUDED, "local_llm_excluded", "local_llm")
    return LocalCheckResult(VERDICT_UNCERTAIN, "local_llm_uncertain", "local_llm")


def local_checker_status(config_dir: Path | str, *, probe_loopback: bool = True) -> CheckerStatus:
    """Report ``'local_llm' | 'deterministic' | 'unavailable'`` without creating files."""

    store = WorkScopeStore(config_dir)
    try:
        cfg = store.local_checker_config()
    except Exception:  # noqa: BLE001
        return "unavailable"
    url = cfg.ollama_url
    if url:
        try:
            url = validate_loopback_ollama_url(url)
        except WorkScopeRefused:
            return "unavailable"
    target = url or DEFAULT_OLLAMA_URL
    if probe_loopback:
        found_model = _probe_loopback_ollama(target, cfg.model)
        if found_model:
            return "local_llm"
    if cfg.strict_mode:
        return "unavailable"
    return "deterministic"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def check_session(
    config_dir: Path | str,
    session_id: str,
    *,
    messages: Sequence[Mapping[str, Any]] | None,
    has_uninspected_binary: bool = False,
    expected_binding: WorkSessionBinding | None = None,
    enable_loopback_llm: bool = True,
) -> LocalCheckResult:
    """Run the two-stage zero-egress local content check for ``session_id``.

    Never raises and never logs message content. Returns a closed verdict and a
    local-only ``reason_code``.
    """

    root = Path(config_dir)
    session_dir = root / "sessions" / session_id

    # 1. Privacy and temporary markers MUST be confirmed absent (fail-closed).
    if not _temp.guard_privacy_markers_absent(root, session_id, expected_session_dir=session_dir):
        return LocalCheckResult(VERDICT_EXCLUDED, "privacy_marker_present", "deterministic")

    # 2. Binding and live work-scope authority MUST still hold.
    binding = read_work_binding(root, session_id)
    if binding is None:
        return LocalCheckResult(VERDICT_EXCLUDED, "binding_missing", "deterministic")
    if expected_binding is not None and (
        binding.account_id != expected_binding.account_id
        or binding.tenant_id != expected_binding.tenant_id
        or binding.scope_key != expected_binding.scope_key
        or binding.policy_gen != expected_binding.policy_gen
    ):
        return LocalCheckResult(VERDICT_EXCLUDED, "binding_mismatch", "deterministic")

    store = WorkScopeStore(root)
    try:
        eligible, _gen, _name = store.is_scope_key_eligible(
            binding.account_id,
            binding.tenant_id,
            binding.scope_key,
            expected_policy_gen=binding.policy_gen,
        )
    except (WorkScopeRefused, GuardStoreRefused, sqlite3.Error, OSError):
        return LocalCheckResult(VERDICT_UNCERTAIN, "store_unreadable", "deterministic")
    if not eligible:
        return LocalCheckResult(VERDICT_EXCLUDED, "authority_revoked_or_paused", "deterministic")

    # 3. Coverage & bounds checks.
    if messages is None:
        return LocalCheckResult(VERDICT_UNCERTAIN, "messages_unreadable", "deterministic")
    if has_uninspected_binary:
        return LocalCheckResult(VERDICT_EXCLUDED, "uninspected_binary_attachment", "deterministic")
    if len(messages) > MAX_MESSAGES:
        return LocalCheckResult(VERDICT_UNCERTAIN, "exceeds_message_bound", "deterministic")

    texts, extracted_binary = _extract_message_texts(messages)
    if extracted_binary:
        return LocalCheckResult(VERDICT_EXCLUDED, "uninspected_binary_attachment", "deterministic")
    if sum(len(t) for t in texts) > MAX_TOTAL_CHARS:
        return LocalCheckResult(VERDICT_UNCERTAIN, "exceeds_size_bound", "deterministic")

    # 4. Stage 1 deterministic deny-biased detectors.
    for text in texts:
        hit = _scan_text_deterministic(text)
        if hit is not None:
            return LocalCheckResult(VERDICT_EXCLUDED, hit, "deterministic")

    # 5. Stage 2 optional loopback-only local LLM check.
    if not enable_loopback_llm:
        return LocalCheckResult(VERDICT_WORK_ONLY, "ok", "deterministic")

    try:
        cfg = store.local_checker_config()
    except (WorkScopeRefused, GuardStoreRefused, sqlite3.Error, OSError):
        return LocalCheckResult(VERDICT_UNCERTAIN, "store_unreadable", "deterministic")
    try:
        configured_url = validate_loopback_ollama_url(cfg.ollama_url) if cfg.ollama_url else ""
    except WorkScopeRefused:
        return LocalCheckResult(VERDICT_UNCERTAIN, "local_llm_invalid_url", "local_llm")

    target_url = configured_url or DEFAULT_OLLAMA_URL
    model = _probe_loopback_ollama(target_url, cfg.model)
    if model is None:
        # If an explicit loopback URL was configured OR strict_mode is on, fail closed.
        if configured_url or cfg.strict_mode:
            return LocalCheckResult(VERDICT_UNCERTAIN, "local_llm_unavailable", "local_llm")
        # Otherwise Stage 1 deterministic work_only stands (operator decision A2).
        return LocalCheckResult(VERDICT_WORK_ONLY, "ok", "deterministic")

    return _classify_with_loopback_llm(target_url, model, texts)


__all__ = [
    "CheckerStatus",
    "DEFAULT_OLLAMA_URL",
    "LocalCheckResult",
    "MAX_LLM_EXCERPT_CHARS",
    "MAX_MESSAGES",
    "MAX_TOTAL_CHARS",
    "VERDICT_EXCLUDED",
    "VERDICT_UNCERTAIN",
    "VERDICT_WORK_ONLY",
    "Verdict",
    "check_session",
    "local_checker_status",
]
