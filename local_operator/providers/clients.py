"""httpx wire clients streaming provider SSE into harness ``StreamEvent``s.

Four clients over the harness contract:

- :class:`OpenAICompatClient` — ``{base}/chat/completions`` (covers openai,
  openrouter, deepseek, kimi, alibaba, mistral, xai, ollama, radient).
- :class:`AnthropicClient` — ``/v1/messages`` with cache-control breakpoints
  on system blocks.
- :class:`GoogleClient` — ``generateContent`` / ``streamGenerateContent``
  (minimal).
- :class:`MockClient`` — deterministic canned events for ``--hosting test``.

All accept an injected ``httpx.AsyncClient`` so tests can use
``httpx.MockTransport`` without touching the network. Error mapping raises
:class:`~local_operator.providers.failover.ProviderError` with status/
retryable/auth flags for the failover layer.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import email.utils
import functools
import hashlib
import json
import logging
import math
import os
import re
import time
import unicodedata
import urllib.parse
import uuid
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from datetime import timezone
from itertools import groupby
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, runtime_checkable

import httpx

from local_operator.ansi import sanitize_prompt_line
from local_operator.clients.radient_attribution import radient_client_headers
from local_operator.compaction.thresholds import (
    CompactionSettings,
    resolve_threshold_percent,
)
from local_operator.compaction.tokens import (
    document_render_excess,
    estimate_messages_tokens,
)
from local_operator.env import DEFAULT_RADIENT_API_BASE_URL
from local_operator.harness.types import (
    AgentTool,
    AudioContent,
    ChatRequest,
    DocumentContent,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamProseEndEvent,
    StreamReasoningDelta,
    StreamStartEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolCall,
    Usage,
)
from local_operator.incidents import CONTEXT_LENGTH_MARKERS
from local_operator.model import tariff
from local_operator.model.ids import (
    _strip_gemini_segment,
    gemini_model_version,
    is_gemini_2_5_or_later,
    is_gemini_3_or_later,
    is_gemini_4_or_later,
    is_gemini_model,
    openai_developer_instructions_model,
)
from local_operator.model.speed import (
    DIALECT_ANTHROPIC_SPEED,
    DIALECT_SERVICE_TIER,
    FastModeSupport,
    fast_mode_support,
)
from local_operator.providers.account_affinity import (
    record_inline_ui_wire_receipt,
    set_wire_hint,
)
from local_operator.providers.context import bind_native_context
from local_operator.providers.documents import (
    DocumentBudget,
    DocumentForm,
    document_budget_for_messages,
    document_budget_for_request,
    document_form,
    document_native_ok,
    document_text_cap,
    fallback_document_text,
)
from local_operator.providers.failover import (
    RADIENT_PROMO_BILLING_CODES,
    RADIENT_PROMO_ERROR_CODES,
    ProviderError,
    extract_radient_promo_code,
    is_radient_provider,
    is_successful_terminal,
)
from local_operator.providers.image_rejection import stream_with_rejected_image_retry
from local_operator.providers.openrouter_attribution import is_openrouter_url
from local_operator.providers.openrouter_attribution import (
    openrouter_attribution_headers as openrouter_attribution_headers,
)
from local_operator.providers.replay import (
    REASONING_ECHO_PLACEHOLDER,
    credential_scope,
    native_payload,
    reasoning_echo_placeholder_tokens,
    replay_items,
)
from local_operator.providers.tool_markup import ToolMarkupFilter
from local_operator.stt import audio as stt_audio

if TYPE_CHECKING:
    from local_operator.providers.auth_store import OAuthAccess
    from local_operator.providers.codex_funding import CodexFunding, CreditHistory


#: "no payload supplied" — distinct from ``None``, which is the legitimate
#: result of a non-JSON body. Lets the two extractors share one parse when the
#: caller has it and still stand alone when it does not.
_UNSET: Any = object()

#: Config/transport problems go to the LOG, never the terminal: this module runs
#: under a full-screen TUI that owns stderr.
logger = logging.getLogger("local_operator.providers.clients")


@runtime_checkable
class WireClient(Protocol):
    """The one method the harness needs from a provider client."""

    def stream(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream one completion. Raises :class:`ProviderError` on failure.

        ``oauth_access`` carries the resolved credential record (kind,
        account/org identity) so OAuth bearers can take provider-specific
        headers/routes that a bare API key must not. Declared without ``async``
        because implementations are async generators: callers get the iterator
        from the bare call and drive it with ``async for``, never ``await``.
        """
        ...  # pragma: no cover


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


# A resource envelope, not a tokenizer: o200k_base contains a token spelling
# 128 ASCII spaces. Smaller byte/token ratios would reject legitimate output.
# Other tokenizers may differ; this deliberately generous policy bounds retained
# generated output without claiming exact universal token-budget enforcement.
STREAM_OUTPUT_BYTES_PER_TOKEN = 128


class StreamOutputEnvelopeExceeded(ProviderError):
    """A provider kept generating beyond this attempt's local resource envelope."""

    def __init__(self, limit: int) -> None:
        super().__init__(
            None,
            f"Provider stream exceeded the local output resource envelope ({limit:,} bytes). "
            "This response was stopped before its pending tool calls could run.",
            kind="unknown",
            retryable=False,
            fail_closed=True,
        )


class _StreamOutputEnvelope:
    """Charge decoded UTF-8 output BEFORE retaining or forwarding each delta.

    Each provider attempt owns one counter shared by prose, reasoning, refusal
    and every tool call. It follows the actual clamped wire ask, not the model's
    advertised capability. Codex omits that wire field, so its effective request
    policy supplies the local budget instead. A larger explicit ask remains
    larger; no tool-specific size limit or elapsed-time cutoff is introduced.
    """

    def __init__(self, max_tokens: int) -> None:
        self.limit = max_tokens * STREAM_OUTPUT_BYTES_PER_TOKEN
        self.bytes = 0

    def check(self, size: int) -> None:
        if size > self.limit:
            raise StreamOutputEnvelopeExceeded(self.limit)

    def charge(self, delta: str) -> None:
        size = self.bytes + len(delta.encode("utf-8", errors="surrogatepass"))
        self.check(size)
        self.bytes = size


def _responses_output_bytes(items: Sequence[Mapping[str, Any]]) -> int:
    """Measure a replay snapshot separately: it repeats deltas, not new output."""
    size = 0
    for item in items:
        if item.get("type") == "function_call":
            size += len(str(item.get("arguments") or "").encode("utf-8"))
            size += len(str(item.get("name") or "").encode("utf-8"))
        for part in [*(item.get("content") or []), *(item.get("summary") or [])]:
            if isinstance(part, Mapping):
                size += len(str(part.get("text") or "").encode("utf-8"))
                # Snapshot-only compatible streams carry refusal under its own
                # field, not text; repeated snapshots remain separate from deltas.
                size += len(str(part.get("refusal") or "").encode("utf-8"))
    return size


def _error_payload(response: httpx.Response) -> Any:
    """The parsed error body, or ``None`` when it is not JSON.

    A single-element LIST is unwrapped: google's ``streamGenerateContent``
    answers a pre-stream failure with ``[{"error": {...}}]``, and the mapping-only
    extractor read straight past it to ``response.text``.
    """
    try:
        payload = response.json()
    except ValueError:
        return None
    if isinstance(payload, list) and len(payload) == 1:
        return payload[0]
    return payload


def _first_text(*candidates: Any) -> str:
    """The first candidate that is a non-blank string."""
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return ""


def _usage_token(raw_usage: Mapping[str, Any], *names: str) -> int:
    """Return the first provider token counter present under ``names``.

    OpenAI-compatible describes a transport, not a shared usage schema. Kimi and
    DeepSeek put cache hits directly on ``usage`` while OpenAI, xAI, Mistral,
    Z.AI, Alibaba, and OpenRouter use ``prompt_tokens_details.cached_tokens``.
    Normalizing the aliases at the wire boundary keeps analytics and pricing from
    silently charging a cache hit at the full input rate.
    """
    for name in names:
        value = raw_usage.get(name)
        if value is not None and not isinstance(value, bool):
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                # A malformed optional detail must not abort an otherwise valid
                # stream; treating it as absent preserves the authoritative totals.
                continue
    return 0


def _stream_id(value: Any) -> str | None:
    """Normalize a provider's native turn id for ``StreamStartEvent``.

    An external runtime commits this value as no-replay proof, so the only
    honest answers are a non-empty string or ``None``. A blank or whitespace-
    only id is coerced to ``None`` rather than forwarded: a consumer that sees
    an empty string cannot tell "the provider gave no id" from "the provider
    gave one and it was lost", and the first must fail closed as indeterminate.
    """
    if not isinstance(value, str):
        return None
    trimmed = value.strip()
    return trimmed or None


def _native_stream_start(
    request: ChatRequest,
    response_id: str,
    *,
    cache_miss_type: str | None = None,
    cache_missed_tokens: int = 0,
) -> StreamStartEvent:
    event = StreamStartEvent(
        response_id=response_id,
        cache_miss_type=cache_miss_type,
        cache_missed_tokens=cache_missed_tokens,
    )
    # Failover may change the wire selector without changing the display
    # model. Do not put a native response ID in that display model's namespace.
    event._native_selector = (request.model.provider, request.model.model_id)
    return event


#: Longest provider display name we will carry back as a cache pin.
#:
#: OpenRouter's own names are short ("Google AI Studio" is 16 characters, the
#: longest in the 106-provider list sits well under 30), so 64 is roughly 2x
#: headroom for a rename rather than a tight fit. The bound exists because the
#: value is provider-controlled text that this harness stores per conversation
#: and then sends BACK as `provider.order` on every subsequent request: an
#: unbounded string rides in front of a cached prefix forever, for a field
#: whose only legitimate content is a short label.
_MAX_SERVED_PROVIDER_CHARS = 64


def _bounded_wire_label(value: Any, limit: int) -> str | None:
    """The ONE gate for a provider-controlled label carried off the wire.

    Two things are refused outright -- leading/trailing whitespace is dropped
    first, then an empty or over-length result and any control character are
    rejected -- and everything else is passed through unchanged. (The earlier
    "byte-for-byte" wording promised more than the code did: ``str.strip``
    removes surrounding whitespace on the way in. Nothing else is rewritten, and
    that is the property worth keeping — no case folding and no truncation,
    because either would invent a label the provider never reported.) Length and
    control characters are the two things a hostile or broken upstream can use
    to poison downstream state, so those are refusals.

    Shared by ``_served_provider_name`` and ``_served_model_slug`` so the two
    cannot drift: they are the same discipline with different bounds.
    """
    if not isinstance(value, str):
        return None
    trimmed = value.strip()
    if not trimmed or len(trimmed) > limit:
        return None
    # ``Cc`` covers NUL, ESC, both newline forms and the C1 8-bit range.
    if any(unicodedata.category(char) == "Cc" for char in trimmed):
        return None
    return trimmed


def _served_provider_name(value: Any) -> str | None:
    """Validate the host name an aggregator reports, or refuse it.

    Review round 1, major-2. The previous form accepted any non-empty string,
    which meant a hostile or broken upstream could put arbitrary text into
    ``StreamEndEvent.served_provider`` and, through the session's pin, into
    every later request body.

    NOT normalised, deliberately — the display name is what an ``order`` entry
    accepts and slug-normalising it is wrong for 13 of 106 providers (``Z.AI``
    is ``z-ai``). So this is a gate, never a transform: a name either comes
    back byte-for-byte or is refused outright and the conversation simply does
    not pin this turn (degrading to today's default routing, which is the same
    failure mode as an unrecognised pin).

    Control characters are refused rather than stripped for the same reason:
    stripping would invent a name the host never reported and pin to it. The
    repo already refuses to trust provider-supplied text elsewhere (see
    ``_attributed_relay_message`` and its hostile-``provider_name`` tests).

    The gate itself is ``_bounded_wire_label``, shared with
    ``_served_model_slug``: one discipline, two bounds.
    """
    return _bounded_wire_label(value, _MAX_SERVED_PROVIDER_CHARS)


#: Longest upstream model slug we will carry as served-model provenance.
#:
#: Longer than ``_MAX_SERVED_PROVIDER_CHARS`` on purpose: a provider display name
#: is a short label ("Google AI Studio"), while a model slug carries an org
#: prefix plus a checkpoint suffix (``deepseek-ai/DeepSeek-V4.1-Flash-1017`` is
#: 33, ``meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8`` is 49) and vendor
#: revisions keep lengthening it. 128 is >2x the longest slug observed in the
#: provider listings, which is headroom for a rename rather than a tight fit.
_MAX_SERVED_MODEL_CHARS = 128


def _served_model_slug(value: Any) -> str | None:
    """Validate the model slug a provider says actually served this turn.

    The served model and the requested one are DIFFERENT FACTS: the request
    carries the route this harness chose (``radient/auto``), and an aggregator may
    answer that route with any family. Only the provider's own stream names what
    answered, which is why this is read off the wire verbatim and never derived
    from ``model_id`` -- deriving it would silently answer the incident question
    ("which family actually served this?") with the thing it is asking about.

    Stored per call, so the same gate as ``_served_provider_name`` applies: this
    is provider-controlled text that a ledger keeps. It does NOT ride in a
    request body (unlike the provider name, which is re-sent as ``provider.order``),
    so the bound here guards the record rather than the wire.
    """
    return _bounded_wire_label(value, _MAX_SERVED_MODEL_CHARS)


def _reported_token_count(raw: Mapping[str, Any], key: str) -> bool:
    """A missing or malformed counter is not an explicitly reported zero."""
    value = raw.get(key)
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _metered_success(usage: Usage, stop_reason: str, error: str | None) -> bool:
    """Keep partial counters as usage, but never treat them as proof of a draw."""
    return (
        is_successful_terminal(stop_reason, error)
        and usage._token_counts_reported is True
        and (usage.input_tokens > 0 or usage.output_tokens > 0)
    )


def _parse_reasoning_tokens(details: Any) -> tuple[int, bool]:
    """Extract ``reasoning_tokens`` while preserving explicit zero vs absent.

    Returns ``(tokens, reported)``. Missing, ``None``, booleans, non-integers,
    and negative counts are rejected as unreported ``(0, False)`` so callers
    never mistake absent or malformed telemetry for a measured zero.
    """
    if not isinstance(details, Mapping):
        return 0, False
    if not _reported_token_count(details, "reasoning_tokens"):
        return 0, False
    return int(details["reasoning_tokens"]), True


def _compat_cache_usage(raw_usage: Mapping[str, Any]) -> tuple[int | None, int]:
    """Normalize counters without mistaking an absent or malformed hit for zero."""
    details = raw_usage.get("prompt_tokens_details") or {}
    if not isinstance(details, Mapping):
        details = {}
    if "cached_tokens" in details:
        # An explicitly reported standard field takes precedence over aliases,
        # including an invalid one: a stray alias cannot repair a broken receipt.
        candidates = (details["cached_tokens"],)
    else:
        candidates = (raw_usage.get("cached_tokens"), raw_usage.get("prompt_cache_hit_tokens"))
    cache_read = None
    for value in candidates:
        if value is None or isinstance(value, bool):
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if parsed >= 0 and (not isinstance(value, float) or value == parsed):
            cache_read = parsed
            break
    return cache_read, _usage_token(details, "cache_write_tokens")


def _openai_service_tier_receipt(
    request: ChatRequest, url: str, tier: Any, input_tokens: int | None = None
) -> Literal["default", "fast", "unknown"] | None:
    """Capture terminal tier only on actual first-party OpenAI routes.

    A project can use Fast on models without a local /fast toggle, so capture
    provenance for every first-party model; the pricing layer separately gates
    the actual tariff on published model IDs. A request or intermediate event
    never proves billed service: OAuth can request priority and finish at default.
    """
    from local_operator.providers.registry import credential_provider_id

    if credential_provider_id(request.model.provider) != "openai" or url not in {
        "https://api.openai.com/v1/chat/completions",
        "https://api.openai.com/v1/responses",
        CODEX_RESPONSES_URL,
    }:
        return None
    if tier == "default":
        return "default"
    if tier in ("priority", "fast"):
        # The older Fast table says <272K while its general footnote says
        # <=272K. Decide on the original call, never a folded token sum.
        # At or above the disputed boundary the published rate is unknown.
        if (
            input_tokens is not None
            and input_tokens >= 272_000
            and re.fullmatch(r"gpt-5\.(?:4|5)(?:-\d{4}-\d{2}-\d{2})?", request.model.model_id)
        ):
            return "unknown"
        return "fast"
    return "unknown"


def _openai_long_context_receipt(request: ChatRequest, url: str, input_tokens: int) -> bool:
    """Only the actual first-party destination can establish a billable tier."""
    from local_operator.model.configure import _OPENAI_LONG_CONTEXT_MODELS
    from local_operator.providers.registry import credential_provider_id

    return bool(
        credential_provider_id(request.model.provider) == "openai"
        and url
        in {
            "https://api.openai.com/v1/chat/completions",
            "https://api.openai.com/v1/responses",
            CODEX_RESPONSES_URL,
        }
        and input_tokens > 272_000
        and _OPENAI_LONG_CONTEXT_MODELS.fullmatch(request.model.model_id)
    )


def _usd_cost(raw_usage: Mapping[str, Any] | None) -> float | None:
    """A provider's own precomputed dollar cost for one request, or ``None``.

    Some providers (OpenRouter's ``usage.cost``) bill the request themselves and
    return the amount they charged. That number is authoritative in a way no
    token×rate reconstruction can be: it already reflects the per-route price the
    request actually landed on, reasoning-token splits, cache discounts, and any
    time- or value-banded overrides — none of which a single flat table row can
    express. Return it as ``None`` when absent, so a caller can tell "the
    provider didn't say" apart from a real ``0.0`` (billed as free).

    Defensive about shape: the field is a JSON number, but a provider that spells
    it as a numeric string must not turn into an exception that aborts a stream.
    """
    if not isinstance(raw_usage, Mapping):
        return None
    value = raw_usage.get("cost")
    # Reject JSON booleans before Usage's float field can erase their type.
    # Otherwise the pricing guard sees a seemingly legitimate $1/$0 receipt
    # and cannot recover the fact that the provider never stated money.
    if value is None or isinstance(value, bool):
        return None
    try:
        cost = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cost) or cost < 0:
        # A negative bill is malformed provider data, not a credit to hand back,
        # and a non-finite one (``json.loads`` parses the non-standard literals
        # ``Infinity``/``NaN`` by default, so ``inf`` is wire-reachable) would
        # poison every summed total forever — ``inf + x == inf`` never recovers.
        # Both fall through to ``None`` so the token×rate estimate answers.
        return None
    return cost


#: Longest provider message carried into an error frame. Every branch of the
#: cascade below is bounded by it: the frame is one wrapped notice line in a
#: terminal, and a provider that answers with a 3 KB error object must not spend
#: the transcript on it.
MAX_ERROR_MESSAGE_CHARS = 500

#: Longest ``metadata.provider_name`` that will be rendered into a frame as an
#: attribution. Real names are short ("Meta", "OpenAI", "Azure", "Stealth");
#: the ceiling exists because the value is provider-controlled text sharing a
#: 500-char budget with the upstream diagnostics, and an attribution long
#: enough to evict the actual error message would make the frame strictly less
#: useful than the generic wording it replaced.
_MAX_PROVIDER_NAME_CHARS = 60


def _extract_error_message(response: httpx.Response, payload: Any = _UNSET) -> str:
    """The provider's OWN words about the failure, from whichever slot it used.

    A cascade rather than one lookup, because the shapes genuinely differ and
    the message is the useful half of the frame — it says WHICH limit and WHEN
    it resets. Covered here:

    - ``{"error": {"message": ...}}`` — openai, anthropic, google.
    - ``{"error": "..."}`` — ollama and several openai-compatible servers.
    - ``{"message": ...}`` / ``{"detail": ...}`` — gateways and FastAPI-shaped
      proxies (litellm, vLLM).
    - ``{"error": {"metadata": {"raw": "<json>"}}}`` — openrouter puts a bare
      ``"Provider returned error"`` in ``message`` and the UPSTREAM provider's
      real text, JSON-encoded, in ``metadata.raw``; both are kept, in that
      order, because the raw part is the one that names the limit.
    - anything else — the raw body, capped.

    ``{"error": {"message": ""}}`` falls THROUGH to the next slot: the previous
    ``error.get("message", error)`` treated a present-but-empty key as an
    answer, so a provider that sent the field blank produced an error that
    printed nothing at all.

    Nothing here ever renders a Python ``repr``. An ``error`` object with no
    readable text falls through to the raw BODY — the real wire bytes, capped —
    and a body that is empty too returns ``""`` so that ``ProviderError``'s own
    floor speaks instead. ``str(error)`` used to stand in that slot and put
    ``{'message': ''}`` in the frame, which is both uglier than the status phrase
    and, uncapped, unbounded.
    """
    if payload is _UNSET:
        payload = _error_payload(response)
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping):
            message = _attributed_relay_message(
                _first_text(error.get("message"), error.get("detail"), error.get("msg")), error
            )
            upstream = _openrouter_upstream_text(error)
            if message and upstream and upstream not in message:
                return _capped(f"{message}: {upstream}")
            resolved = (
                message
                or upstream
                or _first_text(error.get("status"), error.get("code"), error.get("type"))
            )
            if resolved:
                return _capped(resolved)
        else:
            direct = _first_text(
                error,
                payload.get("message"),
                payload.get("detail"),
                payload.get("code"),
                payload.get("type"),
            )
            if direct:
                return _capped(direct)
        # Never fall back to dumping raw JSON containing an unvalidated
        # ``action_url`` field when a structured payload has no text.
        if "action_url" in payload or (isinstance(error, Mapping) and "action_url" in error):
            return ""
    return _capped(response.text)


def _capped(text: str) -> str:
    return text.strip()[:MAX_ERROR_MESSAGE_CHARS].strip()


_RESPONSES_EVENT_DISCRIMINATORS: frozenset[str] = frozenset({"response.failed", "error"})


def _response_request_url(response: httpx.Response) -> httpx.URL | None:
    """Return ``response.request.url`` when attached, else ``None``."""
    try:
        return response.request.url
    except RuntimeError:
        return None


def _is_radient_request(
    provider: str | None = None,
    url: str | httpx.URL | None = None,
) -> bool:
    """Whether a wire error came from Radient (provider flavour or official host).

    Mirrors :meth:`OpenAICompatClient._radient_correlation_headers`: an explicit
    ``radient`` / ``radient-key`` provider matches even against custom or
    loopback base URLs, and a custom provider targeting ``api.radienthq.com``
    matches by host. Any other provider or host stays isolated from Radient
    promo handling.
    """
    if is_radient_provider(provider):
        return True
    if url is not None:
        try:
            parsed = url if isinstance(url, httpx.URL) else httpx.URL(str(url))
            if (parsed.host or "").lower() == "api.radienthq.com":
                return True
        except Exception:
            return False
    return False


def _extract_error_code_from_mapping(
    mapping: Mapping[str, Any],
    *,
    prefer_radient_promo: bool = False,
    skip_types: frozenset[str] = frozenset(),
) -> str | None:
    """Extract ``code`` / ``type`` from one error mapping."""
    candidates: list[str] = []
    for key in ("code", "type"):
        raw = mapping.get(key)
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned:
            continue
        if key == "type" and cleaned in skip_types:
            continue
        candidates.append(cleaned)
    if prefer_radient_promo:
        for candidate in candidates:
            if candidate.lower() in RADIENT_PROMO_ERROR_CODES:
                return candidate.lower()
    return candidates[0] if candidates else None


def _extract_error_code(payload: Any, *, prefer_radient_promo: bool = False) -> str | None:
    """Extract a structured string error code/type from an error JSON payload.

    Inspects nested ``error`` (or ``response.error``) before top-level
    ``code`` / ``type`` and ignores SSE event discriminators
    (``response.failed`` / ``error``). Prefers a known Radient promo code over a
    generic envelope type ONLY when ``prefer_radient_promo=True`` (Radient
    requests), so e.g. ``{"type": "invalid_request_error", "code":
    "promo_request_cost_limit"}`` keeps the promo code without affecting other
    providers.
    """
    if not isinstance(payload, Mapping):
        return None
    candidates: list[str] = []
    error = payload.get("error")
    if isinstance(error, Mapping):
        nested = _extract_error_code_from_mapping(error, prefer_radient_promo=prefer_radient_promo)
        if nested is not None:
            candidates.append(nested)
    response_obj = payload.get("response")
    if isinstance(response_obj, Mapping):
        resp_error = response_obj.get("error")
        if isinstance(resp_error, Mapping):
            nested = _extract_error_code_from_mapping(
                resp_error, prefer_radient_promo=prefer_radient_promo
            )
            if nested is not None:
                candidates.append(nested)
    top = _extract_error_code_from_mapping(
        payload,
        prefer_radient_promo=prefer_radient_promo,
        skip_types=_RESPONSES_EVENT_DISCRIMINATORS,
    )
    if top is not None:
        candidates.append(top)
    if prefer_radient_promo:
        for candidate in candidates:
            if candidate.lower() in RADIENT_PROMO_ERROR_CODES:
                return candidate.lower()
    return candidates[0] if candidates else None


def _safe_action_url(value: Any) -> str | None:
    """Validate a provider-supplied ``action_url`` as a plain ``https://`` URL.

    Rejects non-https schemes, whitespace, terminal control/format characters
    (C0/C1/bidi), and ``userinfo@`` netlocs before the URL can reach a terminal.
    """
    if not isinstance(value, str) or not value:
        return None
    for char in value:
        if char.isspace() or unicodedata.category(char) in ("Cc", "Cf"):
            return None
    try:
        parts = urllib.parse.urlsplit(value)
    except ValueError:
        return None
    if parts.scheme != "https" or not parts.netloc or "@" in parts.netloc:
        return None
    return value


def _extract_action_url(payload: Any, *, error: Any = None) -> str | None:
    """Extract and validate an optional ``action_url`` from an error payload."""
    if isinstance(error, Mapping):
        resolved = _safe_action_url(error.get("action_url"))
        if resolved is not None:
            return resolved
    if not isinstance(payload, Mapping):
        return None
    nested_error = payload.get("error")
    if isinstance(nested_error, Mapping):
        resolved = _safe_action_url(nested_error.get("action_url"))
        if resolved is not None:
            return resolved
    response_obj = payload.get("response")
    if isinstance(response_obj, Mapping):
        resp_error = response_obj.get("error")
        if isinstance(resp_error, Mapping):
            resolved = _safe_action_url(resp_error.get("action_url"))
            if resolved is not None:
                return resolved
        resolved = _safe_action_url(response_obj.get("action_url"))
        if resolved is not None:
            return resolved
    return _safe_action_url(payload.get("action_url"))


def _attributed_relay_message(message: str, error: Mapping[str, Any]) -> str:
    """Name the ORIGIN provider in an aggregator's generic relay message.

    "Provider returned error" is the least useful sentence in any frame: it
    says a provider failed without saying WHICH, and the reader is already
    looking at an aggregator, so "provider" is ambiguous between the gateway
    and the model host. ``metadata.provider_name`` carries the answer, so the
    frame reads ``Meta returned error: ...`` instead — which is the difference
    between a user suspecting their own model id and knowing the upstream host
    is unwell.

    Only the exact generic phrase is rewritten. A relay message that already
    says something specific is left alone, and a body with no
    ``provider_name`` keeps the original wording rather than inventing an
    attribution the wire did not supply.

    The value is provider-controlled text landing in a user-facing frame, so it
    is bounded on three axes before use.

    Sanitised through :func:`~local_operator.ansi.sanitize_prompt_line`, the
    primitive the approval prompts already use, rather than a second local
    rule. It covers the three hazards this value carries, and an earlier draft
    that hand-rolled only the third missed the first two:

    - **Control sequences.** An unstripped name can carry ``ESC[2K`` to erase
      the line already drawn or an OSC to rewrite the terminal title, so the
      frame is not merely wrong but destructive — review demonstrated the
      notice rendering as nothing but its ``!`` glyph. Collapsing whitespace
      does not touch these, because ESC is not whitespace.
    - **Bidi/format characters.** ``U+202E`` reverses the rendered order of
      what follows, so an attribution can be made to read as something else
      entirely while comparing equal to neither.
    - **Whitespace**, so a name cannot forge a second line.

    Length is then bounded separately by :data:`_MAX_PROVIDER_NAME_CHARS`: the
    composed message shares :data:`MAX_ERROR_MESSAGE_CHARS` with the upstream
    diagnostics, so an absurdly long attribution would push the part that says
    what actually went wrong off the end.

    A name that is empty or implausible afterwards is dropped rather than
    trusted: the aggregator's original wording is strictly better than a
    mangled attribution.
    """
    if message.strip().lower() != _OPAQUE_AGGREGATOR_MESSAGE:
        return message
    metadata = error.get("metadata")
    if not isinstance(metadata, Mapping):
        return message
    provider = sanitize_prompt_line(
        _first_text(metadata.get("provider_name")), limit=_MAX_PROVIDER_NAME_CHARS
    )
    if not provider or len(provider) >= _MAX_PROVIDER_NAME_CHARS:
        # At the limit the value was TRUNCATED, so it is not a name the wire
        # actually sent; a half-name is a worse attribution than none.
        return message
    return f"{provider} returned error"


def _openrouter_upstream_text(error: Mapping[str, Any]) -> str:
    """The upstream provider's message out of openrouter's ``metadata.raw``.

    ``raw`` is a JSON *string* holding the origin provider's own error body, so
    it is re-parsed one level. Anything unexpected degrades to the raw string
    itself, which still says more than "Provider returned error".
    """
    metadata = error.get("metadata")
    if not isinstance(metadata, Mapping):
        return ""
    raw = metadata.get("raw")
    if not isinstance(raw, str) or not raw.strip():
        return ""
    try:
        inner = json.loads(raw)
    except ValueError:
        return raw.strip()[:500]
    if isinstance(inner, Mapping):
        nested = inner.get("error")
        if isinstance(nested, Mapping):
            return _first_text(nested.get("message")) or raw.strip()[:500]
        return _first_text(inner.get("message"), nested) or raw.strip()[:500]
    return raw.strip()[:500]


def _openrouter_upstream_error(error: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The origin provider's STRUCTURED error object out of ``metadata.raw``.

    :func:`_openrouter_upstream_text` returns only the human sentence, which is
    all the message cascade needs. Classification needs the sibling fields too
    — chiefly ``param``, the field name that proves the origin was complaining
    about our request rather than about itself — so the same JSON is parsed
    once more here into its object form.

    Returns ``None`` whenever ``raw`` is absent, unparseable, or not an error
    object, so every caller treats "no structured detail" as the absence of a
    signal rather than as evidence either way.
    """
    metadata = error.get("metadata")
    if not isinstance(metadata, Mapping):
        return None
    raw = metadata.get("raw")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        inner = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(inner, Mapping):
        return None
    nested = inner.get("error")
    return nested if isinstance(nested, Mapping) else inner


#: Aggregators answer an UPSTREAM provider failure with an HTTP 400 whose body
#: names nothing: the outer message is exactly "Provider returned error" and
#: ``metadata.raw`` holds a bare sentinel instead of the origin provider's
#: diagnostics. Session e13d092c093c recorded this shape intermittently on a
#: request that live probes at ~750k tokens answered 200 seconds later — an
#: upstream blip wearing a 400. Compared case-insensitively because the casing
#: on the wire ("Provider returned error", raw "ERROR") is the aggregator's,
#: not part of the signal.
_OPAQUE_AGGREGATOR_MESSAGE = "provider returned error"

#: The part of the relay envelope's sentence that ATTRIBUTION cannot change.
#:
#: :func:`_attributed_relay_message` swaps the gateway's generic subject for the
#: upstream host's name whenever the envelope carries a ``provider_name``
#: ("Together returned error"), so matching the full sentence would miss half
#: the envelopes on the wire. This is the fixed predicate of that sentence.
#:
#: Exported because the provider layer has to recognise the same envelope from
#: the COMPOSED error message: ``failover.is_aggregator_upstream_stream_failure``
#: treats a relay envelope on a 5xx as the gateway reporting that an upstream
#: host died — which is the class a re-issue repairs — independently of what
#: the upstream host's (possibly opaque) body said. A second copy of the wording
#: in that module is exactly the drift this constant exists to prevent.
RELAY_ENVELOPE_MARKER = "returned error"

#: Statuses on which a relayed upstream failure is treated as WEATHER.
#:
#: Deliberately just 404, and the exclusion of 400 is the load-bearing part.
#:
#: An earlier draft included 400 and narrowed it afterwards by looking for the
#: OpenAI-dialect ``param`` field. That was dialect-blind: anthropic (via
#: Vertex), google AI Studio and cohere all describe a malformed request
#: WITHOUT a ``param`` key, so their refusals were still retried 12 times over
#: ~35s for defects no wait can fix.
#:
#: Probing a deliberately malformed request across six model families on
#: 2026-09-04 showed the status line already carries the signal, in every
#: dialect, without parsing vendor-specific fields:
#:
#:   openai / anthropic / google / meta  -> HTTP 400 (relay envelope present)
#:   cohere / mistral                    -> HTTP 404 (NO envelope; unroutable)
#:
#: Every relayed complaint about our REQUEST is a 400; not one is a 404. That
#: is the contract a caller can rely on, because "the request was bad" is what
#: 400 MEANS -- an origin provider reaching for 404 is saying something about a
#: resource on ITS side, not about our bytes.
#:
#: So a relayed 400 keeps ``request`` and fails fast, and only a relayed 404 --
#: the recorded incident's shape -- is retried. 401/403 stay out: those describe
#: the caller's credential and must keep reaching credential rotation. 429 is
#: already quota and 5xx already transient, so neither needs this path.
#:
#: This also removes the need to understand any vendor's error schema, which is
#: what made the previous attempt fragile: new provider, new dialect, same bug.
_RELAYED_UPSTREAM_STATUSES = frozenset({404})

#: Statuses this predicate may reclassify AT ALL, whatever the body says.
#:
#: Everything outside it keeps the meaning its status already carries, because
#: those statuses are about the CALLER rather than about a request: 401/403 are
#: the credential (recovered by rotation), 402 is billing, 429 is quota (a wait
#: the driver already honours). Marking any of them retryable sends the request
#: back down the same-credential ladder ahead of the recovery that would
#: actually work.
#:
#: 5xx is excluded for the opposite reason: it is already transient, so passing
#: it through here would change nothing while widening the blast radius.
_RELAY_ELIGIBLE_STATUSES = frozenset({400, 404})

#: Raw bodies short enough to prove nobody tried to say anything. Retained from
#: the ORIGINAL opaque-aggregator fix (session e13d092c093c): a relayed 400
#: whose ``metadata.raw`` is a bare sentinel carries no diagnostics at all, so
#: it cannot be a complaint about our request and stays weather. A relayed 400
#: that says something real is a refusal and is NOT retried — that is the
#: distinction the status set above cannot make on its own.
_OPAQUE_RAW_SENTINELS = frozenset({"error"})

#: An upstream field name that proves a relayed error is about OUR BYTES.
#:
#: Belt-and-braces rather than the primary signal. The status set above does
#: the real work: a relayed 400 is already kept as ``request``, and every
#: malformed-request shape observed in the wild is a 400. This key covers the
#: hypothetical origin that reaches for 404 while still pointing at a field of
#: our request -- a body that contradicts itself, where the field name is the
#: more specific evidence and is therefore believed.
#:
#: It is deliberately NOT relied on alone. ``param`` is an OpenAI-dialect
#: field: anthropic (via Vertex), google AI Studio and cohere describe a
#: malformed request without it, so a predicate resting on this key is blind to
#: exactly the providers this harness uses most. That was a real defect, caught
#: in review, and the comment stays as the reason nobody should promote this
#: check back to primary.
#:
#: ``type`` does not feature at all: the incident and the malformed-request
#: bodies are both ``invalid_request_error``, so it separates nothing.
_UPSTREAM_REQUEST_FIELD_KEY = "param"

#: How many matched quote pairs :func:`_strip_quote_pair` will peel. Real
#: bodies use at most one or two layers; the cap exists so a body made of
#: nothing but quotes cannot spend quadratic CPU (each peel copies the string)
#: on a request that is already failing.
_MAX_QUOTE_PEELS = 4


def _strip_quote_pair(text: str) -> str:
    """Peel MATCHED surrounding quote pairs off ``text``.

    Its caller is the overflow-marker check in
    :func:`_relayed_upstream_failure`: a quoted ``"context length exceeded"``
    must match the same markers as the bare sentence, or a deterministic
    overflow would be retried as weather purely because the aggregator quoted
    it. Normalising the quoting is what makes that comparison honest.

    ``str.strip('"\'')`` would take any leading/trailing RUN of either
    character, silently reshaping unbalanced junk like ``\'\'\'ERROR""``. Pairs
    are peeled one at a time instead, so what reaches the markers differs from
    the wire only by quoting the wire actually applied.

    The peel LOOPS rather than running once to cover a value that arrives
    already wrapped more than once — e.g. ``'"context length"'`` — which costs
    nothing to absorb and keeps the check insensitive to how many layers of
    quoting an aggregator applied.

    A JSON-encoded ``raw`` whose inner value is itself a string (the
    double-encoding case) DOES reach this function. :func:`_openrouter_upstream_text`
    ``json.loads`` it, then — because the inner is a ``str``, not a
    ``Mapping`` — returns the original unparsed ``raw`` rather than the
    decoded inner. The peel then takes matched quote pairs off that original.
    (A ``Mapping`` inner is unwrapped to its ``message`` instead, and never
    gets here.) The earlier claim that double-encoding is "parsed away before
    this sees it" was wrong; the behaviour was always this, only the stated
    reason was not.

    ``_MAX_QUOTE_PEELS`` bounds the loop because slicing copies the string on
    every pass: an adversarial body of a few MB of quotes would otherwise cost
    quadratic time on a request that is already failing. Nothing legitimate
    nests quotes more than a couple of layers deep, so a low cap costs real
    traffic nothing and denies a hostile aggregator the CPU.
    """
    for _ in range(_MAX_QUOTE_PEELS):
        if not (len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'"):
            break
        text = text[1:-1].strip()
    return text


def _relayed_upstream_failure(status: int | None, error: Mapping[str, Any]) -> bool:
    """Is this failure an UPSTREAM blip the aggregator merely relayed?

    OpenRouter forwards an origin provider's failure as ``{"message":
    "Provider returned error", "metadata": {"raw": ...}}``. That envelope is
    the entry condition: the aggregator's OWN refusals (an unknown model slug,
    a routing preference it cannot satisfy) are flat bodies that name the
    problem and carry no ``metadata.raw``, so they never reach this predicate.

    The envelope establishes PROVENANCE only. It says the failure happened at
    the origin; it says nothing about whether a retry could help, and an early
    draft that stopped there retried malformed requests 12 times over ~35s for
    defects no wait can fix. Three gates narrow it, in this order:

    1. **Status eligibility** (:data:`_RELAY_ELIGIBLE_STATUSES`). Only 400 and
       404 may be reclassified at all. 401/403/402/429 describe the CALLER's
       standing and each has its own recovery -- rotation, a bill, a wait --
       which marking them retryable would push behind a pointless retry ladder.
    2. **A body that says NOTHING** (:data:`_OPAQUE_RAW_SENTINELS`) is weather
       on either eligible status, 400 included. This is the original
       opaque-aggregator fix (session e13d092c093c): a bare ``"ERROR"`` from a
       provider named "Stealth", arriving intermittently on a request that
       answered 200 seconds later. A body with no diagnostics cannot be a
       complaint about our request.
    3. **A body that says something real** is weather only on a **404**. Every
       relayed complaint about our request observed across six model families
       is a **400**, in every vendor dialect, because "the request was bad" is
       what 400 MEANS -- an origin reaching for 404 is describing a resource on
       its own side. An intermediate draft tried to narrow by the OpenAI-dialect
       ``param`` field instead and was blind to anthropic, google and cohere,
       which do not send it; the status line is the only part of the contract
       every provider agrees on.

    The failure this exists for, on the 404 path: session 2be018a98088 recorded
    ``"The requested model was not found."`` relayed under a 404 from Meta for
    ``meta/muse-spark-1.3`` -- twice in 75 seconds, with six successful calls on
    the identical model id in between, on a model whose single endpoint reported
    99.98% uptime. Read literally the text looks like an answer, which is why a
    wording-only predicate missed it; but a model id that works either side of
    the failure cannot be the cause, and classifying it ``request`` killed the
    turn with no retry and no failover.

    Two carve-outs then guard the 404 path itself, both meaning "this describes
    our bytes, not the provider's state":

    - :data:`_UPSTREAM_REQUEST_FIELD_KEY` -- a 404 that nevertheless names the
      offending field of our request is believed on the more specific evidence.
    - :data:`~local_operator.incidents.CONTEXT_LENGTH_MARKERS` -- an overflow is
      deterministic however it is delivered, and the canonical list is shared
      with the harness so the two cannot drift.

    Two deliberate widenings remain, both toward "treat no-information as
    transient":

    - The outer message is matched after trimming and case-folding, so
      ``"Provider returned error "`` matches too. The casing and padding on the
      wire are the aggregator's formatting, not part of the signal.
    - The sentinel rule (gate 2) may shadow a real upstream error whose message
      happens to be the single word "error". The cost of that collision is
      bounded retries; the cost of the opposite mistake is a dead turn, so the
      tie is broken toward retrying.

    The price is latency, not correctness, and it is not small: a genuinely
    broken request that gets past every gate saturates the driver's
    server-fault budget (12 requests per target) before surfacing. MEASURED at
    the production defaults (``maxRetries`` 10, 500ms base, 8s cap): **33.5s on
    a single target and 100.1s across a 3-target chain**, at 12 requests per
    target and 36 across three. An earlier draft of this docstring estimated
    64-76s and 4-5 minutes from the backoff ladder alone; the real figures are
    roughly half that, because credential rotation resets the ladder and jitter
    shaves ~12.5% more. The request counts were right and the wall-clock was
    not — recorded precisely because this paragraph is the written record of an
    accepted trade-off, and an unverified number in it is the same defect it
    criticises an earlier draft for.

    That is the accepted trade: a shape that survives every gate is by
    construction unattributable, so the alternative is killing a turn that
    rotation or a fallback could have served.
    """
    message = _first_text(error.get("message"))
    if message.lower() != _OPAQUE_AGGREGATOR_MESSAGE:
        return False
    metadata = error.get("metadata")
    if not isinstance(metadata, Mapping) or not _first_text(metadata.get("raw")):
        # The relay envelope establishes PROVENANCE: without it there is no
        # evidence of an upstream hop at all, so the body keeps whatever its
        # status already meant. It is necessary but NOT sufficient.
        return False
    if status is not None and status not in _RELAY_ELIGIBLE_STATUSES:
        # Auth (401/403), payment (402) and quota (429) describe the CALLER's
        # standing with the provider, not the health of a request, and each has
        # its own recovery -- rotation, a bill, a wait. This gate must come
        # BEFORE the sentinel check: an earlier draft short-circuited a bare
        # sentinel to `retryable` on any status, which bought a 401 ten
        # same-credential retries (~51s) before rotation was even reached,
        # because the driver's retry ladder returns early on `not retryable`.
        return False
    text = _strip_quote_pair(_openrouter_upstream_text(error).strip()).lower()
    if text in _OPAQUE_RAW_SENTINELS:
        # Says NOTHING. A body with no diagnostics at all cannot be a complaint
        # about our request, so it is weather even on a 400 -- which is what the
        # original opaque-aggregator fix established and what this preserves.
        return True
    if status is not None and status not in _RELAYED_UPSTREAM_STATUSES:
        # It said something real. Only a relayed 404 is weather; a relayed 400
        # is the origin refusing our request, in every vendor dialect.
        return False
    upstream = _openrouter_upstream_error(error)
    if upstream is not None and _first_text(upstream.get(_UPSTREAM_REQUEST_FIELD_KEY)):
        # A 404 that nevertheless names a field of OUR request contradicts
        # itself; the field name is the more specific evidence, so it wins and
        # the error stays `request`.
        return False
    if any(marker in text for marker in CONTEXT_LENGTH_MARKERS):
        # An overflow is deterministic however it is delivered: the request is
        # too big and will stay too big. Sourced from the harness's canonical
        # list so this file and `incidents.py` cannot drift apart.
        return False
    return True


#: OpenRouter's routing layer answering HTTP 404 because at that moment NO
#: eligible route exists for the request: every provider that could serve it
#: is excluded by the account's privacy/routing settings. That is the
#: gateway's own state, not a refusal of our bytes — measured 2026-09-26, it
#: struck ~2 of ~600 model calls in one paid run, on a model id that had
#: served hundreds of calls in the same process and kept serving afterwards,
#: and each occurrence ended a paid episode because a flat 404 classifies as
#: a request defect. A single re-ask is the repair, so the class has to reach
#: the transient retry ladder like any other retryable provider failure.
#:
#: Matched on the provider's OWN words, never on the bare status: a 404 for a
#: request the provider actually read — a bad field, a flat unknown-model
#: refusal, a per-request routing constraint such as "No endpoints found that
#: support tool use" — stays a request defect. The marker is OpenRouter's own
#: sentence, so the widening covers exactly this refusal and nothing else.
_OPENROUTER_NO_ROUTE_MARKERS = ("all providers have been ignored",)


def _openrouter_no_route(status: int | None, message: str) -> bool:
    """Is this 404 the gateway reporting no eligible route RIGHT NOW?

    See :data:`_OPENROUTER_NO_ROUTE_MARKERS` for the evidence and why the
    match is message-based. Deliberately narrow: only a 404 carrying
    OpenRouter's own sentence counts.
    """
    if status != 404:
        return False
    lowered = message.lower()
    return any(marker in lowered for marker in _OPENROUTER_NO_ROUTE_MARKERS)


# A code-less error from the upstream HTTP/2 body reader, not the generic
# “Stream error” heading (which can also carry a provider's refusal).
_H2_BODY_READ_STREAM_ERROR = "Stream error: h2 protocol error: error reading a body from connection"


def _has_explicit_error_disposition(fields: Mapping[str, Any]) -> bool:
    # OpenRouter's Chat Completions SSE schema also carries the normalized
    # error type and original provider code in metadata. A status-less
    # classification must not override either, wherever the gateway put it.
    metadata = fields.get("metadata")
    return any(key in fields for key in ("code", "status", "type", "error_type")) or (
        isinstance(metadata, Mapping)
        and any(key in metadata for key in ("error_type", "provider_code"))
    )


def _is_simple_h2_body_read_frame(chunk: Mapping[str, Any], data: str) -> bool:
    # Only the synthetic simple frame qualifies without an authoritative code.
    # An extra field may carry a disposition hidden by message rendering (for
    # example metadata.raw). Leave unknown shapes on the ordinary error path;
    # coded relay failures have their own classifier in failover.
    if chunk.keys() != {"error", "id", "object", "created", "model", "choices"}:
        return False
    error, choices = chunk["error"], chunk["choices"]
    if not isinstance(error, Mapping) or error != {"message": _H2_BODY_READ_STREAM_ERROR}:
        return False
    response_id, model, created = chunk["id"], chunk["model"], chunk["created"]
    if not (
        chunk["object"] == "chat.completion.chunk"
        and isinstance(response_id, str)
        and response_id.strip()
        and isinstance(model, str)
        and model.strip()
        and type(created) is int
        and created >= 0
        and isinstance(choices, list)
        and len(choices) == 1
    ):
        return False
    choice = choices[0]
    # JSON booleans and floats compare equal to Python integers. They aren't
    # valid index framing and must not qualify by equality alone.
    if not (
        isinstance(choice, Mapping)
        and type(choice.get("index")) is int
        and choice == {"index": 0, "delta": {}, "finish_reason": "error"}
    ):
        return False

    # The normal JSON decoder is last-wins. Recheck only a recovery candidate
    # so a duplicate key cannot erase a verdict, without changing other SSE
    # handling (including coded relays).
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate SSE object key")
        return fields

    try:
        json.loads(data, object_pairs_hook=unique_object)
    except ValueError:
        return False
    return True


def _has_competing_stream_choice(chunk: Mapping[str, Any]) -> bool:
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        # `error` only marks the SSE terminator. Any other explicit finish
        # (e.g. content_filter), or dedicated refusal payload, is independent
        # evidence. Check all choices before the error short-circuits parsing.
        if (
            _has_explicit_error_disposition(choice)
            or isinstance(choice.get("error"), (Mapping, str))
            or any(
                choice.get(key) not in (None, "", "error")
                for key in ("finish_reason", "native_finish_reason")
            )
        ):
            return True
        for key in ("delta", "message"):
            content = choice.get(key)
            if isinstance(content, Mapping) and content.get("refusal"):
                return True
    return False


def _compat_stream_error(
    chunk: Mapping[str, Any],
    *,
    prior_disposition: bool = False,
    wire_data: str | None = None,
    provider: str = "",
    url: str | httpx.URL | None = None,
) -> ProviderError:
    """An in-band mid-stream failure on an OpenAI-compatible stream.

    Once a gateway has committed HTTP 200 it can no longer signal an upstream
    failure via the status line, so OpenRouter delivers it INSIDE the stream:
    a ``chat.completion.chunk`` carrying a top-level ``error`` object (``code``,
    ``message``, ``metadata.error_type``) alongside ``finish_reason: "error"``.
    The chunk parser used to read only ``choices`` and ``usage``, so the error
    object was dropped and the terminal finish reason surfaced later as a
    wordless ``stop_reason="error"`` — the turn died as a silent interruption:
    no incident for the model, no retry, no failover, no credential rotation.
    Raising here hands the failure to the failover driver, which names it,
    journals it, and retries or rotates while the budget lasts.

    Simpler compatible servers send the error as a bare string instead of an
    object. The message cascade follows :func:`_extract_error_message`'s slots
    (message, detail, msg, then the ``metadata.raw`` upstream text) but not its
    floors: that function's last resort is ``error.status``/``error.code`` and
    its response-body fallback, neither of which belongs here — ``code`` is
    already consumed as the status, and the body is a live stream that must
    not be read. ``error_type`` plus a substantive default is the better
    floor. The composed message is capped like every other error frame.
    """
    error = chunk.get("error")
    status: int | None = None
    error_type = ""
    relayed_upstream = False
    if isinstance(error, Mapping):
        message = _attributed_relay_message(
            _first_text(error.get("message"), error.get("detail"), error.get("msg")), error
        )
        upstream = _openrouter_upstream_text(error)
        if message and upstream and upstream not in message:
            message = f"{message}: {upstream}"
        else:
            message = message or upstream
        code = error.get("code")
        if isinstance(code, int):
            status = code
        elif isinstance(code, str) and code.isdigit():
            status = int(code)
        metadata = error.get("metadata")
        if isinstance(metadata, Mapping):
            error_type = str(metadata.get("error_type") or "")
        # The SAME relay body arrives on this channel whenever the gateway had
        # already committed HTTP 200 before the upstream failed, so it has to
        # classify the same way here as in `raise_for_status` -- a turn must
        # not die on the relay channel the aggregator happened to pick. Judged
        # on the chunk's `code` rather than a status line, because in-band that
        # is where the status lives.
        relayed_upstream = _relayed_upstream_failure(status, error)
    else:
        message = _first_text(error)
    is_radient = _is_radient_request(provider, url)
    resolved_provider = provider or ("radient" if is_radient else "")
    error_code = _extract_error_code(chunk, prefer_radient_promo=is_radient)
    action_url = _extract_action_url(chunk) if is_radient else None
    promo_code = (
        extract_radient_promo_code(
            status, message, error_code=error_code, provider=resolved_provider
        )
        if is_radient
        else None
    )
    if promo_code and not message:
        message = promo_code
    if not message:
        message = error_type or "provider ended the stream with an error"
    elif error_type and error_type not in message:
        message = f"{error_type}: {message}"
    if promo_code and action_url and action_url not in message:
        message = f"{message} ({action_url})"
    failure = ProviderError(
        status,
        _capped(message),
        retryable=(relayed_upstream or status is None or status == 429 or status >= 500),
        auth_error=status in (401, 403),
        provider=resolved_provider,
        error_code=promo_code or error_code,
        action_url=action_url,
    )
    failure.in_band_h2_body_read_failure = (
        not prior_disposition
        and wire_data is not None
        and _is_simple_h2_body_read_frame(chunk, wire_data)
    )
    return failure


#: Ceiling on any advertised wait. A ``Retry-After`` is provider-supplied and
#: reaches SQLite: a usage-limit failure feeds ``retry_after_ms_from_error``
#: into ``AuthStore.rotate_sibling`` → ``block_credential(block_ms=...)``, which
#: floors the value but has no ceiling of its own. A single ``retryDelay:
#: "99999999s"`` would therefore write a 27,777-hour block against a working
#: credential and print ``retry in 27777h46m`` at the user. Past a day the number
#: is not a wait any interactive session can act on, so it is clamped and the
#: original is logged.
MAX_RETRY_AFTER_MS = 24 * 60 * 60 * 1000


def _clamp_retry_after(delay_ms: int, source: str) -> int:
    if delay_ms <= MAX_RETRY_AFTER_MS:
        return delay_ms
    logger.warning(
        "provider advertised a %d ms wait via %s; clamped to %d ms",
        delay_ms,
        source,
        MAX_RETRY_AFTER_MS,
    )
    return MAX_RETRY_AFTER_MS


def _parse_retry_after(response: httpx.Response, payload: Any = _UNSET) -> int | None:
    """How long to wait, as milliseconds, from the header OR the body.

    ``Retry-After`` (seconds or HTTP-date) first. Google is the reason the body
    is consulted too: gemini sends NO ``Retry-After`` on a quota 429 and puts
    the delay in ``error.details[].retryDelay`` as ``"41s"``. That figure is the
    single most actionable fact in a rate-limit error, and dropping it left the
    frame saying only that the limit was hit.

    A NON-POSITIVE header falls through to the body rather than winning. Zero is
    not an answer to "how long": it renders as no wait at all (``__str__`` tests
    the value for truth) and, worse, ``_same_credential_retry_allowed`` reads it
    as a short throttle and grants an immediate same-key retry of a quota error.
    A gateway that sends ``Retry-After: 0`` alongside google's real ``retryDelay``
    should not erase it.
    """
    header = response.headers.get("retry-after")
    if header is not None:
        parsed = _retry_after_from_header(header)
        if parsed:
            return _clamp_retry_after(parsed, "the Retry-After header")
    if payload is _UNSET:
        payload = _error_payload(response)
    delay = _retry_delay_from_payload(payload)
    return None if delay is None else _clamp_retry_after(delay, "the response body")


def _retry_after_from_header(header: str) -> int | None:
    try:
        # OverflowError as well as ValueError: `float("1e400")` is `inf`, and
        # `int(inf * 1000)` raises rather than returning a number. Unhandled it
        # escaped `raise_for_status` entirely, and in `ApiEmbedder._fetch` it
        # escaped the graceful-degradation handlers too.
        return max(0, int(float(header) * 1000))
    except (ValueError, OverflowError):
        pass
    try:
        when = email.utils.parsedate_to_datetime(header)
    except (TypeError, ValueError, OverflowError):
        return None
    if when.tzinfo is None:
        # HTTP dates are GMT; parsedate yields a naive datetime when the
        # zone is absent.
        when = when.replace(tzinfo=timezone.utc)
    delta_ms = int(when.timestamp() * 1000) - int(time.time() * 1000)
    return max(0, delta_ms)


#: Google's ``RetryInfo.retryDelay``: a protobuf Duration rendered as seconds
#: with an ``s`` suffix (``"41s"``, ``"1.5s"``). Bounded to 12 digits so a
#: pathological body cannot build an enormous int before the clamp sees it.
_RETRY_DELAY_RE = re.compile(r"^\s*(\d{1,12}(?:\.\d{1,6})?)s\s*$")


def _retry_delay_from_payload(payload: Any) -> int | None:
    if not isinstance(payload, Mapping):
        return None
    error = payload.get("error")
    details = error.get("details") if isinstance(error, Mapping) else None
    if not isinstance(details, Sequence) or isinstance(details, (str, bytes)):
        return None
    for detail in details:
        if not isinstance(detail, Mapping):
            continue
        match = _RETRY_DELAY_RE.match(str(detail.get("retryDelay", "")))
        if match:
            return max(0, int(float(match.group(1)) * 1000))
    return None


#: Event ``type`` a non-first-party Messages transport synthesises to hand the
#: shared event loop a usage receipt it read from its own framing (see
#: ``AnthropicClient._stream_once``). Anthropic never sends it.
USAGE_FILL_EVENT = "lop.usage_fill"


def _encode_json_body(body: Any) -> bytes:
    """JSON bytes exactly as ``httpx`` 0.28 encodes ``json=`` (its ``encode_json``).

    Kept identical so moving the Anthropic client from ``json=`` to explicit
    ``content=`` bytes (needed for request signing) changed nothing on the wire.
    The byte-for-byte claim holds for httpx 0.28 only: 0.27's ``encode_json``
    used plain ``json.dumps`` (spaces, ``ensure_ascii=True``), so under the
    ``httpx>=0.27`` floor the JSON is equivalent but the bytes may differ.
    """
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def raise_for_status(response: httpx.Response, *, provider: str = "") -> None:
    """Map HTTP errors onto ProviderError with failover-relevant flags.

    The body is parsed ONCE and handed to both extractors: the message and the
    retry delay can live in the same payload (google puts them there), and
    re-reading ``response.json()`` per lookup parsed it three times.
    """
    status = response.status_code
    if status < 400:
        return
    payload = _error_payload(response)
    auth_error = status in (401, 403)
    # 408/504 are the two "ran out of time" statuses; 429 and 5xx are the
    # classic retryables. Everything else in 4xx is an answer, not a blip.
    retryable = status == 429 or status >= 500 or status in (408, 504)
    # ...except a 4xx the aggregator RELAYED from an origin provider (the
    # `metadata.raw` envelope). That is an upstream failure wearing a client
    # status, not a request the provider read and refused, so it must reach
    # the failover cascade. See :func:`_relayed_upstream_failure` for the
    # shapes and the recorded evidence.
    error = payload.get("error") if isinstance(payload, Mapping) else None
    if isinstance(error, Mapping) and _relayed_upstream_failure(status, error):
        retryable = True
    message = _extract_error_message(response, payload)
    # ...and except the routing layer saying, in the provider's own words,
    # that no eligible route exists for us right now — OpenRouter's "All
    # providers have been ignored" (see :data:`_OPENROUTER_NO_ROUTE_MARKERS`).
    # That is the gateway's momentary state rather than an answer about our
    # request, so it earns the ordinary transient retry ladder instead of
    # ending the turn. Message-matched, never status-matched: a genuine
    # bad-request 404 stays a request defect.
    if _openrouter_no_route(status, message):
        retryable = True
    req_url = _response_request_url(response)
    is_radient = _is_radient_request(provider, req_url)
    resolved_provider = provider or ("radient" if is_radient else "")
    error_code = _extract_error_code(payload, prefer_radient_promo=is_radient)
    action_url = _extract_action_url(payload) if is_radient else None
    promo_code = (
        extract_radient_promo_code(
            status, message, error_code=error_code, provider=resolved_provider
        )
        if is_radient
        else None
    )
    if promo_code and not message:
        message = promo_code
    if promo_code and action_url and action_url not in message:
        message = _capped(f"{message} ({action_url})")
    if promo_code in RADIENT_PROMO_BILLING_CODES:
        # Radient promo 403/400 codes are billing/policy notices on a valid
        # credential: never flag them as rejected auth or retryable blips.
        auth_error = False
        retryable = False
    if is_radient and status == 403:
        from local_operator.providers.failover import org_mfa_guidance
        from local_operator.providers.oauth.callback_server import (
            ORG_MFA_403_CODES,
            extract_org_mfa_org_name,
        )

        top_code = payload.get("code") if isinstance(payload, Mapping) else None
        mfa_code = (
            error_code
            if error_code in ORG_MFA_403_CODES
            else (top_code if isinstance(top_code, str) and top_code in ORG_MFA_403_CODES else None)
        )
        if mfa_code is not None:
            # Hybrid org-MFA 403 on an unexpired access token: surface exact
            # re-login guidance (naming /login radient and lop login radient)
            # instead of raw server prose or generic 403 permission wording.
            error_code = mfa_code
            message = org_mfa_guidance(
                mfa_code,
                org_name=extract_org_mfa_org_name(payload),
                surface="wire",
                locale="en",
            )
            auth_error = True
            retryable = False
    error = ProviderError(
        status,
        message,
        retryable=retryable,
        retry_after_ms=_parse_retry_after(response, payload),
        auth_error=auth_error,
        provider=resolved_provider,
        error_code=promo_code or error_code,
        action_url=action_url,
    )
    # Verdict match on the error's own FIELDS, uncapped (PR #4212, S-7 / S-12):
    # an upstream echoing the input ahead of its verdict must not push the
    # verdict past the message cap, and an HTML error page's scripts or a JSON
    # key elsewhere in the body must not stop a real outage at hop 0.
    error.content_verdict_seen = _names_content_verdict(payload)
    # Typed failure evidence (``providers/failure_evidence.py``): this error IS
    # the HTTP status line, so no response event can have streamed, and the
    # provider's own ``error.type``/``error.code`` strings ride beside the
    # message (raw here; allowlisted where they are published).
    error.response_status_error = True
    error.wire_error_type, error.wire_error_code = _wire_error_type_and_code(payload)
    raise error


def _wire_error_type_and_code(payload: Any) -> tuple[str | None, str | None]:
    """The nested ``error.type``/``error.code`` strings of an error body, raw.

    Deliberately separate from :func:`_extract_error_code`, which folds the two
    into one "most useful identifier" (``code`` else ``type``) for
    classification; the evidence record needs each under its own name.
    """
    error = payload.get("error") if isinstance(payload, Mapping) else None
    if not isinstance(error, Mapping):
        return None, None
    kind, code = error.get("type"), error.get("code")
    return (
        kind.strip() if isinstance(kind, str) and kind.strip() else None,
        code.strip() if isinstance(code, str) and code.strip() else None,
    )


#: Bound on each error field scanned for content-verdict wording.
_CONTENT_VERDICT_SCAN_CHARS = 64 * 1024


def _error_fields(payload: Any) -> list[str]:
    """The provider's error TEXT fields: ``error`` (string, or its ``message``,
    ``code``, ``type`` and a relayed ``metadata.raw``), top-level ``message`` /
    ``detail``. Nothing else in the body is read."""

    fields: list[Any] = []
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping):
            fields += [error.get("message"), error.get("code"), error.get("type")]
            metadata = error.get("metadata")
            if isinstance(metadata, Mapping):
                fields.append(metadata.get("raw"))
        else:
            fields.append(error)
        fields += [payload.get("message"), payload.get("detail")]
    return [str(f)[:_CONTENT_VERDICT_SCAN_CHARS] for f in fields if isinstance(f, (str, int))]


def _names_content_verdict(payload: Any) -> bool:
    from local_operator.providers.failover import names_content_verdict

    try:
        return any(names_content_verdict(text) for text in _error_fields(payload))
    except Exception:  # noqa: BLE001 — an unreadable body is simply not evidence
        return False


def _iter_sse_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Yield decoded ``data:`` payloads from an SSE byte stream.

    Once bytes have started arriving, a silence longer than
    ``STREAM_READ_TIMEOUT_S`` is treated as a stalled stream. The distinction
    this makes — and that httpx's own read timeout cannot — is between a model
    that has not started answering (legitimately minutes of silence for a
    reasoning model) and a connection that accepted the request and died
    (indistinguishable from thinking, for the whole request budget, with the UI
    spinning).
    """

    async def _gen() -> AsyncIterator[str]:
        buffer = ""
        async for chunk in _guarded_chunks(response):
            buffer += chunk
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.rstrip("\r")
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data:
                        yield data

    return _gen()


async def _iter_deepseek_sse_events(response: httpx.Response) -> AsyncIterator[str]:
    """Dispatch complete SSE events, never physical lines or an EOF tail.

    Native DeepSeek's DONE contract depends on the event's blank terminator.
    Assemble multiline data and universal line endings here rather than changing
    the permissive parser other compatibility providers already depend on. The
    shared text decoder and stall watchdog still own UTF-8/chunk timing.
    """
    buffer = ""
    data_lines: list[str] = []
    skip_lf = False
    first_text = True
    async for chunk in _guarded_chunks(response):
        if not chunk:
            continue
        if first_text:
            chunk = chunk.removeprefix("\ufeff")
            first_text = False
        if skip_lf:
            chunk = chunk.removeprefix("\n")
            skip_lf = False
        buffer += chunk
        while match := re.search(r"\r\n|\r|\n", buffer):
            line, buffer = buffer[: match.start()], buffer[match.end() :]
            # A CR is itself a terminator. If its optional LF arrives in the
            # next chunk, swallow that LF instead of inventing a blank event.
            if match.group() == "\r" and not buffer:
                skip_lf = True
            if not line:
                if data_lines:
                    yield "\n".join(data_lines)
                    data_lines.clear()
            elif line.startswith("data:"):
                value = line[5:]
                data_lines.append(value[1:] if value.startswith(" ") else value)
            elif line == "data":
                data_lines.append("")
            # Comments, event/id/retry and unknown SSE fields are not JSON data.
    # No EOF flush: even a complete-looking DONE without the blank event
    # terminator is truncation and is rejected by the native stream consumer.


def _reject_json_constant(value: str) -> Any:
    """Python's optional NaN/Infinity extension is not valid provider JSON."""
    raise ValueError(f"non-standard JSON constant: {value}")


async def _guarded_chunks(response: httpx.Response) -> AsyncIterator[str]:
    """``response.aiter_text()`` with a stall watchdog after the first chunk."""
    iterator = response.aiter_text().__aiter__()
    started = False
    while True:
        try:
            if started:
                chunk = await asyncio.wait_for(iterator.__anext__(), timeout=STREAM_READ_TIMEOUT_S)
            else:
                chunk = await iterator.__anext__()
        except StopAsyncIteration:
            return
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise httpx.ReadTimeout(
                f"stream stalled: no data for {STREAM_READ_TIMEOUT_S:.0f}s",
                request=response.request,
            ) from exc
        started = True
        yield chunk


def _sampling_params(request: ChatRequest, *, top_p_key: str = "top_p") -> dict[str, float]:
    """The sampling pair for this request, or nothing when the model rejects it.

    Empty dict rather than ``{"temperature": None}``: httpx serialises ``None``
    as JSON ``null``, and a provider that rejects the key rejects it just as
    hard with a null value — the whole point is that the key must not appear.

    An explicit ``request.temperature`` loses to the capability on purpose. A
    caller-set value the model cannot accept is a turn that 400s, not a
    preference worth honouring, and every caller inherits the spec's defaults
    anyway so "explicit" here rarely means "deliberate".

    ``top_p_key`` exists only because Gemini spells it ``topP``; the capability
    itself is provider-independent and lives on the spec.

    Each knob is resolved INDEPENDENTLY, and a ``None`` on the spec means OMIT
    that key so the vendor's own default applies (see ``_SAMPLING_POLICY``).
    Vendors diverge on the two constantly — Qwen documents temperature 0.7 with
    top_p 0.8 — so a family may legitimately seed one and omit the other, and
    an all-or-nothing pair would be unable to express that.
    """
    if not request.model.supports_sampling_params or is_gemini_4_or_later(request.model.model_id):
        # Defense-in-depth for Gemini 4+: Google's Gemini 4 Neon/Hydrogen guides
        # fix or reject sampling knobs; guarding here ensures even synthetic
        # ModelSpecs or manual ChatRequest overrides never leak temperature/top_p
        # onto Gemini 4+ across native, Vertex, OpenRouter, Radient, or compat wires.
        return {}
    params: dict[str, float] = {}
    temperature = (
        request.temperature if request.temperature is not None else request.model.temperature
    )
    if temperature is not None:
        params["temperature"] = temperature
    top_p = request.top_p if request.top_p is not None else request.model.top_p
    if top_p is not None:
        params[top_p_key] = top_p
    return params


#: Multiplier applied to a LOCAL token estimate before it is compared against a
#: provider-scale window.
#:
#: ``compaction/tokens.py`` is explicit that its numbers are "a RULER OF ITS OWN,
#: never a prediction of the bill": it counts with ``cl100k_base``, which is
#: OpenAI's tokenizer, so the gap against what a provider actually bills is a
#: per-MODEL property rather than a constant. The window is a PROVIDER figure, so
#: subtracting a raw local estimate from it mixes two rulers — the exact class of
#: bug that module records as having already shipped twice.
#:
#: **This scaling is a safety margin, not a prediction, and it is deliberately
#: confined to sizing the ASK.** Two independent measurements of the same
#: Anthropic ratio disagree by a lot: ``slope_fit.txt`` fits a real session
#: transcript (tool calls, images, cache scaffolding) at p50 1.82-1.96, while QA
#: measured plain conversational text live at 1.21-1.34. Both are probably right
#: about their own content, which is the point — a single number cannot predict
#: this, so it is not asked to. It is rounded UP to 2.0 for the Claude family so
#: the ask stays admissible on the expensive end, and the cost of being wrong on
#: the cheap end is bounded output headroom near the window and nothing below it.
#: Note also that ``ratio p50`` is a median: half the observed requests exceed it
#: by construction, which is another reason to round up rather than to treat the
#: figure as a forecast.
#:
#: What the scaling must NEVER do is decide a refusal — see
#: :func:`_estimated_prompt_tokens`, which returns the unscaled measurement
#: separately for exactly that reason.
#:
#: **Why 1.25, and why not the 2.00 an earlier revision used.** That 2.00 came
#: from reading ``slope_fit.txt``'s Anthropic ``ratio p50`` of 1.82-1.96 as a
#: multiplier. It is not one: those fits carry an INTERCEPT of 24k-50k tokens
#: (``inter=`` in the table), so the median is inflated by a fixed additive term
#: that a pure multiplier then re-applies proportionally to every prompt.
#:
#: A reviewer correctly noted that the same file's ``slope`` column is the fitted
#: coefficient with the intercept already removed, and reads 1.62-1.69 — above
#: this constant. That column is cited here so a future reader does not "correct"
#: this number upward on the strength of it. **It was tested directly and the
#: measurement does not support it**: if a 1.6x coefficient were a per-prompt
#: cost, the observed ratio would climb toward it as prompts grow. Measured live
#: across a 23x range it is flat — 1.174 at 4.5k local tokens, 1.174 at 18k,
#: 1.192 at 53k, 1.201 at 104k. The intercept is per-SESSION scaffolding those
#: fits absorbed, not a term each request pays again.
#:
#: Measured directly instead, live ``prompt_tokens`` over the local estimate on
#: the content agent sessions actually carry:
#:
#: =========================  =======
#: content                      ratio
#: =========================  =======
#: prose / markdown             1.098
#: source code                  1.166
#: log output                   1.167
#: mixed transcript             1.210
#: base64-ish text              1.219
#: =========================  =======
#:
#: QA measured 1.18 independently on its own corpus, and 1.183 as its worst
#: cross-family figure. 1.25 clears every one of those with headroom.
#:
#: **A known gap, stated rather than papered over.** Emoji-interleaved prose
#: measures **1.471**, above this constant. It is not covered, and raising the
#: constant to cover it would be a poor trade: at that ratio the prompt alone
#: crosses the window before any ask is added, so the case belongs to the refusal
#: (which keys on the unscaled measurement) rather than to a multiplier — while
#: every point of extra pessimism shrinks the reply budget of ordinary sessions,
#: which is the silent-truncation failure rounds 1, 3 and 4 each rejected.
#:
#: State it honestly: this is a CHOSEN CONSTANT bounded by measurement, not a
#: fitted parameter. An earlier revision defended 1.75 as the p50 of
#: ``slope_fit.txt``'s unattributed ``None/None`` rows, which claimed more
#: support than one median over an unlabelled bucket gives — and a median is the
#: wrong statistic for a safety margin anyway, since half the population exceeds
#: it by construction (review R18).
#:
#: A SINGLE value, not a per-family table. An earlier revision kept one and keyed
#: it on ``ModelSpec.provider`` — the registry hosting id — so every
#: aggregator-served Claude (``openrouter``, ``radient``, both real registry ids)
#: took a different number than the same model served directly, re-opening the
#: original HTTP 400 on the very provider this bug was reported against (review
#: R9). Measured properly, Anthropic lands where every other family does, so the
#: table decided nothing while still offering a way to get the routing wrong.
#:
#: Cross-family measurements agree: QA measured 1.005-1.183 across families, and
#: ``slope_fit.txt``'s non-Anthropic fits sit at 1.02-1.04. A family that is
#: genuinely more expensive earns a documented exception here, backed by live
#: measurement rather than by a fitted ratio carrying an intercept.
DEFAULT_ESTIMATE_SLOPE = 1.25


def _estimate_slope(model: ModelSpec) -> float:
    """Local-estimate-to-provider ratio for ``model``.

    Kept as a function rather than inlining :data:`DEFAULT_ESTIMATE_SLOPE` at the
    one call site because the ratio IS a per-model property — the value is
    uniform today only because measurement said so. A family that proves more
    expensive gets its exception here, where the routing question (match the
    model, never the provider that serves it — review R9) has already been
    settled, instead of reintroducing a lookup at the call site.
    """
    return DEFAULT_ESTIMATE_SLOPE


#: Characters per token for the system-block and tool-schema term, matching the
#: ratio ``compaction/tokens.py`` uses when tiktoken is absent. Deliberately a
#: local constant rather than an import of that module's private
#: ``_CHARS_PER_TOKEN_FALLBACK``: this is a coarse sizing input for one piece of
#: arithmetic, not a claim to share that module's estimator contract.
_CHARS_PER_TOKEN = 4

#: Tokens held back on top of the prompt estimate, covering what no estimate of
#: OUR message list can see: the provider's own per-request scaffolding (chat
#: templates, injected tool preambles, role framing). Re-derived for the precise
#: estimator — the previous 2048 was chosen against a 3.5-4.5x byte bound that
#: already dwarfed it, so it was inert wherever it was supposed to help (review
#: R4). 4096 is roughly a page of injected scaffolding and is the term that keeps
#: a SMALL prompt against a SMALL window from landing exactly on the boundary.
OUTPUT_CLAMP_SAFETY_MARGIN = 4_096

#: Smallest output ask worth sending on a window large enough to afford it.
#: Below this the reply cannot be a reply: QA measured ``x-ai/grok-4.6`` spending
#: **689 tokens on reasoning alone** at a 512-token cap and emitting zero visible
#: text, because reasoning tokens are billed against this same budget.
#:
#: This is a REFUSAL threshold, not a value that goes on the wire. See
#: :func:`_effective_max_tokens` for why silently sending a doomed cap is the one
#: outcome this must not produce.
#:
#: It is an ABSOLUTE token count, so it cannot be the whole story: on a small
#: window a constant reserve is a large fraction of the model. 4096 + the 4096
#: margin is the ENTIRE 8k window of ``gpt-4`` and ``moonshot-v1-8k``, which is
#: how every request to those models — including a one-token ``"hi"`` — came to
#: be refused. :func:`_output_reserve_tokens` scales it down for exactly that
#: case.
MIN_OUTPUT_TOKENS = 4_096

#: The most aggressive compaction trigger a user can configure
#: (``compaction.threshold_percent`` is a FLOAT setting bounded at 100%, see
#: ``settings_io.py``). :func:`_output_reserve_tokens` sizes itself against THIS
#: rather than the configured value, because its production call site cannot see
#: the configured value and a reserve that is safe at the extreme is safe at
#: every setting below it.
#:
#: Not the 1.0 the setting technically accepts. ``resolve_threshold_tokens``
#: clamps the trigger to ``window - 1``, so at extreme settings compaction fires
#: only when the session is already at the wall and leaves single-digit tokens
#: behind. No reserve can sit above such a trigger and still be a reserve — the
#: ordering would demand a reserve of zero, i.e. no refusal at all — so a strict
#: ordering is arithmetically impossible there, not merely untuned.
#:
#: What the ordering exists to protect is narrower than the ordering itself: the
#: refusal must never pre-empt a compaction pass that could ACTUALLY rescue the
#: turn. Past ~0.9 a pass reclaims less than a usable reply, so there is nothing
#: to pre-empt and the refusal is the correct outcome rather than a wedge. 0.90 is
#: the most aggressive setting at which a pass still frees enough to answer with
#: (20,000 tokens on a 200k window), which makes it the right bound to size
#: against.
MAX_SUPPORTED_THRESHOLD_PERCENT = 0.90


def _output_reserve_tokens(window: int, settings: CompactionSettings | None = None) -> int:
    """Tokens this clamp insists remain for the reply, or it refuses the request.

    The number that decides a refusal has to keep ONE ordering true at EVERY
    window size: **the refusal must never fire where compaction could still have
    rescued the session.** If it fires first, the turn dies non-retryably while
    the session sits below its compaction threshold — and the compaction
    summarizer takes this same code path, so the one remedy the error names
    cannot run either.

    The previous revision reserved a CONSTANT ``MIN_OUTPUT_TOKENS +
    OUTPUT_CLAMP_SAFETY_MARGIN`` (8192) while the compaction trigger is a
    FRACTION of the window. Two different shapes cannot hold a fixed ordering
    across a range, and this one inverted below ~41k: at 32,768 the refusal fired
    at 24,576 against a 26,214 trigger, and at 8,192 it fired unconditionally.
    That is the same wedge twice — which is why the reserve is now expressed in
    the trigger's own shape rather than re-tuned.

    The reserve is therefore the SMALLER of the absolute floor and a fraction of
    the window strictly under the compaction headroom, making the ordering true
    by construction:

        reserve <= window * (1 - trigger_fraction) * SAFETY
        =>  refusal point = window - reserve  >  window * trigger_fraction

    **The fraction is the one the trigger CANNOT exceed, not the configured
    one.** An earlier revision derived it from ``resolve_threshold_percent`` and
    documented that as the reason the ordering holds — but the sole production
    call site has no settings to pass (``ChatRequest`` carries none, and threading
    the session's config through every provider client is a far wider change than
    this fix). The parameter was therefore decorative in production: the reserve
    was pinned to the 0.80 default while the trigger used the user's real
    ``compaction.threshold_percent``, a first-class setting that reaches 1.0, and
    the two re-diverged for anyone who raised it — reproducibly refusing turns
    below the trigger at 0.90 on a 32k model, with ``/compact`` blocked in the
    same band (review R19, QA Q12).

    Deriving from ``MAX_SUPPORTED_THRESHOLD_PERCENT`` closes that by construction:
    a reserve small enough for the most aggressive trigger a user can configure is
    small enough for every less aggressive one, since the refusal point
    ``window - reserve`` only moves further above a trigger that moves down. The
    ordering then holds for EVERY setting without the function needing to observe
    any of them — which is the only way it can be true on a call site that cannot
    supply them.

    ``settings`` is retained for tests that pin the relationship against a
    specific configuration; production correctness must not depend on it.
    """
    if window <= 0:
        return MIN_OUTPUT_TOKENS
    # The configured value only ever makes the trigger EARLIER than this bound,
    # so honouring the maximum covers every configuration including the default.
    percent = MAX_SUPPORTED_THRESHOLD_PERCENT
    if settings is not None:
        percent = max(percent, resolve_threshold_percent(settings))
    # A QUARTER of the post-trigger headroom, not a half. The refusal subtracts
    # BOTH this reserve and a margin clamped to the same value, so a half left
    # `window - 2*reserve == percent * window` — the trigger exactly, with the
    # only separation coming from `int()` truncation (1-2 tokens, review R20).
    # A quarter makes the two subtractions sum to half the headroom, so the
    # designed cushion survives the margin instead of being cancelled by it.
    proportional = int(window * (1.0 - percent) * 0.25)
    return max(1, min(MIN_OUTPUT_TOKENS, proportional))


def _effective_max_tokens(request: ChatRequest) -> int:
    """The output cap to put on the wire, clamped to fit inside the window.

    Providers count ``prompt + max_tokens`` against the context window AT
    ADMISSION, before a single token is generated, so the output reservation is
    not free headroom — it is input capacity spent in advance. A listing that
    advertises a large completion cap therefore silently shrinks the usable
    prompt by exactly that amount.

    That is not hypothetical. OpenRouter advertises ``meta/muse-spark-1.3`` as
    ``context_length: 1048576`` with ``top_provider.max_completion_tokens:
    943718`` (0.9 of the window), which reaches the spec as
    ``max_output_tokens`` and goes out verbatim as ``max_tokens``. The provider
    then admits only ~104,858 tokens of prompt — 10% of a 1M model — and a real
    session died at ~113k input with ``requested about 1057079 tokens (102961 of
    text input, 10400 of tool input, 943718 in the output)``. 82 models in the
    live OpenRouter catalogue advertise exactly this 0.9 ratio (``x-ai/grok-4.6``
    at 500000/450000, ``x-ai/grok-4.20`` at 2000000/1800000), so this is latent
    for a large slice of the catalogue rather than one bad row.

    Compaction cannot rescue it: the trigger is a FRACTION of the window (~838k
    at the default 0.8), far above where the 400 lands, and a compacted prompt
    still carries the same reservation. The clamp has to live here, at body-build
    time, because this is the first point that knows both the window and the
    actual prompt — the spec knows the window and never sees the messages.

    **Sizing the prompt: two rulers, in preference order.** The window is a
    PROVIDER-scale number, so the subtrahend has to be one too. This mirrors
    ``AnthropicClient._cache_ttl_for``, which faces the same problem and resolves
    it the same way:

    1. ``request.context_tokens_hint`` — the provider's OWN count from the
       session's previous call. It is on the right ruler by construction and is
       used unscaled and WHOLE: it already covers the system blocks and tool
       schemas, because ``Usage.context_tokens`` is normalized in this same file
       as ``input + cache_read + cache_write``, i.e. the entire prompt the
       provider read. Adding a locally-estimated prefix on top of it double-counts
       (~21.8k phantom tokens with this repo's default tool set), which is review
       finding R7.
    2. :func:`estimate_messages_tokens` scaled by the model family's measured
       ratio, when no hint exists (a session's first call, a fork, a one-shot
       errand). Only this branch adds the system/tool term, because only here is
       the term genuinely missing.

    An earlier revision used :func:`messages_tokens_upper_bound` on the argument
    that over-estimating is "the safe direction". That reasoning was wrong and is
    recorded here so it is not reintroduced: the bound counts one token per BYTE,
    which is ~4.5x the real count on ASCII and jumps another ~4x the moment a
    single non-ASCII character (a curly apostrophe, an em dash, an accented name)
    flips a block to its ``4 * len`` branch. Subtracting that does not shave the
    ask, it consumes the window several times over — measured, a Claude Sonnet
    200k/64k session at **24% of its window** collapsed from 64000 to the floor
    and returned a real answer truncated mid-sentence with
    ``finish_reason='length'``. Trading a loud HTTP 400 on a handful of models
    for silent truncation on every long session is a worse failure in kind,
    because the user cannot see it happened. The direction-of-error argument
    holds only for a THRESHOLD test that must never read low; here the magnitude
    of the over-estimate is itself the cost.

    System blocks and tool schemas are charged too, not just messages. The 400
    above itemised **10,400 tokens of tool input** separately, and a system
    prompt plus JSON tool schemas is routinely tens of thousands of tokens — a
    term this size is the difference between a clamp that fits and one that
    overflows by exactly the part it forgot to count.

    The clamp only ever LOWERS the ask. That is what preserves
    ``Session.ERRAND_MAX_TOKENS``: a deliberate small ``request.max_tokens``
    (1024 for auto-naming) stays 1024 rather than being raised to fill the
    window. Returns ``0`` when neither the request nor the spec asks for a cap,
    which every call site already spells as "omit the key".

    Raises:
        ProviderError: when the window cannot fund even
            :data:`MIN_OUTPUT_TOKENS` of output. See below for why this refuses
            rather than sending a doomed cap.
    """
    # ``is None``, and never ``or``: the falsy form read an ask of ``0`` as
    # "nobody asked" and fell through to the ADVERTISED CAPABILITY, putting
    # 943,718 back on the wire on exactly the model shape this clamp exists for
    # (QA round 1, Q4). ``0`` can no longer arrive -- ``ChatRequest.max_tokens``
    # is ``ge=1`` -- but be exact about what the ``None`` arm is, because it is
    # easy to read as a guard it is not: an unbounded ask IS still reachable
    # through it. It preserves main's behaviour for a request the validator
    # never saw (``model_construct``, a test double, a caller that genuinely
    # named nothing), and such a request is read as asking for the model's own
    # published capability -- measured at 943,718 on muse-spark, unchanged from
    # main by design (review R2-m1, which caught this comment claiming the
    # opposite). What this delta changed is that ``0`` can no longer reach it.
    named = request.max_tokens
    requested = request.model.max_output_tokens if named is None else named
    if request.model.provider == "deepseek":
        # The documented 384K maximum is a capability, not a default budget.
        # Match native defaults (8K disabled, 64K thinking, 128K max) while
        # respecting explicit small errands and the advertised maximum.
        #
        # This ladder is a provider-native ASK, not a second policy, and the
        # distinction is load-bearing: the contract fills ``max_tokens`` from
        # ``DEFAULT_TURN_OUTPUT_TOKENS``, so ``request.max_tokens or ladder``
        # took the left branch on every rung and left the ladder unreachable in
        # production -- every rung asking the same number and ``max`` no longer
        # buying its 128K (review m1 / QA Q3). A bound the contract FILLED is an
        # upper limit for the provider's own default to sit under; an ask the
        # caller NAMED (an errand's 1024, a host's larger one) still wins
        # outright, which is what the ladder never overrode and still does not.
        effort = _reasoning_effort(request)
        default_budget = 8192 if effort == "none" else 131072 if effort == "max" else 65536
        if request.max_tokens_from_policy:
            requested = min(requested, default_budget)
        elif named is None:
            requested = default_budget
        else:
            requested = named
        if request.model.max_output_tokens > 0:
            requested = min(requested, request.model.max_output_tokens)
    if not requested or requested <= 0:
        # No cap asked for anywhere: the caller omits the key entirely and lets
        # the provider apply its own default. Clamping a value nobody set would
        # turn an absent key into a present one and CAP a model that currently
        # has no ceiling — strictly worse than the status quo.
        return 0

    window = request.model.context_window
    if not window or window <= 0:
        # An unknown window (the -1/0 sentinels the registry still produces for
        # an unlisted model) gives nothing to clamp against. Arithmetic on it
        # would invent a limit from a number that means "no data".
        return requested

    reserve = _output_reserve_tokens(window)
    # The margin is scaled by the same rule and for the same reason: it is an
    # absolute allowance for provider-side scaffolding, and on an 8k window a
    # flat 4096 of it is half the model.
    margin = min(OUTPUT_CLAMP_SAFETY_MARGIN, reserve)

    prompt, measured_prompt = _estimated_prompt_tokens(request)
    available = window - prompt - margin
    measured_available = window - measured_prompt - margin
    if available < reserve <= measured_available:
        # The scaled ask has collapsed below a usable reply while the MEASURED
        # prompt proves the session is not in the state the refusal exists for.
        # Only this narrow case is rescued: when the scaled ask is already
        # healthy it is the slope-protected number and must stand, or the
        # rescue would hand back an ask larger than the safety scaling permits
        # and re-open the overflow (caught by the muse-spark admission test).
        #
        # Restore a PROPORTIONATE ask, not a constant floor. Flooring at
        # ``MIN_OUTPUT_TOKENS`` was round-1's truncation defect returning by
        # another route: on the hint-less path (first call, forks, errands, the
        # compaction summarizer) a Sonnet session at 50% occupancy asked for
        # 4,096 with ~95k tokens of real headroom, and returned an answer cut
        # mid-word with ``finish_reason='length'`` where main completed it. The
        # margin may size the ask DOWN from what the spec wanted; it may not
        # decide the size on its own once the measurement has shown the request
        # is healthy.
        #
        # The restore is bounded by the reserve rather than allowed to consume
        # ``measured_available`` outright. Handing back the full measured
        # headroom would discard the family scaling completely and re-open the
        # very overflow this clamp exists to prevent — the measured figure is a
        # LOCAL count, and a Claude prompt really bills up to ~1.9x it, so an ask
        # sized against it admits a request the provider then rejects. Verified
        # by the suite: the unbounded form failed both the muse-spark admission
        # test and the expensive-tokenizer one.
        #
        # It continues the TAPER on the measured figure rather than flattening to
        # a constant. Granting exactly ``reserve`` made the ask a cliff: 15,908 at
        # 75% occupancy and then 4,096 flat at 80%, 88% and 95% alike, discarding
        # up to 264k tokens on a 1M model and truncating a live answer mid-sentence
        # that main completed (QA Q11). That is the margin deciding the size, which
        # is the failure rounds 1 and 3 both rejected.
        #
        # The bound is ``measured_available`` discounted by the worst ratio
        # actually OBSERVED on real content, not by the slope. Measured live
        # against this provider, agent-shaped content bills 1.10-1.21x the local
        # estimate (prose 1.098, code 1.166, logs 1.167, mixed transcript 1.210,
        # flat across a 23x size range), so the slope's 1.35 is a deliberate
        # over-estimate for the TAPER — where being wrong costs only headroom —
        # while the rescue needs the tighter figure to stay proportionate.
        #
        # Erring here is bounded in the direction this project has chosen three
        # times: an ask that is slightly too large produces a loud, retryable HTTP
        # 400 — exactly what main already does at these sizes — whereas an ask that
        # is too small produces a silent truncation the user cannot see.
        #
        # A RESIDUAL GAP remains above ~78% occupancy and is stated rather than
        # hidden: the slope is a bound, not a prediction, so where content bills
        # nearer 1.10 the ask is smaller than the provider would have allowed.
        # Measured live at 78.2% occupancy the branch asked 18,128 and the model
        # used 18,128 of the 21,174 tokens main's answer took — a graceful
        # truncation of the tail rather than the mid-sentence cut at 4,096 that
        # this replaced. Closing it entirely means lowering the slope until it no
        # longer bounds the overflow it exists to bound; the trade is deliberate,
        # and compaction fires at 80% of the window, so this band is narrow.
        available = max(available, min(requested, reserve))
    if available >= requested:
        # The overwhelmingly common case, and the one an earlier revision broke:
        # an ordinary prompt against a sanely advertised cap sends the spec's
        # number untouched. Anthropic (200k/64k, 1M/128k) and OpenAI (272k/128k)
        # come out byte-identical at every realistic session size.
        return requested

    # There is deliberately NO separate escape hatch for an explicit small ask
    # here. One existed for two rounds and was dead code both times: first
    # comparing against ``available`` (a contradiction no input could satisfy,
    # review R16), then against ``measured_available``, which the rescue above now
    # subsumes — ``min(requested, reserve)`` already returns an explicit ask that
    # is smaller than the reserve, so the caller's own number is honoured before
    # this point. Verified across 585 (window, explicit, occupancy) states: an
    # explicit ask is never raised and never refused while the measurement can
    # fund it, which is the ``Session.ERRAND_MAX_TOKENS`` guarantee. Re-adding a
    # branch here would restore the dead code, not the protection.
    if available < reserve:
        # REFUSE rather than send a cap too small to answer with. Sending it
        # anyway is the one outcome worse than the bug this fixes: reasoning
        # tokens are billed against this same budget (grok-4.6 spent 689 of them
        # thinking at a 512 cap), and ``harness/loop.py`` only retries a
        # COMPLETELY silent truncation — ``silent = not assistant.text and not
        # assistant.tool_calls`` — so a partial answer is accepted with no notice
        # and the user reads a confidently truncated reply.
        #
        # The refusal is judged on ``measured_prompt``, NOT on the scaled
        # estimate, and that distinction is the whole of review finding R8. A
        # scaled figure can exceed the window on a session that is genuinely
        # fine, and refusing there wedges it: the turn dies non-retryably while
        # the session sits BELOW its compaction threshold, and the compaction
        # summarizer — which takes this same path — is refused too, so the one
        # remedy the error names cannot run. Measured, a 200k Anthropic model
        # past ~135k local tokens could not compact at all.
        #
        # Keying on the unscaled figure is half of what makes the invariant hold;
        # :func:`_output_reserve_tokens` is the other half. An earlier revision
        # reserved a constant 8192 and claimed the ordering held "for every window
        # above ~41k, below which a model is too small for the trigger to help
        # anyway". The first clause was true and the second was false —
        # ``resolve_threshold_tokens`` returns a working trigger at 16k and 32k,
        # and the refusal fired beneath it there, wedging exactly as before one
        # window-band lower. The reserve is now a fraction of the same window the
        # trigger is a fraction of, so the ordering holds BY CONSTRUCTION at every
        # size rather than over a tested range.
        #
        # Compaction therefore always gets its chance first, and the summarizer's
        # own call — a fresh prefix, not the bloated transcript — measures small
        # and is never refused.
        #
        # A residual false refusal remains and is ACCEPTED rather than
        # overlooked: the local estimator can itself over-state a prompt (QA
        # measured ~8.8k high at ~93% occupancy), so a request with a little real
        # headroom left can be refused. That band sits far above the compaction
        # trigger, it is not a regression — the pre-fix behaviour there is an
        # HTTP 400 from the provider — and the two failures differ only in which
        # side reports them. Closing it would mean trusting a local count at
        # exactly the occupancy where being wrong is most expensive.
        from local_operator.providers.local import LOCAL_PROVIDER_IDS

        advice = "Compact the conversation or start a new session."
        if request.model.provider in LOCAL_PROVIDER_IDS:
            history = any(message.role == "assistant" for message in request.messages)
            advice = (
                ("Compact the conversation, or increase " if history else "Increase ")
                + "the model's loaded server context where supported, or choose a "
                "larger-context model. Then reselect it with /model or restart. "
                "Check the model's context override in /settings; if the server "
                "cannot report capacity, set it to the server's actual capacity. "
                "Client context overrides do not resize the server."
            )
        raise ProviderError(
            None,
            (
                f"prompt is too large for {request.model.model_id}: about "
                f"{measured_prompt:,} tokens of input against a {window:,}-token "
                f"context window leaves under {reserve:,} tokens for the "
                f"reply. {advice}"
            ),
            kind="request",
            # Raised while BUILDING the body, before any client opens a
            # connection: the provider never saw this prompt. Without the flag
            # ``agent_end.provider_failure`` published ``request_sent: true``
            # for a turn that never left the machine (release review O-1, PR
            # #5041), which tells a supervisor work may have started upstream.
            request_sent=False,
        )
    return available


def _estimated_prompt_tokens(request: ChatRequest) -> tuple[int, int]:
    """Prompt size for :func:`_effective_max_tokens`, as ``(scaled, measured)``.

    TWO numbers, because they answer two different questions and conflating them
    is review finding R8:

    * ``scaled`` carries the safety margin and sizes the ASK. Erring high here
      costs a little output headroom near the window and nothing at all below it.
    * ``measured`` is the best unembellished figure available — the provider's
      own count when there is one, the raw local estimate otherwise. It decides
      whether the request is REFUSED. A refusal must never rest on our own
      inflation: that is what wedged sessions that were fine and blocked the
      compaction pass that would have rescued them.

    On the hinted branch both retain the conversation's measured provider
    prefix. Output sizing adds a margin to the appended local suffix; refusal
    uses the separate unscaled suffix so that margin cannot refuse a prompt
    that still has measured headroom.

    The hint is used WHOLE. ``Usage.context_tokens`` is normalized in this file
    as ``input + cache_read + cache_write`` — the entire prompt the provider
    read, system blocks and tool schemas included — so the prefix term below
    belongs only to the estimated branch. Adding it to a hint double-counts it
    (R7).
    """
    hint = request.context_tokens_hint
    if (
        hint is not None
        and hint > 0
        and request.context_tokens_hint_model
        == f"{request.model.provider}/{request.model.model_id}"
    ):
        # The conversation owner already added the appended suffix. No second
        # slope or prefix term. A calibrated same-model count above the window
        # is evidence of overflow, not evidence that the calibration is stale.
        # Model switches are rejected by provenance above; discarding a valid
        # oversized hint would lose the measured prefix and admit an overflow.
        measured_hint = request.context_tokens_hint_measured
        return hint, measured_hint if measured_hint is not None else hint

    # The provider-bound estimate must measure the same raw tool row the wire
    # encoder will send; analytics and durable history keep using the receipt.
    wire_messages = request.wire_messages()
    # A document renders at most its share of the window, whatever its charge
    # (``document_render_excess``); the refusal below must not rest on the
    # window-blind figure the compaction trigger is happy to over-state.
    local = estimate_messages_tokens(wire_messages) - document_render_excess(
        wire_messages, request.model.context_window
    )

    extra_chars = sum(len(block) for block in request.system_blocks)
    for tool in request.tools:
        # ``len(str(...))`` rather than a json.dumps round trip: this runs per
        # tool on every request across all four clients, and a character count of
        # the schema is as good an input to a /4 estimate as its exact
        # serialization would be (review R6).
        extra_chars += len(tool.name) + len(tool.description) + len(str(tool.parameters))
    prefix = int(extra_chars / _CHARS_PER_TOKEN)

    visible = local + prefix
    native = request.native_context_tokens
    return int(visible * _estimate_slope(request.model)) + native, visible + native


def _inline_ui_hint_tokens(request: ChatRequest) -> int:
    # Only serializers that send the hint count it, wherever they place it (a
    # tail row, or the Anthropic thinking HEAD row). It contributes to this
    # request's admission, but is not part of the stored conversation measure.
    hint = request.inline_ui_hint
    return (len(hint) + 3) // 4 if hint is not None else 0


def _fold_chat_inline_ui_hint(messages: list[dict[str, Any]], hint: str) -> None:
    """Fold ``hint`` into the leading system message for Chat Completions.

    Any OpenAI-compatible Chat Completions gateway may serve a strict chat
    template (Mistral Instruct and friends reject an extra user row after the
    ordinary user turn), so the discovery hint rides the last leading system
    message instead of a tail row. Preserves strict ``system -> user`` role
    alternation (no trailing user row, no mid-thread developer role) and
    leaves ``cache_control`` markers on earlier cached system blocks intact.
    Combined with :func:`inline_ui_hint_binds_head`, the system prefix stays
    byte-stable across turns for upstream prompt caching and signed thinking.
    """
    last_system_idx = -1
    for idx, entry in enumerate(messages):
        if entry.get("role") == "system":
            last_system_idx = idx
        else:
            break
    if last_system_idx < 0:
        messages.insert(0, {"role": "system", "content": hint})
        return
    target = messages[last_system_idx]
    content = target.get("content")
    if isinstance(content, list):
        target["content"] = [*content, {"type": "text", "text": f"\n\n{hint}"}]
    elif isinstance(content, str) and content:
        target["content"] = f"{content}\n\n{hint}"
    else:
        target["content"] = hint


def thinking_binds_prefix(model: ModelSpec) -> bool:
    """Whether a request for ``model`` turns thinking on (signed blocks follow).

    The SAME rule as :func:`_reasoning_effort` (which decides whether
    ``body["thinking"]`` is written), stated on the model so a caller that has
    no request yet (the session's inline-UI head latch) asks the identical
    question the body builder will. ``"none"`` explicitly opts out of thinking
    so it never binds the prefix.
    """
    level = model.reasoning_effort
    return bool(level) and level != "none" and level in model.reasoning_efforts


def inline_ui_hint_binds_head(model: ModelSpec) -> bool:
    """Whether the inline-UI hint must ride a FIXED head row for ``model``.

    True on:
    - the Anthropic Messages body (first party and Bedrock invoke) with
      thinking on: there :meth:`AnthropicClient._build_body` pins the hint at
      ``messages[0]``, and every signed thinking block is bound to all content
      before it, so the head row is part of each signature's prefix.
    - Radient (``model.provider == "radient"``): ``OpenAICompatClient`` folds
      the hint into the initial system message so strict chat templates keep
      ``["system", "user", ...]`` alternation and upstream prompt caches and
      Anthropic signed thinking stay byte-stable across turns.
    - Every other chat-completions provider (registered wire
      ``"openai-compat"``, except ``openai`` whose chat-vs-responses mode is
      resolved from settings elsewhere): ``OpenAICompatClient._build_body``
      folds the hint into the leading system message, so the system prefix is
      part of every request's cached head and must stay byte-stable across
      turns — the session latches it per conversation.

    The session therefore latches the hint per conversation for these models
    (``Session._inline_ui_head_hint``). Bedrock Converse never encodes the hint
    (``bedrock/converse.py``), so a latched hint reaching it is inert.
    """
    if model.provider == "radient":
        return True
    from local_operator.providers.registry import (
        get_provider_definition,
        is_anthropic_messages_wire,
    )

    definition = get_provider_definition(model.provider)
    wire = definition.wire if definition is not None else None
    if wire == "openai-compat":
        # OpenAI is excluded: whether it uses Chat Completions or Responses is
        # decided from settings by the caller, and Responses keeps its own
        # placement rules.
        return model.provider != "openai"
    return is_anthropic_messages_wire(wire) and thinking_binds_prefix(model)


def carries_signed_thinking(messages: Sequence[Any]) -> bool:
    """Whether ``messages`` hold an assistant turn with stored Anthropic thinking.

    Such a turn is replayed with its signed blocks, each bound to everything
    before it, so the head of the conversation is frozen while it is present.
    Conservative on purpose: a payload the replay gate would refuse (another
    model or credential) still counts, which only keeps the latch longer.
    ``_anthropic_native_payload`` writes a payload only when thinking streamed.
    """
    for message in messages:
        if getattr(message, "role", None) != "assistant":
            continue
        payload = (getattr(message, "provider_payload", None) or {}).get("native_replay")
        if isinstance(payload, dict) and payload.get("protocol") == _ANTHROPIC_NATIVE_PROTOCOL:
            return True
    return False


def _reasoning_effort(request: ChatRequest) -> str | None:
    """The effort level to send, or ``None`` when the key must not appear.

    Same omission rule as :func:`_sampling_params`, and for the same reason: a
    model with no effort ladder rejects the key however politely it is spelled,
    so the body must not carry it at all. Each client then places the value
    under its own family's key — the level names are shared vocabulary, the
    key is not.

    The level is re-checked against the spec's ladder rather than trusted,
    because the spec is mutable at runtime: ``/effort`` and ``shift+tab`` write
    it, and a fallback can swap the model underneath it. A value the model does
    not accept is dropped here rather than sent, which costs one turn's worth of
    depth instead of the whole turn.
    """
    level = request.model.reasoning_effort
    if not level or level not in request.model.reasoning_efforts:
        return None
    return level


def _together_map_effort(effort: str) -> str:
    """Map a caller effort spelling to one Together AI accepts.

    Ported from Radient agent-server ``togetherMapEffort`` (measured
    2026-10-16, poc A3): Together direct answers HTTP 400 to ``minimal`` and
    ``medium`` while accepting ``low`` | ``high`` | ``xhigh`` | ``max``
    (``none`` is translated separately into ``reasoning: {"enabled": False}``).
    Unknown spellings pass through unchanged (fail-open).
    """
    if effort == "minimal":
        return "low"
    if effort == "medium":
        return "high"
    if effort == "auto":
        return "max"
    return effort


def _together_effort(request: ChatRequest) -> str | None:
    """The effort level to translate onto the Together AI wire, or ``None``.

    Accepts rungs directly on ``request.model.reasoning_efforts`` as well as
    caller spellings (``minimal`` / ``medium`` / ``auto``) whose Together-mapped
    rung lies on that ladder, so a caller or failover carrying ``minimal`` or
    ``medium`` onto Together translates monotonically (``low`` / ``high``)
    instead of silently dropping reasoning effort or 400ing. Non-reasoning
    models (empty ``reasoning_efforts``) still return ``None``.
    """
    level = request.model.reasoning_effort
    ladder = request.model.reasoning_efforts
    if not level or not ladder:
        return None
    if level in ladder:
        return level
    if _together_map_effort(level) in ladder:
        return level
    return None


def _fast_mode_support(request: ChatRequest) -> "FastModeSupport | None":
    """How to ask for fast service on this request, or ``None`` to send nothing.

    Same omission rule as :func:`_reasoning_effort` and :func:`_sampling_params`,
    and for a sharper version of the same reason: a route that does not sell a
    fast tier rejects the key outright. Measured 2026-09-04, the ChatGPT/Codex
    backend answers ``HTTP 400 {"detail":"Unsupported service_tier: fast"}`` and
    xAI answers ``HTTP 422`` for a value outside its enum, so a body that
    carries the key "just in case" fails every turn.

    BOTH conditions are re-checked here rather than trusted, because the spec is
    mutable at runtime: ``/fast`` writes ``fast_mode`` and a fallback can swap
    the model underneath it. Dropping the key on a target that cannot serve it
    costs one turn's latency rather than the whole turn.
    """
    spec = request.model
    if not getattr(spec, "fast_mode", False):
        return None
    if not getattr(spec, "supports_fast_mode", False):
        return None
    return fast_mode_support(spec.provider, spec.model_id)


def _replayable_tool_arguments(call: ToolCall) -> dict[str, Any]:
    """The argument OBJECT to replay for ``call``, never a parse failure.

    ``raw_arguments`` is the provider's verbatim argument string and is
    normally replayed byte-for-byte, because a model that emitted
    non-canonical JSON must see its own bytes back. But the string is NOT
    guaranteed to be valid JSON: :meth:`AgentLoop._assemble_tool_call` builds
    it by concatenating the streamed argument deltas, so a turn that ends
    mid-call — an abort, a dropped stream, a provider 5xx between deltas —
    stores a truncated fragment like ``{"path": "/tmp/x.py"`` and leaves
    ``arguments`` empty because it could not parse it either.

    That fragment is then permanent: it is written to the transcript and
    replayed on EVERY later request in the session. Parsing it here without a
    guard raised ``JSONDecodeError`` out of body construction, which
    :func:`~local_operator.providers.failover.wrap_transport_error` could only
    read as a transient provider fault — so the harness retried, rebuilt the
    same body, failed identically, and reported the session's own corrupt row
    as the provider being unwell. Every subsequent turn died the same way and
    the session could not be continued at all.

    A fragment carries no recoverable intent, so the fallback is
    ``call.arguments`` (``{}`` for a call the loop could not parse). The pairing
    tool result already tells the model the call did not complete, which is the
    truth the next turn needs; replaying an unparseable argument list buys
    nothing and costs the session.
    """
    # Empty joins `None` rather than being read as `{}`: an empty string is not
    # a call the model made, it is the absence of one, and `call.arguments`
    # is the better answer for it whenever the loop managed to fill it.
    if not call.raw_arguments:
        return call.arguments
    try:
        parsed = json.loads(call.raw_arguments)
    except json.JSONDecodeError:
        # ONCE per corrupt call, not once per request: this parse runs at the
        # replay boundary for every call in the whole history on every request,
        # and an audit of one run counted 221 such lines for 8 distinct calls —
        # which reads as 221 incidents and buries the shape. Deduplicated
        # lines make N mean N, and the fragment's first bytes name the
        # corruption a later reader would otherwise have to reproduce.
        _log_once(
            "tool call %s (%s) carries unparseable raw arguments "
            "(%d bytes, starts %r); replaying parsed arguments instead — the "
            "fragment is permanent in the transcript and is salvaged on "
            "every later request",
            call.id,
            call.name,
            len(call.raw_arguments),
            call.raw_arguments[:80],
        )
        return call.arguments
    # A non-object parse (a bare string or list from a confused model) is just
    # as unusable as a fragment: the wire shape here is an object.
    return parsed if isinstance(parsed, dict) else call.arguments


def _replayable_tool_arguments_json(call: ToolCall) -> str:
    """The argument STRING to replay, for the providers that take one.

    Verbatim when ``raw_arguments`` is valid JSON — byte fidelity matters for a
    model reading back its own call — and a re-encode of the salvaged object
    otherwise. See :func:`_replayable_tool_arguments` for why the raw string
    cannot be trusted. OpenAI-shaped providers did not crash on the fragment
    the way Anthropic did; they were handed invalid JSON on the wire and
    rejected the request instead, which is the same dead session by a longer
    route.
    """
    raw = call.raw_arguments
    # Parse the raw value ITSELF, never `raw or "{}"`: that spelling validates
    # the placeholder and then returns `raw`, so an empty string passed the
    # check and went out as an empty body — invalid JSON on the wire, the exact
    # failure this function exists to prevent. Today's assembler normalizes
    # empty to None (`loop.py`, `raw or None`), but the field is typed `str |
    # None` and transcripts are external input, so the guard cannot lean on it.
    #
    # The `startswith` pre-check skips the parse for strings that CANNOT be an
    # object. It does not speed up the common path — a valid object starts with
    # `{` and is still parsed in full — so the win is confined to the
    # non-object case, where a large string is otherwise decoded in its
    # entirety only to be thrown away. Worth keeping because this runs for
    # every tool call in the whole history on every request, and `lstrip` on a
    # string with nothing to strip returns the same object.
    if raw is not None and raw.lstrip().startswith("{"):
        try:
            if isinstance(json.loads(raw), dict):
                return raw
        except json.JSONDecodeError:
            pass
    return json.dumps(_replayable_tool_arguments(call))


class WireCannotCarryAudio(ProviderError):
    """An audio block reached a wire that cannot carry one, structurally.

    Raised by the renderers rather than dropping the block, because a dropped
    recording is a message the user watched leave and the model never got. The
    three cases that reach it are structural, not provider verdicts: the
    OpenAI Responses API (audio input is a Chat Completions pattern today), the
    Anthropic messages API (no audio input), and an OpenAI-compatible chat
    request whose captured container is neither of the two ``input_audio``
    formats (wav/mp3 — v1 does not transcode). A ``ProviderError`` so the loop
    renders it exactly like the neighbouring structural refusals ("the
    selected model does not support required tool use"): the sentence is the
    diagnosis, and the turn neither retries the same body nor pretends the
    request was the provider's to answer.
    """

    def __init__(self, sentence: str) -> None:
        # Raised by the renderers, so before any HTTP call: the 400 is the
        # harness's own classification, never a status the provider sent, and
        # ``request_sent=False`` keeps ``agent_end.provider_failure`` from
        # reporting either as received.
        super().__init__(400, sentence, retryable=False, request_sent=False)


def audio_format_refusal(model: ModelSpec, mime: str) -> str | None:
    """Why ``model``'s wire cannot carry a recording in ``mime``, or ``None``.

    THE ADMISSION-TIME MIRROR OF THE RENDERERS, and it must stay one: the
    renderers are the authority on what each wire takes (this function and
    ``_message_to_openai``'s ``input_audio`` arm / the Google body builder
    must agree, or a capture is refused that the wire would have taken — or
    worse, admitted and then refused mid-turn, the sticky wedge agent review
    round 1 (M2) measured: the row was already durable, so EVERY later
    request on that wire re-rendered the block and re-failed before a single
    HTTP call). Returns the CLAUSE a refusal sentence embeds, never a full
    sentence: the model label belongs to the caller, which holds it.

    The answers, by wire (``get_provider_definition`` — the same lookup
    ``client_for_spec`` performs):

    * ``google`` — the inline audio part takes Gemini's documented mime list
      (``stt.audio.GOOGLE_MODEL_AUDIO_MIME_TYPES``, kept verbatim from the
      vendor page).
    * ``anthropic`` — no audio at all; the renderer refuses structurally, so
      admission refuses first.
    * ``mock`` — nothing is rendered, so nothing can fail: the test wire is
      never a refusal here (every fixture that stands in for a capable model
      uses provider ``test``).
    * everything else — the OpenAI-compatible chat ``input_audio`` part takes
      wav or mp3 only (``stt.audio.format_for_model_wire``). A spec that ALSO
      states ``supports_responses_api`` is still treated as the chat wire
      here: which body an ``openai`` spec uses is a per-process SETTING
      (``model.configure._openai_api_mode``) this layer deliberately does not
      read, and every shipped audio row is documented as Chat Completions
      (``model/registry.py``, the gpt-audio family). The Responses body's own
      structural refusal remains the backstop for that configuration.

    Capability is NOT this function's question: the renderers don't ask it
    themselves, and the two callers (the admission gate and the history strip
    in ``session/session.py``) check ``supports_audio_input`` first. Keeping
    the two questions apart is what lets a format refusal say "the model
    accepts audio, but not this capture" without re-deriving the capability
    sentence.
    """
    from local_operator.providers.registry import (
        get_provider_definition,
        is_anthropic_messages_wire,
    )

    definition = get_provider_definition(model.provider)
    wire = definition.wire if definition is not None else ""
    if wire == "google":
        if mime in stt_audio.GOOGLE_MODEL_AUDIO_MIME_TYPES:
            return None
        return (
            f"the inline audio part does not take {mime}; Gemini documents "
            "wav, mp3, aiff, aac, ogg, flac, mpeg, m4a, l16, opus, alaw, "
            "mulaw and webm"
        )
    if is_anthropic_messages_wire(wire):
        return "the Anthropic messages API cannot carry audio input"
    if wire == "mock":
        # NOT a refusal, deliberately: the mock wire renders no request at all,
        # so no capture can fail on it — and the test fixtures that stand in
        # for a capable model (provider ``test``) go through here.
        return None
    if stt_audio.format_for_model_wire(mime) is not None:
        return None
    return f"the chat audio part takes wav or mp3 only (this capture is {mime})"


def _is_empty_assistant(message: Message) -> bool:
    """Is ``message`` an assistant turn with nothing on it a provider accepts?

    The harness persists an assistant message for EVERY model turn, including
    turns that died before producing a single token — an errored stream, an
    abort during thinking, a rate-limited request (``harness/loop.py`` appends
    the message and then sets ``stop_reason="error"/"aborted"``). Replayed
    verbatim, that turn serializes as an assistant message with empty content,
    and strict OpenAI-compatible providers reject the whole request: Moonshot/
    Kimi answers HTTP 400 "the message at position N with role 'assistant'
    must not be empty" (observed live 2026-08-19 switching a session from Qwen,
    which tolerates the empty turn, to Kimi, which does not). Anthropic
    likewise 400s on an empty content array.

    So every wire client drops these turns at body-build time — the same
    boundary where empty TOOL results are already backfilled (see
    ``EMPTY_TOOL_RESULT_TEXT``). Dropped rather than backfilled because a
    backfill would put words in the assistant's mouth that it never said, and
    the turn carries zero information: no text, no images, and — decisive for
    wire legality — no tool calls, so nothing downstream (a tool message, an
    Anthropic ``tool_result`` pairing) references it. Fixing the render rather
    than the transcript also repairs every EXISTING session that already
    carries such a turn, which is the actual failure mode: the 400 appears
    hundreds of messages deep, long after the errored turn was written.

    Whitespace-only text counts as empty: it renders to content a strict
    provider may still reject, and dropping it loses nothing a model could
    read. Assistant turns with tool calls are NEVER empty in this sense —
    the calls are the content.
    """
    if message.role != "assistant" or message.tool_calls:
        return False
    if any(isinstance(block, (ImageContent, AudioContent)) for block in message.content):
        return False
    return not message.text.strip()


@functools.lru_cache(maxsize=1024)
def _log_once(message: str, *args: object) -> None:
    """Emit ``logger.warning(message, *args)`` once per distinct warning.

    The replay boundary runs for every call in the whole history on every
    request, so a warning about one PERSISTENT condition fires dozens of
    times: one run's log carried 221 ``unparseable raw arguments`` lines for
    8 distinct calls, and a reader counting lines counts incidents that are
    not distinct (that is how a third of one run's calls were repaired in
    flight without anyone noticing). Deduplicating here makes N lines mean N
    problems, which is what a later investigation must be able to do before
    it can say anything about frequency.

    Keyed on the formatted text, so callers pass the call's identity in
    ``args`` (hashable values only — strings, ints) and get exactly one line
    per distinct repair. The cache is bounded so a long-lived server cannot
    grow it without bound; eviction can only ever cost one extra line for an
    ancient call.
    """
    logger.warning(message, *args)


_HARNESS_CONTINUATION = (
    "[harness continuation — not an operator message]\n"
    "Continue the pending turn from the existing conversation and tool results."
)


def _continuation_tokens() -> int:
    return estimate_messages_tokens([Message.user(_HARNESS_CONTINUATION)])


def _claude_rejects_assistant_prefill(model_id: str) -> bool:
    """Claude 4.6+ rejects a final assistant turn; keep legacy prefill intact.

    See Claude's prompting best practices, “Migrating away from prefilled
    responses”. Callers must first project hosted ids to their Claude ids.
    """
    from local_operator.model.registry import _anthropic_family

    slug = model_id.partition(":")[0].replace(".", "-")
    if not slug.startswith("claude-"):
        return False
    family = _anthropic_family(slug)
    return family is not None and family[1] >= (4, 6)


_OPENROUTER_CHAT_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
_OPENROUTER_RESPONSES_ENDPOINT = "https://openrouter.ai/api/v1/responses"

# Multi-upstream aggregators where endpoint/credential provenance identifies the
# aggregator account rather than the upstream host that minted opaque
# ``reasoning_details`` signatures. Replay MUST fail closed whenever upstream
# attribution is missing, rejected, or not guaranteed by the wire route.
_MULTI_UPSTREAM_AGGREGATOR_PROVIDERS = frozenset({"openrouter", "radient", "radient-key"})

# Radient flavours authorized to replay Vertex Gemini ``extra_content.google.thought_signature``
# blocks captured from Radient's own SSE stream. Signatures never leak to other
# providers (OpenRouter, OpenAI, Together, DeepSeek, Bedrock, custom gateways).
# ``agent-server`` strips signatures if an org switches routing tier mid-session
# away from Gemini, so gating on Radient + Vertex served provider + Gemini served
# model preserves multi-turn Gemini tool loops safely on both ``radient/auto``
# and explicit ``radient/google/gemini-*`` routes.
_RADIENT_REPLAY_PROVIDERS = frozenset({"radient", "radient-key"})
_RADIENT_VERTEX_SERVED_PROVIDERS = frozenset({"vertexai", "Google Vertex"})
# Settings that, each on its own, only say which hosts to prefer. OpenRouter documents
# the two ``preferred_*`` thresholds as never preventing a request from running, unlike
# ``max_price``. Radient's ``auto`` route picks its own host, so losing one breaks no
# limit the user set. Everything NOT listed here is refused there, so a new preference
# fails closed by default.
_RADIENT_AUTO_DROPPABLE_PREFERENCES = frozenset(
    {
        "sort",
        "order",
        "allow_fallbacks",
        "preferred_min_throughput",
        "preferred_max_latency",
    }
)
# Synthetic Vertex sentinel stamped server-side only; ``agent-server`` rejects
# literal client-supplied values with HTTP 400 ``invalid_thought_signature``.
_SKIP_THOUGHT_SIGNATURE_SENTINEL = "skip_thought_signature_validator"

# Direct Meta Responses replay over Radient Chat Completions. Authorized ONLY
# for the registered direct Meta binding; any additional gateway Muse model
# requires its own explicit binding/format rather than enabling
# ``meta-responses-v1`` across arbitrary ``meta/*`` slugs.
_RADIENT_META_PROVIDER = "meta"
_RADIENT_META_FORMAT = "meta-responses-v1"
_RADIENT_META_BLOCK_TYPE = "reasoning.encrypted"
_RADIENT_META_REGISTERED_MODELS: dict[str, str] = {
    "meta/muse-ember-1.1": "muse-ember-1.1",
}
_RADIENT_META_MODEL_CANONICAL: dict[str, str] = {
    canonical: canonical for canonical in _RADIENT_META_REGISTERED_MODELS
} | {bare: canonical for canonical, bare in _RADIENT_META_REGISTERED_MODELS.items()}
_RADIENT_META_BLOCK_KEYS = frozenset({"type", "format", "id", "data", "index"})
_RADIENT_META_MAX_BLOCK_BYTES = 64 * 1024
_RADIENT_META_MAX_MESSAGE_BYTES = 512 * 1024
_RADIENT_META_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_RADIENT_META_MAX_INDEX = (1 << 31) - 1
_RADIENT_ROUTING_HEADER_RE = re.compile(r"^[A-Za-z0-9._/:@-]+$")
_RADIENT_META_UNPLANNED: Any = object()

_CLAUDE_RELAY_ENDPOINTS = {
    "openrouter": _OPENROUTER_CHAT_ENDPOINT,
    "radient": f"{DEFAULT_RADIENT_API_BASE_URL}/chat/completions",
    "radient-key": f"{DEFAULT_RADIENT_API_BASE_URL}/chat/completions",
}


def _anthropic_continuation_row() -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": _HARNESS_CONTINUATION}]}


def _google_user_boundary(turns: list[dict[str, Any]], *, native: bool = False) -> int:
    """Close a rendered Google request without inventing an operator prompt.

    Google rejects assistant/model prefill, including imported histories after
    switches and failover. Repair the FINAL wire shape, not session history:
    empty assistants and invalid tool pairs may already have been filtered out.
    A tool response is already a Google user turn (OpenRouter translates it),
    so leave valid pairs and ordinary user prompts byte-for-byte unchanged.
    The labelled continuation is transport context only; never persist it or
    let compaction count it as the operator's latest instruction. Return its
    token estimate so admission includes the extra bytes we actually send.
    """
    if turns and turns[-1].get("role") in ("user", "tool"):
        return 0
    turn: dict[str, Any] = {"role": "user"}
    if native:
        turn["parts"] = [{"text": _HARNESS_CONTINUATION}]
    else:
        turn["content"] = _HARNESS_CONTINUATION
    turns.append(turn)
    return _continuation_tokens()


def _without_unrenderable_tool_calls(messages: Sequence[Message]) -> Sequence[Message]:
    """The history as far as any wire may render it: no nameless tool calls.

    A tool call whose name never arrived is a call no provider accepts. The
    OpenAI family answers the WHOLE REQUEST with an HTTP 400,
    ``tool_calls[0].function.name must be a non-empty string (got empty
    string)`` (measured live 2026-09-29 on the benchmark fleet — the run had
    spent 44 steps and $5.10 when the identical rebuilt body ended it with
    ``stop_reason: error`` and no finish), and the Anthropic and Google wires
    reject an empty ``tool_use`` / ``functionCall`` name the same way.
    Unlike a truncated ARGUMENT — which ``_replayable_tool_arguments`` can
    salvage to ``{}`` — an empty NAME is unsalvageable: it is the call's
    identity, and inventing one would put a call in the model's history that
    the model never made.

    So the call is dropped — together with every tool result answering it,
    because a result whose call is gone is an orphan, and strict providers
    reject an orphan exactly as they reject the empty name. Dropped at the
    RENDER boundary rather than repaired in the transcript, for the same
    reason ``_is_empty_assistant`` drops dead turns here: rows written before
    this guard existed are already in sessions on disk, and a render-side
    repair fixes those too (the transcript keeps its record; every build of
    any request is cleaned).

    Every distinct dropped call logs ONE warning naming it, so a later reader
    can count repairs instead of rediscovering them — the failure mode this
    family shipped with, where a per-request log made 8 corrupt calls read as
    221.

    Messages that need no repair pass through BY IDENTITY; this runs on every
    request, and consumers downstream (native replay, the Google pairing
    pass) compare messages and key calls by id.
    """
    dropped_ids: set[str] = set()
    for message in messages:
        if message.role != "assistant" or not message.tool_calls:
            continue
        for call in message.tool_calls:
            # ``strip()`` as well as truthiness: a whitespace-only name is as
            # unusable on a wire as an empty one, and no registered tool name
            # carries surrounding whitespace. Names with INTERIOR characters
            # no provider pattern allows are a different class — the registry
            # validates names and the model can only pick from the wire list —
            # deliberately not folded in here.
            if call.name.strip():
                continue
            dropped_ids.add(call.id)
            _log_once(
                "tool call %s has no name and cannot be rendered on any wire; "
                "dropping it and its result from this request (the transcript "
                "keeps the row; every request is repaired)",
                call.id or "<no id>",
            )
    if not dropped_ids:
        return messages
    out: list[Message] = []
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            kept = [call for call in message.tool_calls if call.name.strip()]
            if len(kept) != len(message.tool_calls):
                message = message.model_copy(update={"tool_calls": kept})
        elif message.role == "tool" and (message.tool_call_id or "") in dropped_ids:
            continue
        out.append(message)
    return out


def _deepseek_tool_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep tool results strings and project images after their complete group.

    DeepSeek's vision guide restricts image input to user messages; its official
    harness serializes tool screenshots this way too. Do not insert a user turn
    between parallel tool results: that breaks assistant/tool pairing. A stable
    synthetic user turn also keeps all prior request prefixes byte-identical as
    further turns append (unlike merging into the latest mutable user message).
    """
    output: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []

    def flush() -> None:
        if images:
            output.append({"role": "user", "content": list(images)})
            images.clear()

    for entry in messages:
        if entry.get("role") != "tool":
            flush()
        content = entry.get("content")
        if entry.get("role") == "tool" and isinstance(content, list):
            texts = []
            for block in content:
                if block.get("type") == "image_url":
                    images.extend(
                        [
                            {
                                "type": "text",
                                "text": f"Image from tool result {entry.get('tool_call_id', '')}:",
                            },
                            block,
                        ]
                    )
                elif block.get("type") == "text":
                    texts.append(block.get("text", ""))
            entry = {**entry, "content": "\n".join(texts)}
        output.append(entry)
    flush()
    return output


def _echo_reasoning_content(entry: dict[str, Any]) -> bool:
    """Give one rendered assistant turn the reasoning echo its route requires.

    Called only for a model whose ``requires_reasoning_echo`` is set: the route
    whose validator refuses a request missing that echo (see the field for what
    is measured, and for the shapes that are accepted without it). Filling every
    blank assistant turn is a superset of what the refused shapes need, chosen
    because it is measured-safe in both directions.

    Returns whether this turn took the PLACEHOLDER, which is what the caller
    counts for context calibration -- a turn that already carries real reasoning,
    or that has some recorded thought to echo instead, costs nothing extra here.

    The role check is load-bearing rather than defensive: the echo belongs on
    ASSISTANT turns, and the key is meaningless (or rejected) on a user or tool
    entry, so a helper that filled every entry it was handed would put the field
    on messages that never had reasoning at all.

    The recorded-text preference is not decoration: a reply whose reasoning was
    stored under the compat ``reasoning`` key (some routes emit both) must still
    be echoed as the real thing rather than replaced by a placeholder that says
    the harness lost it. Only when there is nothing at all to echo does the
    placeholder go in, because the alternative -- leaving it blank -- is what the
    refused requests have in common.
    """
    if entry.get("role") != "assistant":
        return False
    value = entry.get("reasoning_content")
    if isinstance(value, str) and value.strip():
        return False
    recorded = entry.get("reasoning")
    if isinstance(recorded, str) and recorded.strip():
        entry["reasoning_content"] = recorded
        return False
    entry["reasoning_content"] = REASONING_ECHO_PLACEHOLDER
    return True


def _document_chat_part(
    block: DocumentContent,
    form: DocumentForm | None,
    budget: DocumentBudget | None = None,
    text_cap: int | None = None,
) -> dict[str, Any]:
    """One document block as an OpenAI-COMPATIBLE chat content part.

    Two shapes live behind that word, and which one is sent is ``form.wire``'s
    decision — computed at REQUEST time from the provider id and the wire this
    client is actually building (contract amendment 6), never from the block's
    admission label. OpenRouter and OpenAI share ``file``; Mistral spells the
    same data URL as ``document_url``.

    Ineligible payloads (no form, over a limit, non-PDF) become TEXT — the
    fallback extraction — never a skipped block: a provider that cannot read
    the file must still receive what the file says. ``text_cap`` is the
    window-aware character ceiling for that text (``document_text_cap``); it is
    a separate argument because ``form`` is ``None`` exactly for the models
    (text-only) whose small windows need it most.
    """
    if document_native_ok(block, form, budget=budget):
        data_url = f"data:{block.mime_type};base64,{block.data}"
        if form is not None and form.wire == "mistral":
            return {"type": "document_url", "document_url": data_url}
        return {
            "type": "file",
            "file": {"filename": block.filename, "file_data": data_url},
        }
    return {"type": "text", "text": fallback_document_text(block, text_cap)}


def _message_to_openai(
    message: Message,
    document_form_: DocumentForm | None = None,
    document_budget_: DocumentBudget | None = None,
    document_text_cap_: int | None = None,
) -> dict[str, Any]:
    """Render one harness message into OpenAI chat-completions shape."""
    if message.role == "assistant" and message.tool_calls:
        # Same whitespace rule as `_is_empty_assistant`: a whitespace-only
        # text next to tool calls is noise, not content, and shipping it
        # would make the two paths disagree about what counts as empty.
        text = message.text if message.text.strip() else ""
        entry: dict[str, Any] = {"role": "assistant"}
        if text:
            entry["content"] = text
        entry["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": _replayable_tool_arguments_json(call),
                },
            }
            for call in message.tool_calls
        ]
        return entry
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id or "",
            "content": _tool_content_openai(message),
        }
    parts: list[dict[str, Any]] = []
    plain_only = True
    for block in message.content:
        if isinstance(block, TextContent):
            # Same blank-block rule as ``AnthropicClient._message_blocks`` and
            # for the same reason: a row poisoned before #2460 decodes to an
            # empty ``TextContent``, and shipping it here re-sends the emptiness
            # to whatever the openai-compat route forwards to — including
            # Claude, which refuses the whole request over it. Dropping it is
            # what lets such a session recover on THIS wire too; the
            # whole-message backfill below still handles a genuinely
            # content-less turn.
            if not block.text.strip():
                continue
            parts.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageContent):
            plain_only = False
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{block.mime_type};base64,{block.data}"},
                }
            )
        elif isinstance(block, DocumentContent):
            # A document part is never "plain": even its fallback text must ride
            # the parts array, because ``plain_only`` would otherwise join the
            # extraction into one string and lose the per-file framing.
            plain_only = False
            parts.append(
                _document_chat_part(block, document_form_, document_budget_, document_text_cap_)
            )
        elif isinstance(block, AudioContent):
            plain_only = False
            wire_format = stt_audio.format_for_model_wire(block.mime_type)
            if wire_format is None:
                # The ONE format gate on this wire, and it belongs here rather
                # than in a caller: ``input_audio`` takes wav/mp3 only, and v1
                # refuses what it cannot send instead of transcoding (OQ-3).
                # The capability layer routes non-OpenAI wires elsewhere, so
                # reaching this with a third container means a spec said the
                # model takes audio and its capture side did not keep to the
                # wav/mp3 contract; a typed refusal names the constraint.
                raise WireCannotCarryAudio(
                    f"The {message.role} message carries audio in a format the model "
                    f"wire cannot take ({block.mime_type}); the OpenAI-compatible "
                    f"audio part accepts wav or mp3 only."
                )
            parts.append(
                {
                    "type": "input_audio",
                    "input_audio": {"data": block.data, "format": wire_format},
                }
            )
    role = message.role
    if not parts and role == "user":
        # Backfilled, not left as ``"content": ""``: an openai-compat route
        # that forwards to Claude (OpenRouter, Radient) translates the empty
        # string into the same blank text block Anthropic refuses the whole
        # request over, and skipping the turn would change the role sequence.
        # Same placeholder, same reason as the Responses wire below; see
        # ``EMPTY_USER_TEXT``.
        return {"role": role, "content": EMPTY_USER_TEXT}
    if plain_only:
        return {"role": role, "content": "".join(p["text"] for p in parts)}
    return {"role": role, "content": parts}


def _tool_output_to_openai_responses(
    output: str | list[dict[str, Any]],
) -> str | list[dict[str, Any]]:
    """Chat-completions tool content -> Responses function output content.

    Responses accepts a string OR native input content blocks. JSON-encoding
    chat's image_url parts turns base64 into megabytes of plain text and makes
    the screenshot invisible to the model; translate to input_text/input_image
    instead.
    """
    if isinstance(output, str):
        return output
    blocks: list[dict[str, Any]] = []
    for part in output:
        if part.get("type") == "text":
            blocks.append({"type": "input_text", "text": part.get("text", "")})
            continue
        if part.get("type") == "image_url":
            image = part.get("image_url") or {}
            url = image.get("url") if isinstance(image, Mapping) else ""
            if url:
                blocks.append({"type": "input_image", "image_url": url})
    return blocks


def _normalize_meta_responses_native_items(
    native: Sequence[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Deep-copy Meta Responses replay items and guarantee ``summary: []`` on reasoning.

    Meta's Responses input contract requires ``summary`` on every replayed
    ``type: "reasoning"`` item (empty list when absent), never omitted or null.
    Existing valid summaries and complete ``encrypted_content`` are preserved
    verbatim; a reasoning item missing non-empty ``encrypted_content`` or
    carrying a malformed ``summary`` rejects native replay so the caller falls
    back cleanly to visible history.
    """
    normalized: list[dict[str, Any]] = []
    for raw_item in native:
        item = copy.deepcopy(raw_item)
        if item.get("type") == "reasoning":
            encrypted = item.get("encrypted_content")
            if not isinstance(encrypted, str) or not encrypted.strip():
                return None
            summary = item.get("summary")
            if summary is None:
                item["summary"] = []
            elif not isinstance(summary, list):
                return None
        normalized.append(item)
    return normalized


def _messages_to_openai_responses(
    messages: Sequence[Message],
    model: ModelSpec | None = None,
    endpoint: str = "",
    scope: str | None = None,
    *,
    request: ChatRequest | None = None,
    meta_responses_dialect: bool = False,
) -> list[dict[str, Any]]:
    """Render harness history as Responses input items, including tool turns."""
    # Request-time document policy: the same provider id reaches Chat OR
    # Responses depending on credentials/config, so this wire asks for ITS row
    # (contract amendment 6) rather than reading the admission label.
    doc_form = (
        document_form(
            model.provider,
            "openai-responses",
            supports_images=model.supports_images,
            context_window=model.context_window,
        )
        if model is not None
        else None
    )
    # The Responses guide's 50 MB is per file AND combined across files; one
    # budget spans every message this body will carry, after the measured
    # non-document payload is reserved (M1 / round-2 minor 2). The full
    # request is preferred (system blocks and tool schemas spend the same
    # ceiling); a caller that only has messages gets the message-only figure.
    if request is not None:
        doc_budget = document_budget_for_request(doc_form, request)
    else:
        doc_budget = document_budget_for_messages(doc_form, messages)
    doc_text_cap = document_text_cap(model.context_window) if model is not None else None
    items: list[dict[str, Any]] = []
    for message in _without_unrenderable_tool_calls(messages):
        if model is not None:
            native = replay_items(message, model, endpoint, "openai-responses", scope)
            if native is not None:
                if meta_responses_dialect:
                    normalized = _normalize_meta_responses_native_items(native)
                    if normalized is not None:
                        items.extend(normalized)
                        continue
                else:
                    items.extend(native)
                    continue
        # Same normalization as chat/completions: an errored/aborted turn's
        # empty assistant message is dead weight a strict provider rejects.
        if _is_empty_assistant(message):
            continue
        if message.role == "assistant" and message.tool_calls:
            # Whitespace-only text is dropped for the same reason
            # `_is_empty_assistant` treats it as empty — see that predicate.
            if message.text.strip():
                if meta_responses_dialect:
                    # Meta documents that unlabeled assistant text replayed
                    # immediately before a function_call may 400; stamp
                    # commentary phase only on known Meta Responses hosts in the
                    # visible fallback path (never unknown compatible hosts).
                    items.append(
                        {
                            "type": "message",
                            "role": "assistant",
                            "phase": "commentary",
                            "content": message.text,
                        }
                    )
                else:
                    items.append({"role": "assistant", "content": message.text})
            for call in message.tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": _replayable_tool_arguments_json(call),
                    }
                )
            continue
        if message.role == "tool":
            output = _tool_content_openai(message)
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id or "",
                    "output": _tool_output_to_openai_responses(output),
                }
            )
            continue

        content: list[dict[str, Any]] = []
        text_type = "output_text" if message.role == "assistant" else "input_text"
        for block in message.content:
            if isinstance(block, TextContent):
                # Blank dropped, mirroring the chat wire above and
                # ``AnthropicClient._message_blocks``: the QA round measured
                # this wire still emitting the poisoned row's empty
                # ``input_text`` (Q1) because only the zero-block case was
                # backfilled here.
                if not block.text.strip():
                    continue
                content.append({"type": text_type, "text": block.text})
            elif isinstance(block, ImageContent):
                content.append(
                    {
                        "type": "input_image",
                        "image_url": f"data:{block.mime_type};base64,{block.data}",
                    }
                )
            elif isinstance(block, DocumentContent):
                if document_native_ok(block, doc_form, budget=doc_budget):
                    content.append(
                        {
                            "type": "input_file",
                            "filename": block.filename,
                            "file_data": f"data:{block.mime_type};base64,{block.data}",
                        }
                    )
                else:
                    content.append(
                        {
                            "type": "input_text",
                            "text": fallback_document_text(block, doc_text_cap),
                        }
                    )
            elif isinstance(block, AudioContent):
                # STRUCTURAL REFUSAL, not a silent drop: the Responses API
                # describes text and image inputs, and audio input is a Chat
                # Completions pattern (checked 2026-09-28). The capability
                # layer already routes audio-capable sends to the chat wire;
                # this guard is what turns a bypass into a named error instead
                # of a request whose audio quietly vanished from the payload.
                raise WireCannotCarryAudio(
                    "The OpenAI Responses API cannot carry audio input; audio "
                    "requests must use the chat-completions wire."
                )
        if not content and message.role == "user":
            # A user turn with nothing to say is backfilled, not skipped, for
            # the same reason the Anthropic wire backfills it (see
            # ``EMPTY_USER_TEXT``) and the same reason Google's builder does
            # (``parts or [{"text": EMPTY_USER_TEXT}]``): the turn occupies a role, so
            # dropping it changes the role sequence. It became reachable when
            # ``Message.user`` stopped emitting an empty text block (#2460) —
            # the message now renders zero blocks where it used to render one
            # blank ``input_text``, and an empty ``content`` array is a shape
            # this wire has never sent.
            #
            # The placeholder rather than ``""`` — the blank part is exactly
            # what this PR drops everywhere else, so reintroducing it here for
            # the empty-turn case would leave the shape QA round 1 flagged
            # (Q1) reachable by another route.
            content = [{"type": "input_text", "text": EMPTY_USER_TEXT}]
        items.append({"role": message.role, "content": content})
    return items


EMPTY_TOOL_RESULT_TEXT = "[tool returned no output]"

#: Sent in place of a USER turn's text when the turn has none at all — every
#: block it carried was blank, so there is nothing to serialize.
#:
#: Backfilled rather than skipped, deliberately, and that is the difference from
#: ``EMPTY_TOOL_RESULT_TEXT``'s neighbouring rule plus
#: ``_is_empty_assistant``: skipping is the right answer for an ASSISTANT turn
#: because dropping it loses nothing (the turn is empty by definition, and a
#: tool result answers a TOOL call, so nothing references it). A user turn is
#: the request's own subject and it OCCUPIES A ROLE, so dropping one is visible
#: to the provider as a role-sequence change — a blank final user turn removed
#: leaves a trailing assistant turn, which newer Claude models read as a
#: PREFILL and refuse, and a blank leading one removed makes the body start
#: with ``assistant`` ("first message must use the user role"). #2460's QA
#: round walked 399 histories and measured 0 histories that skip makes worse
#: than main, but that is a measurement of today's reachability, not a licence
#: to change the role sequence: the placeholder keeps the order while removing
#: the blank block the provider refuses.
EMPTY_USER_TEXT = "[no message text]"


def _tool_content_openai(message: Message) -> str | list[dict[str, Any]]:
    """Render a tool result from its content blocks — never ``message.text``.

    Flattening via ``.text`` drops image-only results to ``""``; render text
    blocks as text and image blocks as data-URL ``image_url`` parts. An empty
    result is backfilled so providers never receive empty content.

    AN AUDIO BLOCK IS SKIPPED HERE, deliberately (agent review round 1, n1),
    not silently: the tool-result part shape on this wire carries text and
    images only, no tool produces audio today, and the alternatives are both
    wrong at this point in the turn — a typed refusal
    (``WireCannotCarryAudio``) would strand an already-paid tool batch over a
    case no producer reaches, while an ``input_audio`` part a strict endpoint
    may reject invents a wire shape the API does not document for tool
    content. The message path keeps its refusal because there it protects
    BEFORE the spend; if a future tool does return audio, that tool's design
    owes this seam a real part.
    """
    parts: list[dict[str, Any]] = []
    has_image = False
    for block in message.content:
        if isinstance(block, TextContent):
            if block.text:
                parts.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageContent):
            has_image = True
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{block.mime_type};base64,{block.data}"},
                }
            )
    if not parts:
        return EMPTY_TOOL_RESULT_TEXT
    if not has_image:
        return "".join(part["text"] for part in parts)
    return parts


# JSON Schema keywords whose values are subschemas (single, map-of-schemas, or
# array-of-schemas). Separating schema-position recursion from literal-value key
# sorting ensures ``required`` deduplication NEVER mutates literal JSON data
# under ``enum``, ``const``, ``default``, ``examples``, or vendor extensions.
_SCHEMA_MAP_KEYS = frozenset(
    {
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
        "dependencies",
    }
)
_SCHEMA_OBJECT_KEYS = frozenset(
    {
        "additionalProperties",
        "additionalItems",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
        "contentSchema",
    }
)
_SCHEMA_ARRAY_KEYS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})


def _sort_json_keys(value: Any) -> Any:
    """Recursively sort dict keys by ``str(key)`` without modifying any values or lists."""
    if isinstance(value, Mapping):
        return {k: _sort_json_keys(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, list):
        return [_sort_json_keys(item) for item in value]
    return value


def _canonicalize_tool_schema(value: Any) -> Any:
    """Canonicalize a tool JSON Schema for byte-stable prompt-cache prefixes.

    WHY: Gemini's implicit prefix cache hashes serialized request bytes, and
    tool declarations sit ahead of ``systemInstruction`` and ``contents`` in
    the prompt prefix. Non-deterministic dict key ordering (e.g. from dynamic
    MCP schemas or reconstructed Pydantic models) or duplicate ``required``
    entries breaks the entire prompt cache from token 0.

    CONSTRAINTS:
    - Recursively returns new dicts with keys sorted deterministically by
      ``str(key)`` so wire JSON is byte-stable across turns and processes.
    - Preserves list order everywhere (never reorders ``enum``, ``anyOf``,
      ``oneOf``, ``allOf``, ``propertyOrdering``, or tool arrays).
    - Deduplicates string entries in schema-level ``"required"`` lists
      preserving first-seen order (mirroring Antigravity's
      ``jsonschema.DedupeRequired``), while NEVER mutating literal JSON values
      under ``enum``, ``const``, ``default``, ``examples``, or unknown/vendor
      extension keywords.
    """
    if not isinstance(value, Mapping):
        return _sort_json_keys(value)
    out: dict[Any, Any] = {}
    for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
        if k == "required" and isinstance(v, list) and all(isinstance(x, str) for x in v):
            out[k] = list(dict.fromkeys(v))
        elif k in _SCHEMA_MAP_KEYS and isinstance(v, Mapping):
            out[k] = {
                sub_k: (
                    _canonicalize_tool_schema(sub_v)
                    if isinstance(sub_v, Mapping)
                    else _sort_json_keys(sub_v)
                )
                for sub_k, sub_v in sorted(v.items(), key=lambda kv: str(kv[0]))
            }
        elif k in _SCHEMA_OBJECT_KEYS and isinstance(v, Mapping):
            out[k] = _canonicalize_tool_schema(v)
        elif k == "items":
            if isinstance(v, Mapping):
                out[k] = _canonicalize_tool_schema(v)
            elif isinstance(v, list):
                out[k] = [
                    (
                        _canonicalize_tool_schema(item)
                        if isinstance(item, Mapping)
                        else _sort_json_keys(item)
                    )
                    for item in v
                ]
            else:
                out[k] = _sort_json_keys(v)
        elif k in _SCHEMA_ARRAY_KEYS and isinstance(v, list):
            out[k] = [
                (
                    _canonicalize_tool_schema(item)
                    if isinstance(item, Mapping)
                    else _sort_json_keys(item)
                )
                for item in v
            ]
        else:
            out[k] = _sort_json_keys(v)
    return out


def _tools_to_openai(tools: Sequence[AgentTool]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": _canonicalize_tool_schema(
                    tool.parameters or {"type": "object", "properties": {}}
                ),
            },
        }
        for tool in tools
    ]


def _modern_public_cache_defaults(model: ModelSpec, endpoint: str) -> bool:
    """Restrict the new cache contract to its documented API family.

    Endpoint recognition is deliberately exact: an OpenAI-shaped body or model
    label does not prove a custom gateway implements the same retention policy.
    Likewise a future major is not a capability promise. Decimal versions and
    published suffix/snapshot spellings stay in their anchored GPT family.
    """
    if model.provider != "openai" or endpoint != "https://api.openai.com/v1/responses":
        return False
    match = re.match(r"^gpt-(5|6)(?:\.(\d+))?(?:-|$)", model.model_id)
    if match is None:
        return False
    return match[1] == "6" or (match[2] is not None and int(match[2]) >= 6)


_RESPONSES_TEXT_VERBOSITY_MODEL_RE = re.compile(
    r"^(?:openai/)?gpt-(?:[5-9]|[1-9]\d+)(?:(?:[.-][a-z0-9]+)+)?$",
    re.IGNORECASE,
)

_UNSUPPORTED_TEXT_VERBOSITY_RE = re.compile(
    r"(?:\btext\.verbosity\b|\bverbosity\b[^.\n]{0,80}"
    r"\b(?:unsupported|unknown|unrecognized|invalid|unexpected|extra|"
    r"not\s+(?:supported|allowed|permitted|recognized))\b"
    r"|\b(?:unsupported|unknown|unrecognized|invalid|unexpected|extra)\b"
    r"[^.\n]{0,80}\b(?:text\.)?verbosity\b)",
    re.IGNORECASE,
)


def _supports_responses_text_verbosity(model_id: str) -> bool:
    """Return True for GPT-5+/GPT-6+ OpenAI Responses models accepting ``text.verbosity``.

    Accepts bare ids (``gpt-5.4``, ``gpt-5.6-sol``, ``gpt-6.2-sol``) and
    ``openai/``-prefixed aggregator ids (with optional ``:variant`` tags like
    ``:nitro`` stripped). Strictly excludes ``gpt-4*``, ``o1*``, ``o3*``,
    ``o4*``, non-OpenAI vendor prefixes, and malformed/lookalike slugs.
    """
    cleaned = (model_id or "").strip().split(":", 1)[0].strip()
    if not cleaned:
        return False
    return _RESPONSES_TEXT_VERBOSITY_MODEL_RE.match(cleaned) is not None


def _merge_responses_text_verbosity(body: dict[str, Any], verbosity: str = "low") -> None:
    """Merge ``text.verbosity`` into ``body`` without clobbering existing ``text`` keys."""
    existing_text = body.get("text")
    if isinstance(existing_text, dict):
        # Shallow copy before mutating so caller-owned dicts stay untouched.
        merged_text = dict(existing_text)
        merged_text.setdefault("verbosity", verbosity)
        body["text"] = merged_text
    elif existing_text is None:
        body["text"] = {"verbosity": verbosity}


def _tools_to_openai_responses(tools: Sequence[AgentTool]) -> list[dict[str, Any]]:
    """Responses tools are flat; chat-completions nests fields under ``function``.

    Responses attempts strict normalization when this flag is omitted. That
    turns optional op-specific fields into required ones and makes the model
    send defaults our validation correctly rejects on the wrong operation.
    Preserve the harness schema as authored, including free-form MCP arguments;
    normal validation and approval still happen at dispatch. Canonicalize
    schema keys and deduplicate ``required`` lists (matching
    :func:`_tools_to_openai`) so serialized tool bytes stay deterministic for
    prefix caching.
    """
    return [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": _canonicalize_tool_schema(
                tool.parameters or {"type": "object", "properties": {}}
            ),
            "strict": False,
        }
        for tool in tools
    ]


_FINISH_TO_STOP_REASON = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "toolUse",
    "function_call": "toolUse",
    # A filtered completion is a REFUSAL, not a clean stop. Mapping it to
    # "stop" ended the turn with an empty frame and no explanation — the user
    # saw nothing and could not tell a refusal from a no-op, which matters
    # because the remedy (rephrase, or switch models) is theirs to choose.
    "content_filter": "refusal",
    # OpenRouter terminates a mid-stream upstream failure with this finish
    # reason. The accompanying chunk normally carries the top-level ``error``
    # object the parser raises; when a gateway sends the reason WITHOUT the
    # object, the end event below still names the failure instead of passing
    # the raw word through as an exotic-but-successful stop reason.
    "error": "error",
}


def _refusal_error(marker: str, refusal_text: str, *, streamed_text: bool = False) -> str:
    """The one visible line a refusal produces, always naming the wire marker.

    ``marker`` is the provider's own terminal signal (``finish_reason=
    content_filter``, ``stop_reason=refusal``, ``finishReason=SAFETY``…) and is
    kept in the message even when refusal prose exists: the prose says what the
    model would not do, the marker says which provider mechanism fired, and
    deciding whether to rephrase or switch models needs both. Providers
    frequently send NO prose at all — that silent case is the whole reason this
    line exists, so it must read as a diagnosis rather than an empty string.

    ``streamed_text`` is whether the client forwarded any answer prose before
    the refusal terminal (design review D1): Anthropic and Gemini safety stops
    often cut a partial answer, and "sent no message" directly under a
    partially-rendered reply asserts the opposite of what is on screen. The
    line must describe the frame the user is looking at.

    Parentheses, not square brackets: this string reaches ``console.print`` in
    the headless renderer, where ``[marker]`` parses as rich markup and the
    diagnosis silently vanishes from its own error line.
    """
    if refusal_text:
        return f"model refused: {_capped(refusal_text)} ({marker})"
    if streamed_text:
        return f"model refused and cut the reply short ({marker})"
    return f"model refused and sent no message ({marker})"


# ---------------------------------------------------------------------------
# OpenAI-compatible
# ---------------------------------------------------------------------------


#: Longest silence tolerated BETWEEN chunks of a streaming response. Providers
#: emit tokens or keep-alives well inside this; a stream that says nothing for
#: three minutes has stalled, and treating that as patience turns a dead
#: connection into a UI that looks frozen for the whole request timeout.
STREAM_READ_TIMEOUT_S = 180.0
CODEX_RESPONSES_URL = "https://chatgpt.com/backend-api/codex/responses"
CODEX_BETA_HEADER = "responses=experimental"


def _stream_timeout(total: float) -> httpx.Timeout:
    """Timeouts shaped for a STREAMING response, not a single request/response.

    ``read`` stays at the caller's total on purpose. httpx applies its read
    timeout to EVERY read on the stream, including the wait for response headers
    and the first body chunk — and a reasoning model over ``/chat/completions``
    emits nothing at all until it has finished thinking, which is legitimately
    minutes. Bounding time-to-first-byte at the inter-chunk budget would kill
    exactly the requests the budget was meant to protect, and `failover` would
    retry them, re-billing the prefill each time.

    The gap BETWEEN chunks is bounded separately, by :func:`_iter_sse_lines`,
    which is the only place that knows a stream has started.
    """
    return httpx.Timeout(total, connect=30.0, read=total, write=120.0)


#: Persistent connection-pool limits for streaming LLM HTTP clients.
#:
#: ``httpx.DEFAULT_LIMITS`` expires idle keep-alive sockets after 5.0 s, tearing
#: down TCP+TLS connections to Google GFE and OpenRouter on nearly every tool
#: call (>5 s) and forcing fresh handshakes on every turn step. Holding idle
#: sockets for 300.0 s keeps connections warm across ordinary tool steps and
#: aligns with the 240 s Gemini 4+ in-turn keepalive cadence. HTTP/2 remains
#: disabled (no ``h2`` dependency and Radient HTTP/2 body-read caveats).
STREAM_HTTP_LIMITS = httpx.Limits(
    max_connections=100,
    max_keepalive_connections=20,
    keepalive_expiry=300.0,
)


_OPENAI_RESPONSE_ERROR_STATUS = {
    "invalid_api_key": 401,
    "authentication_error": 401,
    "permission_denied": 403,
    "rate_limit_exceeded": 429,
    "server_error": 500,
    "context_length_exceeded": 400,
    # OpenRouter/Azure and OpenAI Responses send HTTP 200 SSE `response.failed`
    # events with these client-request codes (e.g. `invalid_prompt: Expected a
    # maximum of 50 images (inclusive)`). Map them to 400 so they classify as
    # non-retryable `kind="request"` and route straight to session recovery
    # instead of futile transport retries or failover cache wipes.
    "invalid_prompt": 400,
    "invalid_request_error": 400,
    "bad_request": 400,
}


def _openai_response_error(
    payload: Mapping[str, Any],
    *,
    provider: str = "",
    url: str | httpx.URL | None = None,
) -> ProviderError:
    """Failed/top-level Responses terminal event -> shared ProviderError."""
    response_obj = payload.get("response") or {}
    raw_error = payload.get("error") or (
        response_obj.get("error") if isinstance(response_obj, Mapping) else None
    )
    is_radient = _is_radient_request(provider, url)
    resolved_provider = provider or ("radient" if is_radient else "")
    if isinstance(raw_error, Mapping):
        error: Mapping[str, Any] = raw_error
        # Read code/type from the resolved inner error object FIRST so the
        # outer SSE event discriminator (``response.failed`` / ``error``) can
        # never shadow the actual error code.
        code = _extract_error_code_from_mapping(error, prefer_radient_promo=is_radient) or ""
    else:
        # Never dump ``str(payload)`` when ``raw_error`` is absent: a payload
        # with no error message may carry an unvalidated ``action_url``.
        error_text = _first_text(raw_error) if isinstance(raw_error, str) else ""
        error = {"message": error_text} if error_text else {}
        code = (
            _extract_error_code_from_mapping(
                payload,
                prefer_radient_promo=is_radient,
                skip_types=_RESPONSES_EVENT_DISCRIMINATORS,
            )
            or ""
        )
    action_url = _extract_action_url(payload, error=error) if is_radient else None
    raw_message = _first_text(error.get("message"), error.get("detail"), error.get("msg"))
    status = _OPENAI_RESPONSE_ERROR_STATUS.get(code)
    promo_code = (
        extract_radient_promo_code(
            status,
            raw_message or code,
            error_code=code or None,
            provider=resolved_provider,
        )
        if is_radient
        else None
    )
    if promo_code:
        message = raw_message or promo_code
        if action_url and action_url not in message:
            message = _capped(f"{message} ({action_url})")
        else:
            message = _capped(message)
        is_billing = promo_code in RADIENT_PROMO_BILLING_CODES
        return ProviderError(
            status,
            message,
            retryable=not is_billing,
            auth_error=False,
            provider=resolved_provider,
            error_code=promo_code,
            action_url=action_url,
        )
    message = raw_message or code or "OpenAI Responses request failed"
    rendered_message = f"{code}: {message}" if code and code not in message else message
    return ProviderError(
        status,
        _capped(rendered_message),
        retryable=status is None or status == 429 or status >= 500,
        auth_error=status in (401, 403),
        provider=resolved_provider,
        error_code=code or None,
        action_url=action_url,
    )


def _part_holds_frame(part: Any, image_part_types: tuple[str, ...]) -> bool:
    """Whether one rendered content part carries a frame.

    A frame reaches the wire either as a top-level part or nested inside a
    ``tool_result`` block's ``content`` -- the shape the Anthropic renderer
    produces for every screenshot a tool returns, and therefore the ONLY shape
    a screenshot-heavy Anthropic session sends. Scanning the top level alone
    finds no frame at all in those sessions, which is why the scan has to
    descend: the block this policy would otherwise leave in place is the
    churning tool_result itself.
    """
    if not isinstance(part, dict):
        return False
    if part.get("type") in image_part_types:
        return True
    nested = part.get("content")
    return isinstance(nested, list) and any(
        isinstance(inner, dict) and inner.get("type") in image_part_types for inner in nested
    )


def _frozen_prefix_ids(request: ChatRequest) -> frozenset[str]:
    """Ids of the Radient Saver epoch rows at the head of ``request.messages``.

    Empty unless ``SessionStreamFn`` spliced a frozen prefix (contract §4), so
    every other request renders exactly as before.
    """
    count = request.frozen_prefix_messages
    if not count or count <= 0:
        return frozenset()
    return frozenset(message.id for message in request.messages[:count])


def _last_block(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The last content block of the last rendered message, normalising a string."""
    if not messages:
        return None
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, str):
        last["content"] = [{"type": "text", "text": content}]
        content = last["content"]
    if isinstance(content, list) and content and isinstance(content[-1], dict):
        return content[-1]
    return None


#: Minimum character count of a split initial-user preamble before placing a
#: render-only cache breakpoint on it (~1,024 tokens at ~3.5 chars/token,
#: clearing Anthropic and Bedrock's 1,024-token cache minimum cleanly).
_REUSABLE_PREFIX_MIN_CHARS = 3600


def _split_reusable_prefix(text: str) -> tuple[str, str] | None:
    """Split a long initial user prompt at a rule, or failing that, a section heading.

    Batch, eval, and team-brief prompts frequently share a large static
    preamble (rubric, context, schema) followed by ``\\n---\\n`` and a small
    per-task suffix. Splitting strictly at render time lets Anthropic/Bedrock
    place a cache breakpoint at the end of the shared preamble without ever
    mutating the stored :class:`Message`.

    Tracks CommonMark fenced code blocks (backticks and tildes, matching fence
    character and length >= 3) so a ``---`` inside a code block is never
    matched. The delimiter stays in ``prefix`` and exact bytes are preserved
    (``prefix + suffix == text``).
    """
    if len(text) <= _REUSABLE_PREFIX_MIN_CHARS:
        return None
    fence_char: str | None = None
    fence_len = 0
    split_at: int | None = None
    heading_split_at: int | None = None
    offset = 0
    # Split strictly on '\n' (not str.splitlines(), which splits on Unicode
    # line separators) so exact '\n---\n' boundaries are matched unambiguously.
    lines = text.split("\n")
    last_index = len(lines) - 1
    for index, line in enumerate(lines):
        next_offset = offset + len(line) + (1 if index < last_index else 0)
        line_no_cr = line[:-1] if line.endswith("\r") else line
        stripped = line_no_cr.lstrip(" ")
        fence_indent_ok = len(line_no_cr) - len(stripped) <= 3
        if fence_char is not None:
            if fence_indent_ok and stripped.startswith(fence_char * fence_len):
                after_fence = stripped.lstrip(fence_char)
                if after_fence.strip(" \t") == "":
                    fence_char = None
                    fence_len = 0
        else:
            if fence_indent_ok and stripped.startswith(("```", "~~~")):
                ch = stripped[0]
                run = len(stripped) - len(stripped.lstrip(ch))
                # CommonMark: a backtick fence info string cannot contain backticks.
                if ch == "~" or "`" not in stripped[run:]:
                    fence_char = ch
                    fence_len = run
            elif line == "---" and index > 0 and index < last_index:
                # Exact '\n---\n': index > 0 guarantees the preceding '\n' and
                # index < last_index guarantees the trailing '\n' in next_offset.
                split_at = next_offset
            elif (
                offset >= _REUSABLE_PREFIX_MIN_CHARS
                and line.startswith(("# ", "## "))
                and index > 0
                and lines[index - 1].rstrip("\r") == ""
            ):
                # Keep the heading with its task; '#' guarantees a nonblank suffix.
                heading_split_at = offset
        offset = next_offset
    if split_at is None or split_at < _REUSABLE_PREFIX_MIN_CHARS:
        split_at = heading_split_at
    if split_at is None:
        return None
    prefix = text[:split_at]
    suffix = text[split_at:]
    if not prefix.strip() or not suffix.strip():
        return None
    return prefix, suffix


def _targets_cover(targets: list[dict[str, Any]], block: dict[str, Any]) -> bool:
    """Whether ``block`` is already in ``targets`` -- by IDENTITY, not equality.

    A content part compares equal to any other part carrying the same bytes,
    and consecutive screenshots of an unchanged screen render byte-identical
    frames. Value equality therefore drops the settled marker whenever the
    newest frame repeats the one before it: the turn goes out with the system
    head and the last message only, and the provider's backward lookback has
    nothing to find -- the collapse this policy exists to prevent, reached
    non-deterministically. Two distinct parts are two distinct blocks, and
    both deserve their marker.
    """
    return any(existing is block for existing in targets)


def _settled_cache_target_with_index(
    messages: list[dict[str, Any]], image_part_types: tuple[str, ...]
) -> tuple[int, dict[str, Any]] | None:
    """Return ``(message_index, content_block)`` whose prefix ends BEFORE the newest frame.

    Frame-heavy sessions cross the wire budget and start re-rendering old
    screenshots -- the fit walk keeps the newest frame at full size and
    downsizes the rest -- so the newest image-bearing message's bytes change
    again on a later turn. Prompt caches are prefix-anchored: a breakpoint
    covering re-rendered bytes stops matching, and providers only find a
    cached block again by walking backward from the request's remaining
    markers (observed: ~20 content blocks), so a breakpoint buried in a long
    conversation silently drops out of the hit set and the read collapses to
    the system head, re-billing the conversation at write price.

    Measured on the 005 benchmark renders behind task_003's cost forensics.
    The 9,850 / $0.2079 and 90,360 / $0.0203 numbers are a REPLAY of that
    turn's real call shape through both marker layouts (offline, real renders,
    real route) -- not a recorded episode row, so nobody reads them later as
    an arm measurement: the live run's own rows are 005a's call 52
    (121,417 / 115,889 / 5,522) followed by call 53 (108,320 / 25,543 /
    82,771), and 003's call 27 (103,896 / 102,015 / 1,875) followed by call 28
    (99,279 / 25,543 / 73,730). Both layouts read token-identical prompts.

    The boundary is the message immediately before the newest image-bearing
    message (its block excludes the frame that re-renders next turn). A
    message that cannot carry a block falls through to the second-newest
    frame -- the frame that was newest on the previous request and was
    re-encoded in THIS render, so it is not settled yet: its bytes hold only
    from the next request on, and the measured recovery came from the
    provider's lookback reaching the marker again, not from that block having
    been final when it was placed. ``None`` when the history has no usable
    frame, in which case callers keep their historical placement.

    The frame scan descends into a part's nested ``content``; see
    :func:`_part_holds_frame` for the Anthropic ``tool_result`` shape that
    makes a top-level-only scan find nothing on a screenshot session.

    Returning the message index alongside the block lets callers tell whether
    an image is already deep in history behind newer text turns: when
    ``prev_user`` sits strictly AFTER the settled boundary, callers keep BOTH
    markers so a tail miss does not collapse hundreds of thousands of tokens
    back to an old screenshot.
    """
    image_indices = [
        i
        for i, message in enumerate(messages)
        if isinstance(message.get("content"), list)
        and any(_part_holds_frame(part, image_part_types) for part in message["content"])
    ]
    if not image_indices:
        return None
    candidates: list[int] = []
    if image_indices[-1] > 0:
        candidates.append(image_indices[-1] - 1)
    if len(image_indices) >= 2:
        candidates.append(image_indices[-2])
    for idx in candidates:
        message = messages[idx]
        content = message.get("content")
        if isinstance(content, str) and content:
            message["content"] = content = [{"type": "text", "text": content}]
        if isinstance(content, list) and content and isinstance(content[-1], dict):
            return idx, content[-1]
    return None


def _settled_cache_target(
    messages: list[dict[str, Any]], image_part_types: tuple[str, ...]
) -> dict[str, Any] | None:
    """The content block whose cached prefix ends BEFORE the newest frame."""
    found = _settled_cache_target_with_index(messages, image_part_types)
    return found[1] if found is not None else None


def _recorded_served_provider(item: Mapping[str, Any]) -> str | None:
    """Return a validated persisted upstream display name, or ``None``.

    Re-applies ``_served_provider_name`` verbatim so missing, empty,
    whitespace-only, or control-character strings never authorize replay or
    upstream route pinning.
    """
    raw = item.get("served_provider")
    if isinstance(raw, str) and _served_provider_name(raw) == raw:
        return raw
    return None


def _recorded_served_model(item: Mapping[str, Any]) -> str | None:
    """Return a validated persisted upstream model slug, or ``None``.

    Re-applies ``_served_model_slug`` verbatim so missing, empty,
    whitespace-only, oversized, or control-character strings never authorize
    Gemini ``thought_signature`` replay.
    """
    raw = item.get("served_model")
    if isinstance(raw, str) and _served_model_slug(raw) == raw:
        return raw
    return None


def _extract_google_thought_signature(extra_content: Any) -> str | None:
    """Extract a valid ``extra_content.google.thought_signature`` string, or ``None``.

    Rejects non-mappings, non-string values, empty or whitespace-only strings,
    ASCII control characters, and the synthetic ``skip_thought_signature_validator``
    sentinel (which ``agent-server`` refuses from clients with HTTP 400).
    Returns the signature verbatim and never logs raw signature bytes.
    """
    if not isinstance(extra_content, Mapping):
        return None
    google = extra_content.get("google")
    if not isinstance(google, Mapping):
        return None
    sig = google.get("thought_signature")
    if not isinstance(sig, str) or not sig or not sig.strip():
        return None
    if sig == _SKIP_THOUGHT_SIGNATURE_SENTINEL:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in sig):
        return None
    return sig


def _charge_google_thought_signature(sig: str, envelope: _StreamOutputEnvelope) -> None:
    """Charge compact ``extra_content`` JSON bytes against the stream envelope BEFORE retaining."""
    encoded = json.dumps(
        {"google": {"thought_signature": sig}},
        separators=(",", ":"),
        ensure_ascii=False,
    )
    envelope.charge(encoded)


def _provider_preferences_for(
    model: ModelSpec, preferences: Mapping[str, Any]
) -> Mapping[str, Any]:
    """The configured routing preferences that ``model``'s route can carry.

    Radient's ``auto`` route answers HTTP 400 ``unsupported_request_field`` to any
    non-empty ``provider`` object; its named models accept one. So on ``auto`` a
    plain routing hint is left out, and a setting that limits cost, where data goes
    or what comes back is REFUSED: sending the request without it would break a limit
    the user set, with nothing to show for it.

    Raised while building the body, not in ``client_for_spec``, so the refusal belongs
    to this route's own attempt: a failover walk then moves on to the next target.
    """
    if model.provider not in _RADIENT_REPLAY_PROVIDERS or model.model_id != "auto":
        return preferences
    refused = {
        key
        for key, value in preferences.items()
        if key not in _RADIENT_AUTO_DROPPABLE_PREFERENCES
        # "allow" permits rather than restricts, so losing it breaks no promise.
        and not (key == "data_collection" and value == "allow")
    }
    # Together these two mean "these hosts and no others", the same limit as ``only``.
    if preferences.get("order") and preferences.get("allow_fallbacks") is False:
        refused |= {"order", "allow_fallbacks"}
    if refused:
        names = ", ".join(f"providers.openrouter.{key}" for key in sorted(refused))
        raise ProviderError(
            None,
            f"Radient's auto route cannot honour {names}. The request was not sent, "
            "because it would have ignored what you set. Choose a named model instead "
            "of auto with /model, or clear it in /settings under OpenRouter.",
            kind="request",
            retryable=False,
            request_sent=False,
        )
    return {}


def _can_replay_radient_vertex_extra_content(model: ModelSpec, item: Mapping[str, Any]) -> bool:
    """Whether ``item`` may re-attach Vertex Gemini ``extra_content`` on ``model``."""
    if model.provider not in _RADIENT_REPLAY_PROVIDERS:
        return False
    if _recorded_served_provider(item) not in _RADIENT_VERTEX_SERVED_PROVIDERS:
        return False
    recorded_model = _recorded_served_model(item)
    return recorded_model is not None and is_gemini_model(recorded_model)


def _is_disallowed_meta_unicode(ch: str) -> bool:
    """Reject Unicode control/format/surrogate/private/unassigned (``C*``) and Zl/Zp."""
    cat = unicodedata.category(ch)
    return cat[0] == "C" or cat in ("Zl", "Zp")


def _parse_radient_routing_header(
    headers: httpx.Headers, name: str, limit: int
) -> tuple[bool, str | None]:
    """Validate a Radient ``X-Radient-Routed-*`` header separately from broker host labels.

    Returns ``(present, value)``. Any over-length raw header, control/format/
    surrogate/separator character (including edge ``\\x0b``/``\\x0c``/``\\x1f``
    checked before stripping RFC 9110 OWS), empty/whitespace/comma-bearing
    token, or conflicting duplicate header returns ``(True, None)`` so Meta
    verification fails closed.
    """
    raw_values = headers.get_list(name)
    if not raw_values:
        return False, None
    valid_values: list[str] = []
    for raw in raw_values:
        if not isinstance(raw, str) or len(raw) > limit:
            return True, None
        # Reject control/format/surrogate/separator characters BEFORE stripping
        # RFC 9110 OWS (" " / "\t") so Python's str.strip() cannot hide edge
        # control chars (\x0b, \x0c, \x1c-\x1f, \r, \n, \x85, \u2028) or
        # unbounded whitespace padding.
        if any(
            ch not in (" ", "\t")
            and (ord(ch) < 0x20 or ord(ch) == 0x7F or _is_disallowed_meta_unicode(ch))
            for ch in raw
        ):
            return True, None
        trimmed = raw.strip(" \t")
        if not trimmed or not _RADIENT_ROUTING_HEADER_RE.fullmatch(trimmed):
            return True, None
        valid_values.append(trimmed)
    if len(set(valid_values)) != 1:
        return True, None
    return True, valid_values[0]


def _claims_meta_reasoning_format(value: Any) -> bool:
    """Whether a block's ``format`` claims any Meta Responses reasoning namespace."""
    if not isinstance(value, str):
        return False
    normalized = value.strip().lower()
    return normalized == _RADIENT_META_FORMAT or normalized.startswith("meta-responses")


def _has_claimed_meta_reasoning_details(details: Any) -> bool:
    """Whether ``details`` contains any block claiming a Meta Responses format."""
    return isinstance(details, list) and any(
        isinstance(block, Mapping) and _claims_meta_reasoning_format(block.get("format"))
        for block in details
    )


def _has_unformatted_encrypted_reasoning_details(details: Any) -> bool:
    """Whether ``details`` contains an opaque ``reasoning.encrypted`` block missing ``format``."""
    return isinstance(details, list) and any(
        isinstance(block, Mapping)
        and block.get("type") == _RADIENT_META_BLOCK_TYPE
        and not (isinstance(block.get("format"), str) and block["format"].strip())
        for block in details
    )


def _load_radient_sse_json(data: str) -> tuple[Any, bool]:
    """Parse one Radient SSE JSON frame and flag duplicate keys in any JSON object.

    Duplicate keys (e.g. ``{"provider":"togetherai","provider":"meta"}`` or
    duplicate ``id``/``data`` inside a ``reasoning_details`` block) poison Meta
    verification instead of resolving silently last-wins.
    """
    has_duplicate_key = False

    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal has_duplicate_key
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                has_duplicate_key = True
            obj[key] = value
        return obj

    return json.loads(data, object_pairs_hook=_pairs_hook), has_duplicate_key


def _is_safe_printable_meta_text(value: str, *, allow_whitespace: bool) -> bool:
    for ch in value:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or _is_disallowed_meta_unicode(ch):
            return False
        if not allow_whitespace and ch.isspace():
            return False
    return True


def _validate_radient_meta_reasoning_block(block: Any) -> tuple[dict[str, Any], int] | None:
    """Validate one canonical 5-field ``meta-responses-v1`` reasoning block under SEC-9 bounds."""
    if not isinstance(block, Mapping):
        return None
    if set(block.keys()) != _RADIENT_META_BLOCK_KEYS:
        return None
    if block.get("type") != _RADIENT_META_BLOCK_TYPE:
        return None
    if block.get("format") != _RADIENT_META_FORMAT:
        return None
    block_id = block.get("id")
    if (
        not isinstance(block_id, str)
        or not block_id.startswith("rs_")
        or len(block_id) <= 3
        or not _is_safe_printable_meta_text(block_id, allow_whitespace=False)
    ):
        return None
    data = block.get("data")
    if (
        not isinstance(data, str)
        or not data.strip()
        or data == _SKIP_THOUGHT_SIGNATURE_SENTINEL
        or not _is_safe_printable_meta_text(data, allow_whitespace=True)
    ):
        return None
    index = block.get("index")
    if type(index) is not int or index < 0 or index > _RADIENT_META_MAX_INDEX:
        return None
    canonical = {
        "type": _RADIENT_META_BLOCK_TYPE,
        "format": _RADIENT_META_FORMAT,
        "id": block_id,
        "data": data,
        "index": index,
    }
    try:
        encoded_bytes = len(
            json.dumps(canonical, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
    except UnicodeEncodeError:
        return None
    if encoded_bytes > _RADIENT_META_MAX_BLOCK_BYTES:
        return None
    return canonical, encoded_bytes


def _validate_radient_meta_reasoning_details(
    raw_details: Any,
) -> tuple[list[dict[str, Any]], int] | None:
    """Validate a turn's ``meta-responses-v1`` blocks under per-block and per-message bounds."""
    if not isinstance(raw_details, list) or not raw_details:
        return None
    canonical_blocks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_indexes: set[int] = set()
    for raw_block in raw_details:
        validated = _validate_radient_meta_reasoning_block(raw_block)
        if validated is None:
            return None
        canonical, _ = validated
        block_id = canonical["id"]
        block_index = canonical["index"]
        if block_id in seen_ids or block_index in seen_indexes:
            return None
        seen_ids.add(block_id)
        seen_indexes.add(block_index)
        canonical_blocks.append(canonical)
    try:
        total_bytes = len(
            json.dumps(canonical_blocks, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
    except UnicodeEncodeError:
        return None
    if total_bytes > _RADIENT_META_MAX_MESSAGE_BYTES:
        return None
    return canonical_blocks, total_bytes


def _extract_radient_meta_replay_item(
    model: ModelSpec, message: Message, item: Mapping[str, Any]
) -> tuple[list[dict[str, Any]] | None, int, str | None] | None:
    """Validate one persisted Radient Meta replay item and return ``(blocks, bytes, phase)``."""
    if model.provider not in _RADIENT_REPLAY_PROVIDERS:
        return None
    if message.role != "assistant" or message.stop_reason not in ("stop", "toolUse"):
        return None
    routed_provider = item.get("radient_routed_provider")
    routed_model = item.get("radient_routed_model")
    if (
        routed_provider != _RADIENT_META_PROVIDER
        or not isinstance(routed_model, str)
        or routed_model not in _RADIENT_META_REGISTERED_MODELS
    ):
        return None
    if _recorded_served_provider(item) != _RADIENT_META_PROVIDER:
        return None
    recorded_model = _recorded_served_model(item)
    if recorded_model is None or _RADIENT_META_MODEL_CANONICAL.get(recorded_model) != routed_model:
        return None
    # Never mix Google extra_content and Meta reasoning_details on one turn.
    if _extract_google_thought_signature(item.get("extra_content")) is not None:
        return None
    raw_call_extras = item.get("tool_call_extra_content")
    if isinstance(raw_call_extras, list) and any(
        _extract_google_thought_signature(extra) is not None for extra in raw_call_extras
    ):
        return None
    raw_phase = item.get("phase")
    if raw_phase is None:
        phase: str | None = None
    elif raw_phase == "commentary":
        phase = "commentary"
    else:
        return None
    raw_details = item.get("reasoning_details")
    if raw_details is None:
        return None, 0, phase
    validated = _validate_radient_meta_reasoning_details(raw_details)
    if validated is None:
        return None
    blocks, msg_bytes = validated
    return blocks, msg_bytes, phase


def _can_replay_radient_meta_reasoning(
    model: ModelSpec, message: Message, item: Mapping[str, Any]
) -> bool:
    """Whether ``item`` is a verified Radient Meta replay turn eligible for ``model``."""
    return _extract_radient_meta_replay_item(model, message, item) is not None


def _plan_radient_meta_replay(
    renderable_messages: Sequence[Message],
    model: ModelSpec,
    endpoint: str,
    scope: str | None,
) -> dict[int, tuple[list[dict[str, Any]] | None, str | None]]:
    """Select Radient Meta replay groups on the contiguous compatible suffix under SEC-9 bounds.

    Walks assistant turns newest-first so the current tool loop budgets first,
    stops at the first foreign/unattributed/invalid assistant turn (never
    resuming old Meta continuity across a provider or model switch), rejects
    cross-turn duplicate replay IDs, and omits older whole replay groups once
    the 2 MiB per-request ceiling would be exceeded. User and tool messages
    inside the suffix do not clear continuity.
    """
    if model.provider not in _RADIENT_REPLAY_PROVIDERS:
        return {}
    planned: dict[int, tuple[list[dict[str, Any]] | None, str | None]] = {}
    remaining_bytes = _RADIENT_META_MAX_REQUEST_BYTES
    seen_ids: set[str] = set()
    for idx in range(len(renderable_messages) - 1, -1, -1):
        message = renderable_messages[idx]
        if message.role != "assistant":
            continue
        native = replay_items(message, model, endpoint, "openai-chat", scope)
        if not native or len(native) != 1:
            break
        extracted = _extract_radient_meta_replay_item(model, message, native[0])
        if extracted is None:
            break
        blocks, msg_bytes, phase = extracted
        if blocks is not None:
            block_ids = {block["id"] for block in blocks}
            if block_ids & seen_ids:
                logger.debug(
                    "radient meta replay dropped: phase=%s blocks=%d bytes=%d "
                    "reason=duplicate_replay_id",
                    phase,
                    len(blocks),
                    msg_bytes,
                )
                break
            if msg_bytes > remaining_bytes:
                logger.debug(
                    "radient meta replay dropped: phase=%s blocks=%d bytes=%d "
                    "reason=request_byte_budget_exceeded",
                    phase,
                    len(blocks),
                    msg_bytes,
                )
                break
            remaining_bytes -= msg_bytes
            seen_ids.update(block_ids)
            planned[idx] = (blocks, phase)
        elif phase == "commentary":
            planned[idx] = (None, "commentary")
    return planned


def _messages_have_image_input(messages: Sequence[Message]) -> bool:
    """Whether any message carries an ``ImageContent`` block for the model.

    Both OpenAI-compatible wires render ``ImageContent`` as an image part
    (``image_url`` in chat and tool results, ``input_image`` in Responses),
    which makes OpenRouter apply ``Filter by Image Support``. Attachment and
    document blocks are not image parts on these wires.
    """
    return any(isinstance(block, ImageContent) for message in messages for block in message.content)


def _effective_single_upstream(
    provider_obj: Mapping[str, Any],
    *,
    provider_avoid: Sequence[str] = (),
) -> str | None:
    """Return the single OpenRouter upstream guaranteed by ``provider_obj``, or ``None``.

    WHY: On OpenRouter, opaque ``reasoning_details`` blocks (such as Gemini 3/4
    ``thought_signature`` ciphertext) are bound to the upstream that minted them
    (e.g. ``Google AI Studio`` vs ``Google Vertex``). Sending an origin-bound
    block onto a route that excludes its origin OR can fall back to another
    upstream causes HTTP 400s or silent cache breaks.

    CONSTRAINTS (fail-closed):
    - ``only`` is OpenRouter's hard allowlist: after excluding hosts present in
      wire ``provider_obj["ignore"]``, if exactly one upstream remains,
      OpenRouter cannot route or fall back outside it.
    - When ``only`` allows multiple hosts (or is absent), a single upstream is
      guaranteed only when ``allow_fallbacks is False`` AND wire ``order``
      (filtered to allowed non-ignored hosts) names exactly one upstream.
    - Any candidate present in ``provider_avoid`` returns ``None``; unsent
      ``provider_avoid`` entries never narrow a multi-host ``only`` down to one.
    """
    wire_ignore = {p for p in (provider_obj.get("ignore") or ()) if isinstance(p, str) and p}
    avoid_set = {p for p in provider_avoid if isinstance(p, str) and p}

    only = provider_obj.get("only")
    order = provider_obj.get("order")
    no_fallbacks = provider_obj.get("allow_fallbacks") is False

    candidate: str | None = None
    if isinstance(only, (list, tuple)) and only:
        unique_allowed = list(
            dict.fromkeys(p for p in only if isinstance(p, str) and p and p not in wire_ignore)
        )
        if len(unique_allowed) == 1:
            candidate = unique_allowed[0]
        elif len(unique_allowed) > 1 and no_fallbacks and isinstance(order, (list, tuple)):
            allowed_set = set(unique_allowed)
            effective_order = list(
                dict.fromkeys(p for p in order if isinstance(p, str) and p and p in allowed_set)
            )
            if len(effective_order) == 1:
                candidate = effective_order[0]
    elif no_fallbacks and isinstance(order, (list, tuple)):
        effective_order = list(
            dict.fromkeys(p for p in order if isinstance(p, str) and p and p not in wire_ignore)
        )
        if len(effective_order) == 1:
            candidate = effective_order[0]

    if candidate is None or candidate in avoid_set:
        return None
    return candidate


def _openrouter_session_id(key: str) -> str:
    """Bound a cache-lineage key to OpenRouter's 256-character ``session_id`` limit.

    OpenRouter activates sticky provider routing on the VERY FIRST successful
    request when ``session_id`` is set (max 256 chars), even before a cache hit
    is observed. Keys within the limit pass verbatim; longer keys retain a
    223-char prefix plus ``:`` and a 32-char SHA-256 hex digest (256 chars
    exact, collision-resistant).
    """
    if len(key) <= 256:
        return key
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    return f"{key[:223]}:{digest}"


def _is_loopback_responses_endpoint(endpoint: str) -> bool:
    """Whether ``endpoint`` is a strict loopback ``.../responses`` URL.

    Loopback ``/responses`` proxies (local wire-metering or evaluation relays
    forwarding to OpenAI/OpenRouter) preserve the Responses schema and need the
    same wire contract. Fails closed on malformed URLs and rejects userinfo,
    queries, fragments, non-http(s) schemes, or invalid ports so this stays as
    strict as exact-match endpoint gates.
    """
    try:
        parsed = urllib.parse.urlsplit(endpoint)
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme in {"http", "https"}
        and parsed.username is None
        and parsed.password is None
        and "@" not in parsed.netloc
        and (port is None or 1 <= port <= 65535)
        and not parsed.query
        and not parsed.fragment
        and "?" not in endpoint
        and "#" not in endpoint
        and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        and parsed.path.rstrip("/").endswith("/responses")
    )


def _find_matching_reasoning_detail_block(
    accumulated: list[dict[str, Any]],
    block_type: str,
    block_index: Any,
    block_id: Any,
) -> dict[str, Any] | None:
    """Find the open ``reasoning.text`` / ``reasoning.summary`` block a delta belongs to."""
    if block_id is not None:
        for existing in reversed(accumulated):
            if existing.get("type") != block_type or existing.get("index") != block_index:
                continue
            existing_id = existing.get("id")
            if existing_id == block_id or existing_id is None:
                return existing
        return None
    if accumulated:
        last = accumulated[-1]
        if last.get("type") == block_type and last.get("index") == block_index:
            return last
    for existing in reversed(accumulated):
        if (
            existing.get("type") == block_type
            and existing.get("index") == block_index
            and existing.get("id") is None
        ):
            return existing
    return None


def _accumulate_reasoning_details(
    accumulated: list[dict[str, Any]],
    incoming: Any,
    *,
    envelope: _StreamOutputEnvelope,
) -> list[str]:
    """Merge OpenRouter/compatible ``delta.reasoning_details`` blocks in place.

    WHY: OpenRouter returns Gemini 3/4 ``thought_signature`` inside
    ``choices[].delta.reasoning_details`` (``format: "google-gemini-v1"``,
    types ``reasoning.encrypted``, ``reasoning.text``, ``reasoning.summary``).
    Dropping ``reasoning_details`` breaks Gemini's prefix cache on every
    continuation and triggers HTTP 400 on Gemini 3+ tool calling over OpenRouter.

    CONSTRAINTS:
    - Ignores non-list / non-dict elements defensively.
    - Charges ``envelope.charge(...)`` on the full compact JSON representation
      of each incoming block BEFORE copying or retaining it, so all text,
      ciphertext, metadata (``id``, ``type``, ``format``, ``index``), nested or
      unknown properties, and per-block structural overhead remain bounded.
    - Deep-copies items so all fields (including unknown extra keys) survive
      verbatim without aliasing parsed SSE dicts.
    - Never concatenates opaque ``reasoning.encrypted`` ciphertext ``data``
      across blocks; skips exact duplicates, fills an empty placeholder matching
      non-None ``id``/``index``, and otherwise appends a new ordered block.
    - Returns newly arrived readable ``text``/``summary`` fragments so the
      caller can surface ``StreamReasoningDelta`` only when the same chunk did
      not already emit ``delta.reasoning`` or ``delta.reasoning_content``.
    """
    if not isinstance(incoming, list):
        return []
    readable_deltas: list[str] = []
    for raw_item in incoming:
        if not isinstance(raw_item, Mapping):
            continue
        encoded_item = json.dumps(raw_item, separators=(",", ":"), ensure_ascii=False, default=str)
        envelope.charge(encoded_item)
        item = copy.deepcopy(dict(raw_item))
        block_type = item.get("type")
        if block_type in ("reasoning.text", "reasoning.summary"):
            text_key = "text" if block_type == "reasoning.text" else "summary"
            incoming_text = item.get(text_key)
            if isinstance(incoming_text, str) and incoming_text:
                readable_deltas.append(incoming_text)
            existing = _find_matching_reasoning_detail_block(
                accumulated, block_type, item.get("index"), item.get("id")
            )
            if existing is None:
                accumulated.append(item)
            else:
                if isinstance(incoming_text, str):
                    prev_text = existing.get(text_key)
                    existing[text_key] = (
                        prev_text if isinstance(prev_text, str) else ""
                    ) + incoming_text
                sig = item.get("signature")
                if isinstance(sig, str) and sig:
                    existing["signature"] = sig
                for meta_key in ("id", "format"):
                    if existing.get(meta_key) is None and item.get(meta_key) is not None:
                        existing[meta_key] = item[meta_key]
                for extra_key, extra_val in item.items():
                    if extra_key in ("type", "index", "id", "format", text_key, "signature"):
                        continue
                    if existing.get(extra_key) is None and extra_val is not None:
                        existing[extra_key] = extra_val
        elif block_type == "reasoning.encrypted":
            block_index = item.get("index")
            block_id = item.get("id")
            incoming_data = item.get("data")
            matched_existing = False
            for existing in accumulated:
                if (
                    existing.get("type") == "reasoning.encrypted"
                    and existing.get("index") == block_index
                    and existing.get("id") == block_id
                    and existing.get("data") == incoming_data
                ):
                    for extra_key, extra_val in item.items():
                        if extra_key in ("type", "index", "id", "data"):
                            continue
                        if existing.get(extra_key) is None and extra_val is not None:
                            existing[extra_key] = extra_val
                    matched_existing = True
                    break
            if matched_existing:
                continue
            if block_id is not None or block_index is not None:
                for existing in reversed(accumulated):
                    if (
                        existing.get("type") == "reasoning.encrypted"
                        and existing.get("index") == block_index
                        and existing.get("id") == block_id
                        and not existing.get("data")
                        and bool(incoming_data)
                    ):
                        existing["data"] = incoming_data
                        for extra_key, extra_val in item.items():
                            if extra_key in ("type", "index", "id", "data"):
                                continue
                            if existing.get(extra_key) is None and extra_val is not None:
                                existing[extra_key] = extra_val
                        matched_existing = True
                        break
            if not matched_existing:
                accumulated.append(item)
        else:
            accumulated.append(item)
    return readable_deltas


class OpenAICompatClient:
    """Stream OpenAI-compatible chat/completions or OpenAI Responses.

    Tool-call deltas are normalized onto the same harness events on both
    routes. Usage includes cached input tokens when the provider reports them.

    ChatGPT OAuth credentials (``oauth_access`` with ``kind == "oauth"`` and
    an ``org_id``) always use ChatGPT's private Codex Responses endpoint and
    headers. Ordinary API keys use the public ``/responses`` route only when
    this client is configured for it and the ``ModelSpec`` advertises support;
    compatibility providers and explicit opt-outs keep chat/completions.
    """

    # Anthropic-backed pools reached through OpenAI-compatible gateways
    # (Radient, OpenRouter) enforce Anthropic's 4-breakpoint limit per request.
    MAX_CACHE_BREAKPOINTS = 4

    #: True only on ``MetaResponsesClient`` subclasses (``meta``/``meta-muse``).
    #: Gates Meta-specific Responses replay rules without affecting unknown
    #: OpenAI-compatible hosts.
    _meta_responses_dialect: bool = False

    #: Whether this wire's request bodies must grow APPEND-ONLY: each body the
    #: Session sends has to extend the previous one byte for byte. That is the
    #: Session's own persisted-prefix protocol (``append_only_state``, opted into
    #: by every production system-block provider in ``session_factory``), and a
    #: wire that honours it — Muse, whose shipped stability tests assert the
    #: byte prefix — cannot carry a per-turn suffix. The suffix is fine where an
    #: uncached tail is tolerated: it costs those tokens once per request. On a
    #: prefix-stable wire it is worse than that: on the next request the suffix
    #: sits MID-conversation (transcript, then suffix, then the new turn), so the
    #: earlier body is no longer a prefix and every request pays to re-send from
    #: the divergence. Wires that declare this therefore pin the inline discovery
    #: hint at the HEAD of ``input``, where it is byte-identical on every request
    #: and rides the cached prefix.
    #:
    #: Trade-off (review round 13, m1): the hint is present or absent per input
    #: surface and re-resolved on every request, so a surface switch costs ONE
    #: cold request whose prefix shares nothing with the previous one. That is
    #: still strictly better than the tail placement, which costs a divergence on
    #: every turn for as long as the hint is on. Ordering caveat (n2): a future
    #: subclass that also takes the developer-instructions path inserts the hint
    #: ahead of the standing instructions, since both are developer messages.
    inline_ui_hint_rides_head = False

    def __init__(
        self,
        base_url: str,
        *,
        http_client: httpx.AsyncClient | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float = 600.0,
        openai_api: str | None = None,
        oauth_base_url: str | None = None,
        openrouter_provider_preferences: Mapping[str, Any] | None = None,
        provider: str | None = None,
        codex_credits: CreditHistory | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._provider = provider
        self._codex_credits: CreditHistory = codex_credits if codex_credits is not None else {}
        # The OpenRouter `provider` routing object, resolved by the CALLER from
        # settings (this class is deliberately settings-free) and stored as a
        # private copy: `_build_body` assigns it onto the request body
        # verbatim, so a caller mutating its dict afterwards must not leak
        # into requests. DEEP, not `dict(...)`: the object nests (`max_price`
        # is a mapping), and a shallow copy shared the nested dict — mutating
        # the caller's `max_price` reached later bodies (review round 1, m1).
        # None (the default) means no preference was configured and the body
        # carries no `provider` key at all — OpenRouter's sticky routing, which
        # keeps a long conversation's prompt cache warm on one host, is left
        # untouched.
        self._openrouter_provider_preferences = (
            copy.deepcopy(openrouter_provider_preferences)
            if openrouter_provider_preferences
            else None
        )
        # Some providers serve subscription OAuth and pay-as-you-go API keys
        # from different hosts (see ``ProviderDefinition.oauth_base_url``). The
        # client is built before the credential is resolved -- failover may
        # rotate between kinds mid-turn -- so the host is chosen per REQUEST
        # from the credential actually presented, not fixed at construction.
        self._oauth_base_url = oauth_base_url.rstrip("/") if oauth_base_url else None
        if openai_api is None:
            # Direct construction remains useful in wire tests and extensions.
            # Only the canonical public base is safe to recognize implicitly;
            # every provider-registry construction passes an explicit mode.
            openai_api = (
                "responses" if self._base_url == "https://api.openai.com/v1" else "chat_completions"
            )
        self._openai_api = openai_api
        self._responses_text_verbosity_unsupported: set[tuple[str, str]] = set()
        self._extra_headers = dict(extra_headers or {})
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(
            timeout=_stream_timeout(timeout),
            limits=STREAM_HTTP_LIMITS,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    def _request_base_url(self, oauth_access: "OAuthAccess | None") -> str:
        """The host this REQUEST goes to, given the credential it carries.

        An OAuth bearer goes to ``oauth_base_url`` when the provider declares
        one; everything else uses the ordinary base. Without this, listing a
        subscription's models (which discovery now does against the OAuth host)
        would advertise models that inference then sends to the API-key host,
        where they 404 -- worse than not listing them at all.
        """
        if (
            self._oauth_base_url
            and oauth_access is not None
            and oauth_access.kind == "oauth"
            and oauth_access.access_token
        ):
            return self._oauth_base_url
        return self._base_url

    def _headers(
        self, api_key: str | None, oauth_access: "OAuthAccess | None" = None
    ) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._extra_headers}
        bearer = api_key
        if oauth_access is not None and oauth_access.kind == "oauth" and oauth_access.access_token:
            bearer = oauth_access.access_token
            if oauth_access.org_id:
                # ChatGPT subscription scope: which account pays for this call.
                headers["chatgpt-account-id"] = oauth_access.org_id
            headers.update(
                {
                    "Accept": "text/event-stream",
                    "OpenAI-Beta": CODEX_BETA_HEADER,
                    "originator": "local-operator",
                    "User-Agent": "local-operator",
                }
            )
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        return headers

    def _codex_affinity_headers(
        self, request: ChatRequest, oauth_access: "OAuthAccess | None", url: str
    ) -> dict[str, str]:
        """Keep a transcript's cache routing stable on the built-in OAuth route.

        Codex emits both headers (codex-api/src/requests/headers.rs at
        459a79eb). Matched live Sol/Astra tool loops favored this pair over the
        body key alone. Independent QA confirmed improvement but also misses:
        affinity is not a cache-hit guarantee. This is a GROUP, not stored history:
        forks intentionally inherit the cache lineage and still replay full
        input with store:false. Stateful transport would need a separate id.
        """
        key = request.prompt_cache_key
        if (
            url != CODEX_RESPONSES_URL
            or self._base_url != "https://api.openai.com/v1"
            or request.model.provider not in {"openai", "openai-device"}
            or not self._codex_responses_mode(oauth_access)
            or not key
            or not key.strip()
        ):
            return {}
        # Never send a filesystem/session label verbatim in a header. A fixed
        # namespace makes the bounded ASCII UUID stable across retries, resumes,
        # model changes and fresh client instances, without retaining credentials.
        affinity = str(uuid.uuid5(uuid.NAMESPACE_URL, f"local-operator:codex-cache:{key}"))
        return {"session-id": affinity, "thread-id": affinity}

    def codex_turn_state_scope(
        self, request: ChatRequest, api_key: str | None, oauth_access: "OAuthAccess | None"
    ) -> tuple[str, str] | None:
        """Only the built-in OAuth route may acquire or echo server turn state."""
        if (
            self._base_url != "https://api.openai.com/v1"
            or request.model.provider not in {"openai", "openai-device"}
            or not self._codex_responses_mode(oauth_access)
        ):
            return None
        from local_operator.providers.replay import credential_scope

        # Model switches may change the server's routing even within one turn.
        return request.model.provider, (
            credential_scope(api_key, oauth_access) + ":" + request.model.model_id
        )

    def _grok_conv_headers(self, request: ChatRequest, url: str) -> dict[str, str]:
        """Keep one conversation on one xAI cache server via ``x-grok-conv-id``.

        xAI caches prompts automatically but stores entries per server; without
        a routing key the load balancer can spread one conversation's turns
        across servers, so a request lands on a server that never saw the
        prefix and pays full input price. xai sat 3-4 points below the
        affinity-routed providers on this shared client (94.0% cached-input
        share over 14 days of analytics vs 97.0-97.7% for anthropic/kimi/zai)
        with no other difference to explain it. The header is xAI's documented
        routing key for exactly this
        (docs.x.ai/developers/advanced-api-usage/prompt-caching and its
        maximizing-cache-hits page); omp ships the same header
        (``promptCacheSessionHeader`` in packages/catalog/src/compat/openai.ts)
        and xai-org/grok-build sends it on every request. Measured before/
        after evidence for this client lives in docs/XAI_CACHING.md.

        Like ``_codex_affinity_headers`` this is a GROUP, not stored history:
        forks inherit the cache lineage and still replay full input. The value
        is a UUIDv5 of ``prompt_cache_key`` under a fixed namespace, so it is
        opaque (never a filesystem/session label) and stable across retries,
        resumes and fresh client instances -- and, because it derives from the
        lineage alone, IDENTICAL across the ``xai``/``xai-oauth`` credential
        flavours, so failover between them keeps a live conversation on its
        warm server. Requests without a lineage (isolated calls) keep today's
        credential-agnostic routing: no key, no header.

        Host fallback: a custom OpenAI-compatible provider pointed at
        api.x.ai is routed by the same xAI fleet, so the HOST gates the header
        too, mirroring omp's host matching. The URL is the actual request
        target (OAuth host included), not the registry base.
        """
        key = request.prompt_cache_key
        if not key or not key.strip():
            return {}
        if request.model.provider not in {"xai", "xai-oauth"} and httpx.URL(url).host != "api.x.ai":
            return {}
        # Same namespace discipline as the Codex pair: never send a
        # filesystem/session label verbatim in a header.
        conv_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"local-operator:grok-cache:{key}"))
        return {"x-grok-conv-id": conv_id}

    @staticmethod
    def _is_radient_route(request: ChatRequest, url: str) -> bool:
        """Whether this request is served by Radient's own agent-server.

        The same gate as ``_radient_correlation_headers``: the provider id
        (covering a base-url override such as a local stub) or the actual host
        (a custom OpenAI-compatible provider pointed at the hub).
        """
        return (
            request.model.provider in {"radient", "radient-key"}
            or httpx.URL(url).host == "api.radienthq.com"
        )

    def _radient_correlation_headers(self, request: ChatRequest, url: str) -> dict[str, str]:
        """The Radient client-correlation headers for one chat call (PR-3).

        WHY this lives here and not only in ``clients/radient.py``: chat does
        not go through ``RadientClient`` at all -- it goes through this generic
        OpenAI-compatible client (the registry builds an
        ``OpenAICompatClient`` for ``radient``/``radient-key``), so the speech
        and transcription call sites were the only ones that ever sent
        ``X-Radient-Client-Session-Id`` / ``X-Radient-Client-Request-Id`` and
        almost no production inference usage row carried a session id. The
        server half already stores a grammatical pair on its usage row; this
        is the missing client half for the chat wire.

        Session value: ``request.prompt_cache_key``. Session hosts populate
        it once from their session id (a fork inherits its parent's lineage,
        which is the same conversation prefix), so it identifies the lop
        session/conversation without this settings-free client needing a
        second session-id channel that failover clones would have to carry.
        It is passed verbatim through ``_correlation_headers`` -- the same
        helper and grammar (``[A-Za-z0-9._:-]{1,64}``) the speech paths use --
        so an ungrammatical lineage (too long, or carrying characters outside
        the grammar) drops the session header silently rather than failing a
        paid request, exactly as on those paths. The request value is minted
        fresh per ``stream()`` call via ``new_correlation_id()``: each call is
        one HTTP attempt that can produce its own usage row, so each attempt
        needs its own join key.

        Scope: ONLY a Radient request may carry these. The gate is the
        provider id (``radient``/``radient-key``, covering a deliberate
        base-url override such as a local stub or proxy) or the actual
        request host ``api.radienthq.com`` (a custom OpenAI-compatible
        provider pointed at the hub is served by the same server, mirroring
        ``_grok_conv_headers``' host gate). Every other provider's request
        stays byte-identical to before. These headers are telemetry only --
        never routing, never money -- per the published contract.

        The import is local and from the stdlib-only ``radient_correlation``
        module on purpose: ``clients.radient`` is a heavy sync (``requests``/
        pydantic) surface and must not be pulled onto the chat path just to
        attach telemetry.
        """
        if not self._is_radient_route(request, url):
            return {}
        from local_operator.clients.radient_correlation import (
            _correlation_headers,
            new_correlation_id,
        )

        return _correlation_headers(request.prompt_cache_key, new_correlation_id())

    def _radient_client_headers(self, request: ChatRequest, url: str) -> dict[str, str]:
        """Harness, client version and User-Agent attribution for Radient routes.

        Same ``_is_radient_route`` gate as ``_radient_correlation_headers`` so a
        base-url override on ``radient`` matches correlation scope while every
        other provider keeps its original User-Agent and sees no X-Radient-* keys.
        Merged after ``self._headers`` so it overrides only User-Agent (leaving
        Authorization and Content-Type intact) and rides every retry/failover
        attempt, each of which rebuilds headers per HTTP attempt.
        """
        if not self._is_radient_route(request, url):
            return {}
        return radient_client_headers()

    def _build_body(
        self, request: ChatRequest, *, scope: str | None = None, wire_endpoint: str | None = None
    ) -> dict[str, Any]:
        endpoint = f"{self._base_url}/chat/completions"
        actual_endpoint = wire_endpoint or endpoint
        direct_deepseek = request.model.provider == "deepseek"
        is_together = request.model.provider == "together"
        effort = _together_effort(request) if is_together else _reasoning_effort(request)
        together_reasoning_disabled = is_together and effort == "none"
        # ONE budget for the whole request: the provider ceilings are per
        # request/combined, so documents must be summed across messages AND
        # the body's other bytes reserved first (agent review round 1 M1 /
        # round 2 minor 2).
        chat_document_form = document_form(
            request.model.provider,
            "openai-chat",
            supports_images=request.model.supports_images,
            context_window=request.model.context_window,
        )
        chat_document_budget = document_budget_for_request(chat_document_form, request)
        messages = self._system_messages(request)
        # Folding the latched inline-UI discovery hint into the leading system
        # block preserves strict ``system -> user`` alternation (compatible
        # chat templates can reject another user row) and leaves existing
        # ``cache_control`` markers on earlier system blocks untouched.
        chat_inline_ui = request.inline_ui_hint is not None
        if chat_inline_ui and request.inline_ui_hint is not None:
            _fold_chat_inline_ui_hint(messages, request.inline_ui_hint)
        wire_messages = request.wire_messages()
        renderable_messages = _without_unrenderable_tool_calls(wire_messages)
        has_image_input = _messages_have_image_input(renderable_messages)

        # Resolve the effective OpenRouter ``provider`` routing block BEFORE
        # replaying messages so upstream-bound ``reasoning_details`` (e.g.
        # Gemini 3/4 thought signatures) are only attached when the wire route
        # guarantees the matching upstream and cannot fall back elsewhere.
        #
        # Builds ONE top-level `provider` key from two independent sources —
        # the user's configured routing preferences and the session's cache
        # affinity pin. The `prompt_cache_key` stamp below writes a SIBLING key
        # on this same dict, and the two must coexist rather than clobber: the
        # cache key asks for sticky routing while a `provider` object expresses
        # routing preferences that may override it, so a body can carry both
        # and OpenRouter reconciles them. An empty dict is never assigned —
        # no preference and no pin means NO `provider` key at all, which is
        # OpenRouter's own sticky routing left untouched.
        #
        # DEEPCOPY, not `dict(...)`: the preferences object nests (`max_price`
        # is a mapping), and a shallow copy shared that nested dict, so a
        # caller mutating its own `max_price` after construction reached later
        # request bodies. Same bug class the constructor fixed at
        # `_openrouter_provider_preferences` (review round 1, m1); the copy
        # also keeps the `order` list we may append below from being a live
        # alias of the caller's configuration.
        # Together AI does not honour OpenRouter's `provider` routing preferences
        # (Radient together.go: forwarding them names OpenRouter hosts to a
        # single-host vendor).
        user_prefs = (
            {}
            if is_together
            else _provider_preferences_for(
                request.model, self._openrouter_provider_preferences or {}
            )
        )
        provider_obj: dict[str, Any] = copy.deepcopy(dict(user_prefs)) if user_prefs else {}
        user_has_routing = bool(user_prefs.keys() & {"order", "only", "ignore", "sort"})
        user_has_fallbacks = "allow_fallbacks" in user_prefs
        if (
            (request.provider_affinity or request.provider_avoid)
            # OPENROUTER ONLY, and this gate is load-bearing rather than
            # cosmetic (review round 1, blocker-1). The pin rides on the
            # ChatRequest so a retry keeps it, but that is also what the
            # failover driver CLONES for a fallback to another model
            # (`ChatRequest.with_model`, which also re-derives the generation
            # bound for the new spec), and the clone keeps the
            # affinity fields while swapping in a direct-DeepSeek/Z.AI spec.
            # Without this check an OpenRouter host name is stamped onto a
            # direct provider's body as `provider.order`, which is a field
            # that provider never defined. Matching `_affinity_enabled`
            # exactly — deliberately NOT radient, whose routing was never
            # measured here — so the two gates cannot drift into disagreeing.
            and request.model.provider == "openrouter"
            and request.model.supports_prompt_cache
            # USER CONFIGURATION WINS, and this is defence in depth: the
            # session-level gate already refuses to pin when any of these keys
            # is configured. An explicit `order`/`only`/`ignore`/`sort` is a
            # routing opinion the user typed, and silently prepending a host to
            # it — or fighting a `sort` — would make their setting mean
            # something other than what the settings page says it means.
            and not user_has_routing
        ):
            # The served DISPLAY NAME verbatim (see `StreamEndEvent.served_
            # provider`). OpenRouter accepts it as an `order` entry and
            # silently ignores an entry it does not recognize, so a stale or
            # renamed host degrades to default routing rather than erroring.
            # Image turns skip the sticky `order` pin: a host pinned on text
            # turns may be text-only, and OpenRouter's `Filter by Image Support`
            # drops it (image tokens also do not share text-only upstream caches).
            # `provider_avoid` `ignore` below still applies so retired/failing
            # hosts stay avoided without narrowing to one upstream.
            if request.provider_affinity and not has_image_input:
                provider_obj["order"] = [request.provider_affinity]
            # Verified live that the two compose: with `order` naming one host
            # and `ignore` another, the ordered host serves every call and the
            # ignored one is never attempted. Sorted for a byte-stable body.
            if request.provider_avoid:
                provider_obj["ignore"] = sorted(request.provider_avoid)

        # When replaying upstream-bound ``reasoning_details`` on OpenRouter with
        # no user routing or fallback policy configured, constrain the route to
        # the matching single upstream (``order`` + ``allow_fallbacks: False``)
        # so OpenRouter cannot silently fall back to a different upstream while
        # carrying the first upstream's opaque signature. Never alters
        # ``provider_obj`` when no eligible upstream-bound ``reasoning_details``
        # exist, when the user configured any routing/fallback preference, or
        # when the request carries image input. On image turns a text-only
        # recorded upstream is removed by OpenRouter's `Filter by Image Support`
        # and `allow_fallbacks: False` then removes every fallback host via
        # `Filter by Fallback` — a hard HTTP 404 on the vision turn. Leaving the
        # route unpinned also leaves `effective_single_upstream` None, so prior
        # upstream-bound `reasoning_details` are not replayed onto another host.
        if (
            request.model.provider == "openrouter"
            and not user_has_routing
            and not user_has_fallbacks
            and not has_image_input
        ):
            eligible_providers: list[str] = []
            for message in renderable_messages:
                if message.role != "assistant" or _is_empty_assistant(message):
                    continue
                native = replay_items(message, request.model, actual_endpoint, "openai-chat", scope)
                if not native:
                    continue
                for item in native:
                    details = item.get("reasoning_details")
                    recorded_provider = _recorded_served_provider(item)
                    if (
                        isinstance(details, list)
                        and details
                        and item.get("radient_routed_provider") != _RADIENT_META_PROVIDER
                        and not _has_claimed_meta_reasoning_details(details)
                        and all(isinstance(block, dict) for block in details)
                        and recorded_provider is not None
                    ):
                        eligible_providers.append(recorded_provider)
            if eligible_providers:
                avoid_set = {p for p in request.provider_avoid if isinstance(p, str) and p}
                pin_target: str | None = None
                if (
                    isinstance(request.provider_affinity, str)
                    and request.provider_affinity
                    and request.provider_affinity not in avoid_set
                    and request.provider_affinity in eligible_providers
                ):
                    pin_target = request.provider_affinity
                elif not request.provider_affinity:
                    latest_recorded = eligible_providers[-1]
                    if latest_recorded not in avoid_set:
                        pin_target = latest_recorded
                if pin_target is not None:
                    provider_obj["order"] = [pin_target]
                    provider_obj["allow_fallbacks"] = False
                    if avoid_set:
                        provider_obj["ignore"] = sorted(avoid_set)

        effective_single_upstream = _effective_single_upstream(
            provider_obj, provider_avoid=request.provider_avoid
        )

        # DeepSeek's thinking mode refuses the shape this builds when the echo is
        # missing (see ``ModelSpec.requires_reasoning_echo`` for what is measured
        # and what its counter-shapes are), so the fill is applied here, at the
        # one boundary where the wire history is rendered, and real recorded
        # reasoning always wins over the placeholder.
        echo_turns = 0
        # Radient Saver (contract §4): the rendered entry that ends the frozen
        # prefix, captured as rendered (one entry per message on this wire).
        radient_meta_plan = (
            _plan_radient_meta_replay(renderable_messages, request.model, actual_endpoint, scope)
            if request.model.provider in _RADIENT_REPLAY_PROVIDERS
            else {}
        )
        epoch_ids = _frozen_prefix_ids(request)
        epoch_entry: dict[str, Any] | None = None
        ephemeral_indices: set[int] = set()
        for msg_idx, message in enumerate(renderable_messages):
            entry = self._replay_chat_message(
                message,
                request.model,
                actual_endpoint,
                scope,
                chat_document_budget,
                effective_single_upstream=effective_single_upstream,
                radient_meta_replay=radient_meta_plan.get(msg_idx),
            )
            # DeepSeek tool requests replay ALL prior native reasoning, even a
            # reasoning-only turn. Validate provenance before retaining it: a
            # display-only thought or another model/account's payload is not
            # replayable state, and other providers still reject empty turns.
            native_reasoning = direct_deepseek and any(
                isinstance(entry.get(key), str) and entry[key]
                for key in ("reasoning_content", "reasoning")
            )
            if _is_empty_assistant(message) and not native_reasoning:
                continue
            if together_reasoning_disabled:
                # Ported from Radient togetherStripReasoningContent (security
                # S-5): when thinking is explicitly disabled ("none"), drop
                # replayed reasoning_content and skip the thinking-mode echo
                # placeholder so disabled reasoning is not shipped back.
                entry.pop("reasoning_content", None)
                entry.pop("reasoning", None)
            elif request.model.requires_reasoning_echo and _echo_reasoning_content(entry):
                echo_turns += 1
            messages.append(entry)
            if getattr(message, "_ephemeral", False):
                ephemeral_indices.add(len(messages) - 1)
            if message.id in epoch_ids:
                epoch_entry = entry
        # Aggregator identity alone is not the model family: Gemini keeps its
        # final-user requirement across OpenRouter, Radient, and custom gateways.
        google_boundary_tokens = 0
        if request.model.provider in ("google", "google-vertex") or is_gemini_model(
            request.model.model_id
        ):
            google_boundary_tokens = _google_user_boundary(messages)
        # These chat relays forward the explicitly selected Claude family. A
        # Chat Completions tool row already translates to a user tool_result.
        relay_continuation = (
            (wire_endpoint or endpoint) == _CLAUDE_RELAY_ENDPOINTS.get(request.model.provider)
            and request.model.model_id.startswith("anthropic/")
            and _claude_rejects_assistant_prefill(request.model.model_id.split("/", 1)[1])
            and bool(messages)
            and messages[-1]["role"] == "assistant"
        )
        # Admission is finalized AFTER the render, so the placeholders the body
        # just added are counted as the input they are -- the model reads the
        # echo and the provider bills it. ``_effective_max_tokens`` below reads
        # the hint this sets, and rendering reads only the model, the messages
        # and the system blocks, none of which the bind writes.
        request = bind_native_context(
            request,
            endpoint,
            "openai-chat",
            scope,
            _estimate_slope(request.model),
            extra_native_tokens=echo_turns * reasoning_echo_placeholder_tokens()
            + google_boundary_tokens
            + (_continuation_tokens() if relay_continuation else 0)
            + (_inline_ui_hint_tokens(request) if chat_inline_ui else 0),
        )
        if direct_deepseek:
            messages = _deepseek_tool_images(messages)
        elif request.cache_markers == "auto" and self._compat_uses_explicit_cache_control(
            request, endpoint=endpoint
        ):
            self._message_cache_markers(
                messages,
                frozen_entry=epoch_entry,
                ephemeral_indices=ephemeral_indices,
            )
        if relay_continuation:
            messages.append({"role": "user", "content": _HARNESS_CONTINUATION})
        # No generic discovery suffix: changing a row can rewrite the cached
        # prefix or a tool pair, and compatible chat templates vary by model.
        body: dict[str, Any] = {
            "model": request.model.model_id,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": messages,
        }
        if request.tools and request.tool_choice == "required" and not request.model.supports_tools:
            # Local refusals while building the body: the 400 is ours and
            # nothing was sent (``agent_end.provider_failure`` reads the flag).
            raise ProviderError(
                400, "The selected model does not support required tool use.", request_sent=False
            )
        if request.tools and request.model.supports_tools:
            if request.model.provider == "ollama":
                # Ollama rejects tool_choice. Dropping only the control for
                # 'none' would authorize tools on an explicitly read-only aside.
                if request.tool_choice == "required":
                    raise ProviderError(
                        400,
                        "Ollama does not support required tool choice; use auto or another server.",
                        retryable=False,
                        request_sent=False,
                    )
                if request.tool_choice != "none":
                    body["tools"] = _tools_to_openai(request.tools)
            else:
                body["tools"] = _tools_to_openai(request.tools)
                # For Gemini models over OpenAI-compatible gateways (OpenRouter,
                # Radient, custom), translating ``tool_choice="none"`` to Gemini's
                # ``mode="NONE"`` strips Position #2 (``tools``) from prompt
                # tokenization and invalidates 100% of ``systemInstruction`` +
                # ``contents`` on warm-prefix forks (``complete_aside``,
                # ``_complete_warm_fork``, ``advise_compaction``,
                # ``_cache_keepalive_ping``). Those callers deliberately send the
                # turn's tool schema to read the cached prefix, ignore
                # ``StreamToolCallDelta`` in Python, and retry once with
                # ``tools=[]`` on a bare tool call. Non-Gemini models keep literal
                # ``"none"`` byte-identical.
                none_choice = "auto" if is_gemini_model(request.model.model_id) else "none"
                body["tool_choice"] = {
                    "auto": "auto",
                    "none": none_choice,
                    "required": "required",
                }.get(request.tool_choice, "auto")
        max_tokens = _effective_max_tokens(request)
        if max_tokens and max_tokens > 0:
            body["max_tokens"] = max_tokens
        body.update(_sampling_params(request))
        if effort is not None:
            # Chat-completions spells it flat and top-level; the Responses body
            # below nests the same value under `reasoning`. Aggregators fronting
            # OpenAI-shaped endpoints take the same key: measured live through
            # OpenRouter on 2026-08-11, `reasoning_effort: "low"` to
            # `openai/gpt-5.4` and `openai/o4-mini` both answered 200. That is
            # the extent of what was measured — an Anthropic model reached
            # through an aggregator, and the top rungs (`xhigh`/`max`), were not
            # exercised, so treat those as expected-to-work rather than proven.
            if is_together:
                # Ported from Radient togetherTranslateReasoning (poc A3/A4):
                # Together disables thinking with `reasoning: {"enabled": false}`
                # (omitting `reasoning_effort`), and accepts flat
                # `reasoning_effort` in low|high|xhigh|max while 400ing on
                # minimal/medium (mapped monotonically via _together_map_effort).
                if effort == "none":
                    body["reasoning"] = {"enabled": False}
                else:
                    body["reasoning_effort"] = _together_map_effort(effort)
            elif direct_deepseek:
                # Native Chat uses a separate toggle; 'none' is NOT a valid
                # reasoning_effort. Never leak this dialect onto OpenRouter.
                body["thinking"] = {"type": "disabled" if effort == "none" else "enabled"}
                if effort != "none":
                    body["reasoning_effort"] = effort
            else:
                body["reasoning_effort"] = effort
        fast = _fast_mode_support(request)
        if fast is not None and fast.dialect == DIALECT_SERVICE_TIER:
            # Top-level, the shape OpenAI defined and every OpenAI-shaped route
            # copied (xAI's Priority Processing, OpenRouter's service tiers).
            # `priority` rather than `fast`: see `model.speed` for the two live
            # rejections of `fast` that settled on the one word all of them take.
            body["service_tier"] = fast.value
        if request.stop_sequences:
            body["stop"] = list(request.stop_sequences)
        if (
            (
                request.model.supports_prompt_cache
                or self._is_radient_route(request, wire_endpoint or endpoint)
            )
            and request.prompt_cache_key
            and not direct_deepseek
            and not is_together
        ):
            # Radient is exempt from the listing-price gate. ``supports_prompt_cache``
            # is derived from a listed cache-READ price, and Radient lists none for
            # several ids that DO cache: ``meta/muse-ember-1.1:free`` quotes 0.0,
            # ``radient-key``'s ``auto`` and any unlisted id resolve to a template
            # row with the flag False. Agent-server serves Muse models straight
            # from Meta and forwards this key, and Meta's cache is KEYED (measured
            # 2026-12-09: 0 cached tokens without a key vs ~97% with one), so
            # dropping it there silently costs ~35x on input. It is Radient's own
            # server, which also uses the key for affinity, so the field is never
            # unknown to the receiver.
            #
            # OpenRouter provider sticky routing expires after 10 minutes of
            # inactivity (https://openrouter.ai/docs/guides/best-practices/prompt-caching).
            # After expiry the next request can land on a different upstream
            # endpoint where the provider's disk cache is cold. DeepSeek's cache
            # requires a FULL prefix-unit match from token 0
            # (https://api-docs.deepseek.com/guides/kv_cache/), which the
            # harness's append-only history already satisfies. Forks
            # intentionally inherit the parent's key (`cache_lineage_id`) so a
            # fork replays into the parent's warm prefix.
            body["prompt_cache_key"] = request.prompt_cache_key
            if (
                request.model.provider == "openrouter"
                and (wire_endpoint or endpoint) == _OPENROUTER_CHAT_ENDPOINT
            ):
                # OpenRouter activates sticky provider routing on the VERY FIRST
                # successful request when ``session_id`` (max 256 chars) is set,
                # even before any cache hit is observed. Without ``session_id``,
                # sticky routing waits until after a cache hit — which hurts
                # Gemini implicit caching where turn 1 warms the cache with
                # ``cached_tokens == 0``. Strictly gated on BOTH the OpenRouter
                # provider and the resolved official OpenRouter endpoint so
                # unknown top-level keys are never sent to Radient, OpenAI,
                # DeepSeek, Ollama, or custom OpenAI-compatible gateways
                # (including ``provider="openrouter"`` with a custom ``base_url``).
                body["session_id"] = _openrouter_session_id(request.prompt_cache_key)
        if provider_obj and not is_together:
            body["provider"] = provider_obj
        if self._base_url == "https://api.openai.com/v1" and body.get("prompt_cache_key"):
            # Legacy public chat caching has no universal guaranteed retention;
            # compatible gateways do not inherit even this bounded heuristic.
            set_wire_hint(request, "openai:chat", 300_000, "bounded-heuristic")
        return body

    def _compat_uses_explicit_cache_control(
        self, request: ChatRequest, *, endpoint: str | None = None
    ) -> bool:
        """Whether this OpenAI-compatible request should emit Anthropic-style ``cache_control``.

        Exemptions:
        - Models with ``supports_prompt_cache=False``.
        - Direct DeepSeek: caches persisted prefixes automatically; moving
          ephemeral markers rewrites old prefixes.
        - Together AI: caches persisted prefixes automatically; Together does not
          honour Anthropic/OpenRouter ``cache_control`` markers (Radient
          ``together.go`` strips ``cache_control``).
        - Direct public OpenAI Chat Completions: caches implicitly;
          ``cache_control`` is not a Chat API field.
        - Known Gemini models across ALL OpenAI-compatible wires (OpenRouter,
          Radient, custom gateways): Gemini 2.5/3/4 use automatic, free
          implicit caching (0 write fee, 0 storage fee, up to 90%–95% read
          discount). Emitting Anthropic-style ``cache_control`` markers on
          OpenRouter/Radient triggers billed explicit cache writes (5m fixed
          storage charge), is unsupported on Gemini 4, and emitting multiple
          breakpoints triggers OpenRouter's live double-billing bug (2x
          ``prompt_tokens``). Gemini also collapses system prompts into one
          immutable ``systemInstruction``, so block splitting cannot preserve
          an uncached dynamic tail. Note: ``prompt_cache_key``, OpenRouter
          ``session_id``, and sticky routing (``provider.order`` /
          ``provider.ignore``) stay active; opaque auto-routers
          (``openrouter/auto``, ``radient/auto``) where ``is_gemini_model`` is
          False keep existing ``cache_control`` behavior.
        """
        if not request.model.supports_prompt_cache:
            return False
        if request.model.provider in ("deepseek", "together"):
            return False
        if is_gemini_model(request.model.model_id):
            return False
        is_direct_openai = request.model.provider == "openai" and (
            endpoint == "https://api.openai.com/v1/chat/completions"
            if endpoint is not None
            else self._base_url == "https://api.openai.com/v1"
        )
        return not is_direct_openai

    @staticmethod
    def _replay_chat_message(
        message: Message,
        model: ModelSpec,
        endpoint: str,
        scope: str | None,
        document_budget_: DocumentBudget | None = None,
        *,
        effective_single_upstream: str | None = None,
        radient_meta_replay: tuple[list[dict[str, Any]] | None, str | None] | None = (
            _RADIENT_META_UNPLANNED
        ),
    ) -> dict[str, Any]:
        entry = _message_to_openai(
            message,
            document_form(
                model.provider,
                "openai-chat",
                supports_images=model.supports_images,
                context_window=model.context_window,
            ),
            document_budget_,
            document_text_cap(model.context_window),
        )
        native = replay_items(message, model, endpoint, "openai-chat", scope)
        if native:
            attached_extra_content = False
            for item in native:
                for key in ("reasoning_content", "reasoning"):
                    if isinstance(item.get(key), str):
                        entry[key] = item[key]
                if _can_replay_radient_vertex_extra_content(model, item):
                    msg_sig = _extract_google_thought_signature(item.get("extra_content"))
                    if msg_sig is not None:
                        entry["extra_content"] = {"google": {"thought_signature": msg_sig}}
                        attached_extra_content = True
                    raw_call_extras = item.get("tool_call_extra_content")
                    wire_calls = entry.get("tool_calls")
                    if (
                        isinstance(raw_call_extras, list)
                        and isinstance(wire_calls, list)
                        and len(raw_call_extras) == len(wire_calls)
                    ):
                        for wire_call, raw_call_extra in zip(wire_calls, raw_call_extras):
                            call_sig = _extract_google_thought_signature(raw_call_extra)
                            if call_sig is not None and isinstance(wire_call, dict):
                                wire_call["extra_content"] = {
                                    "google": {"thought_signature": call_sig}
                                }
                                attached_extra_content = True
                    if attached_extra_content:
                        # ``agent-server`` rejects messages carrying BOTH
                        # ``extra_content`` and ``reasoning_details`` with 400
                        # ``invalid_thought_signature``.
                        entry.pop("reasoning_details", None)
                handled_radient_meta = False
                if not attached_extra_content:
                    selected_meta: tuple[list[dict[str, Any]] | None, str | None] | None = None
                    if radient_meta_replay is _RADIENT_META_UNPLANNED:
                        extracted_meta = _extract_radient_meta_replay_item(model, message, item)
                        if extracted_meta is not None:
                            selected_meta = (extracted_meta[0], extracted_meta[2])
                    elif radient_meta_replay is not None:
                        selected_meta = radient_meta_replay
                    if selected_meta is not None:
                        meta_blocks, meta_phase = selected_meta
                        if meta_blocks:
                            entry["reasoning_details"] = copy.deepcopy(meta_blocks)
                            handled_radient_meta = True
                        if (
                            meta_phase == "commentary"
                            and entry.get("role") == "assistant"
                            and isinstance(entry.get("content"), str)
                            and entry["content"].strip()
                        ):
                            entry["phase"] = "commentary"
                    # Keep Meta-attributed items strictly isolated from generic
                    # aggregator replay even when evicted/rejected (selected_meta
                    # is None) and even when openrouter_provider_preferences
                    # pins ``only: ["meta"]``.
                    if item.get("radient_routed_provider") == _RADIENT_META_PROVIDER or (
                        model.provider in _RADIENT_REPLAY_PROVIDERS
                        and _recorded_served_provider(item) == _RADIENT_META_PROVIDER
                    ):
                        handled_radient_meta = True
                details = item.get("reasoning_details")
                if (
                    not attached_extra_content
                    and not handled_radient_meta
                    and not _has_claimed_meta_reasoning_details(details)
                    and isinstance(details, list)
                    and details
                    and all(isinstance(block, dict) for block in details)
                ):
                    # Multi-upstream aggregators (OpenRouter, Radient): the
                    # endpoint/credential fingerprint identifies the aggregator
                    # account, NOT which upstream minted opaque signatures.
                    # Fail closed whenever upstream attribution is missing,
                    # rejected, or does not match the single guaranteed wire
                    # upstream. Direct single-upstream compatible servers remain
                    # governed by ``replay_items``'s protocol/provider/model/
                    # endpoint/credential/visible-fingerprint checks.
                    recorded_provider = _recorded_served_provider(item)
                    if model.provider in _MULTI_UPSTREAM_AGGREGATOR_PROVIDERS:
                        if (
                            recorded_provider is not None
                            and effective_single_upstream == recorded_provider
                        ):
                            entry["reasoning_details"] = copy.deepcopy(details)
                    elif (
                        recorded_provider is None
                        or effective_single_upstream is None
                        or effective_single_upstream == recorded_provider
                    ):
                        entry["reasoning_details"] = copy.deepcopy(details)
        return entry

    def _system_messages(self, request: ChatRequest) -> list[dict[str, Any]]:
        """System blocks → messages; stable blocks carry ``cache_control``.

        Mirrors ``AnthropicClient``'s ``cache_markers`` policy so gateways
        (Radient, OpenRouter BYOK) routing to Anthropic do not pay 1.25x
        cache-write on one-shot auxiliary prompts:
        - ``"none"``: no ``cache_control`` markers anywhere.
        - ``"system"``: mark only the final system block (caches the static
          head without touching unique user messages, matching
          ``AnthropicClient._build_body`` even for 1-block judge prompts).
        - ``"auto"``: all-but-last-two stable blocks, capped at
          ``MAX_CACHE_BREAKPOINTS``.
        """
        blocks = request.system_blocks
        out: list[dict[str, Any]] = []
        can_mark = request.cache_markers != "none" and self._compat_uses_explicit_cache_control(
            request
        )
        stable_cutoff = min(self.MAX_CACHE_BREAKPOINTS, max(len(blocks) - 2, 0))
        for i, block in enumerate(blocks):
            should_mark = can_mark and (
                (request.cache_markers == "system" and i == len(blocks) - 1)
                or (request.cache_markers == "auto" and i < stable_cutoff)
            )
            if should_mark:
                out.append(
                    {
                        "role": "system",
                        "content": [
                            {"type": "text", "text": block, "cache_control": {"type": "ephemeral"}}
                        ],
                    }
                )
            else:
                out.append({"role": "system", "content": block})
        return out

    def _message_cache_markers(
        self,
        messages: list[dict[str, Any]],
        *,
        frozen_entry: dict[str, Any] | None = None,
        ephemeral_indices: Collection[int] | None = None,
    ) -> None:
        """Mark the final persistent message and the settled/rolling boundary for caching.

        Same economics as the Anthropic client: system-only markers stop the
        warm prefix before the conversation. OpenAI-compatible pools that
        honor ``cache_control`` on content parts (Radient, OpenRouter BYOK)
        then keep the previous request's prefix warm; providers that ignore the
        field are unaffected. Only applied when the model reports prompt
        caching and ``request.cache_markers == "auto"``.

        Tail placement skips trailing transient frames (``ephemeral_indices``,
        such as ``PendingTurn``'s ephemeral body frame) whenever a persistent
        conversation message exists before them, so the tail cache entry
        survives after the turn settles and the frame disappears.

        The second marker sits at the settled boundary -- the last message
        before the newest frame -- rather than on an earlier user turn: an
        older turn's block is stable but sits hundreds of content blocks deep
        once frames start re-rendering, where the provider's backward lookback
        can no longer find it (see ``_settled_cache_target_with_index``). When
        an image sits deep in history and ``prev_user`` is strictly AFTER the
        settled message, BOTH ``settled`` and ``prev_user`` are marked (within
        ``MAX_CACHE_BREAKPOINTS = 4`` by trimming trailing system markers) so a
        tail miss does not collapse 200k tokens back to an old screenshot.

        ``frozen_entry`` is the rendered message ending a Radient Saver prefix
        (contract §4). When present its last block takes the second marker in
        place of the heuristic, exactly as on the Anthropic wire.
        """
        ephemeral = ephemeral_indices if ephemeral_indices is not None else frozenset()
        targets: list[dict[str, Any]] = []
        # Walk backward past trailing ephemeral frames so the tail cache entry
        # lands on the last persistent conversation message.
        tail_msg: dict[str, Any] | None = None
        for idx in range(len(messages) - 1, -1, -1):
            if idx not in ephemeral and messages[idx].get("role") != "system":
                tail_msg = messages[idx]
                break
        if tail_msg is None and messages:
            tail_msg = messages[-1]
        if tail_msg is not None:
            content = tail_msg.get("content")
            if isinstance(content, str):
                tail_msg["content"] = [{"type": "text", "text": content}]
                content = tail_msg["content"]
            if isinstance(content, list) and content:
                targets.append(content[-1])

        settled_pair = _settled_cache_target_with_index(messages, ("image_url",))
        frozen_block = _last_block([frozen_entry]) if frozen_entry is not None else None
        # Filter ephemeral frames out of prev_user candidates so a transient
        # frame neither receives a rolling marker nor displaces the prior user
        # turn that keeps the pre-turn cache warm.
        user_indices = [
            i for i, m in enumerate(messages) if m.get("role") == "user" and i not in ephemeral
        ]
        prev_user_idx = user_indices[-2] if len(user_indices) >= 2 else None

        def _append_prev_user() -> None:
            if prev_user_idx is None:
                return
            prev = messages[prev_user_idx]
            content = prev.get("content")
            if isinstance(content, str):
                prev["content"] = [{"type": "text", "text": content}]
                content = prev["content"]
            if isinstance(content, list) and content:
                prev_block = content[-1]
                if not _targets_cover(targets, prev_block):
                    targets.append(prev_block)

        if frozen_block is not None:
            if not _targets_cover(targets, frozen_block):
                targets.append(frozen_block)
        elif settled_pair is not None:
            settled_idx, settled_block = settled_pair
            if not _targets_cover(targets, settled_block):
                targets.append(settled_block)
            if prev_user_idx is not None and prev_user_idx > settled_idx:
                _append_prev_user()
        else:
            _append_prev_user()

        if not targets:
            return
        # Enforce MAX_CACHE_BREAKPOINTS across system + message markers so
        # Anthropic-backed OpenAI-compat pools never reject >4 cache_control
        # blocks; drop trailing (lowest-value) system markers first.
        system_marker_blocks = [
            part
            for msg in messages
            if msg.get("role") == "system" and isinstance(msg.get("content"), list)
            for part in msg["content"]
            if isinstance(part, dict)
            and "cache_control" in part
            and not _targets_cover(targets, part)
        ]
        budget = max(0, self.MAX_CACHE_BREAKPOINTS - len(targets))
        for block in system_marker_blocks[budget:]:
            block.pop("cache_control", None)
        for block in targets:
            if isinstance(block, dict):
                block["cache_control"] = {"type": "ephemeral"}

    def account_cache_endpoint_mode(
        self, request: ChatRequest, oauth_access: "OAuthAccess | None" = None
    ) -> str | None:
        """Selection-time compatibility uses the same decision as the wire.

        Codex is credential-derived and ignores the public API setting; a
        Responses-capable model can still be explicitly sent through Chat.
        """
        if not request.model.supports_prompt_cache or not request.prompt_cache_key:
            return None
        if self._codex_responses_mode(oauth_access):
            return "codex:responses"
        if self._base_url != "https://api.openai.com/v1":
            return None
        return (
            "openai:responses"
            if self._public_responses_mode(request, oauth_access)
            else "openai:chat"
        )

    def _codex_responses_mode(self, oauth_access: "OAuthAccess | None") -> bool:
        """Whether this credential is a ChatGPT subscription OAuth grant."""
        return bool(
            oauth_access is not None and oauth_access.kind == "oauth" and oauth_access.org_id
        )

    def _public_responses_mode(
        self, request: ChatRequest, oauth_access: "OAuthAccess | None"
    ) -> bool:
        """Whether an ordinary API key should use ``/responses``."""
        endpoint = f"{self._base_url}/responses"
        return (
            not self._codex_responses_mode(oauth_access)
            and self._openai_api == "responses"
            and (
                request.model.supports_responses_api
                # Discovery can omit the capability for newer GPT-6 models.
                # Keep this exception strictly on the built-in public OpenAI
                # route; automatic caching there does not require changing
                # cache-key eligibility or auto-routing custom/loopback bases.
                or (
                    endpoint == "https://api.openai.com/v1/responses"
                    and self._uses_developer_instructions(request.model, endpoint)
                )
                # Explicit OpenRouter Responses opt-in (``providers.openrouter.api
                # == "responses"``) routes direct and loopback OpenRouter targets
                # without mutating ``ModelSpec.supports_responses_api``.
                or self._is_openrouter_responses_target(request, endpoint)
            )
        )

    def _uses_developer_instructions(self, model: ModelSpec, endpoint: str) -> bool:
        is_openai_dev_model = model.provider == "openai" and openai_developer_instructions_model(
            model.model_id
        )
        is_openrouter_openai_dev_model = (
            model.provider == "openrouter"
            and model.model_id.lower().startswith("openai/")
            and openai_developer_instructions_model(model.model_id[len("openai/") :])
        )
        if endpoint == "https://api.openai.com/v1/responses":
            return is_openai_dev_model
        # Codex's standard HTTP client also moved its base instructions into
        # input (openai/codex#51156). Restrict that contract to the built-in
        # subscription route, not a compatible client with a custom base.
        if endpoint == CODEX_RESPONSES_URL:
            return (
                self._base_url == "https://api.openai.com/v1"
                and model.provider in {"openai", "openai-device"}
                and openai_developer_instructions_model(model.model_id)
            )
        # OpenRouter forwards OpenAI Responses requests upstream to OpenAI,
        # where GPT-6.2+ places top-level `instructions` after the last
        # eligible cache breakpoint (billing the system prompt uncached every
        # turn).
        if endpoint == _OPENROUTER_RESPONSES_ENDPOINT:
            return is_openrouter_openai_dev_model
        # Loopback `/responses` proxies (local wire-metering or evaluation
        # relays forwarding to OpenAI/OpenRouter) preserve the Responses schema
        # and need the same developer-role prefix placement so prefix caching
        # stays warm.
        if _is_loopback_responses_endpoint(endpoint):
            return is_openai_dev_model or is_openrouter_openai_dev_model
        return False

    def _has_openrouter_headers(self) -> bool:
        """Whether OpenRouter attribution headers are configured on this client."""
        return any(key.lower().startswith("x-openrouter-") for key in self._extra_headers)

    def _is_openrouter_responses_target(self, request: ChatRequest, endpoint: str) -> bool:
        """Whether a ``/responses`` request targets OpenRouter directly or via loopback proxy.

        Recognizes both the direct official OpenRouter Responses URL
        (``https://openrouter.ai/api/v1/responses``) and strict loopback
        ``.../responses`` proxy URLs (``127.0.0.1``, ``localhost``, ``::1``)
        when the request or client identifies OpenRouter. Fails closed whenever
        ``self._provider`` explicitly names another provider, on unrelated
        request providers (e.g. ``deepseek``, ``xai``, ``radient``,
        ``custom-compat``), on native OpenAI (public and loopback without
        OpenRouter markers), Codex, non-loopback custom gateways, and malformed
        or adversarial URLs.
        """
        is_official = endpoint == _OPENROUTER_RESPONSES_ENDPOINT
        is_loopback = not is_official and _is_loopback_responses_endpoint(endpoint)
        if not (is_official or is_loopback):
            return False
        if self._provider is not None and self._provider != "openrouter":
            return False
        req_provider = request.model.provider
        if req_provider == "openrouter":
            return True
        if is_official or req_provider != "openai":
            # Fail closed on the official URL for non-openrouter specs (e.g.
            # failover clones) and on loopback for unrelated providers
            # (deepseek, xai, radient, custom-compat). Only loopback
            # ``provider="openai"`` relays carrying explicit OpenRouter client
            # markers may use the client-marker fallback below.
            return False
        return (
            self._provider == "openrouter"
            or self._has_openrouter_headers()
            or self._openrouter_provider_preferences is not None
        )

    def _build_responses_body(
        self, request: ChatRequest, *, endpoint: str | None = None, scope: str | None = None
    ) -> dict[str, Any]:
        """Responses body using native input items and flat tools."""
        affinity_request = request
        actual_endpoint = endpoint or f"{self._base_url}/responses"
        request = bind_native_context(
            request,
            actual_endpoint,
            "openai-responses",
            scope,
            _estimate_slope(request.model),
            extra_native_tokens=_inline_ui_hint_tokens(request),
        )
        wire_messages = request.wire_messages()
        body: dict[str, Any] = {
            "model": request.model.model_id,
            "stream": True,
            "input": _messages_to_openai_responses(
                wire_messages,
                request.model,
                actual_endpoint,
                scope,
                request=request,
                meta_responses_dialect=self._meta_responses_dialect,
            ),
        }
        if request.system_blocks:
            instructions = "\n\n".join(request.system_blocks)
            # GPT-6.2+ places top-level instructions after the last eligible
            # cache breakpoint. Keep the exact reusable text first in input
            # without changing history, retention or breakpoint placement.
            if self._uses_developer_instructions(request.model, actual_endpoint):
                body["input"].insert(
                    0,
                    {
                        "type": "message",
                        "role": "developer",
                        "content": [{"type": "input_text", "text": instructions}],
                    },
                )
            else:
                body["instructions"] = instructions
        if request.inline_ui_hint is not None:
            # A real user item would move the Responses turn boundary, discard
            # encrypted tool-round reasoning and reposition top-level instructions.
            hint_item = {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": request.inline_ui_hint}],
            }
            if self.inline_ui_hint_rides_head:
                # Prefix-stable wire: a tail item would break the append-only body
                # contract this wire declares (see the class attribute), so pin it
                # before the transcript where it stays byte-identical.
                body["input"].insert(0, hint_item)
            else:
                body["input"].append(hint_item)
        if request.tools:
            body["tools"] = _tools_to_openai_responses(request.tools)
            body["tool_choice"] = {"auto": "auto", "none": "none", "required": "required"}.get(
                request.tool_choice, "auto"
            )
            if (
                not self._meta_responses_dialect
                and _supports_responses_text_verbosity(request.model.model_id)
                and (actual_endpoint, request.model.model_id)
                not in self._responses_text_verbosity_unsupported
            ):
                # Keep GPT-5+/6+ tool-bearing Responses turns concise without
                # affecting reasoning depth, tool schemas, or non-tool prose/compaction.
                _merge_responses_text_verbosity(body, "low")
        max_tokens = _effective_max_tokens(request)
        if max_tokens and max_tokens > 0:
            body["max_output_tokens"] = max_tokens
        body.update(_sampling_params(request))
        effort = _reasoning_effort(request)
        if effort is not None:
            body["reasoning"] = {"effort": effort}
            # Stateless Responses needs these opaque items on the next input
            # to continue reasoning through function calls. They are persisted
            # in provider_payload and replayed only to the same endpoint/model.
            include = body.setdefault("include", [])
            if "reasoning.encrypted_content" not in include:
                include.append("reasoning.encrypted_content")
        fast = _fast_mode_support(request)
        if fast is not None and fast.dialect == DIALECT_SERVICE_TIER:
            # Same key and the same top-level placement as the chat-completions
            # body above: the Responses API spells `service_tier` identically.
            body["service_tier"] = fast.value
        openrouter_responses = self._is_openrouter_responses_target(request, actual_endpoint)
        if request.model.supports_prompt_cache and request.prompt_cache_key:
            body["prompt_cache_key"] = request.prompt_cache_key
            if openrouter_responses:
                # OpenRouter activates sticky provider routing on the VERY FIRST
                # successful request when ``session_id`` (max 256 chars) is set,
                # matching Chat Completions. Do not blindly attach OpenAI's
                # ``prompt_cache_retention: "24h"`` on OpenRouter ``/responses``
                # where upstream host defaults and ZDR/routing policies apply.
                body["session_id"] = _openrouter_session_id(request.prompt_cache_key)
            elif not (
                request.model.provider == "openai"
                and actual_endpoint == "https://api.openai.com/v1/responses"
            ):
                # The public API's default respects the organization's data policy;
                # forcing 24h can override ZDR's in-memory default or be unsupported
                # on older/unknown models. Leave custom gateways' contract untouched.
                body["prompt_cache_retention"] = "24h"
        elif request.prompt_cache_key and self._is_radient_route(request, actual_endpoint):
            # The key alone, exempt from the listing-price gate for the reason in
            # ``_build_body``'s matching branch. Retention is NOT extended here:
            # it stays tied to a listed cache price, as before.
            body["prompt_cache_key"] = request.prompt_cache_key
        if openrouter_responses:
            # Mirror Chat Completions' OpenRouter ``provider`` routing block:
            # deepcopy caller preferences so neither side mutates the other,
            # respect any explicit user host opinion (``order``/``only``/
            # ``ignore``/``sort``), and otherwise emit sticky ``order``/
            # ``ignore`` cache affinity so OpenRouter does not silently hop
            # upstream hosts mid-session and invalidate the prompt cache.
            user_prefs = self._openrouter_provider_preferences or {}
            provider_obj: dict[str, Any] = copy.deepcopy(dict(user_prefs)) if user_prefs else {}
            user_has_routing = bool(user_prefs.keys() & {"order", "only", "ignore", "sort"})
            has_image_input = _messages_have_image_input(wire_messages)
            if (
                (request.provider_affinity or request.provider_avoid)
                and request.model.supports_prompt_cache
                and not user_has_routing
            ):
                # Same image-turn rule as Chat Completions: `input_image` parts
                # need OpenRouter's vision-capable pool, not a text-pinned host.
                if request.provider_affinity and not has_image_input:
                    provider_obj["order"] = [request.provider_affinity]
                if request.provider_avoid:
                    provider_obj["ignore"] = sorted(request.provider_avoid)
            if provider_obj:
                body["provider"] = provider_obj
        if actual_endpoint == "https://api.openai.com/v1/responses" and body.get(
            "prompt_cache_key"
        ):
            modern = _modern_public_cache_defaults(request.model, actual_endpoint)
            # Public API documentation is not evidence about a compatible
            # gateway or OAuth. Legacy retention is deliberately a heuristic.
            set_wire_hint(
                affinity_request,
                "openai:responses",
                1_800_000 if modern or body.get("prompt_cache_retention") == "24h" else 300_000,
                "documented-default" if modern else "bounded-heuristic",
            )
        return body

    def _build_codex_responses_body(
        self, request: ChatRequest, *, scope: str | None = None
    ) -> dict[str, Any]:
        """ChatGPT Codex body: Responses-shaped, on the ``store:false`` backend.

        Reuses the public builder while removing unsupported retention, output
        cap and sampling fields. The body cache key and encrypted reasoning
        include remain intact. The key is a routing hint, not a cache-hit
        guarantee; current matched experiments also needed the canonical
        session/thread affinity headers. See ``_codex_affinity_headers`` and
        docs/OPENAI_CACHING.md for the measured endpoint-specific evidence.
        """
        body = self._build_responses_body(request, endpoint=CODEX_RESPONSES_URL, scope=scope)
        body["store"] = False
        body.pop("prompt_cache_retention", None)
        body.pop("max_output_tokens", None)
        body.pop("temperature", None)
        body.pop("top_p", None)
        if body.get("prompt_cache_key"):
            # Codex has no documented cache lifetime here; this bounded local
            # lease must never be described as guaranteed OAuth cache retention.
            set_wire_hint(request, "codex:responses", 300_000, "bounded-heuristic")
        return body

    async def stream(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> AsyncIterator[StreamEvent]:
        # A provider refusing ONE image must not end the turn: the wrapper
        # swaps that image for a constant note and resends once, and keeps
        # the swap for every later request (``providers/image_rejection.py``).
        async for event in stream_with_rejected_image_retry(
            request, lambda req, sent: self._stream_once(req, api_key, oauth_access, sent)
        ):
            yield event

    async def _stream_once(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None",
        sent: dict[str, Any],
    ) -> AsyncIterator[StreamEvent]:
        codex_responses = self._codex_responses_mode(oauth_access)
        if codex_responses or self._public_responses_mode(request, oauth_access):
            async for event in self._stream_responses(
                request, api_key, oauth_access, codex=codex_responses
            ):
                yield event
            return
        from local_operator.providers.local import (
            LOCAL_PROVIDER_IDS,
            normalize_base_url,
            resolve_base_url,
        )

        if request.model.provider in LOCAL_PROVIDER_IDS:
            actual_endpoint = normalize_base_url(self._base_url)
            bound_endpoint = getattr(oauth_access, "api_endpoint", None)
            if resolve_base_url(request.model.provider) != actual_endpoint or (
                bound_endpoint is not None and normalize_base_url(bound_endpoint) != actual_endpoint
            ):
                # Sessions retain their selected endpoint. The credential store
                # follows current configuration, so fail before sending either
                # conversation or bearer when those two identities diverge.
                raise ProviderError(
                    400,
                    "Server endpoint changed. Select the model again with "
                    "/model saved before continuing.",
                    request_sent=False,
                )
        url = f"{self._request_base_url(oauth_access)}/chat/completions"
        scope = credential_scope(api_key, oauth_access)
        reasoning_parts: dict[str, list[str]] = {}
        reasoning_details: list[dict[str, Any]] = []
        message_thought_signature: str | None = None
        replay_text: list[str] = []
        replay_calls: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        prior_disposition = False
        usage: Usage | None = None
        provider_payload: dict[str, Any] | None = None
        # Refusal prose arrives in its own delta slot (``delta.refusal``), not
        # ``delta.content``. It is collected rather than yielded as text: it is
        # not an answer, and forwarding it as prose would leave the transcript
        # reading as if the model replied normally.
        refusal_parts: list[str] = []
        streamed_text = False
        #: Whether the on-the-wire acceptance boundary has been announced, and
        #: the provider's native turn id once it is known. An OpenAI-compatible
        #: stream carries ``id`` on its first chunk, so the two are usually set
        #: together; ``started`` is tracked separately because a provider that
        #: omits ``id`` must still produce the boundary (with a null id) rather
        #: than none at all.
        started = False
        response_id: str | None = None
        #: The upstream host an aggregator routed to, read off the chunk's
        #: ``provider`` field (OpenRouter sends it on chunk 1 and every chunk
        #: after). Reported on the END event so a session can pin the next turn
        #: to the same host and keep its prompt cache warm; see
        #: ``StreamEndEvent.served_provider`` for why the display name is kept
        #: verbatim and why this is not part of ``provider_payload``.
        served_provider: str | None = None
        #: The model the UPSTREAM says actually answered, read from the chunk's
        #: ``model`` field and carried on the end event for the per-call ledger
        #: record. Distinct from ``request.model.model_id`` (the route this
        #: harness requested): an aggregator can answer an ``auto`` route with any
        #: family, and the record has to name the family that answered. Captured
        #: with the same rules as ``served_provider``: last carrier wins, a refused
        #: value leaves the previous one standing, ``None`` when never sent.
        served_model: str | None = None
        is_radient_provider = request.model.provider in _RADIENT_REPLAY_PROVIDERS
        meta_header_canonical_model: str | None = None
        meta_header_provider_meta = False
        meta_header_invalid = False
        meta_body_provider_seen = False
        meta_body_model_seen = False
        meta_body_canonical_model: str | None = None
        meta_identity_poisoned = False
        meta_stream_malformed = False
        meta_poison_reason: str | None = None
        meta_blocks_poisoned = False
        assistant_phase_seen: str | None = None
        assistant_phase_poisoned = False
        direct_deepseek = request.model.provider == "deepseek"
        done_received = False
        # Only a finish chunk or its later usage trailer can identify the
        # actual service tier. Earlier streaming chunks are provisional.
        finish_service_tier: Any = None
        # DeepSeek-family models behind a gateway leak residue of their native
        # tool-call markup into ``delta.content`` beside the parsed
        # ``tool_calls`` (seen live on radient/auto). Filtering the deltas here
        # keeps the live render, the persisted text and ``replay_text`` (whose
        # fingerprint must match the persisted text) one string; see
        # ``providers/tool_markup.py`` for what is stripped and what is held.
        markup_filter = ToolMarkupFilter()

        headers = self._headers(api_key, oauth_access)
        headers.update(self._grok_conv_headers(request, url))
        headers.update(self._radient_correlation_headers(request, url))
        headers.update(self._radient_client_headers(request, url))
        body = self._build_body(request, scope=scope, wire_endpoint=url)
        # The body as POSTED, so a refusal's JSON path is walked over exactly
        # what the provider indexed (see ``stream_with_rejected_image_retry``).
        sent["body"] = body
        envelope = _StreamOutputEnvelope(
            int(
                body.get("max_completion_tokens")
                or body.get("max_tokens")
                or _effective_max_tokens(request)
            )
        )
        try:
            async with self._http.stream(
                "POST",
                url,
                json=body,
                headers=headers,
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise_for_status(response, provider=request.model.provider)
                record_inline_ui_wire_receipt(1 if request.inline_ui_hint is not None else None)
                if is_radient_provider:
                    if response.status_code != 200:
                        meta_header_invalid = True
                        meta_poison_reason = "non_200_status"
                        if any(
                            isinstance(raw_v, str)
                            and raw_v.strip().lower() == _RADIENT_META_PROVIDER
                            for raw_v in response.headers.get_list("X-Radient-Routed-Provider")
                        ):
                            meta_header_provider_meta = True
                    else:
                        hdr_prov_present, hdr_prov = _parse_radient_routing_header(
                            response.headers,
                            "X-Radient-Routed-Provider",
                            _MAX_SERVED_PROVIDER_CHARS,
                        )
                        hdr_model_present, hdr_model = _parse_radient_routing_header(
                            response.headers,
                            "X-Radient-Routed-Model",
                            _MAX_SERVED_MODEL_CHARS,
                        )
                        if hdr_prov == _RADIENT_META_PROVIDER:
                            meta_header_provider_meta = True
                        if (
                            hdr_prov == _RADIENT_META_PROVIDER
                            and hdr_model in _RADIENT_META_REGISTERED_MODELS
                        ):
                            meta_header_canonical_model = hdr_model
                        elif (hdr_prov_present and hdr_prov is None) or (
                            hdr_model_present and hdr_model is None
                        ):
                            meta_header_invalid = True
                            meta_poison_reason = "invalid_routing_header"
                        elif hdr_prov_present or hdr_model_present:
                            meta_poison_reason = "non_meta_routing_header"
                        else:
                            meta_poison_reason = "missing_routing_headers"
                payloads = (
                    _iter_deepseek_sse_events(response)
                    if direct_deepseek
                    else _iter_sse_lines(response)
                )
                async for data in payloads:
                    if data == "[DONE]":
                        done_received = True
                        break
                    try:
                        if direct_deepseek:
                            chunk = json.loads(data, parse_constant=_reject_json_constant)
                        elif is_radient_provider:
                            chunk, has_duplicate_key = _load_radient_sse_json(data)
                            if has_duplicate_key:
                                meta_identity_poisoned = True
                                meta_poison_reason = meta_poison_reason or "duplicate_json_key"
                        else:
                            chunk = json.loads(data)
                    except ValueError as exc:
                        if direct_deepseek:
                            raise ProviderError(
                                502, "DeepSeek returned malformed SSE JSON", retryable=True
                            ) from exc
                        if is_radient_provider:
                            meta_stream_malformed = True
                            meta_poison_reason = meta_poison_reason or "malformed_sse_frame"
                        continue
                    if direct_deepseek and not isinstance(chunk, Mapping):
                        raise ProviderError(
                            502, "DeepSeek returned a non-object SSE chunk", retryable=True
                        )
                    if not isinstance(chunk, Mapping):
                        if is_radient_provider:
                            meta_stream_malformed = True
                            meta_poison_reason = meta_poison_reason or "malformed_sse_frame"
                        continue
                    if isinstance(chunk.get("error"), (Mapping, str)):
                        # In-band mid-stream failure: the status line already said
                        # 200, so this chunk is the only channel the failure has.
                        # Raise it NAMED; swallowing it left turns dying as
                        # wordless interruptions (see _compat_stream_error).
                        raise _compat_stream_error(
                            chunk,
                            prior_disposition=prior_disposition,
                            wire_data=data,
                            provider=request.model.provider,
                            url=url,
                        )
                    if not prior_disposition:
                        # A refusal/finish can arrive in a separate SSE frame.
                        # Retain it for the narrow H2 recovery decision only.
                        prior_disposition = _has_competing_stream_choice(chunk)
                    if not started:
                        # First decoded chunk: the request is on the wire and the
                        # provider is generating. Announce the boundary HERE rather
                        # than at the end, because a supervisor commits no-replay
                        # proof against it (see StreamStartEvent) and must not learn
                        # the turn was accepted only once it has already finished.
                        started = True
                        yield StreamStartEvent(response_id=_stream_id(chunk.get("id")))
                    chunk_choices = chunk.get("choices") or []
                    chunk_finished = bool(
                        chunk_choices
                        and isinstance(chunk_choices[0], Mapping)
                        and chunk_choices[0].get("finish_reason")
                    )
                    if chunk_finished:
                        finish_service_tier = chunk.get("service_tier")
                    if isinstance(chunk.get("usage"), Mapping):
                        raw = chunk["usage"]
                        terminal_tier = (
                            chunk.get("service_tier", finish_service_tier)
                            if finish_reason is not None or chunk_finished
                            else None
                        )
                        if (
                            finish_service_tier is not None
                            and "service_tier" in chunk
                            and _openai_service_tier_receipt(request, url, finish_service_tier)
                            != _openai_service_tier_receipt(request, url, terminal_tier)
                        ):
                            # Two terminal claims disagree; neither is a safe
                            # basis for a confident price. "fast"/"priority"
                            # normalize to the same service tier.
                            terminal_tier = None
                        cache_read, cache_write = _compat_cache_usage(raw)
                        completion_details = raw.get("completion_tokens_details") or {}
                        reasoning_tokens, reasoning_tokens_reported = _parse_reasoning_tokens(
                            completion_details
                        )
                        usage = Usage(
                            input_tokens=int(raw.get("prompt_tokens", 0)),
                            openai_long_context=_openai_long_context_receipt(
                                request, url, int(raw.get("prompt_tokens", 0))
                            ),
                            openai_service_tier=_openai_service_tier_receipt(
                                request, url, terminal_tier, int(raw.get("prompt_tokens", 0))
                            ),
                            output_tokens=int(raw.get("completion_tokens", 0)),
                            cache_read_tokens=cache_read if cache_read is not None else 0,
                            cache_write_tokens=cache_write,
                            # The thinking slice of the completion, when the wire
                            # separates it. A SUBSET of ``completion_tokens`` (see
                            # ``Usage.reasoning_tokens``), so analytics can split
                            # output into thinking vs generation.
                            reasoning_tokens=reasoning_tokens,
                            reasoning_tokens_reported=reasoning_tokens_reported,
                            # Prompt tokens ARE the context the provider just read:
                            # this is the authoritative context size the compaction
                            # trigger prefers over its own estimate, and what the
                            # TUI status line reports.
                            context_tokens=int(raw.get("prompt_tokens", 0)) or None,
                            # OpenRouter (and any OpenAI-compatible aggregator that
                            # precomputes billing) reports the dollar amount it
                            # actually charged here. Prefer it over the token×rate
                            # estimate: the routed provider's own price, reasoning-
                            # token split, cache discount and any override are all
                            # already baked in, and none of them are recoverable from
                            # the flat per-model table price.
                            usd_cost=_usd_cost(raw),
                            # WHEN the provider reported this usage, so a tariff row's
                            # rates are evaluated in the window the CALL ran in rather
                            # than in whichever window somebody reads the session back
                            # in (see ``model/tariff.moment_for``).
                            at_ms=tariff.now_ms(),
                        )
                        usage._cache_read_reported = cache_read is not None
                        usage._token_counts_reported = _reported_token_count(
                            raw, "prompt_tokens"
                        ) and _reported_token_count(raw, "completion_tokens")
                        yield StreamUsageEvent(usage=usage)
                    # Observe chunk provider/model across ALL SSE frames,
                    # including usage-only frames with empty choices. General
                    # last-carrier telemetry stays independent of Radient Meta's
                    # strict fail-closed identity check.
                    candidate = _served_provider_name(chunk.get("provider"))
                    if candidate:
                        served_provider = candidate
                    model_candidate = _served_model_slug(chunk.get("model"))
                    if model_candidate:
                        served_model = model_candidate
                    if is_radient_provider:
                        if "provider" in chunk and chunk["provider"] is not None:
                            if chunk["provider"] == _RADIENT_META_PROVIDER:
                                meta_body_provider_seen = True
                            else:
                                meta_identity_poisoned = True
                                meta_poison_reason = (
                                    meta_poison_reason or "conflicting_chunk_provider"
                                )
                        if "model" in chunk and chunk["model"] is not None:
                            raw_chunk_model = chunk["model"]
                            canonical_chunk_model = (
                                _RADIENT_META_MODEL_CANONICAL.get(raw_chunk_model)
                                if isinstance(raw_chunk_model, str)
                                else None
                            )
                            if canonical_chunk_model is None:
                                meta_identity_poisoned = True
                                meta_poison_reason = meta_poison_reason or "conflicting_chunk_model"
                            elif (
                                meta_header_canonical_model is not None
                                and canonical_chunk_model != meta_header_canonical_model
                            ):
                                meta_identity_poisoned = True
                                meta_poison_reason = (
                                    meta_poison_reason or "header_body_model_mismatch"
                                )
                            elif (
                                meta_body_canonical_model is not None
                                and canonical_chunk_model != meta_body_canonical_model
                            ):
                                meta_identity_poisoned = True
                                meta_poison_reason = meta_poison_reason or "conflicting_chunk_model"
                            else:
                                meta_body_model_seen = True
                                meta_body_canonical_model = canonical_chunk_model
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    if direct_deepseek:
                        # A finish seals the completion. Usage-only trailers may
                        # still arrive before DONE, but later executable tools (or
                        # text/reasoning) must never enter the assembled turn.
                        if finish_reason is not None:
                            new_finish = choice.get("finish_reason")
                            if any(
                                delta.get(field)
                                for field in (
                                    "content",
                                    "reasoning_content",
                                    "reasoning",
                                    "reasoning_details",
                                    "tool_calls",
                                    "refusal",
                                )
                            ) or (new_finish is not None and new_finish != finish_reason):
                                raise ProviderError(
                                    502,
                                    "DeepSeek returned completion data after its finish reason",
                                    retryable=True,
                                )
                    emitted_chunk_reasoning = False
                    for reasoning_key in ("reasoning_content", "reasoning"):
                        fragment = delta.get(reasoning_key)
                        if isinstance(fragment, str) and fragment:
                            envelope.charge(fragment)
                            reasoning_parts.setdefault(reasoning_key, []).append(fragment)
                            emitted_chunk_reasoning = True
                            # SURFACED as well as collected. The reasoning is kept
                            # for replay whether or not anyone listens, but a
                            # caller that sees no ``text_delta`` has no way to tell
                            # "the model thought and said nothing" from "the client
                            # threw away what it said" without this event -- the
                            # ambiguity behind a "reply carried no tool call and no
                            # text" rejection that could as easily have been ours.
                            # Emitted on the reasoning channel only, so every
                            # consumer that ignores it renders exactly the turn it
                            # rendered before.
                            yield StreamReasoningDelta(delta=fragment)
                    raw_details = delta.get("reasoning_details")
                    if raw_details is not None:
                        detail_deltas = _accumulate_reasoning_details(
                            reasoning_details, raw_details, envelope=envelope
                        )
                        if is_radient_provider:
                            if not isinstance(raw_details, list) or any(
                                _validate_radient_meta_reasoning_block(raw_block) is None
                                for raw_block in raw_details
                            ):
                                meta_blocks_poisoned = True
                        # Avoid double UI rendering when the same chunk already
                        # surfaced readable reasoning via ``delta.reasoning`` /
                        # ``delta.reasoning_content``.
                        if not emitted_chunk_reasoning:
                            for detail_text in detail_deltas:
                                yield StreamReasoningDelta(delta=detail_text)
                    if "phase" in delta and delta["phase"] is not None:
                        raw_phase = delta["phase"]
                        if isinstance(raw_phase, str):
                            envelope.charge(raw_phase)
                        if raw_phase == "commentary":
                            if assistant_phase_seen in (None, "commentary"):
                                assistant_phase_seen = "commentary"
                            else:
                                assistant_phase_poisoned = True
                        elif raw_phase == "final_answer":
                            if assistant_phase_seen in (None, "final_answer"):
                                assistant_phase_seen = "final_answer"
                            else:
                                assistant_phase_poisoned = True
                        else:
                            assistant_phase_poisoned = True
                    text = delta.get("content")
                    if text:
                        # The envelope bounds what the WIRE sent, so it is charged
                        # the raw delta, markup included.
                        envelope.charge(text)
                        visible = markup_filter.feed(text)
                        if visible:
                            replay_text.append(visible)
                            streamed_text = True
                            yield StreamTextDelta(delta=visible)
                    msg_sig = _extract_google_thought_signature(delta.get("extra_content"))
                    if msg_sig is not None:
                        # Charge every non-empty wire signature before retaining
                        # and keep only the first non-empty signature (never
                        # concatenate or overwrite across chunks).
                        _charge_google_thought_signature(msg_sig, envelope)
                        if message_thought_signature is None:
                            message_thought_signature = msg_sig
                    refusal = delta.get("refusal")
                    if refusal:
                        envelope.charge(str(refusal))
                        refusal_parts.append(str(refusal))
                    for tool_delta in delta.get("tool_calls") or []:
                        if not isinstance(tool_delta, Mapping):
                            continue
                        index = int(tool_delta.get("index", 0))
                        function = tool_delta.get("function") or {}
                        call_id = tool_delta.get("id")
                        name = function.get("name")
                        call_sig = _extract_google_thought_signature(
                            tool_delta.get("extra_content")
                        )
                        if call_sig is not None:
                            # Charge before retaining or forwarding tool deltas;
                            # keep the first non-empty signature per index so
                            # later argument-delta chunks never concatenate or
                            # overwrite it.
                            _charge_google_thought_signature(call_sig, envelope)
                        saved = replay_calls.setdefault(
                            index, {"id": "", "name": "", "arguments": ""}
                        )
                        if call_sig is not None and "thought_signature" not in saved:
                            saved["thought_signature"] = call_sig
                        if call_id:
                            saved["id"] = call_id
                        if name:
                            envelope.charge(name)
                            saved["name"] += name
                        envelope.charge(function.get("arguments") or "")
                        saved["arguments"] += function.get("arguments") or ""
                        if call_id:
                            yield StreamToolCallDelta(index=index, id=call_id)
                        if name:
                            yield StreamToolCallDelta(index=index, name=name)
                        argument_delta = function.get("arguments")
                        if argument_delta:
                            yield StreamToolCallDelta(index=index, argument_delta=argument_delta)
                    if choice.get("finish_reason"):
                        incoming_finish = str(choice["finish_reason"])
                        if (
                            is_radient_provider
                            and finish_reason is not None
                            and incoming_finish != finish_reason
                        ):
                            meta_stream_malformed = True
                            meta_poison_reason = meta_poison_reason or "conflicting_finish_reason"
                        finish_reason = incoming_finish
                        if direct_deepseek and finish_reason == "insufficient_system_resource":
                            raise ProviderError(
                                503,
                                "DeepSeek reported insufficient_system_resource",
                                retryable=True,
                            )
                    if chunk.get("id") or chunk.get("system_fingerprint"):
                        provider_payload = {
                            "id": chunk.get("id"),
                            "system_fingerprint": chunk.get("system_fingerprint"),
                        }
                        if not response_id:
                            response_id = _stream_id(chunk.get("id"))
        except Exception:
            # A provider error or a dropped connection ends the turn here:
            # release what is still held before the error, or the partial prose
            # the operator was reading loses its last words. The verdict on a
            # held bare-parameter tail is the same as at a normal end: a named
            # call already received is the evidence it is residue, and an
            # interrupted turn's partial text is committed and replayed, so a
            # leak let through here would reach history all the same. A
            # consumer closing the stream (``GeneratorExit``) or a cancellation
            # is not caught: nobody is left to receive text.
            held = markup_filter.finish(
                has_tool_calls=any(saved["name"] for saved in replay_calls.values())
            )
            if held:
                replay_text.append(held)
                streamed_text = True
                yield StreamTextDelta(delta=held)
            raise

        # Only now is it known whether the turn carried structured calls, which
        # decides whether a held bare-parameter tail is residue or prose. A
        # nameless call is dropped by the loop, so it is not evidence.
        held = markup_filter.finish(
            has_tool_calls=any(saved["name"] for saved in replay_calls.values())
        )
        if held:
            replay_text.append(held)
            streamed_text = True
            yield StreamTextDelta(delta=held)

        # DeepSeek's protocol ends with [DONE] AND a recognized finish reason.
        # Natural EOF is a truncated response, not a successful answer. Raising
        # through the existing ProviderError path preserves retry/error handling;
        # cancellation still propagates without manufacturing a terminal event.
        if direct_deepseek:
            if not done_received:
                raise ProviderError(502, "DeepSeek stream ended before [DONE]", retryable=True)
            if finish_reason not in {"stop", "length", "tool_calls", "content_filter"}:
                raise ProviderError(
                    502, "DeepSeek stream has no recognized finish reason", retryable=True
                )
        stop_reason = _FINISH_TO_STOP_REASON.get(finish_reason or "", finish_reason or "stop")
        # A refusal delta with a non-filter finish (OpenAI sends
        # ``finish_reason=stop`` for its own refusals; only third-party filters
        # send ``content_filter``) is still a refusal: the prose slot is the
        # authoritative signal that no answer was produced. ``length`` counts
        # too — refusal prose truncated by the token cap is a refusal whose
        # message got cut, and ending the turn as a bare "length" dropped the
        # collected prose entirely (review R1-3). ``toolUse`` is left alone: a
        # turn that produced executable calls is actionable output.
        if refusal_parts and stop_reason in ("stop", "length"):
            stop_reason = "refusal"
        error: str | None = None
        retryable_interruption = False
        if stop_reason == "refusal":
            # Name what actually detected the refusal (design review D2): when
            # the finish reason was an ordinary stop/length and the prose slot
            # was the signal, a bare "(finish_reason=stop)" argues with the
            # word "refused" and names a mechanism that did not fire.
            marker = f"finish_reason={finish_reason or 'stop'}"
            if finish_reason != "content_filter":
                marker = f"delta.refusal, {marker}"
            # ``streamed_text`` matters on the content_filter path, where a
            # third-party filter commonly terminates AFTER answer chunks have
            # rendered and there is no refusal prose: "sent no message" under a
            # partial reply is the D1 contradiction again (review R3-1).
            error = _refusal_error(marker, "".join(refusal_parts), streamed_text=streamed_text)
        elif stop_reason == "error":
            # A wordless error end is exactly the silent-interruption defect:
            # the loop journals `error` as the incident, so name the failure,
            # not just the wire field that signalled it.
            error = f"provider reported a mid-stream failure (finish_reason '{finish_reason}')"
            # Eligible for the loop's bounded interrupted-turn continuation.
            # WHY this branch is the condition: it fires only for a bare
            # ``error`` finish -- a refusal took the branch above, a hard
            # error object raised in ``_compat_stream_error`` before we got
            # here, and a local envelope violation aborts the session. It is
            # an ELIGIBILITY, not a causal claim: the stream ended without the
            # provider saying why, and retryability is unknown from the wire.
            retryable_interruption = True
        has_tool_thought_signatures = any(
            isinstance(saved.get("thought_signature"), str) and saved["thought_signature"]
            for saved in replay_calls.values()
        )
        has_google_extra = message_thought_signature is not None or has_tool_thought_signatures
        captured_phase = (
            "commentary"
            if (not assistant_phase_poisoned and assistant_phase_seen == "commentary")
            else None
        )
        meta_turn_candidate = is_radient_provider and (
            meta_header_canonical_model is not None
            or meta_header_provider_meta
            or meta_body_provider_seen
            or served_provider == _RADIENT_META_PROVIDER
            or _has_claimed_meta_reasoning_details(reasoning_details)
            or captured_phase is not None
            or assistant_phase_poisoned
        )
        validated_meta_blocks: list[dict[str, Any]] | None = None
        validated_meta_bytes = 0
        meta_route_verified = False
        meta_drop_reason: str | None = None
        if is_radient_provider:
            if meta_header_canonical_model is None:
                meta_drop_reason = meta_poison_reason or "missing_routing_headers"
            elif meta_header_invalid or meta_identity_poisoned:
                meta_drop_reason = meta_poison_reason or "identity_conflict"
            elif meta_stream_malformed:
                meta_drop_reason = meta_poison_reason or "malformed_sse_frame"
            elif not (meta_body_provider_seen and meta_body_model_seen):
                meta_drop_reason = "missing_body_identity"
            elif (
                not done_received
                or finish_reason not in ("stop", "tool_calls")
                or stop_reason not in ("stop", "toolUse")
                or error is not None
            ):
                meta_drop_reason = "invalid_terminal"
            elif has_google_extra:
                meta_drop_reason = "mixed_namespace"
            elif assistant_phase_poisoned:
                meta_drop_reason = "conflicting_phase"
            elif meta_blocks_poisoned:
                meta_drop_reason = "invalid_blocks"
            elif reasoning_details:
                validated = _validate_radient_meta_reasoning_details(reasoning_details)
                if validated is None:
                    meta_drop_reason = "invalid_blocks"
                else:
                    validated_meta_blocks, validated_meta_bytes = validated
                    meta_route_verified = True
            else:
                meta_route_verified = True

        # Never persist unvalidated/malformed Meta blocks or spoofed
        # ``meta-responses-*`` payloads into ``native_replay`` (on Radient OR
        # non-Radient upstreams), and drop ambiguous unformatted
        # ``reasoning.encrypted`` blocks on Radient.
        drop_unverified_meta_details = _has_claimed_meta_reasoning_details(reasoning_details) or (
            is_radient_provider
            and (
                meta_header_canonical_model is not None
                or meta_header_provider_meta
                or meta_body_provider_seen
                or served_provider == _RADIENT_META_PROVIDER
                or _has_unformatted_encrypted_reasoning_details(reasoning_details)
            )
        )
        persisted_reasoning_details = (
            validated_meta_blocks
            if meta_route_verified
            else ([] if drop_unverified_meta_details else reasoning_details)
        )
        visible_text = "".join(replay_text)
        has_visible_output = bool(visible_text.strip() or replay_calls)
        if meta_route_verified and not has_visible_output:
            meta_route_verified = False
            validated_meta_blocks = None
            validated_meta_bytes = 0
            persisted_reasoning_details = []
            meta_drop_reason = "no_visible_output"

        if meta_turn_candidate:
            if meta_route_verified:
                logger.debug(
                    "radient meta replay accepted: phase=%s blocks=%d bytes=%d reason=ok",
                    captured_phase if visible_text.strip() else None,
                    len(validated_meta_blocks or ()),
                    validated_meta_bytes,
                )
            else:
                logger.debug(
                    "radient meta replay dropped: phase=%s blocks=%d bytes=0 reason=%s",
                    captured_phase,
                    len(reasoning_details),
                    meta_drop_reason or "unverified",
                )

        if (
            reasoning_parts
            or persisted_reasoning_details
            or message_thought_signature is not None
            or has_tool_thought_signatures
            or meta_route_verified
        ):
            calls = []
            tool_call_extra_content: list[dict[str, Any] | None] = []
            valid = True
            # Match AgentLoop's sorted-index tool-call assembly order so both
            # ``visible_fingerprint`` and positional ``tool_call_extra_content``
            # stay aligned when SSE deltas arrive with out-of-order indices.
            for _, saved in sorted(replay_calls.items()):
                try:
                    arguments = json.loads(saved["arguments"] or "{}")
                except ValueError:
                    valid = False
                    break
                calls.append({"id": saved["id"], "name": saved["name"], "args": arguments})
                call_sig = saved.get("thought_signature")
                tool_call_extra_content.append(
                    {"google": {"thought_signature": call_sig}}
                    if isinstance(call_sig, str) and call_sig
                    else None
                )
            if valid:
                replay_item: dict[str, Any] = {
                    key: "".join(parts) for key, parts in reasoning_parts.items()
                }
                if persisted_reasoning_details:
                    replay_item["reasoning_details"] = persisted_reasoning_details
                if message_thought_signature is not None:
                    replay_item["extra_content"] = {
                        "google": {"thought_signature": message_thought_signature}
                    }
                if has_tool_thought_signatures:
                    replay_item["tool_call_extra_content"] = tool_call_extra_content
                if meta_route_verified and meta_header_canonical_model is not None:
                    replay_item["served_provider"] = _RADIENT_META_PROVIDER
                    replay_item["served_model"] = (
                        served_model or _RADIENT_META_REGISTERED_MODELS[meta_header_canonical_model]
                    )
                    replay_item["radient_routed_provider"] = _RADIENT_META_PROVIDER
                    replay_item["radient_routed_model"] = meta_header_canonical_model
                    if captured_phase == "commentary" and visible_text.strip():
                        replay_item["phase"] = "commentary"
                elif (
                    persisted_reasoning_details
                    or message_thought_signature is not None
                    or has_tool_thought_signatures
                ):
                    if served_provider:
                        replay_item["served_provider"] = served_provider
                    if served_model:
                        replay_item["served_model"] = served_model
                provider_payload = {
                    **(provider_payload or {}),
                    **native_payload(
                        request.model,
                        url,
                        "openai-chat",
                        [replay_item],
                        visible_text,
                        calls,
                        scope,
                    ),
                }
        yield StreamEndEvent(
            stop_reason=stop_reason,
            usage=usage,
            provider_payload=provider_payload,
            error=error,
            served_provider=served_provider,
            served_model=served_model,
            retryable_interruption=retryable_interruption,
        )

    def _observe_responses_event(self, payload: dict[str, Any]) -> None:
        """Dialect hook for safe, non-token provider receipts (default: no-op)."""

    def _observe_responses_headers(self, headers: httpx.Headers) -> None:
        """Dialect hook for request attribution; never copy all response headers."""

    def _observe_responses_error(self, response: httpx.Response) -> None:
        """Dialect hook for bounded safe diagnostics before HTTP classification.

        The body has been read, but may reflect credentials or submitted content.
        Implementations must not retain raw prose or change failover classification.
        """

    async def _stream_responses(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None",
        *,
        codex: bool,
    ) -> AsyncIterator[StreamEvent]:
        """Normalize public OpenAI and private ChatGPT Responses SSE."""
        scope = credential_scope(api_key, oauth_access)
        credit = None
        if (
            codex
            and oauth_access is not None
            and self.codex_turn_state_scope(request, api_key, oauth_access) is not None
        ):
            from local_operator.providers.codex_funding import CodexFunding

            credit = CodexFunding(
                self._codex_credits, scope, oauth_access.org_id or "", request.model.model_id
            )

        # Codex can send rate_limits AFTER the terminal. Defer publication, not
        # collection: a failed tail still owes the ledger the original receipt,
        # but cannot draw credits or establish a baseline for the next attempt.
        pending = None
        try:
            async for event in self._response_events(
                request, api_key, oauth_access, codex=codex, scope=scope, credit=credit
            ):
                if credit is not None and isinstance(event, StreamUsageEvent):
                    pending = event
                    continue
                if pending is not None and isinstance(event, StreamEndEvent):
                    if (
                        credit is not None
                        and _metered_success(pending.usage, event.stop_reason, event.error)
                        and credit.draw(event.served_model or request.model.model_id)
                    ):
                        pending.usage.funding = "extra_credits"
                    receipt, pending = pending, None
                    yield receipt
                yield event
        except (Exception, asyncio.CancelledError):
            # Abort cancels the pump in the tail read. It still drains usage
            # before cancellation propagates; GeneratorExit must never yield.
            if pending is not None:
                yield pending
            raise

    async def _response_events(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None",
        *,
        codex: bool,
        scope: str,
        credit: CodexFunding | None,
    ) -> AsyncIterator[StreamEvent]:
        url = CODEX_RESPONSES_URL if codex else f"{self._base_url}/responses"
        body = (
            self._build_codex_responses_body(request, scope=scope)
            if codex
            else self._build_responses_body(request, scope=scope)
        )
        envelope = _StreamOutputEnvelope(
            int(body.get("max_output_tokens") or _effective_max_tokens(request))
        )
        headers = self._headers(api_key, oauth_access)
        headers.update(self._codex_affinity_headers(request, oauth_access, url))
        turn_state = request._codex_turn_state
        turn_generation = None
        if turn_state is not None:
            turn_scope = self.codex_turn_state_scope(request, api_key, oauth_access)
            turn_state.observe_attempt(*(turn_scope or ("", "")))
            turn_generation, token = turn_state.bind_endpoint(url)
            if turn_scope is not None and url == CODEX_RESPONSES_URL:
                if token is not None:
                    headers["x-codex-turn-state"] = token
            else:
                turn_generation = None
        headers.update(self._grok_conv_headers(request, url))
        headers.update(self._radient_correlation_headers(request, url))
        headers.update(self._radient_client_headers(request, url))
        usage: Usage | None = None
        provider_payload: dict[str, Any] | None = None
        tool_call_count = 0
        terminal_stop: str | None = None
        terminal_error: str | None = None
        announced_id: str | None = None
        #: The upstream host an aggregator routed to, read off Responses SSE
        #: frames (top-level ``provider`` or nested ``response.provider``). Same
        #: contract as the chat wire: last valid carrier wins, a refused value
        #: leaves the previous one standing, ``None`` when never sent.
        served_provider: str | None = None
        #: The model the upstream says actually answered (``response.model``), read
        #: off frames this loop already parses. Same contract as the chat wire's
        #: capture: the last carrier wins and a refused value leaves the previous
        #: one standing, so ``None`` means the wire never named one.
        served_model: str | None = None
        # Refusal prose streams in its own event type (``response.refusal.delta``)
        # and is collected, not yielded as text: it is not an answer, and the
        # transcript must not read as if the model replied normally.
        refusal_parts: list[str] = []
        streamed_text = False
        # Unlike streamed_text (ever sent, for terminal reconciliation), this
        # latch re-arms for each burst of prose in the same Responses call.
        prose_open = False
        prose_item_id: str | None = None
        # Output item/call ids -> normalized tool-call index.
        call_indexes: dict[str, int] = {}
        output_items: dict[int, dict[str, Any]] = {}
        argument_parts: dict[int, list[str]] = {}
        added_argument_snapshots: dict[int, str] = {}
        added_argument_bytes = 0
        output_call_indexes: dict[int, int] = {}
        call_identities: dict[int, tuple[str, str, str]] = {}
        finalized_arguments: set[int] = set()

        def conflicting_call(reason: str) -> ProviderError:
            # A single marker hid which invariant failed in context-dependent
            # streams. Name only the local check and its recognized SSE branch:
            # arguments, identities and raw payloads may contain user secrets.
            # All callers supply literal reasons, and event_type is reachable
            # here only through the explicitly handled lifecycle events below.
            return ProviderError(
                None,
                f"responses_tool_arguments_conflict (reason={reason}, event={event_type})",
                retryable=False,
                fail_closed=True,
            )

        def reconcile_arguments(index: int, arguments: Any) -> list[StreamToolCallDelta]:
            """Final snapshots repeat deltas, but may be the ONLY argument source.

            Append only a missing suffix. A contradictory snapshot cannot be
            repaired with append-only deltas: fail closed before any pending
            tool (especially a write) can execute with the wrong arguments.
            """
            if not isinstance(arguments, str):
                return []
            parts = argument_parts.setdefault(index, [])
            streamed = "".join(parts)
            if not arguments.startswith(streamed):
                raise conflicting_call("argument_prefix")
            suffix = arguments[len(streamed) :]
            if not suffix:
                return []
            envelope.charge(suffix)
            parts.append(suffix)
            return [StreamToolCallDelta(index=index, argument_delta=suffix)]

        def reconcile_item(
            item: Mapping[str, Any], output_index: int, *, final: bool = False
        ) -> list[StreamToolCallDelta]:
            nonlocal tool_call_count, added_argument_bytes
            if item.get("type") != "function_call":
                # A completed message/reasoning item cannot erase a call that
                # already owns this output slot. Partial deltas are pending,
                # not permission to execute a call contradicted by its final.
                if output_index in output_call_indexes:
                    raise conflicting_call("slot_type")
                return []
            call_id = item.get("call_id") or item.get("id") or ""
            item_id = item.get("id") or ""
            index = call_indexes.get(call_id, call_indexes.get(item_id))
            position_index = output_call_indexes.get(output_index)
            if position_index is not None:
                if index is not None and index != position_index:
                    raise conflicting_call("slot_identity")
                index = position_index
            identity = (call_id, item_id, item.get("name") or "")
            if index is not None and call_identities[index] != identity:
                raise conflicting_call("call_identity")
            if final and not isinstance(item.get("arguments"), str):
                raise conflicting_call("final_arguments_type")
            events: list[StreamToolCallDelta] = []
            if index is None:
                index = tool_call_count
                tool_call_count += 1
                envelope.charge(item.get("name") or "")
                events.append(StreamToolCallDelta(index=index, id=call_id, name=item.get("name")))
                call_identities[index] = identity
            output_call_indexes[output_index] = index
            if final:
                finalized_arguments.add(index)
            if call_id:
                call_indexes[call_id] = index
            if item_id:
                call_indexes[item_id] = index
            arguments = item.get("arguments")
            if final:
                snapshot = added_argument_snapshots.get(index, "")
                if not isinstance(arguments, str) or not arguments.startswith(snapshot):
                    raise conflicting_call("added_argument_prefix")
                events.extend(reconcile_arguments(index, arguments))
            elif isinstance(arguments, str) and arguments:
                # The added item is a snapshot, not the first argument delta:
                # providers may repeat its populated arguments in the stream.
                # Keep the sources separate until a final snapshot reconciles
                # them, so native replay and dispatch cannot disagree.
                previous = added_argument_snapshots.get(index)
                if previous is not None and previous != arguments:
                    raise conflicting_call("added_arguments_changed")
                if previous is None:
                    added_argument_bytes += len(arguments.encode("utf-8"))
                    envelope.check(added_argument_bytes)
                    added_argument_snapshots[index] = arguments
            return events

        async with contextlib.AsyncExitStack() as stack:
            retried_without_verbosity = False
            while True:
                response = await stack.enter_async_context(
                    self._http.stream(
                        "POST",
                        url,
                        json=body,
                        headers=headers,
                    )
                )
                if response.status_code >= 400:
                    await response.aread()
                    if (
                        response.status_code in (400, 422)
                        and not retried_without_verbosity
                        and isinstance(body.get("text"), dict)
                        and body["text"].get("verbosity") == "low"
                    ):
                        err_msg = _extract_error_message(response, _error_payload(response))
                        if _UNSUPPORTED_TEXT_VERBOSITY_RE.search(err_msg):
                            if len(self._responses_text_verbosity_unsupported) < 64:
                                self._responses_text_verbosity_unsupported.add(
                                    (url, request.model.model_id)
                                )
                            text_copy = dict(body["text"])
                            text_copy.pop("verbosity", None)
                            if text_copy:
                                body["text"] = text_copy
                            else:
                                body.pop("text", None)
                            retried_without_verbosity = True
                            await stack.aclose()
                            continue
                    self._observe_responses_headers(response.headers)
                    self._observe_responses_error(response)
                    raise_for_status(response, provider=request.model.provider)
                break
            if turn_state is not None and turn_generation is not None:
                turn_state.receive(turn_generation, response.headers.get("x-codex-turn-state"))
            self._observe_responses_headers(response.headers)
            # Reject both headers and SSE evidence from a redirected response.
            # The attempt already consumed the previous sample at dispatch.
            if credit is not None:
                if (
                    response.is_success
                    and not response.history
                    and response.url == CODEX_RESPONSES_URL
                ):
                    credit.headers(response.headers)
                else:
                    credit = None
            record_inline_ui_wire_receipt(1 if request.inline_ui_hint is not None else None)
            async for data in _iter_sse_lines(response):
                if data == "[DONE]":
                    break
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                self._observe_responses_event(payload)
                if credit is not None and payload.get("type") == "codex.rate_limits":
                    credit.event(payload)
                provider_candidate = _served_provider_name(payload.get("provider"))
                if provider_candidate:
                    served_provider = provider_candidate
                nested_response = payload.get("response")
                if isinstance(nested_response, Mapping):
                    nested_provider = _served_provider_name(nested_response.get("provider"))
                    if nested_provider:
                        served_provider = nested_provider
                event_type = payload.get("type", "")
                if terminal_stop is not None:
                    # Completion closes generated output, not the transport's
                    # metadata tail. Muse's subscription receipt arrives AFTER
                    # response.completed and must reach the observer above;
                    # late output deltas must not mutate pending calls.
                    if event_type in ("response.failed", "error"):
                        raise _openai_response_error(
                            payload, provider=request.model.provider, url=url
                        )
                    continue
                if event_type == "response.created":
                    created = payload.get("response") or {}
                    # Output and terminal IDs are not acceptance proof. If a
                    # gateway delays the native opener, keep it in wire order.
                    if announced_id is None:
                        announced_id = _stream_id(created.get("id"))
                        if announced_id is not None:
                            yield _native_stream_start(request, announced_id)
                    created_model = _served_model_slug(created.get("model"))
                    if created_model:
                        served_model = created_model
                # Reasoning remains invisible here, but plaintext deltas still
                # consume the shared output envelope BEFORE this opaque skip.
                # Charging later in the dispatcher is unreachable for this family.
                if event_type.startswith("response.reasoning"):
                    if event_type in (
                        "response.reasoning_text.delta",
                        "response.reasoning_summary_text.delta",
                    ):
                        delta = payload.get("delta")
                        if delta:
                            envelope.charge(delta)
                            # Some compatible streams omit the item opener. Only
                            # the edge crosses this seam, never the reasoning.
                            if prose_open:
                                prose_open = False
                                yield StreamProseEndEvent()
                    continue
                if event_type == "response.output_item.added":
                    item = payload.get("item") or {}
                    if item.get("type") == "reasoning":
                        if prose_open:
                            prose_open = False
                            yield StreamProseEndEvent()
                        continue
                    for event in reconcile_item(
                        item, int(payload.get("output_index", tool_call_count))
                    ):
                        yield event
                elif event_type == "response.output_item.done":
                    item = payload.get("item")
                    if isinstance(item, dict):
                        index = int(payload.get("output_index", len(output_items)))
                        envelope.check(
                            _responses_output_bytes(
                                [value for key, value in output_items.items() if key != index]
                                + [item]
                            )
                        )
                        output_items[index] = item
                        # Only commentary promises a mid-call handoff. A final
                        # answer (or an unphased item) must not flash thinking
                        # while the provider sends its terminal metadata.
                        if (
                            prose_open
                            and item.get("type") == "message"
                            and item.get("phase") == "commentary"
                            and (not prose_item_id or item.get("id") in (None, prose_item_id))
                        ):
                            prose_open = False
                            yield StreamProseEndEvent()
                        for event in reconcile_item(item, index, final=True):
                            yield event
                elif event_type == "response.function_call_arguments.done":
                    call_id = payload.get("call_id") or payload.get("item_id") or ""
                    index = call_indexes.get(call_id)
                    if index is not None:
                        if not isinstance(payload.get("arguments"), str):
                            raise conflicting_call("done_arguments_type")
                        finalized_arguments.add(index)
                        for event in reconcile_arguments(index, payload.get("arguments")):
                            yield event
                elif event_type == "response.function_call_arguments.delta":
                    call_id = payload.get("call_id") or payload.get("item_id") or ""
                    delta = payload.get("delta")
                    if delta:
                        envelope.charge(delta)
                        fallback_index = int(payload.get("output_index", 0) or 0)
                        index = call_indexes.get(
                            call_id, output_call_indexes.get(fallback_index, fallback_index)
                        )
                        if index in finalized_arguments:
                            raise conflicting_call("delta_after_final")
                        argument_parts.setdefault(index, []).append(delta)
                        yield StreamToolCallDelta(index=index, argument_delta=delta)
                elif event_type == "response.output_text.delta":
                    delta = payload.get("delta")
                    if delta:
                        envelope.charge(delta)
                        streamed_text = True
                        prose_open = True
                        prose_item_id = payload.get("item_id")
                        yield StreamTextDelta(delta=delta)
                elif event_type == "response.refusal.delta":
                    delta = payload.get("delta")
                    if delta:
                        envelope.charge(str(delta))
                        refusal_parts.append(str(delta))
                elif event_type in ("response.completed", "response.incomplete"):
                    response_obj = payload.get("response") or {}
                    if response_obj.get("id"):
                        provider_payload = {"id": response_obj["id"]}
                    # The terminal frame is the last carrier of the served slug, so
                    # it supersedes whatever ``response.created`` named.
                    completed_model = _served_model_slug(response_obj.get("model"))
                    if completed_model:
                        served_model = completed_model
                    expected_call_positions = set(output_call_indexes)
                    explicit_output = "output" in response_obj
                    if not explicit_output:
                        # Compatible endpoints may omit the FIELD and rely on
                        # item.done snapshots. An explicit [] is authoritative,
                        # not an invitation to resurrect earlier pending calls.
                        native_indexes = sorted(output_items)
                        native = [output_items[index] for index in native_indexes]
                    else:
                        native = response_obj["output"]
                        if not isinstance(native, list):
                            raise conflicting_call("terminal_output_type")
                        native_indexes = list(range(len(native)))
                    envelope.check(
                        _responses_output_bytes(
                            [item for item in native if isinstance(item, Mapping)]
                        )
                    )
                    final_call_positions: set[int] = set()
                    final_call_indices: set[int] = set()
                    for output_index, item in zip(native_indexes, native):
                        if isinstance(item, Mapping):
                            for event in reconcile_item(item, output_index, final=True):
                                yield event
                            if item.get("type") == "function_call":
                                index = output_call_indexes[output_index]
                                if index in final_call_indices:
                                    raise conflicting_call("duplicate_terminal_call")
                                final_call_indices.add(index)
                                final_call_positions.add(output_index)
                    if not explicit_output:
                        # Legacy endpoints can omit final items as well as the
                        # terminal field. Reconcile a populated added snapshot
                        # with a separately streamed prefix without duplicating
                        # either source; a shorter added snapshot stays partial.
                        for index, snapshot in added_argument_snapshots.items():
                            streamed = "".join(argument_parts.get(index, []))
                            if snapshot.startswith(streamed):
                                for event in reconcile_arguments(index, snapshot):
                                    yield event
                            elif not streamed.startswith(snapshot):
                                raise conflicting_call("legacy_argument_prefix")
                    # Never dispatch survivors of an explicitly contradictory
                    # batch. An absent field is not a membership assertion:
                    # legacy delta-only streams and length truncation retain
                    # their existing completion/partial-call handling.
                    if explicit_output and not expected_call_positions.issubset(
                        final_call_positions
                    ):
                        raise conflicting_call("terminal_call_membership")
                    # Terminal output is authoritative; .done events cover
                    # compatible endpoints whose terminal omits output.
                    replay_text: list[str] = []
                    replay_calls: list[dict[str, Any]] = []
                    valid_native = bool(native)
                    for item in native:
                        if not isinstance(item, dict):
                            valid_native = False
                            break
                        if item.get("type") == "reasoning" and not item.get("encrypted_content"):
                            # An id alone depends on provider-side storage and
                            # credential identity. Resumes/account rotation and
                            # Codex store:false cannot rely on either. Fall back
                            # to ordinary visible replay instead of sending an
                            # unusable reasoning reference.
                            valid_native = False
                            break
                        if item.get("type") == "message":
                            replay_text.extend(
                                part.get("text", "")
                                for part in item.get("content", [])
                                if part.get("type") == "output_text"
                            )
                        elif item.get("type") == "function_call":
                            try:
                                arguments = json.loads(item.get("arguments") or "{}")
                            except (TypeError, ValueError):
                                valid_native = False
                                break
                            replay_calls.append(
                                {
                                    "id": item.get("call_id") or item.get("id") or "",
                                    "name": item.get("name"),
                                    "args": arguments,
                                }
                            )
                    if valid_native:
                        provider_payload = {
                            **(provider_payload or {}),
                            **native_payload(
                                request.model,
                                url,
                                "openai-responses",
                                native,
                                "".join(replay_text),
                                replay_calls,
                                scope,
                            ),
                        }
                    raw = response_obj.get("usage") or {}
                    if raw:
                        details = raw.get("input_tokens_details") or {}
                        if not isinstance(details, Mapping):
                            details = {}
                        output_details = raw.get("output_tokens_details") or {}
                        reasoning_tokens, reasoning_tokens_reported = _parse_reasoning_tokens(
                            output_details
                        )
                        usage = Usage(
                            input_tokens=int(raw.get("input_tokens", 0)),
                            openai_long_context=_openai_long_context_receipt(
                                request, url, int(raw.get("input_tokens", 0))
                            ),
                            openai_service_tier=_openai_service_tier_receipt(
                                request,
                                url,
                                response_obj.get("service_tier"),
                                int(raw.get("input_tokens", 0)),
                            ),
                            output_tokens=int(raw.get("output_tokens", 0)),
                            cache_read_tokens=_usage_token(details, "cached_tokens"),
                            cache_write_tokens=_usage_token(details, "cache_write_tokens"),
                            # Responses breaks reasoning out under
                            # ``output_tokens_details``. A SUBSET of
                            # ``output_tokens`` (see ``Usage.reasoning_tokens``).
                            reasoning_tokens=reasoning_tokens,
                            reasoning_tokens_reported=reasoning_tokens_reported,
                            context_tokens=int(raw.get("input_tokens", 0)) or None,
                            # The window a time-of-use row is priced in is the
                            # call's own (see ``model/tariff.moment_for``).
                            at_ms=tariff.now_ms(),
                        )
                        usage._cache_read_reported = _reported_token_count(details, "cached_tokens")
                        usage._token_counts_reported = _reported_token_count(
                            raw, "input_tokens"
                        ) and _reported_token_count(raw, "output_tokens")
                        yield StreamUsageEvent(usage=usage)
                    if event_type == "response.completed":
                        if refusal_parts:
                            # A completed response whose only output was a
                            # refusal item: the wire says "completed", the
                            # content says "no". The content wins — reporting
                            # "stop" here is the silent-empty-turn bug.
                            terminal_stop = "refusal"
                            terminal_error = _refusal_error(
                                "response.completed with a refusal item",
                                "".join(refusal_parts),
                            )
                        else:
                            terminal_stop = "toolUse" if tool_call_count else "stop"
                    else:
                        incomplete = response_obj.get("incomplete_details") or {}
                        reason = str(
                            incomplete.get("reason")
                            if isinstance(incomplete, Mapping)
                            else incomplete
                        )
                        if reason in ("max_output_tokens", "max_output_chars"):
                            if refusal_parts:
                                # Refusal prose truncated by the output cap is
                                # still a refusal; a bare "length" terminal
                                # dropped the collected prose (review R1-3).
                                # The refusal slot is named as the detection
                                # signal (D2): the incomplete reason alone
                                # describes the truncation, not the refusal.
                                terminal_stop = "refusal"
                                terminal_error = _refusal_error(
                                    f"response.refusal, incomplete_details.reason={reason}",
                                    "".join(refusal_parts),
                                )
                            else:
                                # Length means the loop pairs placeholders and
                                # NEVER executes a partial function call.
                                terminal_stop = "length"
                        elif reason == "content_filter":
                            # A filtered response is a refusal, not a transport
                            # fault: raising ProviderError here sent it into
                            # failover's retry machinery for a request the
                            # provider had already declined on content grounds.
                            terminal_stop = "refusal"
                            # ``streamed_text`` for the same reason as the
                            # chat-completions filter terminal: a filter that
                            # cut a partially-rendered answer must not claim
                            # "sent no message" under it (review R3-1).
                            terminal_error = _refusal_error(
                                "incomplete_details.reason=content_filter",
                                "".join(refusal_parts),
                                streamed_text=streamed_text,
                            )
                        else:
                            raise ProviderError(
                                400,
                                f"OpenAI Responses incomplete: {reason or 'unknown reason'}",
                                retryable=False,
                            )
                elif event_type in ("response.failed", "error"):
                    raise _openai_response_error(payload, provider=request.model.provider, url=url)

        if terminal_stop is None:
            raise ProviderError(
                None,
                "OpenAI Responses stream ended without a terminal event",
                retryable=True,
            )
        yield StreamEndEvent(
            stop_reason=terminal_stop,
            usage=usage,
            provider_payload=provider_payload,
            error=terminal_error,
            served_provider=served_provider,
            served_model=served_model,
        )


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------

ANTHROPIC_API_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
#: Anthropic Context Editing beta required for ``context_management`` edits
#: (specifically ``clear_thinking_20251015`` with ``keep: "all"``, overriding
#: Anthropic's server-side default of clearing prior-turn thinking blocks on
#: adaptive-thinking turns).
ANTHROPIC_CONTEXT_MANAGEMENT_BETA = "context-management-2025-06-27"
#: Anthropic Structured Outputs beta required for wire-level ``"strict": true``
#: grammar-constrained tool calling on enum-bearing schemas.
ANTHROPIC_STRUCTURED_OUTPUTS_BETA = "structured-outputs-2025-11-13"

#: Anthropic's mid-stream ``error`` events carry the diagnosis in ``type``, not
#: in a status: the HTTP response was 200 long before one arrives. Mapping the
#: type back to the status it would have had is what lets the shared classifier
#: call an ``overloaded_error`` transient and an ``authentication_error`` auth,
#: instead of the blanket ``retryable=True`` that used to re-send a request the
#: API had already refused.
_ANTHROPIC_ERROR_STATUS = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "conflict_error": 409,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "timeout_error": 504,
    "overloaded_error": 529,
}


def _anthropic_stream_error(error: Mapping[str, Any]) -> ProviderError:
    """One mid-stream anthropic ``error`` event as a ``ProviderError``.

    The ``type`` is prepended to the message because anthropic's text alone is
    frequently one bare word ("Overloaded"), and an unknown type keeps
    ``retryable=True`` — the pre-existing assumption, correct for the api_error
    and overloaded cases this event mostly carries.
    """
    error_type = str(error.get("type") or "")
    status = _ANTHROPIC_ERROR_STATUS.get(error_type)
    message = _first_text(error.get("message"))
    if not message:
        message = error_type or (str(error) if error else "")
    elif error_type and error_type not in message:
        message = f"{error_type}: {message}"
    return ProviderError(
        status,
        message,
        retryable=status is None or status == 429 or status >= 500,
        auth_error=status in (401, 403),
    )


#: Process-wide latch: the API refused the ``diagnostics`` body field once, so
#: no later request sends it. Cache diagnostics are GA and need no beta header
#: (https://platform.claude.com/docs/en/build-with-claude/cache-diagnostics),
#: but they are pure telemetry: a workspace, region or future API version that
#: rejects the key must cost one retried request, never a turn, and never one
#: wasted round trip per call for the rest of the process. A list so the latch
#: is a mutation rather than a ``global`` rebinding; tests reset it.
#:
#: PROCESS-wide rather than keyed by credential/workspace/model, deliberately.
#: The cost is that one refusing org or model (e.g. a ZDR "covered model" that
#: answers 400 rather than ``unavailable``) blinds diagnostics for every other
#: account in the same process until it restarts. That costs telemetry only,
#: never a turn, and no refusal has ever been observed, while a keyed latch adds
#: state whose key (org id is not known for API keys) would itself be a guess.
#: Revisit with a ``(credential, model)`` key if a real refusal shows up.
_ANTHROPIC_DIAGNOSTICS_REFUSED: list[bool] = [False]

#: ``(base_url, model_id)`` pairs that refused ``context_management`` (or its
#: beta header) with HTTP 400 in this process. Scoped per ``(base_url, model)``
#: so an incompatible relay or an older model on a shared relay never disables
#: ``keep: "all"`` on first-party ``api.anthropic.com`` or newer models on the
#: same endpoint.
_ANTHROPIC_CONTEXT_MGMT_REFUSED: set[tuple[str, str]] = set()
#: Leak ceiling for :data:`_ANTHROPIC_CONTEXT_MGMT_REFUSED`.
_ANTHROPIC_CONTEXT_MGMT_REFUSED_MAX = 256

#: ``(base_url, model_id)`` pairs that refused wire-level ``strict: true`` tool
#: schemas (or :data:`ANTHROPIC_STRUCTURED_OUTPUTS_BETA`) with HTTP 400 in this
#: process. Latched on Turn 1 before any cache write or thinking signature.
_ANTHROPIC_STRICT_TOOLS_REFUSED: set[tuple[str, str]] = set()
_ANTHROPIC_STRICT_TOOLS_REFUSED_MAX = 256
_ANTHROPIC_STRICT_MAX_TOOLS = 16
_ANTHROPIC_STRICT_MAX_TOTAL_PROPERTIES = 160
_ANTHROPIC_STRICT_MAX_NODE_PROPERTIES = 64
# Anthropic's structured-outputs CFG compiler exhibits O(2^k) state growth on
# optional object properties (measured live on Claude Sonnet 5.5: <=6 optional
# props compile fast, 9 optional props exceed 30s compile timeout, and 14
# optional props return HTTP 400 "Schema is too complex.") and caps total
# optional parameters across all strict tools in a request at 24. Stay well
# below both server limits so polymorphic MCP/TUI tools never fail Turn 1.
_ANTHROPIC_STRICT_MAX_NODE_OPTIONAL_PROPERTIES = 6
_ANTHROPIC_STRICT_MAX_TOTAL_OPTIONAL_PROPERTIES = 12
_ANTHROPIC_STRICT_MAX_DEPTH = 6

_ANTHROPIC_STRICT_UNSUPPORTED_KEYWORDS: frozenset[str] = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minProperties",
        "maxProperties",
    }
)
_ANTHROPIC_STRICT_BAILOUT_KEYWORDS: frozenset[str] = frozenset(
    {
        "$ref",
        "$defs",
        "definitions",
        "patternProperties",
        "not",
        "if",
        "then",
        "else",
        "dependentSchemas",
        "dependentRequired",
        "allOf",
        "oneOf",
        "prefixItems",
        "contains",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
    }
)
_CLAUDE_VERSION_RE = re.compile(
    r"claude-(?:(?:sonnet|opus|haiku)-)?(\d+)(?:[.-](\d{1,2}))?(?:\b|$)"
)


def _supports_anthropic_strict_tools(model: ModelSpec, base_url: str) -> bool:
    """Whether ``model`` on ``base_url`` supports wire-only ``strict: true`` tools.

    Restricted strictly to direct first-party Anthropic Messages routes
    (``https://api.anthropic.com``) on Claude 4.5+, and cleared for any
    ``(base_url, model_id)`` pair that returned HTTP 400 on Turn 1.

    Aggregators (OpenRouter, loopback proxies forwarding to OpenRouter, Vertex,
    and Bedrock) are explicitly excluded: sending
    ``anthropic-beta: structured-outputs-2025-11-13`` + ``strict: true`` to
    OpenRouter disqualifies AWS Bedrock and bounces traffic onto zero-cache
    Vertex backends.
    """
    if model.provider == "bedrock":
        return False
    parsed = urllib.parse.urlsplit(base_url.strip())
    if (
        parsed.scheme.lower() != "https"
        or parsed.netloc.lower() != "api.anthropic.com"
        or parsed.path.rstrip("/").lower() not in ("", "/v1")
        or parsed.query
        or parsed.fragment
    ):
        return False
    if (base_url, model.model_id) in _ANTHROPIC_STRICT_TOOLS_REFUSED:
        return False
    norm = model.model_id.strip().lower()
    if "/" in norm:
        norm = norm.rsplit("/", 1)[-1]
    for sep in (":", "@"):
        if sep in norm:
            norm = norm.split(sep, 1)[0]
    norm = re.sub(r"-\d{8}$", "", norm)
    match = _CLAUDE_VERSION_RE.search(norm)
    if match is None:
        return False
    major = int(match.group(1))
    minor = int(match.group(2)) if match.group(2) is not None else 0
    return major >= 5 or (major == 4 and minor >= 5)


def _schema_has_string_enum(node: Any, depth: int = 0) -> bool:
    """Return True iff ``node`` recursively contains a non-empty string ``enum``."""
    if depth > _ANTHROPIC_STRICT_MAX_DEPTH or not isinstance(node, Mapping):
        return False
    enum_val = node.get("enum")
    if isinstance(enum_val, list) and enum_val and all(isinstance(v, str) for v in enum_val):
        return True
    props = node.get("properties")
    if isinstance(props, Mapping):
        for child in props.values():
            if _schema_has_string_enum(child, depth + 1):
                return True
    items = node.get("items")
    if isinstance(items, Mapping) and _schema_has_string_enum(items, depth + 1):
        return True
    for union_key in ("anyOf", "oneOf", "allOf"):
        branches = node.get(union_key)
        if isinstance(branches, list):
            for branch in branches:
                if _schema_has_string_enum(branch, depth + 1):
                    return True
    return False


def _fold_strict_constraint_hints(node: dict[str, Any], stripped: dict[str, Any]) -> None:
    """Append stripped numeric/length/array bounds into ``description`` if absent."""
    hints: list[str] = []
    lo = stripped.get("minimum", stripped.get("exclusiveMinimum"))
    hi = stripped.get("maximum", stripped.get("exclusiveMaximum"))
    if lo is not None and hi is not None:
        hints.append(f"range: {lo}..{hi}")
    elif lo is not None:
        op = ">" if "exclusiveMinimum" in stripped and "minimum" not in stripped else ">="
        hints.append(f"{op} {lo}")
    elif hi is not None:
        op = "<" if "exclusiveMaximum" in stripped and "maximum" not in stripped else "<="
        hints.append(f"{op} {hi}")

    min_items = stripped.get("minItems")
    max_items = stripped.get("maxItems")
    if min_items is not None and max_items is not None:
        hints.append(f"items: {min_items}..{max_items}")
    elif min_items is not None:
        hints.append(f"items >= {min_items}")
    elif max_items is not None:
        hints.append(f"items <= {max_items}")

    min_len = stripped.get("minLength")
    max_len = stripped.get("maxLength")
    if min_len == 1 and max_len is None:
        hints.append("non-empty")
    elif min_len is not None and max_len is not None:
        hints.append(f"length: {min_len}..{max_len}")
    elif min_len is not None:
        hints.append(f"length >= {min_len}")
    elif max_len is not None:
        hints.append(f"length <= {max_len}")

    if not hints:
        return
    desc = str(node.get("description") or "")
    desc_low = desc.lower()
    missing_hints = [hint for hint in hints if hint.lower() not in desc_low]
    if not missing_hints:
        return
    suffix = f" ({'; '.join(missing_hints)})"
    node["description"] = f"{desc}{suffix}" if desc else suffix.strip()


def _count_schema_optional_properties(node: Any, depth: int = 0) -> int:
    """Count total optional object properties across a strictified tool schema."""
    if depth > _ANTHROPIC_STRICT_MAX_DEPTH or not isinstance(node, Mapping):
        return 0
    total = 0
    props = node.get("properties")
    if isinstance(props, Mapping):
        req_raw = node.get("required")
        req_set = {k for k in req_raw if isinstance(k, str)} if isinstance(req_raw, list) else set()
        total += sum(1 for k in props if k not in req_set)
        for child in props.values():
            total += _count_schema_optional_properties(child, depth + 1)
    items = node.get("items")
    if isinstance(items, Mapping):
        total += _count_schema_optional_properties(items, depth + 1)
    for union_key in ("anyOf", "oneOf", "allOf"):
        branches = node.get(union_key)
        if isinstance(branches, list):
            for branch in branches:
                total += _count_schema_optional_properties(branch, depth + 1)
    return total


def _strictify_anthropic_tool_schema(
    schema: Mapping[str, Any],
) -> tuple[dict[str, Any], int] | None:
    """Return ``(strict_schema, property_count)`` for Anthropic ``strict: true``, or ``None``.

    Pure wire-only transform: deep-copies ``schema`` so ``AgentTool.parameters``
    (and context-budget measurements) are never mutated. Returns ``None`` on
    unsupported JSON Schema constructs so the caller leaves that tool non-strict.
    """
    cloned = copy.deepcopy(dict(schema))

    def _walk(node: Any, depth: int) -> int | None:
        if depth > _ANTHROPIC_STRICT_MAX_DEPTH:
            return None
        if not isinstance(node, dict):
            return None
        for bad_kw in _ANTHROPIC_STRICT_BAILOUT_KEYWORDS:
            if bad_kw in node:
                return None

        if "anyOf" in node:
            if "properties" in node or "items" in node:
                return None
            branches = node["anyOf"]
            if not isinstance(branches, list) or len(branches) != 2:
                return None
            non_null = [b for b in branches if not (isinstance(b, dict) and b == {"type": "null"})]
            if len(non_null) != 1 or not isinstance(non_null[0], dict):
                return None
            branch_props = _walk(non_null[0], depth + 1)
            if branch_props is None:
                return None
            # Strip unsupported validation keywords on the outer nullable wrapper too.
            stripped_outer = {
                kw: node.pop(kw)
                for kw in list(_ANTHROPIC_STRICT_UNSUPPORTED_KEYWORDS)
                if kw in node
            }
            if stripped_outer:
                _fold_strict_constraint_hints(node, stripped_outer)
            return branch_props

        if "enum" in node:
            enum_val = node["enum"]
            if (
                not isinstance(enum_val, list)
                or not enum_val
                or not all(isinstance(v, str) for v in enum_val)
            ):
                return None

        stripped = {
            kw: node.pop(kw) for kw in list(_ANTHROPIC_STRICT_UNSUPPORTED_KEYWORDS) if kw in node
        }
        if stripped:
            _fold_strict_constraint_hints(node, stripped)

        node_type = node.get("type")
        is_object = (
            node_type == "object"
            or (isinstance(node_type, list) and "object" in node_type)
            or "properties" in node
        )
        # Anthropic's strict grammar rejects untyped leaves; keep the original
        # schema rather than narrowing a free-form input (such as setting.value).
        if node_type is None and not is_object:
            return None
        prop_count = 0
        if is_object:
            props = node.get("properties")
            if not isinstance(props, dict) or not props:
                return None
            if len(props) > _ANTHROPIC_STRICT_MAX_NODE_PROPERTIES:
                return None
            req_raw = node.get("required")
            req_set = (
                {k for k in req_raw if isinstance(k, str)} if isinstance(req_raw, list) else set()
            )
            node_optional = sum(1 for k in props if k not in req_set)
            if node_optional > _ANTHROPIC_STRICT_MAX_NODE_OPTIONAL_PROPERTIES:
                return None
            addl = node.get("additionalProperties")
            if addl is True or isinstance(addl, dict):
                return None
            node["additionalProperties"] = False
            prop_count += len(props)
            for child in props.values():
                child_props = _walk(child, depth + 1)
                if child_props is None:
                    return None
                prop_count += child_props

        is_array = node_type == "array" or (isinstance(node_type, list) and "array" in node_type)
        if is_array:
            items = node.get("items")
            if not isinstance(items, dict):
                return None
            item_props = _walk(items, depth + 1)
            if item_props is None:
                return None
            prop_count += item_props

        return prop_count

    total_props = _walk(cloned, 0)
    if total_props is None:
        return None
    return cloned, total_props


#: ``StreamStartEvent.cache_miss_type`` values that are NOT a prefix break:
#: the conversation's first diagnosed request, a compared request whose prefix
#: matched (a miss there is TTL expiry), and a comparison still running.
ANTHROPIC_CACHE_DIAGNOSIS_NO_BREAK = frozenset({"baseline", "unchanged", "pending"})


def _anthropic_cache_diagnosis(
    message: Mapping[str, Any], *, previous_id: str | None
) -> tuple[str, int]:
    """``(cache_miss_type, cache_missed_tokens)`` from a diagnosed ``message_start``.

    Only called when the request carried ``diagnostics``. The API's three
    shapes: ``diagnostics: null`` (no divergence, or the first turn — told
    apart by whether we named a previous id), ``{"cache_miss_reason": null}``
    (comparison still running) and ``{"cache_miss_reason": {"type": ...,
    "cache_missed_input_tokens": n}}``. Anything unrecognised reads as
    ``unavailable`` — the API's own word for "no comparison produced" — so a
    shape change degrades the telemetry instead of raising into the stream.
    """
    diagnostics = message.get("diagnostics")
    if diagnostics is None:
        return ("unchanged" if previous_id else "baseline"), 0
    if not isinstance(diagnostics, Mapping):
        return "unavailable", 0
    reason = diagnostics.get("cache_miss_reason")
    if reason is None:
        return "pending", 0
    if not isinstance(reason, Mapping):
        return "unavailable", 0
    kind = _first_text(reason.get("type")) or "unavailable"
    try:
        missed = max(0, int(reason.get("cache_missed_input_tokens") or 0))
    except (TypeError, ValueError):
        missed = 0
    return kind, missed


#: The refusal shapes :func:`_refuses_diagnostics` latches on, matched against
#: the lower-cased, stripped error message. Either the message opens with the
#: field name, or a CLAUSE does: a clause starts at the message start or after
#: ``;``/``,`` plus optional whitespace (``messages: ok, but diagnostics: ...``
#: has ``but`` in between, so free words up to the name are allowed), and must
#: not already have named a path of its own (``[^;,:]*`` refuses to cross a
#: ``:``). That last rule is what keeps quoted request text out: in
#: ``system.0.text: run diagnostics: please`` the clause already said
#: ``system.0.text:`` before reaching the word. The reviewer's sketch,
#: ``(?:^|[\s;,])diagnostics[:.]``, still matched that repro (a space precedes
#: the word), which is why the clause rule replaced it.
#:
#: The tail is ``(?::|\.\w)``, not ``[:.]``: a period counts only when a path
#: segment follows it (``diagnostics.previous_message_id``). A bare ``[:.]`` also
#: took a sentence-ending period after a comma clause, so prose such as
#: ``tools.0.description: checks health, runs diagnostics. returns status``
#: latched (PR #3018 review round 1, m1).
#:
#: Residual, accepted: quoted text that itself contains ``, diagnostics:`` or
#: ``, diagnostics.<word>`` still latches. The cost is telemetry only (one
#: resend, diagnostics off until restart) and the API's validation messages do
#: not normally echo prompt text.
_DIAGNOSTICS_REFUSAL = re.compile(
    r"^diagnostics\b|(?:^|[;,])[^;,:]*?(?<![\w.])diagnostics(?::|\.\w)"
)


def _refuses_thinking_level(response: httpx.Response) -> bool:
    """Whether an already-read Gemini error is the thinking-level refusal.

    Matched on status 400 plus Google's own phrase, measured live on Vertex
    2026-11-19: ``Thinking level is unsupported: THINKING_LEVEL_MINIMAL``. Not
    on status alone — an ordinary 400 (a bad tool schema, an invalid enum like
    ``bogus``, which Google words differently) is a request defect that must
    surface unchanged rather than be silently retried.
    """
    if response.status_code != 400:
        return False
    try:
        text = response.text
    except Exception:  # noqa: BLE001 — an unreadable body is not this refusal
        return False
    return "thinking level is unsupported" in text.lower()


#: ``(route, model_id, level)`` thinking levels Google has refused in THIS
#: process (400 ``Thinking level is unsupported``). Without it the shed in
#: ``GoogleClient._open_content_stream`` healed one request only: the session's
#: ``reasoning_effort`` keeps the refused rung, so every later turn repaid a
#: 400 round trip and re-logged the warning. Remembering the refusal lets
#: ``_build_body`` omit the level up front -- the same request the retry sends
#: -- so the warning is logged once per (route, model, level). In-process only
#: on purpose: a refusal is evidence about the ladder source being stale, and a
#: restart (typically after the catalogue is refreshed) should re-try it.
_REFUSED_THINKING_LEVELS: set[tuple[str, str, str]] = set()
#: Leak ceiling for :data:`_REFUSED_THINKING_LEVELS`; clearing costs at most
#: one extra 400 per entry.
_REFUSED_THINKING_LEVELS_MAX = 256


async def _refuses_diagnostics(response: httpx.Response) -> bool:
    """Whether an error response is the API rejecting the ``diagnostics`` key.

    Matched on status 400 plus the field NAME in the refusal's own shape — the
    message starts with ``diagnostics`` or names it as a path (``diagnostics:``
    / ``diagnostics.``, e.g. ``diagnostics: Extra inputs are not permitted``) —
    never on status alone: an ordinary 400 is a defect in the request and must
    surface unchanged. Never on a bare substring either: a 400 about a tool or
    schema path that merely CONTAINS the word (``tools.0.name: run_diagnostics
    ...``) would otherwise switch the feature off for the whole process.

    The second arm requires the name to START a path segment — at a clause
    boundary (whitespace, ``;`` or ``,``) — not merely to follow some non-word
    character. A 400 that QUOTES request text (``system.0.text: run
    diagnostics: please``) has ``diagnostics:`` after a space too, so the
    boundary alone cannot tell them apart; what can is that the API names a
    field by its full path, so a refusal of the top-level key is either the
    whole message or a later clause (``...; diagnostics: Extra inputs``), and
    quoted text sits after another path's ``: `` (PR #2984 review round 2,
    r2-n1). Hence the lookbehind on the clause separators and the guard that
    no ``<path>: `` precedes the match within the same clause.
    """
    if response.status_code != 400:
        return False
    await response.aread()
    message = _extract_error_message(response, _error_payload(response)).strip().lower()
    # ``^diagnostics\b`` (not a bare ``startswith``) so ``diagnostics_level: ...``
    # opening a message about some OTHER field cannot latch either.
    return bool(_DIAGNOSTICS_REFUSAL.search(message))


async def _refuses_context_management(response: httpx.Response) -> bool:
    """Whether an HTTP 400 response rejects ``context_management`` or its beta header.

    Matched on status 400 plus an explicit mention of ``context_management``,
    ``clear_thinking``, or :data:`ANTHROPIC_CONTEXT_MANAGEMENT_BETA` — never on
    status alone, so ordinary 400 request defects surface unchanged.
    """
    if response.status_code != 400:
        return False
    await response.aread()
    message = _extract_error_message(response, _error_payload(response)).strip().lower()
    try:
        raw = response.text.lower()
    except Exception:  # noqa: BLE001 — fall back to extracted error text if body decode fails
        raw = ""
    haystack = f"{message}\n{raw}" if message and message not in raw else (raw or message)
    return any(
        token in haystack
        for token in (
            "context_management",
            "clear_thinking",
            ANTHROPIC_CONTEXT_MANAGEMENT_BETA,
        )
    )


async def _refuses_strict_tools(response: httpx.Response) -> bool:
    """Whether ``response`` is an HTTP 400 refusing wire-level ``strict: true`` tools.

    Matches only when the error body explicitly implicates structured-outputs /
    grammar / ``strict`` tool schema fields — never on unrelated 400 errors.
    """
    if response.status_code != 400:
        return False
    await response.aread()
    message = _extract_error_message(response, _error_payload(response)).strip().lower()
    try:
        raw = response.text.lower()
    except Exception:  # noqa: BLE001 — fall back to extracted error text if body decode fails
        raw = ""
    haystack = f"{message}\n{raw}" if message and message not in raw else (raw or message)
    if any(
        token in haystack
        for token in (
            ANTHROPIC_STRUCTURED_OUTPUTS_BETA,
            "structured-outputs",
            "structured_outputs",
            "grammar",
            "schema is too complex",
            "schemas is too complex",
            "too many optional parameters",
            "grammar compilation",
            "schema complexity",
        )
    ):
        return True
    schema_terms = ("input_schema", "additionalproperties", "json schema", "tools.")
    if "strict" in haystack and any(
        term in haystack
        for term in (
            *schema_terms,
            "extra inputs",
            "not permitted",
            "unsupported",
            "not supported",
            "unexpected",
        )
    ):
        return True
    return "not supported" in haystack and any(term in haystack for term in schema_terms)


def _strip_anthropic_beta(headers: dict[str, str], beta: str) -> None:
    """Remove ``beta`` from ``headers['anthropic-beta']``, popping the header if empty."""
    existing = headers.get("anthropic-beta")
    if not existing:
        return
    remaining = [
        part.strip() for part in existing.split(",") if part.strip() and part.strip() != beta
    ]
    if remaining:
        headers["anthropic-beta"] = ",".join(remaining)
    else:
        headers.pop("anthropic-beta", None)


def _overage_account(oauth_access: "OAuthAccess | None") -> str:
    """The key overage state is recorded under for one subscription credential.

    Overage is a property of the billed account, so the account id is the
    natural key; the credential row id stands in when the record carries no
    account (an older stored token), which is still one subscription.
    """
    if oauth_access is None:
        return ""
    if oauth_access.account_id:
        return f"account:{oauth_access.account_id}"
    return f"credential:{oauth_access.credential_id}"


def _anthropic_cache_marker_ttl_ms(body: dict[str, Any]) -> int:
    """Read legal cache marker positions, never nested user/tool JSON fields.

    The builder owns these exact top-level system/tool and message-block
    markers. Recursing arbitrary inputs could mistake a tool argument named
    cache_control for provider caching evidence when no marker was emitted.
    """
    blocks = []
    for field in ("system", "tools"):
        value = body.get(field)
        if isinstance(value, list):
            blocks.extend(block for block in value if isinstance(block, dict))
    messages = body.get("messages")
    if isinstance(messages, list):
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, list):
                blocks.extend(block for block in content if isinstance(block, dict))
    lifetimes = []
    for block in blocks:
        marker = block.get("cache_control")
        if not isinstance(marker, dict) or marker.get("type") != "ephemeral":
            continue
        if marker.get("ttl") in (None, "5m"):
            lifetimes.append(300_000)
        elif marker.get("ttl") == "1h":
            lifetimes.append(3_600_000)
    return min(lifetimes, default=0)


#: ``native_replay`` protocol tag for Anthropic thinking continuity.
#:
#: WHY THIS EXISTS. ``AnthropicClient`` sends ``thinking: {"type": "adaptive"}``
#: on every effort-capable request, and the model answers with ``thinking`` (or
#: ``redacted_thinking``) blocks ahead of its text and ``tool_use``. Anthropic's
#: extended-thinking docs ("Preserving thinking blocks") REQUIRE those blocks be
#: passed back "complete and unmodified" on the next request of a tool-use turn,
#: so the model resumes each tool step with its own prior reasoning. The client
#: used to parse only text and tool_use, so every later request in a turn
#: replayed none of it: the API still answered 200, but the model re-derived its
#: reasoning from scratch at each step. Measured on the harness-cost benchmark
#: (v1 full arm, last request of each run): Claude Code carried 30 thinking
#: blocks, omp 28, OpenCode 30, Local Operator 0.
#:
#: CONSTRAINTS, all enforced by the shared ``providers.replay`` gate:
#:
#: - A signature is bound to the model and credential that produced it; replayed
#:   to another model, provider, endpoint or account it is an HTTP 400. So the
#:   payload records all four and is replayed only on an exact match — a
#:   ``/model`` switch, a failover hop to another account or model, or a relay
#:   endpoint change falls back to the visible-only render (today's body).
#: - The thinking text must not change. Blocks are stored verbatim (every field,
#:   ``signature``/``data`` included) and copied, never mutated, at render.
#: - The harness owns the visible message. The payload is fingerprinted against
#:   the text and tool calls it was captured with, so a redaction, argument
#:   repair, compaction rewrite or imported-history edit invalidates it rather
#:   than replaying stale content around a changed call. Compaction summaries and
#:   carried rows are new messages with no payload, so they never replay any.
#: - Tool-call ``input`` is NOT duplicated into the payload (a file-writing call
#:   can carry megabytes): the replay fills it from the message's own call by id,
#:   which the fingerprint has just proved identical.
#: - Thinking is protocol state, not prose: it is never surfaced in the
#:   transcript (``provider_payload`` is not painted, and ``session.open_frame``
#:   drops ``native_replay`` from client frames; Saver never uploads it).
#: - Sessions persisted before this field existed have no payload and render
#:   exactly as before.
#: - Admission counts valid replayed thinking in the native-context binding,
#:   both on cold histories and as an appended suffix to provider calibration.
#:   Anthropic keeps that calibration across user turns; unlike Responses,
#:   its thinking replay has no latest-user-turn invalidation boundary.
_ANTHROPIC_NATIVE_PROTOCOL = "anthropic-messages"
_CONTINUATION_AFTER = "continuation_after_v1"
_CONTINUATION_PREFIX = "continuation_prefix_sha256_v1"
_CONTINUATION_PORTABLE_PREFIX = "continuation_portable_prefix_sha256_v1"


class _AnthropicWirePrefix:
    """Digest of rendered content, advancing once across verified checkpoints."""

    def __init__(self, system: Sequence[dict[str, Any]], *, portable: bool = False) -> None:
        self._digest = hashlib.sha256()
        self._offset = 0
        self._portable = portable
        self._add("system", system)

    def _add(self, role: str, blocks: Sequence[dict[str, Any]]) -> None:
        # Cache annotations belong to the renderer, not the signed content.
        # Do not strip keys inside tool arguments or other nested content.
        content = [
            {k: v for k, v in block.items() if k != "cache_control"}
            for block in blocks
            if not self._portable or block.get("type") not in ("thinking", "redacted_thinking")
        ]
        self._digest.update(
            json.dumps([role, content], sort_keys=True, separators=(",", ":")).encode("ascii")
        )

    def through(self, rows: Sequence[dict[str, Any]], stop: int) -> str:
        for index in range(self._offset, stop):
            row = rows[index]
            self._add(row["role"], row["content"])
        self._offset = stop
        return self._digest.hexdigest()


class _AnthropicRenderedMessages(NamedTuple):
    rows: list[dict[str, Any]]
    continuation_ids: list[str]
    # (wire row offset, source message position, saved digest, portable)
    checkpoints: list[tuple[int, int, str, bool]]
    unverified_from: int | None
    last_assistant_id: str | None
    epoch_block: dict[str, Any] | None
    static_prefix_block: dict[str, Any] | None
    ephemeral_indices: set[int]
    native_rows: dict[int, Message]
    prefix_mismatch: bool


_NativeCommit = Callable[[dict[str, Any], list[dict[str, Any]]], bool]


def _anthropic_native_payload(
    model: ModelSpec,
    endpoint: str,
    blocks: dict[int, dict[str, Any]],
    tool_json: dict[int, list[str]],
    text: str,
    scope: str | None,
    continuation_ids: Sequence[str] = (),
    continuation_body: dict[str, Any] | None = None,
    *,
    commit: _NativeCommit | None = None,
) -> dict[str, Any] | None:
    """The ``native_replay`` payload for one streamed response, or ``None``.

    ``None`` unless the response carried a thinking block, so a model without
    thinking (or a turn the model chose not to think on) persists and replays
    exactly the body it always did. Also ``None`` when a tool call's streamed
    arguments are not JSON: the loop then stores repaired arguments the
    fingerprint could never match, so the payload would be dead weight.
    """
    ordered = [blocks[index] for index in sorted(blocks)]
    if not any(block.get("type") in ("thinking", "redacted_thinking") for block in ordered):
        return None
    items: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    for index in sorted(blocks):
        block = blocks[index]
        kind = block.get("type")
        if kind == "text":
            # Blank text is dropped exactly as ``_message_blocks`` drops it:
            # Anthropic refuses an empty text block on replay.
            if str(block.get("text") or "").strip():
                items.append(block)
        elif kind == "tool_use":
            raw = "".join(tool_json.get(index, [])).strip()
            try:
                arguments = json.loads(raw) if raw else {}
            except ValueError:
                return None
            if not isinstance(arguments, dict):
                return None
            calls.append({"id": block["id"], "name": block["name"], "args": arguments})
            items.append({"type": "tool_use", "id": block["id"], "name": block["name"]})
        else:
            items.append(block)
    payload = native_payload(model, endpoint, _ANTHROPIC_NATIVE_PROTOCOL, items, text, calls, scope)
    replay = payload["native_replay"]
    witnessed = commit is not None and len(items) == len(ordered) and commit(replay, calls)
    if continuation_ids and continuation_body is not None:
        # Anchor IDs locate synthetic rows; the provider signs the contents
        # (including any reconstructed rows), not those IDs. No prompt bytes
        # or transport-only user text need to be persisted in the payload.
        rows = continuation_body["messages"]
        system = continuation_body.get("system", [])
        replay[_CONTINUATION_AFTER] = list(continuation_ids)
        replay[_CONTINUATION_PREFIX] = _AnthropicWirePrefix(system).through(rows, len(rows))
        if witnessed:
            # The Bedrock witness separately validates the ordered native tail.
            # A valid leading cut must not erase a synthetic continuation row.
            replay[_CONTINUATION_PORTABLE_PREFIX] = _AnthropicWirePrefix(
                system, portable=True
            ).through(rows, len(rows))
    return payload


def _anthropic_native_blocks(
    message: Message, model: ModelSpec, endpoint: str, scope: str | None
) -> list[dict[str, Any]] | None:
    """The assistant content array to replay verbatim, or ``None`` to render.

    ``None`` whenever ``replay_items`` refuses provenance or the visible
    fingerprint, and also when the stored array would END on a thinking block:
    Anthropic forbids ``cache_control`` on thinking, and the breakpoint pass
    marks the last block of a message, so such a turn takes the visible render.
    """
    items = replay_items(message, model, endpoint, _ANTHROPIC_NATIVE_PROTOCOL, scope)
    if not items or items[-1].get("type") in ("thinking", "redacted_thinking"):
        return None
    calls = {call.id: call for call in message.tool_calls}
    rendered: list[dict[str, Any]] = []
    for item in items:
        if item.get("type") == "tool_use":
            call = calls.get(str(item.get("id")))
            if call is None:
                return None
            rendered.append({**item, "input": _replayable_tool_arguments(call)})
        else:
            rendered.append(item)
    return rendered


_ANTHROPIC_TOOL_ID = re.compile(r"[a-zA-Z0-9_-]+")


def _alias_anthropic_tool_ids(
    messages: list[dict[str, Any]], foreign_calls: dict[int, list[dict[str, Any]]]
) -> None:
    """Replace foreign IDs on rebuilt blocks, never in the native or stored history."""
    if not foreign_calls:
        return

    # An alias cannot shadow any existing wire ID, even one in a later signed
    # block or a dangling result. Reserve those before assigning in wire order.
    id_fields = {"tool_use": "id", "tool_result": "tool_use_id"}
    reserved = {
        call_id
        for row in messages
        for block in row["content"]
        if (field := id_fields.get(block.get("type", "")))
        and isinstance(call_id := block.get(field), str)
        and _ANTHROPIC_TOOL_ID.fullmatch(call_id)
    }
    next_suffix: dict[str, int] = {}
    aliases: dict[str, str] = {}
    # Messages joins consecutive assistant rows into a single tool-use batch.
    # Start a fresh pairing map at each such batch, not one per request or row.
    for role, batch in groupby(enumerate(messages), key=lambda entry: entry[1]["role"]):
        if role != "assistant":
            _, first = next(batch)
            for block in first["content"]:
                if block["type"] == "tool_result" and block["tool_use_id"] in aliases:
                    block["tool_use_id"] = aliases[block["tool_use_id"]]
            # The renderer puts tool results together in the first user row.
            # Later user rows start with other content, not a tool response.
            aliases.clear()
            continue

        rows = list(batch)
        calls = [call for index, _ in rows for call in foreign_calls.get(index, [])]
        if not calls:
            continue
        counts = Counter(
            block["id"]
            for _, row in rows
            for block in row["content"]
            if block.get("type") == "tool_use" and isinstance(block.get("id"), str)
        )
        for call in calls:
            original = call["id"]
            # Reuse across batches is fine. This batch's duplicates are
            # ambiguous, so leave their references intact rather than guess.
            if counts[original] != 1:
                continue
            digest = hashlib.sha256(original.encode("utf-8", "surrogatepass")).hexdigest()
            base = "toolu_lop_" + digest[:32]
            suffix = next_suffix.get(base, 1)
            alias = base if suffix == 1 else f"{base}_{suffix}"
            while alias in reserved:
                suffix += 1
                alias = f"{base}_{suffix}"
            # Don't depend on position or tail length: ordinary appends leave
            # the provider's cached (and possibly signed) prefix IDs intact.
            next_suffix[base] = suffix + 1
            reserved.add(alias)
            call["id"] = aliases[original] = alias


class AnthropicClient:
    """``POST {base}/v1/messages`` streaming.

    System blocks are sent as an array with ``cache_control: {type:
    "ephemeral"}`` on every block EXCEPT the last (the breakpoint policy:
    the volatile tail stays un-cached). Content arrives as
    ``content_block_start/delta/stop`` events for ``text``, ``tool_use``,
    ``thinking`` and ``redacted_thinking`` blocks; tool arguments stream via
    ``input_json_delta``, thinking via ``thinking_delta`` + ``signature_delta``.

    Thinking is captured verbatim and replayed, never displayed: see
    ``_ANTHROPIC_NATIVE_PROTOCOL`` for why and for the provenance gate.

    Some requests switch every marker to the 1-hour cache TTL; see
    ``_cache_ttl_for`` for the policy and the wire constraint.
    """

    def __init__(
        self,
        base_url: str = ANTHROPIC_API_URL,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 600.0,
        cache_ttl_1h_min_context_tokens: int = 0,
        subagent_cache_ttl_1h_min_context_tokens: int = 0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(
            timeout=_stream_timeout(timeout),
            limits=STREAM_HTTP_LIMITS,
        )
        # Context size (tokens) from which requests carry the 1h TTL; 0 keeps
        # every request on the default 5m. Defaults OFF at the constructor so a
        # bare ``AnthropicClient()`` (tests, scripts) sends the exact body it
        # always did; ``client_for_spec`` passes the configured threshold.
        self._cache_ttl_1h_min_context_tokens = max(0, int(cache_ttl_1h_min_context_tokens))
        # Delegated-child size gate; 0 (never 1h) everywhere by default because
        # the measured subagent trade is negative at every size — see
        # ``providers/anthropic_cache_ttl.py``.
        self._subagent_cache_ttl_1h_min_context_tokens = max(
            0, int(subagent_cache_ttl_1h_min_context_tokens)
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    @staticmethod
    def _is_oauth(oauth_access: "OAuthAccess | None") -> bool:
        """True when this request carries a subscription (OAuth) credential.

        One definition, because two things now depend on it and they MUST agree:
        the auth header scheme and the Claude Code identity block. A request that
        sends the Bearer token without the block is refused, and one that sends
        the block with ``x-api-key`` alters an API-key user's prompt for nothing.
        """
        return (
            oauth_access is not None
            and oauth_access.kind == "oauth"
            and bool(oauth_access.access_token)
        )

    def _headers(
        self,
        api_key: str | None,
        oauth_access: "OAuthAccess | None" = None,
        *,
        effort: str | None = None,
        fast_beta: str | None = None,
        context_management_beta: bool = False,
        strict_tools_beta: bool = False,
    ) -> dict[str, str]:
        headers = {"anthropic-version": ANTHROPIC_VERSION, "Content-Type": "application/json"}
        if self._is_oauth(oauth_access):
            # Claude Pro/Max OAuth: Bearer + the oauth beta header (the
            # ``x-api-key`` scheme 401s OAuth-issued access tokens).
            assert oauth_access is not None  # narrowed by _is_oauth
            headers["Authorization"] = f"Bearer {oauth_access.access_token}"
            headers["anthropic-beta"] = "oauth-2025-04-20"
        elif api_key:
            headers["x-api-key"] = api_key
        if effort:
            beta = "effort-2025-11-24"
            existing = headers.get("anthropic-beta")
            headers["anthropic-beta"] = f"{existing},{beta}" if existing else beta
        if fast_beta:
            # Anthropic's `speed` key is gated on its beta flag and is REFUSED
            # without it: measured 2026-09-04, the same body minus this header
            # answers `HTTP 400 "speed: Extra inputs are not permitted"`. The
            # caller therefore passes the header and writes the body key from
            # the one decision, so the two can never disagree.
            existing = headers.get("anthropic-beta")
            headers["anthropic-beta"] = f"{existing},{fast_beta}" if existing else fast_beta
        if context_management_beta:
            # Paired with ``body["context_management"]`` by the caller so the
            # beta header and body edit can never drift apart.
            existing = headers.get("anthropic-beta")
            headers["anthropic-beta"] = (
                f"{existing},{ANTHROPIC_CONTEXT_MANAGEMENT_BETA}"
                if existing
                else ANTHROPIC_CONTEXT_MANAGEMENT_BETA
            )
        if strict_tools_beta:
            # Paired with ``strict: true`` tool entries in ``body["tools"]`` by
            # the caller so header and wire schema can never drift apart.
            existing = headers.get("anthropic-beta")
            headers["anthropic-beta"] = (
                f"{existing},{ANTHROPIC_STRUCTURED_OUTPUTS_BETA}"
                if existing
                else ANTHROPIC_STRUCTURED_OUTPUTS_BETA
            )
        return headers

    # Anthropic caps cache_control markers per request; the harness keeps the
    # first 3 stable system blocks breakpointed and never exceeds the cap.
    MAX_CACHE_BREAKPOINTS = 4

    #: Anthropic gates OAuth (Claude Pro/Max subscription) credentials to Claude
    #: Code: a request whose FIRST system block is not this exact identity is
    #: refused. The refusal is an opaque ``HTTP 429 Error``, not a 401 or a 403,
    #: so it reads as rate limiting and sends the operator looking at their quota
    #: instead of at their request. Measured against the live endpoint with a
    #: valid subscription token and ``model: claude-opus-5``:
    #:
    #:     no system block          -> HTTP 429
    #:     ordinary system block    -> HTTP 429
    #:     this block first         -> HTTP 200
    #:
    #: API-key credentials are NOT gated and must not receive it — an identity
    #: line changes how the model answers, and paying customers did not ask to be
    #: told they are a CLI.
    CLAUDE_CODE_IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."

    #: Rough bytes-per-token for the byte-based context estimate in
    #: ``_cache_ttl_for``. English prose and JSON both sit near 4; the estimate
    #: only has to land on the right side of a 150k threshold, not be exact.
    _BYTES_PER_TOKEN_ESTIMATE = 4

    #: Token FLOOR counted per image in the byte-based context estimate in
    #: ``_cache_ttl_for``. The serialized body carries images as base64 in
    #: ``source.data``, so a naive ``len(json) / 4`` turns one ~1 MB screenshot
    #: into ~330k "tokens". Anthropic bills an image by its PIXEL AREA
    #: (``width × height / 750``, capped at ~1.15 megapixels), so a worst-case
    #: image is ~1.6k tokens no matter how many bytes its base64 spelling
    #: takes. A floor rather than a parse: media_type/size metadata is not
    #: reliably present on every path that builds an ``ImageContent``, and
    #: the estimate only has to land on the right side of the threshold.
    _IMAGE_TOKENS_ESTIMATE = 1_600

    @staticmethod
    def _estimate_context_tokens(body: dict[str, Any]) -> int:
        """Size the request for ``_cache_ttl_for``'s threshold comparison.

        Counts the serialized body's characters EXCEPT base64 image payloads,
        each of which contributes ``_IMAGE_TOKENS_ESTIMATE`` instead: bytes of
        base64 say nothing about the tokens a provider bills (see that
        constant), and leaving them in makes any first call, fork or resume
        carrying a screenshot flip to the 1h TTL on a ~1.6k-token image.
        Images are located by walking the body's shape — any dict with a
        ``source`` whose ``type`` is ``base64`` and whose ``data`` is a string
        — rather than by key position, because tool results nest them one
        level deeper than plain message content.
        """
        images = 0

        def _swap_out_images(value: Any) -> Any:
            nonlocal images
            if isinstance(value, dict):
                source = value.get("source")
                if (
                    isinstance(source, dict)
                    and source.get("type") == "base64"
                    and isinstance(source.get("data"), str)
                ):
                    images += 1
                    # The key stays so the shape (and key order) matches what
                    # gets serialized; only the counted payload shrinks.
                    return {**value, "source": {**source, "data": ""}}
                return {k: _swap_out_images(v) for k, v in value.items()}
            if isinstance(value, list):
                return [_swap_out_images(item) for item in value]
            return value

        # ``default=str`` guards against any non-JSON-native value a caller
        # slipped into the body; ``separators`` matches what httpx sends.
        serialized = json.dumps(_swap_out_images(body), default=str, separators=(",", ":"))
        return len(serialized) // AnthropicClient._BYTES_PER_TOKEN_ESTIMATE + (
            images * AnthropicClient._IMAGE_TOKENS_ESTIMATE
        )

    @staticmethod
    def _cache_control(ttl: str | None) -> dict[str, Any]:
        """One ``cache_control`` marker. ``ttl`` is ``"1h"`` or None (5m).

        The 5m marker deliberately omits the ``ttl`` key rather than spelling
        ``"5m"``: it is the exact shape every prior request sent, so a client
        below the threshold (or with the feature off) produces a byte-identical
        body to the one before this feature existed, and nothing about the
        default path has to be re-validated.
        """
        marker: dict[str, Any] = {"type": "ephemeral"}
        if ttl:
            marker["ttl"] = ttl
        return marker

    def _cache_ttl_for(
        self,
        request: ChatRequest,
        body: dict[str, Any],
        *,
        oauth: bool = False,
        account: str = "",
    ) -> str | None:
        """Pick the prompt-cache TTL for this request: ``"1h"`` or None (5m).

        The policy lives in ``providers/anthropic_cache_ttl.py`` (measured
        numbers, Claude Code parity, overage); this method feeds
        it the facts only the wire client has — whether the credential is a
        subscription (``oauth``), whose overage state applies (``account``),
        and the body to size when no hint exists:

        * subscription main thread, not in overage -> 1h at any size;
        * subagent turns -> 5m unless
          ``subagent_cache_ttl_1h_min_context_tokens`` opts them in by size;
        * auxiliary one-shots (compaction, naming, asides...) -> 5m;
        * API key, or a subscription drawing on overage -> the size threshold
          below for the main thread.

        The threshold rationale, kept for the API-key main thread it still
        governs. WHY: a 5m entry expires while a large session waits on a subagent, a
        scheduled wake, or the user, and its next call then rewrites the whole
        prefix at 1.25× base. Measured over 24h of this harness's own traffic:
        276 such rewrites of >150k contexts cost 89.5M write tokens (~112M
        base-equivalent), while ALL incremental writes on those contexts were
        14.7M tokens — which at the 1h rate (2× base instead of 1.25×) cost
        ~11M base-equivalent extra. Above the threshold the 1h TTL is a
        ~10:1 win; below it, small prefixes are cheap to rewrite and the 2×
        write rate on every turn would cost more than the expiries it avoids.

        CONSTRAINT (Anthropic, "Mixing different TTLs"): a 1h marker must
        appear BEFORE every 5m marker in the request, so a body cannot carry
        5m markers on the system blocks and 1h markers on the messages. The
        result of this method is therefore applied to EVERY marker in the
        request — system blocks and message breakpoints alike — never to a
        subset.

        No hysteresis is needed: a request whose TTL differs from the one
        that wrote the prefix still reads that prefix in full (measured live,
        PR #2985 review round 1), so crossing the threshold in either
        direction changes only the rate of NEW writes, never re-writes the
        cached prefix.

        Two size sources, in preference order:

        1. ``request.context_tokens_hint`` — the provider's OWN count from
           the session's previous call, stamped by ``SessionStreamFn``. It is
           exact for the prefix this request replays, and off only by the
           one new turn appended since.
        2. A byte estimate of the serialized body when no hint exists: a
           session's first call, a fork's first request, a one-shot errand
           with no usage history. The estimate (``_estimate_context_tokens``)
           excludes base64 image payloads — Anthropic bills an image by pixel
           area, not bytes — but is otherwise coarse; it only has to land on
           the right side of a 150k threshold, and the hint replaces it from
           the second call on. Without the fallback a resumed 400k session
           would send its first (and most expensive) request at 5m.
        """
        from local_operator.providers import anthropic_cache_ttl as policy

        def size() -> int:
            hint = request.context_tokens_hint
            return hint if hint is not None else self._estimate_context_tokens(body)

        role = request.cache_role or policy.cache_role(request.purpose, delegated=False)
        return policy.decide_cache_ttl(
            role=role,  # type: ignore[arg-type]  # validated by the producer
            subscription=oauth,
            overage=oauth and policy.overage_active(account),
            main_min_context_tokens=self._cache_ttl_1h_min_context_tokens,
            subagent_min_context_tokens=self._subagent_cache_ttl_1h_min_context_tokens,
            context_size=size,
            after_long_call=request.cache_after_long_call,
            automation=request.cache_automation,
            after_long_gap=request.cache_after_long_gap,
        )

    @classmethod
    def _system_blocks(
        cls,
        blocks: Sequence[str],
        *,
        ttl: str | None = None,
        frozen: bool = False,
        stable_head: int = 0,
    ) -> list[dict[str, Any]]:
        """System blocks → Anthropic ``system`` array with cache breakpoints.

        When ``frozen=True`` (explicitly signalled by ``Session`` when its
        prefix epoch freezes every system block including ``env``, ``<skills/>``
        and any ``OutputContract``), emit marker-free entries for
        ``blocks[:-1]`` and ONE ``cache_control`` marker on ``rendered[-1]``.
        That caches ``tools + system[0..N]`` in a single breakpoint instead of
        spending 2-3 slots on the head and leaving trailing frozen blocks
        uncached across turns/sessions.

        When ``frozen=False`` (standalone callers whose trailing blocks may
        change per call), preserve the existing policy: every block except the
        last two gets an ephemeral breakpoint, CAPPED at
        ``MAX_CACHE_BREAKPOINTS`` (Anthropic rejects >4 markers).

        ``stable_head`` (frozen only) counts the leading blocks that are
        identical across sessions — the OAuth identity block, persona and tool
        inventory, ending right before the env block (date, cwd). When it ends
        strictly before ``rendered[-1]`` a SECOND marker goes on
        ``rendered[stable_head - 1]``. WHY: the tail marker alone caches a
        prefix that includes the env block, so a new session or subagent in
        another cwd or on another day could never read the tools+persona bytes
        another session just wrote; with the head marker it reads them. The
        tail marker is kept: it still caches the whole frozen system for this
        session's later turns. The head marker is the first system marker
        ``_message_cache_breakpoints`` sheds when the 4-marker cap binds.

        ``ttl`` is the request-wide TTL from ``_cache_ttl_for``; every marker
        placed here carries it, because a 1h marker may not follow a 5m one.
        """
        rendered: list[dict[str, Any]] = []
        if frozen:
            for block in blocks:
                rendered.append({"type": "text", "text": block})
            if 0 < stable_head < len(rendered):
                rendered[stable_head - 1]["cache_control"] = cls._cache_control(ttl)
            if rendered:
                rendered[-1]["cache_control"] = cls._cache_control(ttl)
            return rendered
        stable_count = min(cls.MAX_CACHE_BREAKPOINTS, max(0, len(blocks) - 2))
        for index, block in enumerate(blocks):
            entry: dict[str, Any] = {"type": "text", "text": block}
            if index < stable_count:
                entry["cache_control"] = cls._cache_control(ttl)
            rendered.append(entry)
        return rendered

    @staticmethod
    def _render_message_blocks(
        message: Message,
        document_form_: DocumentForm | None = None,
        document_budget_: DocumentBudget | None = None,
        document_text_cap_: int | None = None,
        *,
        split_reusable_prefix: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Render one message's content blocks for the Anthropic wire.

        When ``split_reusable_prefix=True``, the first ordinary
        :class:`TextContent` block that matches :func:`_split_reusable_prefix`
        is replaced IN PLACE by two rendered text blocks ``[prefix, suffix]``
        and the ``prefix`` dict is returned as the cache-breakpoint target.
        The stored :class:`Message` is never mutated, and non-text / document
        fallback blocks are never split.

        An empty or whitespace-only text block is DROPPED, never shipped:
        Anthropic refuses the whole request with "messages: text content
        blocks must be non-empty", so one such block fails every turn that
        replays the message — and a message in history is replayed on every
        later turn of the session. This is the render-side half of #2460;
        #448 fixed the same 400 for assistant tool-only turns by not writing
        the block in the first place. Repairing it HERE rather than in the
        transcript is deliberate, for the reason ``_is_empty_assistant``
        documents one layer down: rows are already stored on disk holding the
        empty block (an image-only send persisted ``[{}, {attachment...}]``),
        and a render-side drop recovers those sessions without a hand-edited
        transcript.

        Whitespace counts as empty because a blank block is refused exactly
        like an empty one and carries nothing a model can read.
        """
        blocks: list[dict[str, Any]] = []
        static_prefix_block: dict[str, Any] | None = None
        for block in message.content:
            if isinstance(block, TextContent):
                if not block.text.strip():
                    continue
                if split_reusable_prefix and static_prefix_block is None:
                    split = _split_reusable_prefix(block.text)
                    if split is not None:
                        prefix, suffix = split
                        static_prefix_block = {"type": "text", "text": prefix}
                        blocks.append(static_prefix_block)
                        blocks.append({"type": "text", "text": suffix})
                        continue
                blocks.append({"type": "text", "text": block.text})
            elif isinstance(block, ImageContent):
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": block.mime_type,
                            "data": block.data,
                        },
                    }
                )
            elif isinstance(block, DocumentContent):
                # Native ``document`` block on the messages API; anything not
                # eligible (a non-PDF, an over-limit file, a model row that
                # does not exist) becomes extracted text here, so the model
                # always has SOMETHING to read (contract §3).
                if document_native_ok(block, document_form_, budget=document_budget_):
                    blocks.append(
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": block.data,
                            },
                        }
                    )
                else:
                    blocks.append(
                        {"type": "text", "text": fallback_document_text(block, document_text_cap_)}
                    )
            elif isinstance(block, AudioContent):
                # No audio input on this wire — the spec's capability flag for
                # every Anthropic model stays false, so reaching here means a
                # bypass. Refuse loudly: a dropped recording would leave the
                # message the user watched leave as text alone, silently.
                raise WireCannotCarryAudio(
                    "The Anthropic messages API cannot carry audio input; "
                    "route the recording through speech-to-text instead."
                )
        return blocks, static_prefix_block

    @staticmethod
    def _message_blocks(
        message: Message,
        document_form_: DocumentForm | None = None,
        document_budget_: DocumentBudget | None = None,
        document_text_cap_: int | None = None,
    ) -> list[dict[str, Any]]:
        """Render one message's content blocks for the Anthropic wire."""
        blocks, _ = AnthropicClient._render_message_blocks(
            message, document_form_, document_budget_, document_text_cap_
        )
        return blocks

    @staticmethod
    def _tool_result_blocks(
        message: Message,
        document_form_: DocumentForm | None = None,
        document_budget_: DocumentBudget | None = None,
        document_text_cap_: int | None = None,
    ) -> list[dict[str, Any]]:
        """Render a tool result's content as Anthropic blocks.

        Uses the message's content blocks (never ``message.text``) so
        image-only results survive; an empty result is backfilled because
        Anthropic 400s on empty ``tool_result`` content.

        When ``message.is_error`` is true, Anthropic's ``/v1/messages`` schema
        strictly requires EVERY block in ``tool_result.content`` to have
        ``type == "text"`` (HTTP 400: ``all content must be type 'text' if
        'is_error' is true``). Defense-in-depth guard: disable native PDF
        promotion (preserving extracted text without consuming document budget)
        and coerce any remaining non-text blocks (e.g. ``image`` or ``document``)
        into a concise text note so no tool can ever trigger this 400, while
        leaving ``is_error=False`` multimodal results untouched.
        """
        effective_doc_form = None if message.is_error else document_form_
        effective_doc_budget = None if message.is_error else document_budget_
        blocks = AnthropicClient._message_blocks(
            message, effective_doc_form, effective_doc_budget, document_text_cap_
        )
        if message.is_error:
            sanitized: list[dict[str, Any]] = []
            omitted_non_text = 0
            for block in blocks:
                if block.get("type") == "text":
                    if str(block.get("text") or "").strip():
                        sanitized.append(block)
                else:
                    omitted_non_text += 1
            if omitted_non_text:
                noun = "block" if omitted_non_text == 1 else "blocks"
                note = f"[omitted {omitted_non_text} non-text {noun} on error tool_result]"
                sanitized.append({"type": "text", "text": note})
            blocks = sanitized
        if not blocks:
            return [{"type": "text", "text": EMPTY_TOOL_RESULT_TEXT}]
        return blocks

    def _message_cache_breakpoints(
        self,
        messages: list[dict[str, Any]],
        body: dict[str, Any],
        *,
        ttl: str | None = None,
        frozen_block: dict[str, Any] | None = None,
        static_prefix_block: dict[str, Any] | None = None,
        ephemeral_indices: Collection[int] | None = None,
        system_head_marker: int | None = None,
    ) -> None:
        """Place cache_control on the conversation, not just the system head.

        Anthropic caches the prefix ending at each marker; system-only
        markers stop the cached prefix before the first message, so the
        growing conversation (every tool result, every assistant turn) is
        re-processed at full price on every request. Mark the last content
        block of the final persistent message (skipping trailing ephemeral
        frames such as ``PendingTurn``'s body frame so the cache entry
        survives once the frame disappears) and the settled boundary -- the
        message immediately before the newest frame -- so the second
        breakpoint's block survives the frame re-renders that long screenshot
        sessions perform (see ``_settled_cache_target_with_index`` for the
        measured cost of the older placement). When an image sits deep in
        history and ``prev_user`` is strictly AFTER the settled message, BOTH
        ``settled`` and ``prev_user`` are marked so a tail miss does not
        collapse 200k tokens back to an old screenshot. With no usable frame
        in the history the previous persistent user turn is marked instead,
        the historical layout for text-only sessions.

        Centralized budget (``MAX_CACHE_BREAKPOINTS`` = 4 across ``system`` +
        ``messages``, deduplicated by object identity):
          1. Persistent rolling tail (``tail_msg["content"][-1]``)
          2. Settled / Saver ``frozen_block``
          3. ``static_prefix_block`` (render-only split of a reusable preamble
             on the first persistent user message)
          4. System breakpoints (preserving at least one system marker when
             present — notably the single frozen ``system[-1]`` marker — while
             dropping surplus trailing legacy system markers first)
          5. ``prev_user`` fallback (omitted if adding it would exceed 4 or
             force evicting the last remaining system marker)

        ``ttl`` must be the SAME value the system markers were rendered with:
        Anthropic rejects a 1h marker that follows a 5m one, and the message
        markers always follow the system ones.

        ``frozen_block`` is the last rendered block of a Radient Saver prefix
        (``ChatRequest.frozen_prefix_messages``, contract §4). When present it
        REPLACES the settled/previous-user heuristic as the second marker: the
        epochs are byte-stable until the chain advances, so a marker there is a
        cache entry the next turn reads in full. System markers and the budget
        are unchanged.

        ``system_head_marker`` is the index of the cross-session head marker
        ``_system_blocks`` placed before the env block (frozen epochs only).
        It is the LOWEST-priority marker in the request and is dropped before
        any other system or message marker when the cap binds: within one
        session the tail marker already covers the whole frozen system, so
        losing the head costs only cross-session reuse on that one request,
        whereas losing the tail or a message marker re-bills this session's
        own prefix.
        """
        system = body.get("system") or []
        system_markers = [i for i, entry in enumerate(system) if "cache_control" in entry]
        if system_head_marker is not None and system_head_marker in system_markers:
            # Keep-priority order: the head marker moves to the end so the
            # budget trim below sheds it first; the rest keep their
            # historical earliest-first priority. Rebuilt rather than
            # mutated in place: ``test_no_session_deletion`` flags any
            # ``.remove(x)`` on a non-literal receiver as a possible disk
            # removal, and an in-memory index list must not need an exemption.
            system_markers = [i for i in system_markers if i != system_head_marker] + [
                system_head_marker
            ]
        ephemeral = ephemeral_indices if ephemeral_indices is not None else frozenset()
        message_targets: list[dict[str, Any]] = []
        # 1. Persistent rolling tail: skip trailing ephemeral frames so the
        #    cache entry survives once the frame disappears.
        tail_msg: dict[str, Any] | None = None
        for idx in range(len(messages) - 1, -1, -1):
            if idx not in ephemeral:
                tail_msg = messages[idx]
                break
        if tail_msg is None and messages:
            tail_msg = messages[-1]
        if tail_msg is not None:
            if isinstance(tail_msg.get("content"), list) and tail_msg["content"]:
                tail_block = tail_msg["content"][-1]
                if isinstance(tail_block, dict):
                    message_targets.append(tail_block)

        settled_pair = _settled_cache_target_with_index(messages, ("image",))
        user_indices = [
            i for i, m in enumerate(messages) if m.get("role") == "user" and i not in ephemeral
        ]
        prev_user_idx = user_indices[-2] if len(user_indices) >= 2 else None
        prev_user_block: dict[str, Any] | None = None
        if prev_user_idx is not None:
            prev_user = messages[prev_user_idx]
            if isinstance(prev_user.get("content"), list) and prev_user["content"]:
                candidate = prev_user["content"][-1]
                if isinstance(candidate, dict):
                    prev_user_block = candidate

        # 2. Settled / Saver frozen_block.
        allow_prev_user = False
        if frozen_block is not None:
            if not _targets_cover(message_targets, frozen_block):
                message_targets.append(frozen_block)
        elif settled_pair is not None:
            settled_idx, settled_block = settled_pair
            if not _targets_cover(message_targets, settled_block):
                message_targets.append(settled_block)
            if prev_user_idx is not None and prev_user_idx > settled_idx:
                allow_prev_user = True
        else:
            # Second-to-last persistent USER turn keeps the previous request's prefix warm.
            allow_prev_user = True

        # 3. Render-only static prefix block on the first persistent user turn.
        if static_prefix_block is not None:
            if not _targets_cover(message_targets, static_prefix_block):
                message_targets.append(static_prefix_block)

        # 5. prev_user fallback — lower priority than the last remaining system
        #    marker (priority 4), so omit it if adding it would exceed the cap
        #    or force dropping the sole remaining system breakpoint.
        min_system_markers = 1 if system_markers else 0
        if (
            allow_prev_user
            and prev_user_block is not None
            and not _targets_cover(message_targets, prev_user_block)
            and len(message_targets) + 1 + min_system_markers <= self.MAX_CACHE_BREAKPOINTS
        ):
            message_targets.append(prev_user_block)

        if len(message_targets) > self.MAX_CACHE_BREAKPOINTS:
            message_targets = message_targets[: self.MAX_CACHE_BREAKPOINTS]
        if not message_targets:
            return
        budget = max(0, self.MAX_CACHE_BREAKPOINTS - len(message_targets))
        # Drop the lowest-value system breakpoints (the cross-session head
        # marker first, then the last stable blocks) until system + message
        # markers fit the cap.
        for index in system_markers[budget:]:
            system[index].pop("cache_control", None)
        for block in message_targets:
            if isinstance(block, dict):
                block["cache_control"] = self._cache_control(ttl)

    def account_cache_endpoint_mode(
        self, request: ChatRequest, oauth_access: "OAuthAccess | None" = None
    ) -> str | None:
        return "anthropic:messages" if self._base_url == ANTHROPIC_API_URL else None

    def _rejects_assistant_prefill(self, model: ModelSpec) -> bool:
        return (
            self._base_url == ANTHROPIC_API_URL
            and model.provider in ("anthropic", "anthropic-key")
            and _claude_rejects_assistant_prefill(model.model_id)
        )

    def _render_message_rows(
        self,
        request: ChatRequest,
        scope: str | None,
        *,
        can_continue: bool,
        unsafe_from: int | None = None,
        recover_anchors: bool = True,
    ) -> _AnthropicRenderedMessages:
        # Request-time document policy for THIS wire (contract amendment 6).
        # The row is the Anthropic document-input form; a model reached through
        # this client on another provider id gets no row and therefore the
        # fallback, which is the table's default.
        doc_form = document_form(
            request.model.provider,
            "anthropic-messages",
            supports_images=request.model.supports_images,
            context_window=request.model.context_window,
            model_id=request.model.model_id,
        )
        doc_budget = document_budget_for_request(doc_form, request)
        doc_text_cap = document_text_cap(request.model.context_window)
        messages: list[dict[str, Any]] = []
        wire_messages = _without_unrenderable_tool_calls(request.wire_messages())
        # The inline-UI replay floor: native signed thinking may replay only at
        # or after the floor message (the turn the latched head row first rode).
        # Earlier blocks were signed WITHOUT that row; replaying them under it
        # rewrites their prefix (HTTP 400). The floor only matters when the
        # request actually carries the head hint; without it there is no head
        # row to protect. A floor message that is GONE (compaction summarized
        # it away once its cut passed it, keeping its signed tail verbatim)
        # means every remaining message is at or after the floor: index 0.
        # Defaulting to ``len(wire_messages)`` would drop native replay for
        # the whole request, stripping the in-flight tool turn's thinking and
        # 400ing a thinking-on request.
        floor_index: int | None = None
        if request.native_replay_floor is not None and request.inline_ui_hint is not None:
            floor_index = next(
                (
                    index
                    for index, message in enumerate(wire_messages)
                    if getattr(message, "id", None) == request.native_replay_floor
                ),
                0,
            )
        recovery_claims: dict[str, int] = {}
        if can_continue and recover_anchors:
            for position, message in enumerate(wire_messages):
                if unsafe_from is not None and position >= unsafe_from:
                    break
                if floor_index is not None and position < floor_index:
                    continue
                replay = (message.provider_payload or {}).get("native_replay")
                if (
                    not isinstance(replay, dict)
                    or not isinstance(replay.get(_CONTINUATION_PORTABLE_PREFIX), str)
                    or not isinstance(expected := replay.get(_CONTINUATION_AFTER), list)
                    or not _anthropic_native_blocks(message, request.model, self._base_url, scope)
                    or not self._witnessed_native_replay(message, request.model)
                ):
                    continue
                for anchor in expected:
                    if isinstance(anchor, str):
                        recovery_claims.setdefault(anchor, position)
        foreign_calls: dict[int, list[dict[str, Any]]] = {}
        # Radient Saver (contract §4): the rendered block that ENDS the frozen
        # prefix. The rendered list is not 1:1 with the request (tool rows merge
        # into one user message, empty turns drop), so the block is captured as
        # it is rendered rather than located by index afterwards.
        epoch_ids = _frozen_prefix_ids(request)
        epoch_block: dict[str, Any] | None = None
        ephemeral_indices: set[int] = set()
        seen_first_persistent_user = False
        static_prefix_block: dict[str, Any] | None = None
        continuation_ids: list[str] = []
        checkpoints: list[tuple[int, int, str, bool]] = []
        last_assistant_id: str | None = None
        unverified_from: int | None = None
        native_rows: dict[int, Message] = {}
        prefix_mismatch = False
        for position, message in enumerate(wire_messages):
            # Anthropic 400s on an assistant message whose content array is
            # empty, which is exactly what an errored/aborted model turn
            # replays as. Same drop as the OpenAI paths; see
            # `_is_empty_assistant`.
            if _is_empty_assistant(message):
                continue
            # Identify the FIRST original persistent user message BEFORE
            # tool-result/user coalescing so a leading or merged tool_result
            # never shifts or masks the initial user prompt's static preamble.
            is_first_persistent_user = (
                not seen_first_persistent_user
                and message.role == "user"
                and not getattr(message, "_ephemeral", False)
            )
            if is_first_persistent_user:
                seen_first_persistent_user = True
            native = (
                _anthropic_native_blocks(message, request.model, self._base_url, scope)
                if floor_index is None or position >= floor_index
                else None
            )
            if (
                native is None
                and message.role == "assistant"
                and last_assistant_id is not None
                and (claim := recovery_claims.get(last_assistant_id)) is not None
                and claim > position
            ):
                # The next assistant lost its envelope, but a later witnessed
                # turn still names this boundary. The candidate row can only
                # be sent after a checkpoint confirms the resulting prefix.
                ephemeral_indices.add(len(messages))
                messages.append(_anthropic_continuation_row())
                continuation_ids.append(last_assistant_id)
                unverified_from = claim if unverified_from is None else min(claim, unverified_from)
            if native is not None:
                original_native = native
                replay = (message.provider_payload or {}).get("native_replay", {})
                if _CONTINUATION_AFTER in replay or _CONTINUATION_PREFIX in replay:
                    expected = replay.get(_CONTINUATION_AFTER)
                    portable_digest = (
                        replay.get(_CONTINUATION_PORTABLE_PREFIX)
                        if self._witnessed_native_replay(message, request.model)
                        else None
                    )
                    portable = isinstance(portable_digest, str)
                    digest = portable_digest if portable else replay.get(_CONTINUATION_PREFIX)
                    if (
                        not can_continue
                        or not isinstance(digest, str)
                        or (unsafe_from is not None and position >= unsafe_from)
                    ):
                        native = None
                    elif expected == continuation_ids and continuation_ids:
                        checkpoints.append((len(messages), position, digest, portable))
                        if portable:
                            unverified_from = None
                    elif last_assistant_id and expected == [*continuation_ids, last_assistant_id]:
                        # Reconstruct provisionally; only the rendered prefix
                        # after result grouping/ID aliasing can validate it.
                        ephemeral_indices.add(len(messages))
                        messages.append(_anthropic_continuation_row())
                        continuation_ids.append(last_assistant_id)
                        checkpoints.append((len(messages), position, digest, portable))
                        if portable:
                            unverified_from = None
                    else:
                        native = None
                elif continuation_ids:
                    # A legacy block was not generated with these extra rows.
                    native = None
                if native is None:
                    prefix_mismatch = True
                    if self._witnessed_native_replay(message, request.model):
                        # A rejected continuation cannot carry its signatures,
                        # but its already validated visible wire blocks can.
                        portable_blocks = [
                            block
                            for block in original_native
                            if block["type"] not in ("thinking", "redacted_thinking")
                        ]
                        native = portable_blocks or None
            if native is not None:
                # The model's own content array, thinking first and in its
                # original order. Per-block copies because the cache-breakpoint
                # pass below writes ``cache_control`` into rendered blocks IN
                # PLACE, and the stored payload must stay byte-identical for
                # every later request (and on disk).
                native_rows[len(messages)] = message
                messages.append({"role": "assistant", "content": [dict(b) for b in native]})
                if getattr(message, "_ephemeral", False):
                    ephemeral_indices.add(len(messages) - 1)
            elif message.role == "assistant" and message.tool_calls:
                content = self._message_blocks(message, doc_form, doc_budget, doc_text_cap)
                for call in message.tool_calls:
                    block = {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": _replayable_tool_arguments(call),
                    }
                    content.append(block)
                    if call.id and not _ANTHROPIC_TOOL_ID.fullmatch(call.id):
                        foreign_calls.setdefault(len(messages), []).append(block)
                messages.append({"role": "assistant", "content": content})
                if getattr(message, "_ephemeral", False):
                    ephemeral_indices.add(len(messages) - 1)
            elif message.role == "tool":
                # Anthropic groups tool results under one user message.
                content = [
                    {
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id or "",
                        "content": self._tool_result_blocks(
                            message, doc_form, doc_budget, doc_text_cap
                        ),
                        **({"is_error": True} if message.is_error else {}),
                    }
                ]
                is_ephemeral_tool = bool(getattr(message, "_ephemeral", False))
                if (
                    messages
                    and messages[-1]["role"] == "user"
                    and isinstance(messages[-1]["content"], list)
                ):
                    messages[-1]["content"].extend(content)
                    if not is_ephemeral_tool:
                        ephemeral_indices.discard(len(messages) - 1)
                else:
                    messages.append({"role": "user", "content": content})
                    if is_ephemeral_tool:
                        ephemeral_indices.add(len(messages) - 1)
            else:
                if is_first_persistent_user and request.cache_markers == "auto":
                    blocks, static_prefix_block = self._render_message_blocks(
                        message,
                        doc_form,
                        doc_budget,
                        doc_text_cap,
                        split_reusable_prefix=True,
                    )
                else:
                    blocks = self._message_blocks(message, doc_form, doc_budget, doc_text_cap)
                if not blocks:
                    # Every block was blank, so there is no content left to
                    # send — but the message still OCCUPIES A ROLE, and that is
                    # why this is a backfill rather than the ``continue`` an
                    # empty assistant turn gets. Dropping the message changes
                    # the role sequence the provider sees: a blank final user
                    # turn removed leaves a trailing assistant turn, which
                    # newer Claude models read as a PREFILL and refuse, and a
                    # blank leading one removed opens the body with
                    # ``assistant`` ("first message must use the user role").
                    # The placeholder removes the blank block the provider
                    # refuses while leaving the order intact; see
                    # ``EMPTY_USER_TEXT`` for why backfilling beats skipping
                    # here, and ``_is_empty_assistant`` for the assistant case
                    # where skipping is the right answer.
                    blocks = [{"type": "text", "text": EMPTY_USER_TEXT}]
                messages.append({"role": message.role, "content": blocks})
                if getattr(message, "_ephemeral", False):
                    ephemeral_indices.add(len(messages) - 1)
            if message.id in epoch_ids:
                epoch_block = _last_block(messages)
            last_assistant_id = message.id if message.role == "assistant" else None

        _alias_anthropic_tool_ids(messages, foreign_calls)
        return _AnthropicRenderedMessages(
            messages,
            continuation_ids,
            checkpoints,
            unverified_from,
            last_assistant_id,
            epoch_block,
            static_prefix_block,
            ephemeral_indices,
            native_rows,
            prefix_mismatch,
        )

    def _build_body(
        self,
        request: ChatRequest,
        *,
        oauth: bool = False,
        account: str = "",
        scope: str | None = None,
        continuation_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        blocks = list(request.system_blocks)
        if oauth:
            # The API requires the Claude Code identity first. It is constant
            # and therefore also the first section of the signed/cache head.
            blocks.insert(0, self.CLAUDE_CODE_IDENTITY)
        system = [{"type": "text", "text": block} for block in blocks]
        hint_row = (
            {"role": "user", "content": [{"type": "text", "text": request.inline_ui_hint}]}
            if request.inline_ui_hint is not None
            else None
        )
        hint_at_head = hint_row is not None and thinking_binds_prefix(request.model)
        can_continue = self._rejects_assistant_prefill(request.model)
        head = hint_row if hint_at_head else None

        def first_unproved(rendered: _AnthropicRenderedMessages) -> int | None:
            # Independently validate the rendered wire after grouping results
            # and aliasing IDs, including every provisionally restored row.
            rows = [head, *rendered.rows] if head is not None else rendered.rows
            prefixes: dict[bool, _AnthropicWirePrefix] = {}
            cutoff = rendered.unverified_from
            for offset, position, expected, portable in rendered.checkpoints:
                if cutoff is not None and position >= cutoff:
                    break
                if portable not in prefixes:
                    prefixes[portable] = _AnthropicWirePrefix(system, portable=portable)
                if prefixes[portable].through(rows, offset + int(head is not None)) != expected:
                    return position
            return cutoff

        rendered = self._render_message_rows(request, scope, can_continue=can_continue)
        if (cutoff := first_unproved(rendered)) is not None:
            rendered = self._render_message_rows(
                request, scope, can_continue=can_continue, unsafe_from=cutoff
            )
            if first_unproved(rendered) is not None:
                # A failed later claim can also change an earlier provisional
                # prefix. Fall back to adjacent, directly evidenced markers;
                # the classic cutoff cannot change any prefix before itself.
                rendered = self._render_message_rows(
                    request, scope, can_continue=can_continue, recover_anchors=False
                )
                if (cutoff := first_unproved(rendered)) is not None:
                    rendered = self._render_message_rows(
                        request,
                        scope,
                        can_continue=can_continue,
                        unsafe_from=cutoff,
                        recover_anchors=False,
                    )
        messages = rendered.rows
        # Inspect the final rendered role, not the saved tail: blank assistants
        # and invalid tool pairs may already be gone. Valid results are user
        # rows on this wire; a tail discovery hint is already a user row too.
        tail_anchor = (
            rendered.last_assistant_id
            if rendered.last_assistant_id is not None
            and (hint_row is None or hint_at_head)
            and can_continue
            else None
        )
        if tail_anchor is not None:
            rendered.continuation_ids.append(tail_anchor)
        if continuation_ids is not None:
            continuation_ids.extend(rendered.continuation_ids)

        body: dict[str, Any] = {
            "model": request.model.model_id,
            "stream": True,
            "messages": messages,
            "max_tokens": 0,  # Bound after the complete prefix is rendered, below.
        }
        # Rendered marker-free first: the TTL every marker will carry is
        # decided once messages, tools and system text are ALL in the body, so
        # the byte-estimate fallback sees everything the provider will count.
        # See ``_cache_ttl_for`` for why one value applies to every marker.
        if system:
            body["system"] = system
        if request.tools:
            base_tools = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters or {"type": "object", "properties": {}},
                }
                for tool in request.tools
            ]
            if _supports_anthropic_strict_tools(request.model, self._base_url):
                # Grammar-constrain only enum-bearing tools (prioritizing MCP
                # and verdict schemas) to eliminate enum hallucinations without
                # triggering combined CFG grammar-size errors on enum-free tools.
                enum_indices = [
                    idx
                    for idx, entry in enumerate(base_tools)
                    if _schema_has_string_enum(entry["input_schema"])
                ]
                enum_indices.sort(
                    key=lambda idx: (
                        (
                            0
                            if (
                                str(base_tools[idx]["name"]).startswith("mcp__")
                                or base_tools[idx]["name"] == "submit_verdict"
                            )
                            else 1
                        ),
                        idx,
                    )
                )
                strict_count = 0
                strict_props = 0
                strict_optional_props = 0
                for idx in enum_indices:
                    if strict_count >= _ANTHROPIC_STRICT_MAX_TOOLS:
                        break
                    converted = _strictify_anthropic_tool_schema(base_tools[idx]["input_schema"])
                    if converted is None:
                        continue
                    strict_schema, prop_count = converted
                    opt_count = _count_schema_optional_properties(strict_schema)
                    if strict_props + prop_count > _ANTHROPIC_STRICT_MAX_TOTAL_PROPERTIES:
                        continue
                    if (
                        strict_optional_props + opt_count
                        > _ANTHROPIC_STRICT_MAX_TOTAL_OPTIONAL_PROPERTIES
                    ):
                        continue
                    base_tools[idx]["input_schema"] = strict_schema
                    base_tools[idx]["strict"] = True
                    strict_count += 1
                    strict_props += prop_count
                    strict_optional_props += opt_count
            body["tools"] = base_tools
        # Resolve any transport-specific prefix binding before both output
        # sizing and cache decoration. These passes must see the actual blocks
        # that will go out, and the prefix proof excludes only cache markers.
        native_rows = rendered.native_rows
        if hint_at_head and hint_row is not None and native_rows:
            # The eventual head is part of every signature's prefix. Project
            # it here without moving upstream's cache targets or TTL estimate.
            body["messages"] = [hint_row, *messages]
            native_rows = {row + 1: message for row, message in native_rows.items()}
        exact_checkpoints = {
            offset + int(head is not None): expected
            for offset, _, expected, portable in rendered.checkpoints
            if not portable
        }
        selected = self._select_native_replay(request, body, native_rows, scope, exact_checkpoints)
        body["messages"] = messages
        if selected is None and rendered.prefix_mismatch:
            native_by_id = {
                message.id: messages[row]["content"]
                for row, message in rendered.native_rows.items()
            }
            selected = [native_by_id.get(message.id) for message in request.messages]
        request = bind_native_context(
            request,
            self._base_url,
            _ANTHROPIC_NATIVE_PROTOCOL,
            scope,
            _estimate_slope(request.model),
            replay_floor=request.native_replay_floor,
            extra_native_tokens=_inline_ui_hint_tokens(request)
            + (
                len(rendered.continuation_ids) * _continuation_tokens()
                if rendered.continuation_ids
                else 0
            ),
            selected_native=selected,
        )
        body["max_tokens"] = _effective_max_tokens(request)
        ttl = self._cache_ttl_for(request, body, oauth=oauth, account=account)
        if request.cache_markers != "auto":
            # One-shot auxiliary calls (see ``ChatRequest.cache_markers``):
            # "none" leaves the marker-free render above as it is; "system"
            # caches only the static head (e.g. the guardrail judge's fixed
            # prompt, re-sent within the TTL), never the unique user turn.
            system_rows = body.get("system")
            if request.cache_markers == "system" and isinstance(system_rows, list) and system_rows:
                system_rows[-1]["cache_control"] = self._cache_control(ttl)
        else:
            # The OAuth identity block is a constant prepended to EVERY OAuth
            # request, so it belongs to the session-agnostic head too.
            stable_head = request.system_stable_head_blocks
            if stable_head and oauth:
                stable_head += 1
            head_marker = (
                stable_head - 1
                if request.system_blocks_frozen and 0 < stable_head < len(blocks)
                else None
            )
            if blocks:
                body["system"] = self._system_blocks(
                    blocks,
                    ttl=ttl,
                    frozen=request.system_blocks_frozen,
                    stable_head=stable_head,
                )
            # System-only breakpoints stop the cached prefix before the first
            # message: the entire growing conversation would be re-processed at
            # full price on every request. Mark the last content block of the
            # final message and the settled boundary (the message before the
            # newest frame; the previous user turn when there is none) so the
            # second breakpoint's block survives frame re-renders, within
            # MAX_CACHE_BREAKPOINTS by dropping the lowest-value system
            # breakpoint.
            self._message_cache_breakpoints(
                messages,
                body,
                ttl=ttl,
                frozen_block=rendered.epoch_block,
                static_prefix_block=rendered.static_prefix_block,
                ephemeral_indices=rendered.ephemeral_indices,
                system_head_marker=head_marker,
            )
        if tail_anchor is not None:
            # New suffix, after all cache breakpoints: the existing prefix is
            # still the one to warm, not this transport-only context.
            messages.append(_anthropic_continuation_row())
        # The discovery hint is request-only: it is never stored, so the next
        # request's history cannot contain it where this one put it. WHERE it
        # rides therefore decides whether earlier turns stay byte-stable.
        if hint_row is not None:
            if hint_at_head:
                # Thinking is on (same rule as ``_reasoning_effort``, which
                # writes ``body["thinking"]`` below), so signed thinking blocks
                # get replayed. Sonnet/Opus/Haiku 5.5 bind each block to ALL
                # content before it: a tail hint sits right before the block the
                # model produces next, then vanishes from the following request
                # ("Content that preceded this block when it was created is
                # missing", HTTP 400, every 2nd tool call since v0.113.0). Pin it
                # at the HEAD instead, so every replayed block sees the prefix it
                # was created with. Consecutive user rows are accepted (the API
                # joins them into one turn); cache markers were placed on block
                # dicts above, so prepending moves none.
                # CONSTRAINT: the head row must NEVER change within a
                # conversation. Adding, dropping or editing it shifts the prefix
                # of every signed block already in history: a signature
                # rejection (400) AND a miss of the whole message-level cache,
                # since the row sits before every message breakpoint. This
                # builder cannot enforce that alone (the hint is decided per
                # request), so the session latches it per conversation and
                # sends the same bytes on every Anthropic thinking request,
                # asides included (``Session._inline_ui_head_hint``).
                messages.insert(0, hint_row)
            else:
                # No thinking, so there is no signature to break. Keep the
                # suffix past every cache point, so the cached prefix and the
                # user/tool-result row before it stay byte-identical.
                messages.append(hint_row)
        if request.tools:
            # Safe default: unmapped values fall back to auto (PR-22).
            #
            # ``none`` is DELIBERATELY sent as ``auto`` on this wire, and only
            # here. Anthropic's cache hierarchy is tools -> system -> messages,
            # and per the prompt-caching docs ("What invalidates the cache")
            # ``tool_choice`` is rendered into the MESSAGES level: a request
            # whose ``tool_choice`` differs from the one that wrote the prefix
            # keeps the tools+system head warm and re-writes every message
            # block. The callers that send a non-empty tool list with
            # ``tool_choice="none"`` — ``Session.complete_aside`` (``/btw`` and
            # the ``/loop`` judge) and ``Session.advise_compaction`` — exist to
            # ride the working turn's cached prefix, and the turn sends
            # ``{"type": "auto"}``.
            #
            # This mapping is hygiene, not a measured saving. Measured live
            # (``scripts/measure_aside_tool_choice_cache.py``, result in
            # ``docs/evidence/compaction-advisor/aside-tool-choice-measurement.txt``):
            # a ~37k-token aside sent with ``none`` read the turn's FULL prefix
            # and wrote only its appended question, identical to ``auto`` — no
            # cache break reproduced on either model tried. The fleet's
            # head-only-hit signature that first pointed here was root-caused
            # elsewhere: per-account cache isolation when the quota preflight
            # moved a session between OAuth accounts under a reserve verdict
            # (PR #537). ``auto`` is kept because it makes the aside body
            # byte-identical to the turn's request, which is the only shape the
            # invalidation rule is guaranteed not to bite, and nothing about an
            # aside changes the tool surface the turn declared.
            #
            # The "reads the turn, calls nothing" contract those callers promise
            # is therefore NOT enforced on the wire for Anthropic. It is
            # enforced by the callers: both consume only ``StreamTextDelta`` /
            # ``StreamUsageEvent`` and never execute a ``StreamToolCallDelta``,
            # so a ``tool_use`` block in the answer is inert (the model is also
            # told in the appended prompt to answer in text). ``complete_aside``
            # retries once WITHOUT tools when the answer was a tool call and
            # nothing else, which is the only way the mapping is observable.
            #
            # The no-tools callers (naming, compaction summary, server operator)
            # send ``tools=[]`` and never reach this branch, so they carry no
            # ``tool_choice`` key at all, exactly as before. Gemini wires
            # (native ``GoogleClient`` and Gemini models on
            # ``OpenAICompatClient``) apply the same ``none`` -> ``auto``/``AUTO``
            # mapping because Gemini ``mode="NONE"`` strips Position #2
            # (``tools``) from prompt tokenization and invalidates the cached
            # prefix; non-Gemini OpenAI-compatible wires keep a literal ``none``.
            body["tool_choice"] = {
                "auto": {"type": "auto"},
                "none": {"type": "auto"},
                "required": {"type": "any"},
            }.get(request.tool_choice, {"type": "auto"})
        effort = _reasoning_effort(request)
        if effort is not None and effort != "none":
            # `output_config`, NOT a `thinking` budget: Anthropic's effort
            # parameter covers ALL tokens in the response — text, tool calls and
            # thinking — and needs no beta header, where a thinking budget only
            # bounds the thinking block and requires it to be enabled. See
            # https://platform.claude.com/docs/en/build-with-claude/effort.
            #
            # `thinking: adaptive` is a different thing from a budget and rides
            # along from main: it lets the model choose its own depth instead of
            # being handed a token ceiling. Kept INSIDE the validated gate, so a
            # model with no effort ladder is still sent neither key.
            body["thinking"] = {"type": "adaptive"}
            body["output_config"] = {"effort": effort}
            if (
                request.model.provider != "bedrock"
                and (self._base_url, request.model.model_id) not in _ANTHROPIC_CONTEXT_MGMT_REFUSED
            ):
                # Override Anthropic's server-side default of clearing prior-turn
                # thinking blocks on adaptive-thinking requests so prior reasoning
                # stays in the cached prefix rather than being re-derived at
                # output-token rates. Bedrock drops first-party context_management.
                body["context_management"] = {
                    "edits": [{"type": "clear_thinking_20251015", "keep": "all"}]
                }
        else:
            # The sampling pair goes out ONLY when thinking does not. Anthropic
            # rejects the combination — HTTP 400 ``` `temperature` may only be
            # set to 1 when thinking is enabled or in adaptive mode ``` (and the
            # same for `top_p`), observed live on `claude-opus-4-8` on
            # 2026-08-21 — and every turn on such a model died on it. Generation
            # 5+ never hit this because `_NO_SAMPLING_PARAMS` already drops the
            # pair, but 4.5–4.9 models accept temperature on its own while
            # carrying an effort ladder, and the ladder is what switches
            # adaptive thinking on above. Keying the omission on the SAME gate
            # that writes `thinking` (rather than on a second model-name list)
            # means any future model with an effort ladder is automatically
            # safe: whichever way the gate resolves, the body is one Anthropic
            # accepts. Omitting the pair costs nothing real — with thinking on,
            # the only accepted value is the provider default.
            body.update(_sampling_params(request))
        fast = _fast_mode_support(request)
        if fast is not None and fast.dialect == DIALECT_ANTHROPIC_SPEED:
            # OUTSIDE the effort branch above, because the two dials are
            # independent: fast mode is a serving SPEED (same weights, same
            # answer, delivered sooner at a premium) while effort is thinking
            # DEPTH. Nesting this in either arm would tie a latency choice to a
            # reasoning choice — a model on a fast tier with no effort ladder
            # would silently lose the tier it is being billed for.
            #
            # The matching beta header is attached by `stream` from this same
            # predicate; the key alone is a 400.
            body["speed"] = fast.value
        if request.stop_sequences:
            body["stop_sequences"] = list(request.stop_sequences)
        if (
            request.cache_diagnostics
            and self._base_url == ANTHROPIC_API_URL
            and not _ANTHROPIC_DIAGNOSTICS_REFUSED[0]
        ):
            # First-party API only: Bedrock, Vertex and relays do not offer
            # the feature, and an unknown key there is a guaranteed 400. Sent
            # on EVERY turn of the conversation, including the first with an
            # explicit null, because the object is the opt-in — the API
            # fingerprints a response only when its request carried it, so a
            # skipped turn would leave the next one nothing to compare with.
            # Outside the cached prefix: the comparison is server-side.
            body["diagnostics"] = {"previous_message_id": request.cache_diagnostics_previous_id}
        if self._base_url == ANTHROPIC_API_URL:
            lifetime = _anthropic_cache_marker_ttl_ms(body)
            if lifetime:
                # Read actual marker locations shaped above, not a separate
                # context-size approximation or arbitrary nested tool input.
                set_wire_hint(request, "anthropic:messages", lifetime, "explicit-wire")
        return body

    # -- Transport hooks -------------------------------------------------
    #
    # The methods below are the HTTP seams a Messages-shaped transport
    # that is not ``api.anthropic.com`` needs to override (Amazon Bedrock's
    # ``InvokeModelWithResponseStream`` is the one today, see
    # ``providers/bedrock/client.py``). Everything else — body building,
    # cache breakpoints, thinking replay, the event loop and its usage
    # accounting — is shared, so a Bedrock turn carries the same tuned body as
    # a first-party one. The first-party implementations are byte-for-byte what
    # ``_stream_once`` did inline before the extraction (pinned by
    # ``tests/unit/providers/bedrock/test_client.py`` T4 regression cells).

    def _witnessed_native_replay(self, message: Message, model: ModelSpec) -> bool:
        """Does this transport validate native thinking independently of continuation rows?"""
        return False

    def _select_native_replay(
        self,
        request: ChatRequest,
        body: dict[str, Any],
        native_rows: dict[int, Message],
        scope: str | None,
        exact_checkpoints: dict[int, str],
    ) -> list[Any] | None:
        """Optional transport proof; return the exact selection for admission."""
        return None

    async def _messages_request(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
        api_key: str | None,
        *,
        evidence_binding: Any = None,
        proof_scope: str | None = None,
    ) -> tuple[str, bytes, dict[str, str], _NativeCommit | None]:
        """URL, exact bytes, headers and optional completed-response binder.

        ``proof_scope`` is absent if any request-private overlay is armed.

        Async because a signing transport may have to resolve credentials
        (network) and must sign the EXACT bytes that go on the wire — which is
        why this returns encoded bytes rather than letting httpx serialise
        ``json=``. Called once per send, so the diagnostics retry below
        re-encodes (and a signer re-signs) after the body changed.
        """
        del api_key, evidence_binding, proof_scope  # first party uses ``headers`` for auth
        return f"{self._base_url}/v1/messages", _encode_json_body(body), headers, None

    def _iter_events(self, response: httpx.Response) -> AsyncIterator[Any]:
        """Decoded Anthropic stream events, in order (first party: SSE ``data:``)."""

        async def _gen() -> AsyncIterator[Any]:
            async for data in _iter_sse_lines(response):
                try:
                    yield json.loads(data)
                except json.JSONDecodeError:
                    continue

        return _gen()

    def _raise_for_status(self, response: httpx.Response) -> None:
        """Map an HTTP error response (already read) onto ``ProviderError``."""
        raise_for_status(response, provider="anthropic")

    @contextlib.asynccontextmanager
    async def _open_messages_stream(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
        api_key: str | None = None,
        *,
        evidence_binding: Any = None,
        proof_scope: str | None = None,
        unstrict_tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[tuple[httpx.Response, _NativeCommit | None]]:
        """Open the Messages stream, shedding refused optional fields cleanly.

        Fail-open handling for three optional wire fields:
        - ``diagnostics``: if the API answers HTTP 400 naming the field, flip
          the process-wide latch, pop ``diagnostics`` IN PLACE (the caller reads
          ``"diagnostics" in body``), and retry.
        - ``context_management``: if the endpoint answers HTTP 400 naming
          ``context_management``, ``clear_thinking``, or
          :data:`ANTHROPIC_CONTEXT_MANAGEMENT_BETA`, latch
          ``(self._base_url, model_id)``, pop ``context_management`` IN PLACE,
          strip the beta header, and retry.
        - ``strict`` tool schemas: if the endpoint answers HTTP 400 refusing
          ``strict`` / structured-outputs / grammar compilation, latch
          ``(self._base_url, model_id)``, restore unstrict ``body["tools"]``
          IN PLACE (preserving any ``cache_control`` marker), strip
          :data:`ANTHROPIC_STRUCTURED_OUTPUTS_BETA`, and retry.

        Nothing has been streamed yet, so the retry is invisible to the turn;
        unrelated 400s and every other status pass through untouched.
        """
        active_headers = dict(headers)
        for _ in range(4):
            url, content, sent_headers, commit = await self._messages_request(
                body,
                active_headers,
                api_key,
                evidence_binding=evidence_binding,
                proof_scope=proof_scope,
            )
            shed_diagnostics = False
            shed_context_mgmt = False
            shed_strict_tools = False
            has_strict_tools = any(
                isinstance(tool_entry, dict) and tool_entry.get("strict") is True
                for tool_entry in (body.get("tools") or ())
            )
            async with self._http.stream(
                "POST", url, content=content, headers=sent_headers
            ) as response:
                if "diagnostics" in body and await _refuses_diagnostics(response):
                    shed_diagnostics = True
                if "context_management" in body and await _refuses_context_management(response):
                    shed_context_mgmt = True
                if (
                    has_strict_tools
                    and unstrict_tools is not None
                    and await _refuses_strict_tools(response)
                ):
                    shed_strict_tools = True
                if not shed_diagnostics and not shed_context_mgmt and not shed_strict_tools:
                    # A redirect under a supplied HTTP pool must not attest to a
                    # different route than the one which actually produced output.
                    yield response, commit if not response.history else None
                    return
            if shed_diagnostics:
                _ANTHROPIC_DIAGNOSTICS_REFUSED[0] = True
                body.pop("diagnostics", None)
                logger.info(
                    "anthropic: cache diagnostics refused by the API (HTTP 400); "
                    "disabled for this process"
                )
            if shed_context_mgmt:
                refused_model = str(body.get("model") or "")
                if len(_ANTHROPIC_CONTEXT_MGMT_REFUSED) >= _ANTHROPIC_CONTEXT_MGMT_REFUSED_MAX:
                    _ANTHROPIC_CONTEXT_MGMT_REFUSED.clear()
                _ANTHROPIC_CONTEXT_MGMT_REFUSED.add((self._base_url, refused_model))
                body.pop("context_management", None)
                _strip_anthropic_beta(active_headers, ANTHROPIC_CONTEXT_MANAGEMENT_BETA)
                logger.info(
                    "anthropic: context_management refused by %s for model %s (HTTP 400); "
                    "disabled for this (base URL, model) in this process",
                    self._base_url,
                    refused_model or "<unknown>",
                )
            if shed_strict_tools and unstrict_tools is not None:
                refused_model = str(body.get("model") or "")
                if len(_ANTHROPIC_STRICT_TOOLS_REFUSED) >= _ANTHROPIC_STRICT_TOOLS_REFUSED_MAX:
                    _ANTHROPIC_STRICT_TOOLS_REFUSED.clear()
                _ANTHROPIC_STRICT_TOOLS_REFUSED.add((self._base_url, refused_model))
                current_tools = body.get("tools") or []
                restored_tools: list[dict[str, Any]] = []
                for idx, orig in enumerate(unstrict_tools):
                    restored = copy.deepcopy(orig)
                    if (
                        idx < len(current_tools)
                        and isinstance(current_tools[idx], dict)
                        and "cache_control" in current_tools[idx]
                    ):
                        restored["cache_control"] = current_tools[idx]["cache_control"]
                    restored_tools.append(restored)
                body["tools"] = restored_tools
                _strip_anthropic_beta(active_headers, ANTHROPIC_STRUCTURED_OUTPUTS_BETA)
                logger.info(
                    "anthropic: strict tool schemas refused by %s for model %s (HTTP 400); "
                    "disabled for this (base URL, model) in this process",
                    self._base_url,
                    refused_model or "<unknown>",
                )

    async def stream(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> AsyncIterator[StreamEvent]:
        # A provider refusing ONE image must not end the turn: the wrapper
        # swaps that image for a constant note and resends once, and keeps
        # the swap for every later request (``providers/image_rejection.py``).
        async for event in stream_with_rejected_image_retry(
            request, lambda req, sent: self._stream_once(req, api_key, oauth_access, sent)
        ):
            yield event

    async def _stream_once(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None",
        sent: dict[str, Any],
    ) -> AsyncIterator[StreamEvent]:
        # The companion may replace raw evidence, so it cannot use the legacy
        # EOF-as-stop behavior. Leave existing primary Anthropic turns alone.
        strict_completion = (
            request.model.provider == "bedrock"
            and request._evidence_binding is not None
            and request._evidence_binding.expected is not None
        )
        stop_reason = "incomplete" if strict_completion else "stop"
        terminal = False
        # Stamped at construction, before the request goes out: the ``Usage`` is
        # filled in as the stream arrives, and a call's time-of-use window is a
        # property of the call (seconds of skew across a stream boundary cannot
        # change a window that is hours wide).
        usage = Usage(at_ms=tariff.now_ms())
        input_reported = False
        output_reported = False
        streamed_text = False
        block_index_to_call: dict[int, tuple[str, str]] = {}
        oauth = self._is_oauth(oauth_access)
        overage_account = _overage_account(oauth_access) if oauth else ""
        extra_credits = False
        # Thinking signatures are bound to the credential that produced them;
        # the scope is the opaque identity both the capture below and the
        # replay gate in ``_build_body`` compare.
        scope = credential_scope(api_key, oauth_access)
        continuation_ids: list[str] = []
        body = self._build_body(
            request,
            oauth=oauth,
            account=overage_account,
            scope=scope,
            continuation_ids=continuation_ids,
        )
        # As posted, for the per-image refusal retry (see the OpenAI client).
        sent["body"] = body
        strict_tools_beta = any(
            isinstance(tool_entry, dict) and tool_entry.get("strict") is True
            for tool_entry in (body.get("tools") or ())
        )
        unstrict_tools: list[dict[str, Any]] | None = (
            [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": copy.deepcopy(
                        tool.parameters or {"type": "object", "properties": {}}
                    ),
                }
                for tool in request.tools
            ]
            if strict_tools_beta and request.tools
            else None
        )
        # The response's content array, by block index, for native replay (see
        # ``_ANTHROPIC_NATIVE_PROTOCOL``). Text and tool_use are kept beside
        # thinking so the replay preserves the provider's exact block order
        # (interleaved thinking can sit between tool calls).
        native_blocks: dict[int, dict[str, Any]] = {}
        tool_json: dict[int, list[str]] = {}
        visible_text: list[str] = []
        announced_id: str | None = None
        #: The model the API says served this turn (``message.model`` on
        #: ``message_start``). Captured for the per-call ledger record because the
        #: request names the ROUTE the harness asked for, never the checkpoint
        #: that answered; last carrier wins, ``None`` when the wire never sends it.
        served_model: str | None = None
        native_complete = False
        native_started = False
        native_open: set[int] = set()

        async with self._open_messages_stream(
            body,
            self._headers(
                api_key,
                oauth_access,
                effort=request.model.reasoning_effort,
                # Read through the SAME predicate the body key is written from
                # (`_build_body` -> `_fast_mode_support`), so the header and the
                # key are switched by one decision rather than by two that could
                # drift apart into a guaranteed 400.
                fast_beta=(
                    fast.beta_header
                    if (fast := _fast_mode_support(request)) is not None
                    and fast.dialect == DIALECT_ANTHROPIC_SPEED
                    else None
                ),
                context_management_beta=("context_management" in body),
                strict_tools_beta=strict_tools_beta,
            ),
            api_key,
            evidence_binding=(
                request._evidence_binding if request.model.provider == "bedrock" else None
            ),
            # A raw one-turn overlay must never become a durable digest, even
            # if a caller uses this codec below the router's payload scrubber.
            proof_scope=None if request.has_one_turn_secrets else scope,
            unstrict_tools=unstrict_tools or None,
        ) as (response, commit):
            native_proven = commit is not None
            if overage_account:
                # Before the status check: a 429 carries the same headers, and
                # "plan limits spent, overage allowed" is exactly what the NEXT
                # request's TTL must know. See ``anthropic_cache_ttl``.
                from local_operator.providers.anthropic_cache_ttl import (
                    observe_unified_headers,
                    unified_overage,
                )

                observe_unified_headers(overage_account, response.headers)
                # TTL policy observes errors too; billing must only use this
                # successful first-party response, never last account state.
                extra_credits = (
                    request.model.provider == "anthropic"
                    and self._base_url == ANTHROPIC_API_URL
                    and response.is_success
                    and not response.history
                    and response.url == f"{ANTHROPIC_API_URL}/v1/messages"
                    and unified_overage(response.headers)
                )
            if response.status_code >= 400:
                await response.aread()
                self._raise_for_status(response)
            record_inline_ui_wire_receipt(1 if request.inline_ui_hint is not None else None)
            async for event in self._iter_events(response):
                event_type = event.get("type")
                if native_proven:
                    # Prove only stream shapes the existing native decoder
                    # reconstructs exactly. Unknown block/delta types can be
                    # visible to the model without appearing in our envelope.
                    if event_type == "message_start":
                        native_proven = not native_started and not (event.get("message") or {}).get(
                            "content"
                        )
                        native_started = True
                    elif event_type == "content_block_start":
                        index = event.get("index")
                        block = event.get("content_block") or {}
                        kind = block.get("type")
                        native_proven = (
                            native_started
                            and not native_complete
                            and not native_open
                            and isinstance(index, int)
                            and index == len(native_blocks)
                            and (
                                kind in ("thinking", "redacted_thinking")
                                or block == {"type": "text", "text": ""}
                                or (
                                    kind == "tool_use"
                                    and block.keys() == {"type", "id", "name", "input"}
                                    and block["input"] == {}
                                )
                            )
                        )
                        if native_proven:
                            native_open.add(index)
                    elif event_type in ("content_block_delta", "content_block_stop"):
                        index = event.get("index")
                        native_proven = isinstance(index, int) and index in native_open
                        if native_proven and event_type == "content_block_stop":
                            native_open.discard(index)
                        elif native_proven:
                            target = native_blocks[index]["type"]
                            native_proven = (event.get("delta") or {}).get("type") in {
                                "thinking": ("thinking_delta", "signature_delta"),
                                "redacted_thinking": (),
                                "text": ("text_delta",),
                                "tool_use": ("input_json_delta",),
                            }[target]
                    elif event_type == "message_stop":
                        native_proven = native_started and not native_open and not native_complete
                        native_complete = True
                if event_type == USAGE_FILL_EVENT:
                    # Synthesised by a transport, never sent by Anthropic: the
                    # receipt a wrapper carries OUTSIDE the Messages events
                    # (Bedrock's ``amazon-bedrock-invocationMetrics`` on the
                    # last chunk). It fills ONLY counters the Messages events
                    # did not report, so a stream that did report keeps its
                    # own numbers and cost never silently under-reports when
                    # one did not.
                    fill = event.get("usage") or {}
                    if not input_reported and _reported_token_count(fill, "input_tokens"):
                        input_reported = True
                        usage.input_tokens = int(fill["input_tokens"])
                        usage.cache_read_tokens = int(fill.get("cache_read_input_tokens") or 0)
                        usage.cache_write_tokens = int(fill.get("cache_creation_input_tokens") or 0)
                        usage.context_tokens = (
                            usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
                        ) or None
                    if not output_reported and _reported_token_count(fill, "output_tokens"):
                        output_reported = True
                        usage.output_tokens = int(fill["output_tokens"])
                    continue
                if event_type == "message_start":
                    message = event.get("message") or {}
                    if announced_id is None:
                        announced_id = _stream_id(message.get("id"))
                        if announced_id is not None:
                            # Only this opener can name the turn and carry cache
                            # diagnostics for a request that opted in.
                            miss_type, missed_tokens = (
                                _anthropic_cache_diagnosis(
                                    message, previous_id=request.cache_diagnostics_previous_id
                                )
                                if "diagnostics" in body
                                else (None, 0)
                            )
                            yield _native_stream_start(
                                request,
                                announced_id,
                                cache_miss_type=miss_type,
                                cache_missed_tokens=missed_tokens,
                            )
                    start_model = _served_model_slug(message.get("model"))
                    if start_model:
                        served_model = start_model
                    raw_usage = (event.get("message") or {}).get("usage") or {}
                    input_reported = _reported_token_count(raw_usage, "input_tokens")
                    usage.input_tokens = int(raw_usage.get("input_tokens", usage.input_tokens))
                    usage.cache_read_tokens = int(raw_usage.get("cache_read_input_tokens", 0))
                    usage.cache_write_tokens = int(raw_usage.get("cache_creation_input_tokens", 0))
                    # The per-TTL split of the write count. Anthropic documents
                    # ``cache_creation_input_tokens`` as the SUM of these two,
                    # and the two are priced differently (1.25× vs 2× base), so
                    # analytics needs them apart to judge the 1h trade. The
                    # object is absent on older API versions; both then stay 0.
                    creation = raw_usage.get("cache_creation") or {}
                    if isinstance(creation, dict):
                        usage.cache_write_5m_tokens = int(
                            creation.get("ephemeral_5m_input_tokens", 0) or 0
                        )
                        usage.cache_write_1h_tokens = int(
                            creation.get("ephemeral_1h_input_tokens", 0) or 0
                        )
                    # Anthropic reports input_tokens EXCLUDING cached blocks
                    # (OpenAI includes them), so the context actually read is
                    # the sum of the three. The compaction trigger and the TUI
                    # status line both consume context_tokens, so the provider
                    # difference has to be normalized here, not downstream.
                    usage.context_tokens = (
                        usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
                    ) or None
                elif event_type == "content_block_start":
                    block = event.get("content_block") or {}
                    block_type = block.get("type")
                    if block_type in ("thinking", "redacted_thinking"):
                        # Verbatim, every field kept: ``redacted_thinking``
                        # arrives whole (``data``), ``thinking`` fills in from
                        # its deltas. Neither is surfaced to the transcript.
                        native_blocks[int(event.get("index", 0))] = dict(block)
                    elif block_type == "text":
                        native_blocks[int(event.get("index", 0))] = {"type": "text", "text": ""}
                    if block_type == "tool_use":
                        index = int(event.get("index", 0))
                        block_index_to_call[index] = (block.get("id", ""), block.get("name", ""))
                        native_blocks[index] = {
                            "type": "tool_use",
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                        }
                        tool_json[index] = []
                        yield StreamToolCallDelta(
                            index=index, id=block.get("id"), name=block.get("name")
                        )
                elif event_type == "content_block_delta":
                    delta = event.get("delta") or {}
                    delta_type = delta.get("type")
                    if delta_type == "text_delta":
                        text = delta.get("text")
                        if text:
                            streamed_text = True
                            visible_text.append(text)
                            target = native_blocks.get(int(event.get("index", 0)))
                            if target is not None and target.get("type") == "text":
                                target["text"] += text
                            yield StreamTextDelta(delta=text)
                    elif delta_type == "input_json_delta":
                        index = int(event.get("index", 0))
                        partial = delta.get("partial_json")
                        if partial:
                            tool_json.setdefault(index, []).append(partial)
                            yield StreamToolCallDelta(index=index, argument_delta=partial)
                    elif delta_type in ("thinking_delta", "signature_delta"):
                        key = "thinking" if delta_type == "thinking_delta" else "signature"
                        target = native_blocks.get(int(event.get("index", 0)))
                        if target is not None and target.get("type") == "thinking":
                            target[key] = str(target.get(key) or "") + str(delta.get(key) or "")
                elif event_type == "message_delta":
                    delta = event.get("delta") or {}
                    if delta.get("stop_reason"):
                        stop_reason = str(delta["stop_reason"])
                    raw_usage = event.get("usage") or {}
                    if "output_tokens" in raw_usage:
                        output_reported = _reported_token_count(raw_usage, "output_tokens")
                        usage.output_tokens = int(raw_usage["output_tokens"])
                elif event_type == "message_stop":
                    terminal = stop_reason != "incomplete"
                elif event_type == "error":
                    raise _anthropic_stream_error(event.get("error") or {})

        if strict_completion and not (terminal and input_reported and output_reported):
            # Never emit the provisional Usage: a missing counter is not zero,
            # and downstream would otherwise price it in analytics and receipts.
            yield StreamEndEvent(stop_reason="incomplete", served_model=served_model)
            return

        mapped = {
            "end_turn": "stop",
            "max_tokens": "length",
            "tool_use": "toolUse",
            "stop_sequence": "stop",
            # Anthropic's documented refusal terminal (classifier-stopped
            # output). It passed through this map UNMAPPED, and downstream —
            # which only branches on error/aborted/length — treated the unknown
            # value as a clean stop: an empty turn with no explanation.
            "refusal": "refusal",
        }.get(stop_reason, stop_reason)
        error: str | None = None
        if mapped == "refusal":
            # Anthropic sends no refusal prose alongside this stop_reason; any
            # text it did stream has already been forwarded, so the terminal
            # line only needs to name the mechanism — and whether it cut a
            # partially-streamed answer or produced nothing at all (D1).
            error = _refusal_error("stop_reason=refusal", "", streamed_text=streamed_text)
        usage._token_counts_reported = input_reported and output_reported
        if extra_credits and terminal and _metered_success(usage, mapped, error):
            usage.funding = "extra_credits"
        yield StreamUsageEvent(usage=usage)
        yield StreamEndEvent(
            stop_reason=mapped,
            usage=usage,
            error=error,
            served_model=served_model,
            provider_payload=_anthropic_native_payload(
                request.model,
                self._base_url,
                native_blocks,
                tool_json,
                "".join(visible_text),
                scope,
                continuation_ids,
                body,
                commit=(
                    commit
                    if native_proven and native_complete and mapped in ("stop", "toolUse")
                    else None
                ),
            ),
        )


# ---------------------------------------------------------------------------
# Google
# ---------------------------------------------------------------------------

GOOGLE_API_URL = "https://generativelanguage.googleapis.com"
VERTEX_API_URL = "https://aiplatform.googleapis.com"

#: Official Vertex AI HTTPS hosts: global ``aiplatform.googleapis.com``,
#: multi-region ``aiplatform.(us|eu).rep.googleapis.com`` (and optional
#: ``(us|eu)-aiplatform.googleapis.com``), and GCP regional endpoints
#: ``<region>-aiplatform.googleapis.com`` (e.g. ``us-central1``,
#: ``europe-west4``, ``northamerica-northeast1``). Arbitrary prefixes and
#: dot-subdomains fail closed.
_VERTEX_OFFICIAL_HOST_RE = re.compile(
    r"^(?:"
    r"aiplatform\.googleapis\.com"
    r"|aiplatform\.(?:us|eu)\.rep\.googleapis\.com"
    r"|(?:us|eu|[a-z]{2,16}-[a-z]{1,16}\d{1,2})-aiplatform\.googleapis\.com"
    r")$"
)


def _is_official_google_base_url(base_url: str) -> bool:
    """Whether ``base_url`` is Google's official AI Studio HTTPS origin."""
    if base_url == GOOGLE_API_URL:
        return True
    try:
        parsed = urllib.parse.urlsplit(base_url)
        port = parsed.port
    except ValueError:
        return False
    if (
        parsed.scheme != "https"
        or "@" in (parsed.netloc or "")
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        return False
    return (parsed.hostname or "").casefold() == "generativelanguage.googleapis.com"


def _is_official_vertex_base_url(base_url: str) -> bool:
    """Whether ``base_url`` is an official Vertex AI HTTPS origin."""
    if base_url == VERTEX_API_URL:
        return True
    try:
        parsed = urllib.parse.urlsplit(base_url)
        port = parsed.port
    except ValueError:
        return False
    if (
        parsed.scheme != "https"
        or "@" in (parsed.netloc or "")
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        return False
    host = (parsed.hostname or "").casefold()
    return _VERTEX_OFFICIAL_HOST_RE.fullmatch(host) is not None


# ``@`` closes the major too: Vertex model ids carry a version suffix
# (``gemini-4@001``, ``gemini-4-neon@default``), and without it a bare major
# followed by ``@`` failed the gate and silently lost the Gemini 3+ wire rules.
def _is_gemini_3_or_later(model_id: str) -> bool:
    """Whether ``model_id`` is a Gemini generation 3 or later model.

    Delegates to :func:`local_operator.model.ids.is_gemini_3_or_later` so
    native Google/Vertex replay rules and compatible-wire Gemini rules share
    one canonical parser (handling vendor/resource prefixes, router ``:variant``
    tags, and Vertex ``@version`` pins).
    """
    return is_gemini_3_or_later(model_id)


# ---------------------------------------------------------------------------
# Google/Vertex prompt-cache miss telemetry (silent: analytics + logs only)
# ---------------------------------------------------------------------------
#
# WHY: Anthropic's ``diagnostics`` object names the prefix section that broke a
# cache (``_anthropic_cache_diagnosis``); Gemini's ``generateContent`` returns
# no such thing, only ``usageMetadata`` (``promptTokenCount``,
# ``cachedContentTokenCount``) at the end of the stream. Without a local
# comparison every Google row left ``calls.cache_miss_type`` blank, so a ledger
# reader could not tell an idle/routing eviction (nothing we can fix) from a
# prefix mutation (something we can). This classifier answers that locally.
#
# CONSTRAINTS: purely in-memory and local. Nothing here adds a network call or
# touches the body sent to Google; the digests are taken from the body AFTER it
# is built. The result reaches ``StreamEndEvent.cache_miss_type`` and from there
# only ``analytics.db`` and the log file -- it is never rendered anywhere.
#
# SCOPING mirrors Anthropic's chain: only requests ``SessionStreamFn`` opted in
# (``ChatRequest.cache_diagnostics``, conversation turns) are classified, and
# the chain is that stream fn's own ``cache_diagnostics_chain`` token, so a fork
# (which shares its parent's ``prompt_cache_key``) or an aside never compares
# against another conversation. The wire client is rebuilt per attempt, so the
# state cannot live on ``GoogleClient``; it lives here, keyed by chain plus
# route, model and credential scope (any change of those is a new cache, hence
# ``baseline``), and bounded so it never grows with process lifetime.

#: Most chains kept. One entry per (conversation, route, model, credential); a
#: process hosts a handful of live conversations, so 128 keeps every live one
#: while bounding a long-running daemon. Evicting a live chain only costs one
#: ``baseline`` row, never a turn.
_GOOGLE_PREFIX_SNAPSHOTS_MAX = 128

#: The implicit-caching minimum below which a zero cache read is expected, not
#: an eviction. 4096 is the LARGEST documented Gemini minimum (Pro tiers;
#: Flash tiers document less), chosen so a sub-minimum prompt is never blamed on
#: eviction; a smaller-minimum model merely under-reports a few evictions.
_GOOGLE_IMPLICIT_CACHE_MIN_TOKENS = 4096

#: Largest identical-prefix shortfall that is still a HEALTHY read, inclusive.
#:
#: Evidence (PR #4340 QA Q-O1, and the operator's read-only analytics.db,
#: ``provider='google-vertex'`` rows through 2026-11-20): when the whole
#: previous prompt is a byte-identical prefix, Vertex reads back either
#: ``prev_prompt + 1`` (a full hit) or a little LESS than ``prev_prompt``, and
#: that shortfall was never above 2049 -- 713, 1503, 1779, and exactly 2049 on
#: 4 of the operator's 25 adjacent pairs and on every non-baseline row of
#: QA's live ``lop exec`` runs. The recurring exact 2049 is the fingerprint of
#: implicit caching committing whole blocks and leaving the final partial
#: block of the previous prompt unread; no larger shortfall appeared without
#: an idle gap or prefix change. Such a turn is not a break, so it gets the
#: non-break label ``unchanged_block_tail`` with its honest
#: ``cache_missed_tokens`` (a distinct label, rather than plain ``unchanged``,
#: so a ledger query can still measure what the block tail costs and notice if
#: Google's granularity ever moves). Inclusive, because 2049 itself is the
#: observed healthy maximum; anything larger is ``partial_eviction``.
_GOOGLE_CACHE_BLOCK_TAIL_TOKENS = 2049

#: Vertex AI models whose documented implicit-cache minimum is 6,144 tokens
#: (Vertex AI ``context-cache-overview.md``). Includes their ``-cyber``
#: variants so sub-6144 zero-cache turns on Vertex are not misclassified as
#: ``evicted_or_rerouted``.
_VERTEX_6144_IMPLICIT_CACHE_MODELS = frozenset(
    {
        "gemini-3-flash-preview",
        "gemini-3.0-flash-preview",
        "gemini-3.1-pro-preview",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
    }
)

#: Documented trailing recompute window for Gemini 4+ implicit caching (Google
#: AI Studio ``caching.md``: up to 2,050 trailing tokens recomputed at full
#: rate even on an identical prefix).
_GOOGLE_CACHE_BLOCK_TAIL_TOKENS_V4 = 2050


def _google_implicit_cache_min_tokens(model_id: str, *, vertex: bool) -> int:
    """Implicit-caching token minimum below which a zero cache read is expected."""
    if vertex:
        bare = _strip_gemini_segment(model_id)
        if (
            bare in _VERTEX_6144_IMPLICIT_CACHE_MODELS
            or bare.removesuffix("-cyber") in _VERTEX_6144_IMPLICIT_CACHE_MODELS
            or bare.replace("-cyber", "") in _VERTEX_6144_IMPLICIT_CACHE_MODELS
        ):
            return 6144
    ver = gemini_model_version(model_id)
    if ver is not None and ver < (3, 0):
        return 2048
    return _GOOGLE_IMPLICIT_CACHE_MIN_TOKENS


def _google_cache_block_tail_tokens(model_id: str) -> int:
    """Healthy identical-prefix trailing recompute bound, inclusive."""
    if is_gemini_4_or_later(model_id):
        return _GOOGLE_CACHE_BLOCK_TAIL_TOKENS_V4
    return _GOOGLE_CACHE_BLOCK_TAIL_TOKENS


def _google_route_key(url: str) -> str:
    """Credential-free route identity for Google/Vertex cache chains.

    Strips query parameters, fragments, userinfo, and the ``:streamGenerateContent``
    method suffix so the chain key captures host + Vertex project + location +
    model path (a location or project switch starts a fresh ``baseline`` instead
    of falsely reporting ``evicted_or_rerouted``) without ever retaining tokens.
    """
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    path = parts.path.split(":", 1)[0]
    return f"{parts.scheme}://{netloc}{path}"


#: Google ``cache_miss_type`` values that are NOT a prefix break. Shared by
#: ``SessionStreamFn._log_cache_break`` and any ledger analysis so the new
#: healthy-tail label can never be counted (or logged) as a break.
GOOGLE_CACHE_DIAGNOSIS_NO_BREAK = frozenset({"baseline", "unchanged", "unchanged_block_tail"})


class _GooglePrefixSnapshot(NamedTuple):
    # Raw 32-byte SHA-256 digests in Google's documented prefix serialization
    # order: thinkingConfig -> responseMimeType -> tools -> toolConfig ->
    # systemInstruction -> contents. Keeping raw 32-byte digests instead of
    # 64-char hex strings halves per-chain memory.
    thinking_config_hash: bytes
    response_format_hash: bytes
    tools_hash: bytes
    tool_config_hash: bytes
    system_hash: bytes
    contents_hashes: tuple[bytes, ...]
    prompt_tokens: int = 0
    model_id: str = ""
    vertex: bool = False


_GOOGLE_PREFIX_SNAPSHOTS: OrderedDict[tuple[str, ...], _GooglePrefixSnapshot] = OrderedDict()


def _google_digest(value: Any) -> bytes:
    # Preserve wire dict insertion order (``sort_keys=False``) so any
    # producer-side JSON key-order drift in ``systemInstruction``, ``tools``,
    # or ``contents`` is caught as the wire-byte break Google's tokenizer sees
    # (tool schemas are canonicalized on emit).
    encoded = json.dumps(
        value, sort_keys=False, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).digest()


def _google_prefix_snapshot(
    body: Mapping[str, Any],
    *,
    has_inline_ui_suffix: bool = False,
    has_continuation_suffix: bool = False,
    model_id: str = "",
    vertex: bool = False,
) -> _GooglePrefixSnapshot:
    contents = body.get("contents") or []
    # This classifier attributes changes to the durable history. Both
    # synthetic tail rows move after new messages without rewriting any durable
    # prefix bytes: ``_google_user_boundary`` appends ``_HARNESS_CONTINUATION``
    # first and ``_build_body_with_meta`` appends ``inline_ui_hint`` last, so
    # stripping ``inline_ui_hint`` first and ``_HARNESS_CONTINUATION`` second
    # removes the exact transient suffix(es) in reverse order. Do not alter the
    # actual POST or the provider's token receipts.
    if has_inline_ui_suffix:
        contents = contents[:-1]
    if has_continuation_suffix:
        contents = contents[:-1]
    generation_config = body.get("generationConfig")
    gen_cfg = generation_config if isinstance(generation_config, Mapping) else {}
    thinking_config = gen_cfg.get("thinkingConfig")
    response_mime = gen_cfg.get("responseMimeType")
    response_schema = gen_cfg.get("responseSchema")
    response_json_schema = gen_cfg.get("responseJsonSchema")
    response_format: Any = (
        None
        if response_mime is None and response_schema is None and response_json_schema is None
        else {
            "responseMimeType": response_mime,
            "responseSchema": response_schema,
            "responseJsonSchema": response_json_schema,
        }
    )
    return _GooglePrefixSnapshot(
        thinking_config_hash=_google_digest(thinking_config),
        response_format_hash=_google_digest(response_format),
        tools_hash=_google_digest(body.get("tools")),
        tool_config_hash=_google_digest(body.get("toolConfig")),
        system_hash=_google_digest(body.get("systemInstruction")),
        contents_hashes=tuple(_google_digest(item) for item in contents),
        model_id=model_id,
        vertex=vertex,
    )


def _google_cache_diagnosis(
    previous: _GooglePrefixSnapshot | None,
    current: _GooglePrefixSnapshot,
    cached_tokens: int,
    *,
    model_id: str | None = None,
    vertex: bool | None = None,
) -> tuple[str, int]:
    """``(cache_miss_type, cache_missed_tokens)`` for one Google request.

    Checks sections in Google's documented Gemini prefix serialization order
    so the reported divergence is the TRUE earliest byte change in the prompt:
    1. ``thinkingConfig`` (``thinking_config_changed``)
    2. structured-output mode ``responseMimeType`` (``response_format_changed``)
    3. ``tools`` (``tools_changed``) — serialized BEFORE ``systemInstruction``
    4. ``toolConfig`` (``tool_config_changed``)
    5. ``systemInstruction`` (``system_changed``)
    6. ``contents`` (``messages_changed``)

    ``cache_missed_tokens`` is the previously-cacheable prompt that was not
    read back: ``previous.prompt_tokens - cached_tokens`` (never negative), or
    0 when nothing was lost (``baseline``, ``unchanged``).
    """
    if previous is None:
        return "baseline", 0
    shortfall = max(0, previous.prompt_tokens - max(0, cached_tokens))
    if current.thinking_config_hash != previous.thinking_config_hash:
        return "thinking_config_changed", shortfall
    if current.response_format_hash != previous.response_format_hash:
        return "response_format_changed", shortfall
    if current.tools_hash != previous.tools_hash:
        return "tools_changed", shortfall
    if current.tool_config_hash != previous.tool_config_hash:
        return "tool_config_changed", shortfall
    if current.system_hash != previous.system_hash:
        return "system_changed", shortfall
    prev_contents = previous.contents_hashes
    if len(current.contents_hashes) < len(prev_contents) or any(
        a != b for a, b in zip(current.contents_hashes, prev_contents)
    ):
        return "messages_changed", shortfall
    resolved_model_id = current.model_id if model_id is None else model_id
    resolved_vertex = current.vertex if vertex is None else vertex
    min_tokens = _google_implicit_cache_min_tokens(resolved_model_id, vertex=resolved_vertex)
    tail_tokens = _google_cache_block_tail_tokens(resolved_model_id)
    # The durable prompt is a matching prefix. Shortfall still comes from
    # the provider's exact wire token counts, including any transient tail.
    if cached_tokens <= 0:
        if previous.prompt_tokens >= min_tokens:
            return "evicted_or_rerouted", previous.prompt_tokens
        return "unchanged", 0
    if shortfall > tail_tokens:
        return "partial_eviction", shortfall
    if shortfall > 0:
        return "unchanged_block_tail", shortfall
    return "unchanged", 0


def _google_chain_key(
    request: ChatRequest, base_url: str, vertex: bool, scope: str
) -> tuple[str, ...] | None:
    chain = request.cache_diagnostics_chain
    if not request.cache_diagnostics or request.purpose != "turn" or not chain:
        return None
    return (chain, base_url, "vertex" if vertex else "ai-studio", request.model.model_id, scope)


def _google_record_prefix(
    key: tuple[str, ...],
    snapshot: _GooglePrefixSnapshot,
    *,
    prompt_tokens: int,
    cached_tokens: int,
) -> tuple[str, int]:
    """Classify against the chain's last snapshot, then store this one.

    Called only once ``usageMetadata`` reported ``prompt_tokens > 0``: a 4xx/5xx
    raises before it and an aborted or usage-less stream never reaches it, so a
    failed attempt never becomes the baseline the next call is compared with.
    """
    miss = _google_cache_diagnosis(_GOOGLE_PREFIX_SNAPSHOTS.get(key), snapshot, cached_tokens)
    # A routing/model/account switch starts a fresh chain, including when the
    # user later switches BACK: an old route's snapshot is no longer adjacent.
    for old_key in tuple(_GOOGLE_PREFIX_SNAPSHOTS):
        if old_key[0] == key[0] and old_key != key:
            del _GOOGLE_PREFIX_SNAPSHOTS[old_key]
    _GOOGLE_PREFIX_SNAPSHOTS[key] = snapshot._replace(prompt_tokens=prompt_tokens)
    _GOOGLE_PREFIX_SNAPSHOTS.move_to_end(key)
    while len(_GOOGLE_PREFIX_SNAPSHOTS) > _GOOGLE_PREFIX_SNAPSHOTS_MAX:
        _GOOGLE_PREFIX_SNAPSHOTS.popitem(last=False)
    return miss


def forget_google_cache_chain(chain: str) -> None:
    """Drop every snapshot of one comparison chain (its stream fn closed).

    The LRU bound alone would keep a closed conversation's snapshots until 128
    newer chains pushed them out; a closed ``SessionStreamFn`` can never send
    on that chain again, so its entries are dead weight. Best-effort: teardown
    must never fail on telemetry.
    """
    try:
        for key in tuple(_GOOGLE_PREFIX_SNAPSHOTS):
            if key[0] == chain:
                _GOOGLE_PREFIX_SNAPSHOTS.pop(key, None)
    except Exception:  # noqa: BLE001 — telemetry teardown, never fatal
        logger.debug("google cache chain eviction failed", exc_info=True)


class GoogleClient:
    """Minimal Gemini client: ``streamGenerateContent?alt=sse``.

    Serves both Google AI Studio (``vertex=False``) and Google Cloud Vertex AI
    (``vertex=True``), because both endpoints accept the same Gemini request
    body and SSE chunk schema while differing in URL layout and authentication
    headers.
    """

    def __init__(
        self,
        base_url: str = GOOGLE_API_URL,
        *,
        vertex: bool = False,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 600.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._vertex = vertex
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(
            timeout=_stream_timeout(timeout),
            limits=STREAM_HTTP_LIMITS,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    def _vertex_effective_route(
        self, oauth_access: "OAuthAccess | None"
    ) -> tuple[str, str, str, str] | None:
        """Resolve the validated official Vertex route tuple for cache affinity.

        Returns ``(effective_host, auth_kind, project_id, location)`` or
        ``None`` (fail closed) when the origin is non-official or OAuth
        project/location routing inputs are missing or invalid. Matches the
        exact precedence and host synthesis of :meth:`_vertex_endpoint_and_headers`.
        """
        from local_operator.model.defaults import vertex_location
        from local_operator.providers.oauth.vertex import LOCATION_RE, PROJECT_ID_RE

        if oauth_access is not None and oauth_access.kind == "oauth":
            raw = oauth_access.raw or {}
            project_id = (
                str(raw.get("project_id") or "").strip()
                or (os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
                or (os.environ.get("VERTEX_PROJECT") or "").strip()
            )
            if not project_id or not PROJECT_ID_RE.fullmatch(project_id) or ".." in project_id:
                return None
            location = vertex_location(str(raw.get("location") or ""))
            if not LOCATION_RE.fullmatch(location):
                return None
            effective_host = self._base_url
            if self._base_url == VERTEX_API_URL:
                if location in {"us", "eu"}:
                    effective_host = f"https://aiplatform.{location}.rep.googleapis.com"
                elif location != "global":
                    effective_host = f"https://{location}-aiplatform.googleapis.com"
            if not _is_official_vertex_base_url(effective_host):
                return None
            return (effective_host, "oauth", project_id, location)
        if not _is_official_vertex_base_url(self._base_url):
            return None
        return (self._base_url, "api_key", "", "")

    def account_cache_endpoint_mode(
        self, request: ChatRequest, oauth_access: "OAuthAccess | None" = None
    ) -> str | None:
        """Selection-time cache affinity mode for official Google / Vertex routes.

        Fails closed (``None``) for models before Gemini 2.5 (no implicit
        caching), for any custom/third-party base URL, and for Vertex OAuth
        credentials whose project or location cannot be validated. Vertex modes
        bind to a credential-free 16-hex digest of ``(effective_host, auth_kind,
        project_id, location)`` so project/region/host/auth changes never reuse
        an unrelated cache receipt.
        """
        if not is_gemini_2_5_or_later(request.model.model_id):
            return None
        if self._is_vertex(request):
            route = self._vertex_effective_route(oauth_access)
            if route is None:
                return None
            route_hash = hashlib.sha256(
                json.dumps(route, separators=(",", ":")).encode()
            ).hexdigest()[:16]
            return f"google-vertex:content:{route_hash}"
        return "google:content" if _is_official_google_base_url(self._base_url) else None

    def _build_body(
        self,
        request: ChatRequest,
        *,
        scope: str | None = None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> dict[str, Any]:
        body, _ = self._build_body_with_meta(request, scope=scope, oauth_access=oauth_access)
        return body

    def _build_body_with_meta(
        self,
        request: ChatRequest,
        *,
        scope: str | None = None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> tuple[dict[str, Any], bool]:
        # Request-time document policy: Gemini's row is the only one this wire
        # may use, and its limits are checked per block (contract amendment 6).
        doc_form = document_form(
            request.model.provider,
            "google-content",
            supports_images=request.model.supports_images,
            context_window=request.model.context_window,
        )
        doc_budget = document_budget_for_request(doc_form, request)
        doc_text_cap = document_text_cap(request.model.context_window)
        contents: list[dict[str, Any]] = []
        last_tool_result = False
        rendered_call_ids: dict[str, str | None] = {}
        # The rendered call's NAME, keyed like ``rendered_call_ids``. Gemini's
        # ``functionResponse.name`` is REQUIRED: an empty string is "missing" to
        # the proto, and Vertex rejects the WHOLE request with HTTP 400
        # ``REQUIRED_FIELD_MISSING``. A tool row persisted without
        # ``tool_name`` (``computer_hud`` results before the fix that named
        # them) therefore failed every later request of its session -- a
        # Computer turn ended after one call with nothing on screen. The paired
        # call is the authoritative name (it is the call the result answers),
        # so it backfills a nameless row instead of the row bricking history.
        rendered_call_names: dict[str, str] = {}
        wire_messages = request.wire_messages()
        for message in _without_unrenderable_tool_calls(wire_messages):
            if message.role != "tool":
                last_tool_result = False
            native = replay_items(message, request.model, self._base_url, "google-content", scope)
            if native is not None:
                native_calls = [part["functionCall"] for part in native if "functionCall" in part]
                for call, wire_call in zip(message.tool_calls, native_calls):
                    rendered_call_ids[call.id] = wire_call.get("id")
                    rendered_call_names[call.id] = str(wire_call.get("name") or call.name or "")
                contents.append({"role": "model", "parts": native})
                continue
            # The `if parts or ...` guard below already skips an assistant
            # turn with NO parts, but a whitespace-only text still renders
            # one. Route through the shared predicate so all three clients
            # agree on what an empty assistant turn is; see
            # `_is_empty_assistant`.
            if _is_empty_assistant(message):
                continue
            role = "user" if message.role == "user" else "model"
            # Blank text is dropped, the rule ``AnthropicClient._message_blocks``
            # and both OpenAI wires follow: ``if message.text`` let a
            # whitespace-only text beside an image ship as ``{"text": "  \n"}``.
            # Tested on the JOINED text rather than per block so a message with
            # real text keeps the exact part it always had (inner whitespace
            # blocks included; ``drop_blank_text_blocks`` keeps them on disk and
            # on replay whenever real text is present) and only a turn with
            # nothing to read loses it.
            text = message.text
            parts: list[dict[str, Any]] = [{"text": text}] if text.strip() else []
            for block in message.content:
                if isinstance(block, ImageContent):
                    parts.append(
                        {"inline_data": {"mime_type": block.mime_type, "data": block.data}}
                    )
                elif isinstance(block, DocumentContent):
                    if document_native_ok(block, doc_form, budget=doc_budget):
                        parts.append(
                            {"inline_data": {"mime_type": block.mime_type, "data": block.data}}
                        )
                    else:
                        parts.append({"text": fallback_document_text(block, doc_text_cap)})
                elif isinstance(block, AudioContent):
                    # Mirrors the image branch above, snake_case spelling and
                    # all: the REST API accepts ``inline_data``/``inlineData``
                    # interchangeably, and the sibling branch in THIS loop is
                    # the convention the wire here already speaks. No format
                    # gate: Gemini's supported-audio list is wider than the
                    # OpenAI part's and is the provider's to judge.
                    parts.append(
                        {"inline_data": {"mime_type": block.mime_type, "data": block.data}}
                    )
            if message.role == "assistant" and message.tool_calls:
                call_parts: list[dict[str, Any]] = [
                    {"functionCall": {"id": call.id, "name": call.name, "args": call.arguments}}
                    for call in message.tool_calls
                ]
                rendered_call_ids.update((call.id, call.id) for call in message.tool_calls)
                rendered_call_names.update(
                    (call.id, call.name or "") for call in message.tool_calls
                )
                if _is_gemini_3_or_later(request.model.model_id):
                    # Imported/model-switched history has no valid signature.
                    # Google's documented migration marker avoids a 400 while
                    # making no claim to preserve another model's reasoning.
                    # Real same-route signatures take the native path above.
                    # Gemini 4 enforces the same strict validation as 3 (the
                    # Neon guide), so the gate is "3 or later", not "3".
                    call_parts[0]["thoughtSignature"] = "skip_thought_signature_validator"
                parts.extend(call_parts)
            if message.role == "tool":
                response_part: dict[str, Any] = {
                    "name": message.tool_name
                    or rendered_call_names.get(message.tool_call_id or "", ""),
                    "response": {"content": self._tool_response_content(message)},
                }
                # Gemini 3 and later (Gemini 4's Neon guide documents the same
                # multimodal ``functionResponse.parts``) take images inside
                # functionResponse. Older models accept image parts alongside
                # it in the user content.
                # Both paths preserve actual image bytes; prose saying an
                # image existed leaves screenshot-driven loops blind.
                images = [
                    {"inlineData": {"mimeType": block.mime_type, "data": block.data}}
                    for block in message.content
                    if isinstance(block, ImageContent)
                ]
                result_parts: list[dict[str, Any]] = [{"functionResponse": response_part}]
                if images and _is_gemini_3_or_later(request.model.model_id):
                    response_part["parts"] = images
                else:
                    result_parts.extend(images)
                # Pair against the actual rendered call, not an id-prefix
                # heuristic: native ids may start with fc_, and imported calls
                # acquire explicit ids during normalized rendering above.
                wire_id = rendered_call_ids.get(message.tool_call_id or "")
                if wire_id is not None:
                    response_part["id"] = wire_id
                # Parallel calls require their results together in the next
                # user content, in original call order, rather than separate
                # user turns each answering only part of the batch.
                if last_tool_result:
                    contents[-1]["parts"].extend(result_parts)
                else:
                    contents.append({"role": "user", "parts": result_parts})
                last_tool_result = True
                continue
            if parts or message.role == "user":
                # An empty user turn keeps its role but never a blank part: see
                # ``EMPTY_USER_TEXT`` (``[{"text": ""}]`` was the old filler,
                # and an empty part is what every other wire stopped sending).
                contents.append({"role": role, "parts": parts or [{"text": EMPTY_USER_TEXT}]})

        boundary_tokens = _google_user_boundary(contents, native=True)
        has_continuation_suffix = boundary_tokens > 0
        request = bind_native_context(
            request,
            self._base_url,
            "google-content",
            scope,
            _estimate_slope(request.model),
            extra_native_tokens=boundary_tokens + _inline_ui_hint_tokens(request),
        )
        if request.inline_ui_hint is not None:
            contents.append({"role": "user", "parts": [{"text": request.inline_ui_hint}]})
        body: dict[str, Any] = {"contents": contents}
        if request.system_blocks:
            # Gemini's dedicated system slot (not folded into a user turn).
            body["systemInstruction"] = {
                "parts": [{"text": block} for block in request.system_blocks]
            }
        generation_config: dict[str, Any] = {}
        max_tokens = _effective_max_tokens(request)
        if max_tokens and max_tokens > 0:
            generation_config["maxOutputTokens"] = max_tokens
        generation_config.update(_sampling_params(request, top_p_key="topP"))
        # Gemini 3+ takes a NAMED thinking tier on `generateContent` itself:
        # ``generationConfig.thinkingConfig.thinkingLevel``. Probed live on Vertex
        # 2026-11-19: gemini-4-neon answers 200 for low/medium/high/xhigh and 400
        # "Thinking level is unsupported" for minimal; gemini-3.8-flash answers
        # 200 for low/medium/high and 400 for minimal/xhigh. So the value is the
        # ladder word verbatim, and it is sent ONLY when `_reasoning_effort`
        # finds the chosen level on this model's ladder (``model.effort`` /
        # the models.dev projection). Unset sends no ``thinkingConfig`` at all,
        # so the model's own default depth applies — never a guessed tier. A
        # stale ladder that offers a rung the model refuses is healed in
        # ``stream`` (one retry without the key), not here.
        thinking_level = _reasoning_effort(request)
        if (
            thinking_level is not None
            and (
                self._thinking_route(request),
                request.model.model_id,
                thinking_level,
            )
            not in _REFUSED_THINKING_LEVELS
        ):
            generation_config["thinkingConfig"] = {"thinkingLevel": thinking_level}
        if request.stop_sequences:
            generation_config["stopSequences"] = list(request.stop_sequences)
        body["generationConfig"] = generation_config
        if request.tools:
            # Vertex AI's ``parameters`` is the strict OpenAPI-subset ``Schema``
            # message, and it 400s on the JSON-Schema keywords our tool schemas
            # use (``Unknown name "exclusiveMinimum"`` / ``"$defs"`` / ``"$ref"``),
            # which failed EVERY tool-carrying Vertex turn. Vertex's
            # ``parametersJsonSchema`` takes standard JSON Schema verbatim — live
            # probe 2026-11-19: 200 with correct functionCall args for a schema
            # holding all three keywords — so Vertex gets that key on every
            # endpoint (project/location OAuth+SA and the API-key publisher
            # path share this body). AI Studio (``google`` hosting) keeps
            # ``parameters``, byte-identical to before: it is a working path,
            # and nothing here has verified the swap against it.
            schema_key = "parametersJsonSchema" if self._is_vertex(request) else "parameters"
            body["tools"] = [
                {
                    "function_declarations": [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            schema_key: _canonicalize_tool_schema(
                                tool.parameters or {"type": "object", "properties": {}}
                            ),
                        }
                        for tool in request.tools
                    ]
                }
            ]
            # Gemini has no per-request tool_choice field; it takes the mode
            # under toolConfig.functionCallingConfig instead. ``none`` is
            # DELIBERATELY sent as ``AUTO`` when ``request.tools`` is non-empty,
            # mirroring ``AnthropicClient._build_body``.
            #
            # Every caller sending non-empty ``tools`` + ``tool_choice="none"``
            # (``complete_aside``, ``_complete_warm_fork``, ``advise_compaction``,
            # ``_cache_keepalive_ping``) sends the turn's tool schema ONLY to
            # read the cached prefix, ignores ``StreamToolCallDelta`` in Python,
            # and (``complete_aside`` / ``_complete_warm_fork``) retries once
            # with ``tools=[]`` if the model emits a bare tool call. Sending
            # ``mode="NONE"`` caused Gemini 4 to omit Position #2 (``tools``)
            # from prompt tokenization and invalidate 100% of
            # ``systemInstruction`` + ``contents`` (measured live on Vertex
            # ``gemini-4-neon``: 21/21 = 0% cache read on first forks, ~14-16k
            # token drop in ``promptTokenCount``). Callers with empty
            # ``request.tools`` never enter this branch and omit both ``tools``
            # and ``toolConfig``.
            body["toolConfig"] = {
                "functionCallingConfig": {
                    "mode": {"auto": "AUTO", "none": "AUTO", "required": "ANY"}.get(
                        request.tool_choice, "AUTO"
                    )
                }
            }
        mode = self.account_cache_endpoint_mode(request, oauth_access)
        if mode is not None:
            # Google implicit caching carries no wire-guaranteed TTL; use a
            # bounded-heuristic lease (60m cap for Gemini 4+ durable SSD cache,
            # 5m for Gemini 2.5/3) so multi-account OAuth routing preserves
            # per-account/per-project cache stickiness.
            ttl_ms = 3_600_000 if is_gemini_4_or_later(request.model.model_id) else 300_000
            set_wire_hint(request, mode, ttl_ms, "bounded-heuristic")
        return body, has_continuation_suffix

    @staticmethod
    def _tool_response_content(message: Message) -> str:
        """Render a tool result from its content blocks — never ``message.text``.

        Same policy as the other two clients: text blocks concatenated,
        image-only results identified, empty results backfilled so the
        provider never receives an empty ``functionResponse``.

        An audio block is skipped here for the same reason as the OpenAI chat
        sibling (see ``_tool_content_openai``): this part shape carries text
        and images, no tool produces audio, and the alternative — a typed
        refusal — would strand an already-paid tool batch over a case no
        producer reaches.
        """
        texts: list[str] = []
        has_image = False
        for block in message.content:
            if isinstance(block, TextContent):
                if block.text:
                    texts.append(block.text)
            elif isinstance(block, ImageContent):
                has_image = True
        if texts and not has_image:
            return "".join(texts)
        if texts:
            return "".join(texts)
        if has_image:
            return "[tool returned image content]"
        return EMPTY_TOOL_RESULT_TEXT

    def _is_vertex(self, request: ChatRequest) -> bool:
        """Whether ``request`` goes to Vertex AI rather than AI Studio.

        The ONE spelling of the rule ``stream`` routes on, so the body builder
        (which picks the tool-schema key) and the URL choice cannot disagree.
        """
        return self._vertex or request.model.provider == "google-vertex"

    def _thinking_route(self, request: ChatRequest) -> str:
        """The key a thinking-level refusal is remembered under.

        Vertex and AI Studio are separate backends that may disagree about one
        model's ladder, so a refusal on one must not strip the level on the other.
        """
        return "google-vertex" if self._is_vertex(request) else "google"

    @contextlib.asynccontextmanager
    async def _open_content_stream(
        self,
        request: ChatRequest,
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
    ) -> AsyncIterator[tuple[httpx.Response, dict[str, Any]]]:
        """Open the SSE stream, shedding a REFUSED ``thinkingConfig`` once.

        Yields ``(response, effective_body)`` where ``effective_body`` is the
        exact request body Google accepted (``body`` on first-attempt success,
        or ``retry_body`` after stripping a refused ``thinkingConfig``) so
        local cache-prefix telemetry hashes what Google actually cached.

        The ladder that decides which thinking levels we offer comes from a
        live third-party catalogue (models.dev) or an offline family rule, and
        either can be wrong for a model released or changed after it was
        written. A wrong rung must cost the user one turn's worth of depth, not
        the turn: when Google answers 400 ``Thinking level is unsupported`` and
        this body carried a ``thinkingConfig``, the identical request is sent
        again without it (the model's own default depth) and a warning names
        the model and level so the stale ladder is visible. Nothing has been
        streamed yet, so the retry is invisible to the turn. Same shape as the
        Anthropic client's ``diagnostics`` shed (``_open_messages_stream``).
        Every other error passes through unchanged.
        """
        async with self._http.stream("POST", url, json=body, headers=headers) as response:
            if response.status_code < 400:
                yield response, body
                return
            await response.aread()
            if not (
                "thinkingConfig" in body.get("generationConfig", {})
                and _refuses_thinking_level(response)
            ):
                raise_for_status(response, provider=request.model.provider)
        generation_config = dict(body["generationConfig"])
        refused = generation_config.pop("thinkingConfig")
        refused_level = refused.get("thinkingLevel") if isinstance(refused, Mapping) else None
        if isinstance(refused_level, str):
            if len(_REFUSED_THINKING_LEVELS) >= _REFUSED_THINKING_LEVELS_MAX:
                _REFUSED_THINKING_LEVELS.clear()
            _REFUSED_THINKING_LEVELS.add(
                (self._thinking_route(request), request.model.model_id, refused_level)
            )
        logger.warning(
            "google: %s refused thinking level %r (HTTP 400 'Thinking level is "
            "unsupported'); retrying once at the model's default depth",
            request.model.model_id,
            refused.get("thinkingLevel") if isinstance(refused, Mapping) else refused,
        )
        retry_body = {**body, "generationConfig": generation_config}
        async with self._http.stream("POST", url, json=retry_body, headers=headers) as response:
            if response.status_code >= 400:
                await response.aread()
                raise_for_status(response, provider=request.model.provider)
            yield response, retry_body

    def _vertex_endpoint_and_headers(
        self,
        model_id: str,
        api_key: str | None,
        oauth_access: "OAuthAccess | None",
        *,
        streaming: bool = True,
    ) -> tuple[str, dict[str, str]]:
        """Resolve Vertex AI's content URL and auth headers for this credential.

        OAuth and service-account credentials call the project/location path
        with a Bearer token; API keys (express mode or service-account-bound)
        call the publisher endpoint with ``x-goog-api-key``.
        """
        # Every path segment is percent-encoded and project/location are
        # validated: they come from stored credentials and env vars, and a
        # value like ``attacker.com/x#`` in ``location`` would otherwise be
        # spliced into the regional HOST and send the bearer token elsewhere.
        from local_operator.model.defaults import vertex_location
        from local_operator.providers.oauth.vertex import LOCATION_RE, PROJECT_ID_RE

        quoted_model = urllib.parse.quote(model_id, safe="")
        # The advisory one-shot call must follow the same validated OAuth
        # project/location and host rules as the normal streaming client.
        method = "streamGenerateContent?alt=sse" if streaming else "generateContent"
        headers = {"Content-Type": "application/json"}
        if oauth_access is not None and oauth_access.kind == "oauth":
            raw = oauth_access.raw or {}
            project_id = (
                str(raw.get("project_id") or "").strip()
                or (os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
                or (os.environ.get("VERTEX_PROJECT") or "").strip()
            )
            if not project_id:
                # Configuration refusals while building the URL, before any
                # request: the 400s here are ours, never Vertex's.
                raise ProviderError(
                    400,
                    "Google Vertex AI OAuth/service-account credentials require a GCP project ID. "
                    "Set GOOGLE_CLOUD_PROJECT (or VERTEX_PROJECT) or re-run "
                    "`/login google-vertex`.",
                    retryable=False,
                    request_sent=False,
                )
            location = vertex_location(str(raw.get("location") or ""))
            if not PROJECT_ID_RE.fullmatch(project_id) or ".." in project_id:
                raise ProviderError(
                    400,
                    f"Invalid Google Vertex AI project ID {project_id[:80]!r}.",
                    retryable=False,
                    request_sent=False,
                )
            if not LOCATION_RE.fullmatch(location):
                raise ProviderError(
                    400,
                    f"Invalid Google Vertex AI location {location[:80]!r} "
                    "(expected 'global' or a region such as 'us-central1').",
                    retryable=False,
                    request_sent=False,
                )
            # Only synthesize the regional host when the client is on Vertex's
            # default global host; preserve an explicit custom base URL override
            # (gateway, proxy, or test fixture).
            host = self._base_url
            if self._base_url == VERTEX_API_URL:
                if location in {"us", "eu"}:
                    # Multi-region jurisdictions use Google's .rep. endpoints,
                    # not the host pattern for ordinary regions.
                    host = f"https://aiplatform.{location}.rep.googleapis.com"
                elif location != "global":
                    host = f"https://{location}-aiplatform.googleapis.com"
            url = (
                f"{host}/v1/projects/{urllib.parse.quote(project_id, safe='')}"
                f"/locations/{urllib.parse.quote(location, safe='')}"
                f"/publishers/google/models/{quoted_model}:{method}"
            )
            headers["Authorization"] = f"Bearer {oauth_access.access_token}"
            headers["x-goog-user-project"] = project_id
            return url, headers

        url = f"{self._base_url}/v1/publishers/google/models/{quoted_model}" f":{method}"
        if api_key:
            headers["x-goog-api-key"] = api_key
        return url, headers

    async def stream(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> AsyncIterator[StreamEvent]:
        if self._is_vertex(request):
            url, headers = self._vertex_endpoint_and_headers(
                request.model.model_id, api_key, oauth_access
            )
        else:
            url = (
                f"{self._base_url}/v1beta/models/{request.model.model_id}"
                ":streamGenerateContent?alt=sse"
            )
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["x-goog-api-key"] = api_key
        scope = credential_scope(api_key, oauth_access)
        usage: Usage | None = None
        stop_reason = "stop"
        # Gemini's abnormal finish reasons split into two families, and the
        # split decides the diagnosis the user reads (review R1-2). Content
        # classifiers (the allowlist below) are REFUSALS — "rephrase or switch
        # models" is the right advice. Model/tooling defects
        # (MALFORMED_FUNCTION_CALL, UNEXPECTED_TOOL_CALL…) are ERRORS — a plain
        # retry usually works, and calling them refusals steers the user away
        # from it. Both used to collapse into the "stop" fallback of the
        # finishReason map below: the silent empty turn this field exists to
        # prevent. The marker is kept verbatim either way so the visible line
        # names WHICH terminal fired. Unknown reasons land on the error side:
        # "the model refused" is a strong claim to make about a marker we have
        # never seen, while an error line with the verbatim marker stays true.
        refusal_marker: str | None = None
        defect_marker: str | None = None
        streamed_text = False
        # Gemini returns one complete functionCall per part with no ids and
        # no part indexes, so the harness must mint both. They must be UNIQUE
        # per response: the loop dedups tool calls by id (first-wins), and a
        # parallel batch of same-tool calls with a shared id silently drops
        # every call after the first — the model believes two reads ran when
        # only one did. The index doubles as the stream slot used to assemble
        # argument deltas, matching the OpenAI per-index contract.
        call_index = 0
        native_parts: list[dict[str, Any]] = []
        visible_text: list[str] = []
        replay_calls: list[dict[str, Any]] = []
        #: The model the API says served this turn (``modelVersion``, which Gemini
        #: puts on its response chunks). Same contract as the other wires: the last
        #: carrier wins and ``None`` means it was never named.
        served_model: str | None = None

        body, has_continuation_suffix = self._build_body_with_meta(
            request, scope=scope, oauth_access=oauth_access
        )
        is_vertex = self._is_vertex(request)
        cache_key = _google_chain_key(request, _google_route_key(url), is_vertex, scope)
        prefix: _GooglePrefixSnapshot | None = None
        prompt_tokens = 0
        async with self._open_content_stream(request, url, body, headers) as (
            response,
            effective_body,
        ):
            if cache_key is not None:
                # Snapshot the ACCEPTED request body (post any refused-thinking
                # retry) so a retried turn 1 does not trigger a false
                # ``thinking_config_changed`` on turn 2. Silent telemetry must
                # never fail a turn: a hashing bug only loses this call's
                # diagnosis.
                try:
                    prefix = _google_prefix_snapshot(
                        effective_body,
                        has_inline_ui_suffix=request.inline_ui_hint is not None,
                        has_continuation_suffix=has_continuation_suffix,
                        model_id=request.model.model_id,
                        vertex=is_vertex,
                    )
                except Exception:  # noqa: BLE001 — telemetry is best-effort
                    logger.debug("google cache snapshot failed", exc_info=True)
            record_inline_ui_wire_receipt(1 if request.inline_ui_hint is not None else None)
            started = False
            async for data in _iter_sse_lines(response):
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if not started:
                    # Gemini's streaming surface exposes no stable per-response
                    # id, so the boundary carries ``None``. It is still emitted:
                    # a supervisor needs to know the provider began generating,
                    # and a MISSING boundary is worse than an id-less one — it
                    # cannot be distinguished from "the request never went out",
                    # so a consumer waits forever instead of failing closed on an
                    # indeterminate acceptance (which is the documented contract).
                    started = True
                    yield StreamStartEvent(response_id=None)
                version = _served_model_slug(chunk.get("modelVersion"))
                if version:
                    served_model = version
                for candidate in chunk.get("candidates") or []:
                    for part in (candidate.get("content") or {}).get("parts") or []:
                        # Keep signature-only chunks and the exact original
                        # part boundaries. Combining them invalidates Gemini's
                        # signatures, even when the visible text is identical.
                        native_parts.append(part)
                        text = part.get("text")
                        if text and not part.get("thought"):
                            streamed_text = True
                            visible_text.append(text)
                            yield StreamTextDelta(delta=text)
                        function_call = part.get("functionCall")
                        if function_call:
                            name = function_call.get("name")
                            call_id = function_call.get("id") or f"fc_{call_index}_{name or 'call'}"
                            replay_calls.append(
                                {
                                    "id": call_id,
                                    "name": name,
                                    "args": function_call.get("args") or {},
                                }
                            )
                            yield StreamToolCallDelta(
                                index=call_index,
                                id=call_id,
                                name=name,
                                argument_delta=json.dumps(function_call.get("args") or {}),
                            )
                            call_index += 1
                    if candidate.get("finishReason"):
                        reason = str(candidate["finishReason"])
                        normal = {"STOP": "stop", "MAX_TOKENS": "length", "TOOL_USE": "toolUse"}
                        refusals = (
                            "SAFETY",
                            "RECITATION",
                            "PROHIBITED_CONTENT",
                            "SPII",
                            "BLOCKLIST",
                            "IMAGE_SAFETY",
                            "OTHER",
                        )
                        if reason in normal:
                            stop_reason = normal[reason]
                        elif reason in refusals:
                            stop_reason = "refusal"
                            refusal_marker = f"finishReason={reason}"
                        else:
                            stop_reason = "error"
                            defect_marker = f"finishReason={reason}"
                # A prompt blocked outright never produces a candidate, only
                # ``promptFeedback.blockReason`` — without this the stream ends
                # on the "stop" default with nothing on screen.
                feedback = chunk.get("promptFeedback")
                if isinstance(feedback, Mapping) and feedback.get("blockReason"):
                    stop_reason = "refusal"
                    refusal_marker = f"promptFeedback.blockReason={feedback['blockReason']}"
                raw_usage = chunk.get("usageMetadata")
                if raw_usage:
                    # Gemini reports thinking and tool-use prompt tokens outside
                    # the ordinary candidate/prompt counters, but includes both in
                    # ``totalTokenCount`` and bills them at the corresponding
                    # output/input rates. Dropping them makes a thinking or grounded
                    # call look materially cheaper than the provider's own usage.
                    prompt_tokens = _usage_token(raw_usage, "promptTokenCount")
                    tool_tokens = _usage_token(raw_usage, "toolUsePromptTokenCount")
                    candidate_tokens = _usage_token(raw_usage, "candidatesTokenCount")
                    thought_tokens = _usage_token(raw_usage, "thoughtsTokenCount")
                    input_tokens = prompt_tokens + tool_tokens
                    usage = Usage(
                        input_tokens=input_tokens,
                        output_tokens=candidate_tokens + thought_tokens,
                        cache_read_tokens=_usage_token(raw_usage, "cachedContentTokenCount"),
                        context_tokens=input_tokens or None,
                        reasoning_tokens=thought_tokens,
                        # The moment the provider reported this usage; the window
                        # a time-of-use row is priced in (``model/tariff``).
                        at_ms=tariff.now_ms(),
                    )
                    usage._token_counts_reported = _reported_token_count(
                        raw_usage, "promptTokenCount"
                    ) and (
                        _reported_token_count(raw_usage, "candidatesTokenCount")
                        or _reported_token_count(raw_usage, "thoughtsTokenCount")
                    )

        if stop_reason == "stop" and replay_calls:
            # Gemini returns finishReason="STOP" even on functionCall turns. Match
            # AnthropicClient, OpenAICompatClient, OpenAIResponsesClient, and
            # GoogleAIUltraClient so tool-calling turns carry stop_reason="toolUse"
            # and downstream UI condensation does not misclassify mid-turn narration
            # as a completed-thought handover.
            stop_reason = "toolUse"
        if usage is not None:
            yield StreamUsageEvent(usage=usage)
        error: str | None = None
        if stop_reason == "refusal":
            # Gemini sends no refusal prose; any text it did stream has been
            # forwarded already, so the line names the classifier that fired —
            # and whether it cut a partial answer or produced nothing (D1).
            error = _refusal_error(
                refusal_marker or "finishReason=OTHER", "", streamed_text=streamed_text
            )
        elif stop_reason == "error":
            error = f"model call failed ({defect_marker or 'unknown finishReason'})"
        cache_miss_type: str | None = None
        cache_missed_tokens = 0
        if (
            cache_key is not None
            and prefix is not None
            and usage is not None
            and prompt_tokens > 0
            and error is None
            and (visible_text or replay_calls)
        ):
            # Commit only after a successful, non-empty stream. GeneratorExit,
            # transport failures and provider-error finishes leave the last
            # usable baseline intact, even when a partial usage chunk arrived.
            try:
                cache_miss_type, cache_missed_tokens = _google_record_prefix(
                    cache_key,
                    prefix,
                    prompt_tokens=prompt_tokens,
                    cached_tokens=usage.cache_read_tokens,
                )
            except Exception:  # noqa: BLE001 — telemetry is best-effort
                # Same contract as the snapshot step: the completed stream
                # still ends normally, just without a diagnosis.
                cache_miss_type, cache_missed_tokens = None, 0
                logger.debug("google cache diagnosis failed", exc_info=True)
        yield StreamEndEvent(
            stop_reason=stop_reason,
            usage=usage,
            error=error,
            served_model=served_model,
            cache_miss_type=cache_miss_type,
            cache_missed_tokens=cache_missed_tokens,
            provider_payload=(
                native_payload(
                    request.model,
                    self._base_url,
                    "google-content",
                    native_parts,
                    "".join(visible_text),
                    replay_calls,
                    scope,
                )
                if native_parts
                else None
            ),
        )


# ---------------------------------------------------------------------------
# Mock
# ---------------------------------------------------------------------------


#: The mock's status ahead of a long ``[bash:N]`` sleep: long enough
#: (``OWED_REPLY_NARRATION_MIN_CHARS``) to pay the owed reply beside the call.
_MOCK_BASH_STATUS = (
    "Status for your request: I have looked at what you asked and the next step is a "
    "shell command that takes about {seconds} seconds to finish. Nothing else is "
    "pending on my side, nothing has failed so far, and I will carry on with the rest "
    "of the work as soon as that command returns its result."
)


def _mock_bash_sleep(text: str) -> int | None:
    """The ``N`` of a ``[bash:N]`` marker, bounded to a minute, else ``None``.

    Only the LAST user message is consulted by the caller, for the same
    reason ``[tool]`` is: the marker stays in history forever, and a mock
    that re-read it would re-issue the call on every later turn.
    """
    match = re.search(r"\[bash:(\d{1,2})\]", text)
    if match is None:
        return None
    return min(int(match.group(1)), 60)


def _mock_ask_kind(text: str) -> str | None:
    """Which real ``ask`` shape an ``[ask]`` marker selects, if any.

    ``[ask-secret]`` is checked first because its leading ``[ask`` is a prefix
    of neither complete marker: a substring test for ``[ask]`` does not match
    it, but ordering the check makes that independence explicit.
    """
    if "[ask-secret]" in text:
        return "secret"
    if "[ask]" in text:
        return "choice"
    return None


class MockClient:
    """Deterministic canned stream for ``--hosting test``.

    Emits two text deltas + usage + end; when the last user message contains
    ``[tool]`` it emits one tool call (``echo`` with ``{"text": "hi"}``) and
    stops with ``toolUse`` instead. ``[ask]`` / ``[ask-secret]`` emit the REAL
    ``ask`` tool with a choice or credential-shaped question, so a surface that
    needs a genuine pending card can get one with no provider and no secret;
    dispatch and the ask gate stay production paths. ``[bash:N]`` calls the REAL
    ``bash`` tool with ``N``-second ``sleep`` — the one way to make an assembled
    runtime genuinely busy
    for a known duration from outside (``echo`` is not a production tool, so
    ``[tool]`` errors and completes at once); the e2e stage uses it to prove
    a refresh never fires mid-turn. ``[refuse]`` ends the stream as a refusal
    with a canned provider message — the only way to exercise the whole
    refusal path (loop → event → TUI notice → transcript replay) against a
    real running app without needing a provider to actually decline.
    """

    async def stream(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> AsyncIterator[StreamEvent]:
        # Resolve once per stream, exactly like a production wire build. Safe
        # request history remains untouched; only this provider-bound view can
        # carry an armed value.
        messages = request.wire_messages()
        # Mirror the real clients: the boundary leads every stream, including
        # the refusal path, so anything exercised against the mock sees the
        # same event shape a provider produces.
        yield StreamStartEvent(response_id="mock-response-id")
        if any("[refuse]" in message.text for message in messages):
            yield StreamUsageEvent(usage=Usage(input_tokens=10, output_tokens=0))
            yield StreamEndEvent(
                stop_reason="refusal",
                usage=Usage(input_tokens=10, output_tokens=0),
                error=_refusal_error("stop_reason=mock_refusal", "I can't help with that request."),
            )
            return
        # The LAST user message only. Scanning the whole history made every
        # turn after the first re-emit the tool call — the trigger text stays
        # in the conversation forever, so an aborted "runaway" resumed as a
        # fresh runaway and a follow-up after Esc looped identically (round 2,
        # U6/N2). A real provider decides per request; the mock's closest
        # analogue is the newest instruction.
        #
        # ``_ephemeral`` messages are request-local tails, never the user's
        # words: the voice session appends its spoken-summary note as the LAST
        # message of a dictated turn. Reading that tail as the newest message
        # hid every marker in the dictated text, so the turn answered at once
        # and a steer landed on a finished turn (QA round 2, Q1). Both the
        # marker text and the "newest message" test skip them; a real provider
        # reads the note as an instruction, not as the user's request.
        newest = next((m for m in reversed(messages) if not getattr(m, "_ephemeral", False)), None)
        last_user = next(
            (
                m
                for m in reversed(messages)
                if m.role == "user" and not getattr(m, "_ephemeral", False)
            ),
            None,
        )
        # ``[hang]``: a request that NEVER returns. The one shape that leaves a
        # runtime busy with nothing this process can read as a step — the
        # parent's own provider request is not a term of
        # ``process._step_in_flight`` (its stream counter is CHILD-only) and
        # nothing else in the runtime moves while a parent call is the only
        # activity — so a turn parked here reports neither movement nor an
        # executing step. The 2026-10-01 progress-gated signal drain is why
        # that shape needs a marker at all: it is the ONLY one the drain's
        # bound still disposes, so the escalated exit cannot be reached end to
        # end without it. Scoped to the NEWEST user instruction, like
        # ``[bash:N]`` and for its reason: a marker that stayed in the
        # transcript would hang every later request of the session.
        hangs = last_user is not None and newest is last_user and "[hang]" in last_user.text
        if hangs:
            # Park forever: the consumer sees a request in flight and nothing
            # else, which is the marker's whole contract. Cancellation at
            # teardown is the only way out, as for a real provider that has
            # stopped answering.
            await asyncio.Event().wait()
            return
        wants_tool = last_user is not None and "[tool]" in last_user.text
        # ``[bash:N]`` fires ONCE per prompt: only when the newest real message
        # is the user's. After the tool result comes back the newest real
        # message is the tool row, and the mock answers with text so the turn
        # completes instead of sleeping again forever.
        sleep_for = (
            _mock_bash_sleep(last_user.text)
            if last_user is not None and newest is last_user
            else None
        )
        if sleep_for is not None:
            from local_operator.session import owed_reply as _owed

            if sleep_for > _owed.OWED_REPLY_SLEEP_SECONDS:
                # A person's prompt owes a reply before a long foreground
                # sleep (``session/owed_reply.py`` refuses a bare one), so the
                # mock behaves like a compliant model and narrates a real
                # status first; the sleep itself still runs as the e2e
                # parked-turn cells require.
                yield StreamTextDelta(delta=_MOCK_BASH_STATUS.format(seconds=sleep_for))
            yield StreamToolCallDelta(index=0, id="call_mock_bash", name="bash")
            yield StreamToolCallDelta(
                index=0, argument_delta=json.dumps({"command": f"sleep {sleep_for}"})
            )
            yield StreamUsageEvent(usage=Usage(input_tokens=10, output_tokens=5))
            yield StreamEndEvent(
                stop_reason="toolUse", usage=Usage(input_tokens=10, output_tokens=5)
            )
            return
        if wants_tool:
            yield StreamToolCallDelta(index=0, id="call_mock_1", name="echo")
            yield StreamToolCallDelta(index=0, argument_delta=json.dumps({"text": "hi"}))
            yield StreamUsageEvent(usage=Usage(input_tokens=10, output_tokens=5))
            yield StreamEndEvent(
                stop_reason="toolUse", usage=Usage(input_tokens=10, output_tokens=5)
            )
            return
        # ``[ask]``/``[ask-secret]``: a REAL ``ask`` tool call from the mock wire.
        # The desktop UI recovery needs a credentials-free path to a genuine
        # pending gate; emitting the tool call here (rather than setting a
        # renderer flag or synthesising an Ask card) keeps normal dispatch,
        # permission tier, secret storage and the blocking/queued gate in the
        # production path. Scoped to the newest USER message for the same reason
        # as ``[bash:N]``: the marker remains in history, and after the tool
        # result the newest message is the tool row, so the follow-up completes.
        askable = last_user is not None and newest is last_user
        ask_kind = _mock_ask_kind(last_user.text) if askable and last_user is not None else None
        if ask_kind is not None:
            question: dict[str, Any] = (
                {
                    "id": "mock_choice",
                    "question": "Which option should the mock choose?",
                    "options": [
                        {"label": "First", "description": "The first mock option."},
                        {"label": "Second", "description": "The second mock option."},
                    ],
                    "multi": False,
                    "recommended": None,
                    "secret": False,
                    "persist": False,
                }
                if ask_kind == "choice"
                else {
                    "id": "mock_secret",
                    "question": "Paste the mock credential for this session.",
                    "options": [],
                    "multi": False,
                    "recommended": None,
                    "secret": True,
                    "persist": False,
                }
            )
            yield StreamToolCallDelta(index=0, id="call_mock_ask", name="ask")
            yield StreamToolCallDelta(index=0, argument_delta=json.dumps({"questions": [question]}))
            yield StreamUsageEvent(usage=Usage(input_tokens=10, output_tokens=5))
            yield StreamEndEvent(
                stop_reason="toolUse", usage=Usage(input_tokens=10, output_tokens=5)
            )
            return
        yield StreamTextDelta(delta="Hello")
        yield StreamTextDelta(delta=" from the mock provider!")
        yield StreamUsageEvent(usage=Usage(input_tokens=10, output_tokens=8))
        yield StreamEndEvent(stop_reason="stop", usage=Usage(input_tokens=10, output_tokens=8))


def client_for_spec(
    spec: ModelSpec,
    *,
    http_client: httpx.AsyncClient | None = None,
    openai_api: str = "responses",
    openrouter_api: str = "chat_completions",
    codex_credits: CreditHistory | None = None,
    anthropic_cache_ttl_1h_min_context_tokens: int = 0,
    anthropic_subagent_cache_ttl_1h_min_context_tokens: int = 0,
    openrouter_provider_preferences: Mapping[str, Any] | None = None,
) -> WireClient:
    """Build the wire client for a ``ModelSpec`` via the provider registry.

    Unknown providers raise :class:`ValueError` — the legacy fallback to the
    local ollama endpoint silently served the wrong wire shape.

    ``anthropic_cache_ttl_1h_min_context_tokens`` is the configured
    ``providers.anthropic.cache_ttl_1h_min_context_tokens`` (see
    ``AnthropicClient._cache_ttl_for``); it only reaches the Anthropic wire,
    as does ``anthropic_subagent_cache_ttl_1h_min_context_tokens``
    (``providers.anthropic.subagent_cache_ttl_1h_min_context_tokens``).
    ``openrouter_provider_preferences`` is the resolved ``providers.openrouter``
    routing block (see ``model.configure._openrouter_provider_preferences``);
    it only reaches clients serving an OpenRouter-routed spec, and Radient's
    ``auto`` route never puts it on the wire (``_provider_preferences_for``). Like
    ``openai_api`` both are per-provider settings resolved by the caller
    (``SessionStreamFn._client_for``) so this function stays settings-free.
    """
    from local_operator.providers.registry import (
        credential_provider_id,
        get_provider_definition,
    )

    definition = get_provider_definition(spec.provider)
    if definition is None:
        raise ValueError(f"Unknown provider: {spec.provider!r}")
    wire = definition.wire
    if wire == "mock":
        # THE SUPPLY EDGE OF THE "test sessions never notify" RULE. This is the
        # one choke point every mock stream passes — a session that BOOTS on
        # the test hosting, and the mid-session `/model test/test-model` switch
        # that turns a real conversation into a mock one, both build their
        # client here. A mock session's reply is the canned "Hello from the
        # mock provider!", and a notification body is a snippet of the
        # session's last assistant line, so without this a test or a drive-by
        # rig puts that sentence on the operator's lock screen (see
        # `tui.notify.suppress_notifications_for_process`, which is also called
        # earlier — at spec adoption in `model/configure.py` — so a process that
        # knows it is a test surface never builds a notifier at all).
        #
        # Imported HERE rather than at module scope: `tui.notify` pulls the
        # terminal/process plumbing, and this module is on the hot import path
        # of every provider build — the mock branch is the only arm that wants
        # it, and it pays for it once.
        from local_operator.tui.notify import suppress_notifications_for_process

        suppress_notifications_for_process(f"mock hosting ({spec.provider}/{spec.model_id})")
        return MockClient()
    if wire == "anthropic":
        base = spec.base_url or (definition.base_url if definition else None) or ANTHROPIC_API_URL
        return AnthropicClient(
            base_url=base,
            http_client=http_client,
            cache_ttl_1h_min_context_tokens=anthropic_cache_ttl_1h_min_context_tokens,
            subagent_cache_ttl_1h_min_context_tokens=(
                anthropic_subagent_cache_ttl_1h_min_context_tokens
            ),
        )
    if wire == "bedrock":
        # BEFORE the openai-compat fallthrough below, which would otherwise
        # build a client aimed at localhost:11434 for a provider with no
        # base_url. Imported here so botocore-adjacent code stays off the hot
        # import path of every other provider (botocore itself is imported
        # only when a Bedrock request is signed or decoded).
        from local_operator.providers.bedrock.models import client_for_bedrock_spec

        return client_for_bedrock_spec(
            spec,
            http_client=http_client,
            cache_ttl_1h_min_context_tokens=anthropic_cache_ttl_1h_min_context_tokens,
            subagent_cache_ttl_1h_min_context_tokens=(
                anthropic_subagent_cache_ttl_1h_min_context_tokens
            ),
        )
    if wire == "google-ai-ultra":
        from local_operator.providers.google_ai_ultra_client import GoogleAIUltraClient

        return GoogleAIUltraClient(http_client=http_client)
    if wire == "google":
        is_vertex = spec.provider == "google-vertex"
        default_base = VERTEX_API_URL if is_vertex else GOOGLE_API_URL
        base = spec.base_url or (definition.base_url if definition else None) or default_base
        return GoogleClient(base_url=base, vertex=is_vertex, http_client=http_client)
    base = (
        spec.base_url
        or (definition.base_url if definition else None)
        or "http://localhost:11434/v1"
    )
    if spec.provider == "meta-muse":
        # Muse is Responses-only; merely setting supports_responses_api does
        # not select that wire in the general compatible-provider factory.
        from local_operator.providers.meta_muse_client import MetaMuseClient

        return MetaMuseClient(base_url=base, http_client=http_client, openai_api="responses")
    if spec.provider == "meta":
        # The pay-as-you-go Meta Model API: the same Responses dialect, its own
        # key gate (``meta_model_api_client``). A separate branch, never the
        # Muse client with a flag, so neither route can serve the other's key.
        from local_operator.providers.meta_model_api_client import MetaModelApiClient

        return MetaModelApiClient(base_url=base, http_client=http_client, openai_api="responses")
    extra_headers = None
    if spec.provider == "openrouter" or is_openrouter_url(base):
        # Attribution follows the OpenRouter host too: custom `openai-compatible`
        # specs pointed at openrouter.ai bypass `spec.provider == "openrouter"`.
        # `routed_preferences` and `openai_api` stay gated on `spec.provider` so
        # those custom specs keep their plain chat-completions wire dialect.
        extra_headers = {**(extra_headers or {}), **openrouter_attribution_headers()}
    elif credential_provider_id(spec.provider) == "kimi":
        # The OAuth grant is minted against a device fingerprint; every
        # inference call must present the same X-Msh-* headers or the provider
        # can reject the session as an unknown device (kimi.py invariant).
        # Resolve the storage id so a manual kimi-wechat/k3 spec keeps the same
        # binding without rewriting the provider or model the caller selected.
        from local_operator.providers.oauth.kimi import kimi_common_headers

        extra_headers = kimi_common_headers()
    # Radient fronts OpenRouter, so its named models take the same routing object.
    # Its `auto` route takes none, but still gets the preferences here: the body
    # build needs them to refuse a limit it cannot honour. Every other compat
    # provider gets None and its body never grows a `provider` key it would not
    # understand.
    routed_preferences = (
        openrouter_provider_preferences
        if spec.provider in ("openrouter", "radient", "radient-key")
        else None
    )
    return OpenAICompatClient(
        base_url=base,
        http_client=http_client,
        extra_headers=extra_headers,
        openai_api=(
            openai_api
            if spec.provider == "openai"
            else (openrouter_api if spec.provider == "openrouter" else "chat_completions")
        ),
        openrouter_provider_preferences=routed_preferences,
        codex_credits=codex_credits,
        provider=spec.provider,
        # Suppressed only when the spec names a base the registry did NOT
        # supply, which is a deliberate endpoint override (a gateway, a proxy)
        # and must not be second-guessed per credential. `build_model_spec`
        # copies `definition.base_url` onto every spec, so testing
        # `spec.base_url` alone would disable the OAuth host for every request
        # and silently send the coding-plan bearer to the API-key platform.
        oauth_base_url=(
            definition.oauth_base_url
            if not spec.base_url or spec.base_url == definition.base_url
            else None
        ),
    )
