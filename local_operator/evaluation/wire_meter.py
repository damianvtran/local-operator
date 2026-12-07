"""Transparent loopback HTTP wire-metering and parity proxy for matched evaluations.

Sits on ``127.0.0.1`` between an evaluated harness (``local-operator``,
``Claude Code``, ``Codex CLI``, or any Anthropic Messages / OpenAI Responses
client) and the configured upstream API endpoint.

Key guarantees:

* **Loopback-only binding.** Strictly binds ``127.0.0.1`` (never ``0.0.0.0``),
  defaulting to ephemeral ``port=0``.
* **SSE pass-through streaming.** Relays upstream chunks as they arrive,
  including keepalives and semantic completion. Only the HTTP zero chunk
  waits for ledger commit.
* **Authoritative wire telemetry.** Records one JSONL ledger entry per HTTP
  attempt (success, 4xx/5xx, transport failure, or controller-side budget cap),
  extracting ``wire_served_model`` strictly from wire frames (never falling
  back to ``request_model``), outgoing tool names + canonical schema digest,
  full token breakdowns, provider-reported USD when present, and independent
  per-request list rate-card USD.
* **Controller-side spend stop.** Checks ``cumulative_usd >= max_usd`` under
  lock before contacting upstream and returns HTTP ``402`` locally once tripped.
  With a cap, admission waits for any SSE stream that has relayed (or is
  about to relay) semantic completion to settle, or returns HTTP ``503`` if
  still pending. This does not reserve spend for other in-flight requests.
* **Secret hygiene.** Resolves ``upstream_api_key_env`` strictly from process
  environment, strips client auth headers when substituting upstream auth, and
  scrubs all secret values and credential shapes before writing any ledger
  field or error message.
"""

from __future__ import annotations

import argparse
import email.message
import gzip
import hashlib
import http.server
import importlib
import io
import json
import math
import os
import re
import signal
import socket
import sys
import threading
import time
import urllib.parse
import zlib
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from local_operator.atomic_files import atomic_write_text
from local_operator.redaction_shapes import REDACTION_MARKER, scrub_secrets


def _optional_import(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


# PEP 784 stdlib zstd (Python 3.14+), official backport (3.12/3.13), or optional zstandard.
_zstd_pep784: Any = _optional_import("compression.zstd") or _optional_import("backports.zstd")
_zstandard_mod: Any = _optional_import("zstandard")

#: Strictly supported proxy paths (query strings such as ``?beta=true`` are preserved).
ANTHROPIC_MESSAGES_PATHS: frozenset[str] = frozenset({"/v1/messages", "/messages"})
OPENAI_RESPONSES_PATHS: frozenset[str] = frozenset({"/v1/responses", "/responses"})
PROXIED_PATHS: frozenset[str] = ANTHROPIC_MESSAGES_PATHS | OPENAI_RESPONSES_PATHS

#: Hard character cap on persisted ``error`` diagnostics in the JSONL ledger.
MAX_ERROR_CHARS = 512
_ERROR_TRUNCATION_SUFFIX = "... [truncated]"

#: Maximum characters accepted for a wire-reported served model identifier.
_MAX_WIRE_MODEL_CHARS = 256

#: Maximum buffered bytes decoded for error-body secret scrubbing BEFORE slicing
#: to :data:`MAX_ERROR_CHARS`, so a secret straddling byte 512 is always intact
#: when :func:`scrub_secrets` runs.
_MAX_ERROR_SCRUB_BYTES = 64 * 1024

#: Maximum buffered bytes for non-streaming JSON response inspection (64 MiB).
_MAX_JSON_INSPECT_BYTES = 64 * 1024 * 1024

#: Maximum accepted incoming (and decompressed) POST request body size (256 MiB).
#: Applied symmetrically across all evaluated arms so large stateless-history
#: multi-turn visual requests are never artificially rejected locally before
#: upstream dispatch.
_MAX_REQUEST_BODY_BYTES = 256 * 1024 * 1024

#: Maximum single chunk-size or trailer header line length in chunked requests.
_MAX_CHUNK_LINE_BYTES = 8192

#: Maximum seconds to keep draining an upstream HTTP 200 SSE stream after the
#: downstream client disconnects mid-stream (e.g. an agent hitting ``wall_s``),
#: so exact upstream usage/model/cost still settles into the ledger rather than
#: failing parity with ``unknown_cost_requests=1``.
_CLIENT_DISCONNECT_DRAIN_TIMEOUT_S: float = 30.0

#: Maximum seconds :meth:`WireMeterProxy.stop` waits for in-flight handlers
#: (including draining SSE streams) before closing the shared ``httpx.Client``.
_STOP_DRAIN_TIMEOUT_S: float = 15.0

_HEX_DIGITS_RE = re.compile(rb"^[0-9A-Fa-f]+$")
_UNSIGNED_INT_RE = re.compile(r"^[0-9]+$")

#: RFC 7230 §6.1 hop-by-hop headers plus framing headers managed by the proxy.
#: ``content-encoding`` is intentionally NOT here: on requests it is stripped
#: only when the proxy actually decompresses/rewrites the body, whereas on
#: responses :data:`_RESPONSE_STRIP_HEADERS` always strips it because ``httpx``
#: transparently decompresses response streams in ``iter_bytes()``.
_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "accept-encoding",
    }
)

_RESPONSE_STRIP_HEADERS: frozenset[str] = _HOP_BY_HOP_HEADERS | frozenset({"content-encoding"})

_AUTH_HEADER_NAMES: frozenset[str] = frozenset({"authorization", "x-api-key"})
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_BUDGET_CAP_BODY: bytes = json.dumps(
    {
        "type": "error",
        "error": {
            "type": "budget_cap",
            "message": "Matched evaluation USD budget cap reached",
        },
    },
    separators=(",", ":"),
).encode("utf-8")

_BUDGET_PENDING_BODY = (
    b'{"type":"error","error":{"type":"budget_pending",'
    b'"message":"Previous SSE usage has not settled"}}'
)


def _validate_finite_nonneg_float(value: float, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{field_name} must be a finite non-negative number")
    return result


def _reject_bool_int(value: Any, *, field_name: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, not bool")
    return value


class TierRate(BaseModel):
    """Per-million-token pricing tier triggered above ``min_prompt_tokens``.

    Applies when a request's total prompt token count strictly exceeds
    ``min_prompt_tokens`` (``prompt_tokens > min_prompt_tokens``), matching the
    published OpenAI ``>272k`` and Anthropic ``>200k`` long-context threshold
    rules in :func:`local_operator.model.configure.cost_for_usage`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_prompt_tokens: int = Field(ge=0)
    input_per_m: float = Field(ge=0.0)
    cached_input_per_m: float = Field(ge=0.0)
    cache_write_5m_per_m: float = Field(ge=0.0)
    cache_write_1h_per_m: float = Field(ge=0.0)
    output_per_m: float = Field(ge=0.0)

    @field_validator("min_prompt_tokens", mode="before")
    @classmethod
    def _no_bool_threshold(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="min_prompt_tokens")

    @field_validator(
        "input_per_m",
        "cached_input_per_m",
        "cache_write_5m_per_m",
        "cache_write_1h_per_m",
        "output_per_m",
        mode="before",
    )
    @classmethod
    def _finite_rate(cls, value: Any) -> float:
        return _validate_finite_nonneg_float(value, field_name="rate")


class RateCard(BaseModel):
    """Editable per-request USD-per-million-token pricing card for one model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_per_m: float = Field(ge=0.0)
    cached_input_per_m: float = Field(ge=0.0)
    cache_write_5m_per_m: float = Field(ge=0.0)
    cache_write_1h_per_m: float = Field(ge=0.0)
    output_per_m: float = Field(ge=0.0)
    #: True for OpenAI Responses / OpenAI-compat where ``input_tokens`` already
    #: includes ``cached_input_tokens``; False for Anthropic Messages where
    #: ``input_tokens``, cache reads, and cache writes are disjoint buckets.
    cached_included_in_input: bool = False
    tiers: tuple[TierRate, ...] = ()

    @field_validator(
        "input_per_m",
        "cached_input_per_m",
        "cache_write_5m_per_m",
        "cache_write_1h_per_m",
        "output_per_m",
        mode="before",
    )
    @classmethod
    def _finite_rate(cls, value: Any) -> float:
        return _validate_finite_nonneg_float(value, field_name="rate")

    def active_rates(self, total_prompt_tokens: int) -> RateCard | TierRate:
        """Select the base card or highest matching long-context tier."""
        selected: RateCard | TierRate = self
        best_threshold = -1
        for tier in self.tiers:
            if total_prompt_tokens > tier.min_prompt_tokens and (
                tier.min_prompt_tokens > best_threshold
            ):
                selected = tier
                best_threshold = tier.min_prompt_tokens
        return selected

    def compute_usd(
        self,
        *,
        input_tokens: int,
        cached_input_tokens: int = 0,
        cache_write_5m_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        output_tokens: int = 0,
    ) -> float:
        """Compute USD cost for a single request's wire token counters."""
        raw_input = max(0, int(input_tokens))
        cached = max(0, int(cached_input_tokens))
        write_5m = max(0, int(cache_write_5m_tokens))
        write_1h = max(0, int(cache_write_1h_tokens))
        output = max(0, int(output_tokens))

        if self.cached_included_in_input:
            # OpenAI Responses input_tokens includes cached_tokens (and any
            # reported cache_write_tokens); floor fresh input at 0 against
            # malformed upstream counts.
            fresh_input = max(0, raw_input - cached - write_5m - write_1h)
            total_prompt_tokens = raw_input
        else:
            fresh_input = raw_input
            total_prompt_tokens = fresh_input + cached + write_5m + write_1h

        rates = self.active_rates(total_prompt_tokens)
        return (
            fresh_input * rates.input_per_m
            + cached * rates.cached_input_per_m
            + write_5m * rates.cache_write_5m_per_m
            + write_1h * rates.cache_write_1h_per_m
            + output * rates.output_per_m
        ) / 1_000_000.0


# Built-in editable default rate cards aligned with local_operator/model/registry.py
# and local_operator/model/configure.py published list rates (USD / MTok).
_CLAUDE_SONNET_5_5_CARD = RateCard(
    input_per_m=2.0,
    cached_input_per_m=0.20,
    cache_write_5m_per_m=2.50,
    cache_write_1h_per_m=4.00,
    output_per_m=10.0,
    cached_included_in_input=False,
)

_CLAUDE_OPUS_5_5_CARD = RateCard(
    input_per_m=4.0,
    cached_input_per_m=0.20,
    cache_write_5m_per_m=5.00,
    cache_write_1h_per_m=8.00,
    output_per_m=20.0,
    cached_included_in_input=False,
)

# OpenAI Sol models apply a 2x input / 2x cache / 1.5x output surcharge across
# the whole request once prompt tokens exceed 272,000.
_OPENAI_SOL_LONG_CONTEXT_TIER = TierRate(
    min_prompt_tokens=272_000,
    input_per_m=4.0,
    cached_input_per_m=0.20,
    cache_write_5m_per_m=5.00,
    cache_write_1h_per_m=5.00,
    output_per_m=15.0,
)

_GPT_6_2_SOL_CARD = RateCard(
    input_per_m=2.0,
    cached_input_per_m=0.10,
    cache_write_5m_per_m=2.50,
    cache_write_1h_per_m=2.50,
    output_per_m=10.0,
    cached_included_in_input=True,
    tiers=(_OPENAI_SOL_LONG_CONTEXT_TIER,),
)

_GPT_6_1_SOL_CARD = RateCard(
    input_per_m=2.0,
    cached_input_per_m=0.10,
    cache_write_5m_per_m=2.50,
    cache_write_1h_per_m=2.50,
    output_per_m=10.0,
    cached_included_in_input=True,
    tiers=(_OPENAI_SOL_LONG_CONTEXT_TIER,),
)

#: Built-in editable rate cards keyed by exact wire model IDs (both aggregator
#: ``provider/model`` spellings and direct-provider wire IDs).
DEFAULT_RATE_CARDS: Mapping[str, RateCard] = {
    "anthropic/claude-sonnet-5.5": _CLAUDE_SONNET_5_5_CARD,
    "anthropic/claude-sonnet-5-5": _CLAUDE_SONNET_5_5_CARD,
    "claude-sonnet-5.5": _CLAUDE_SONNET_5_5_CARD,
    "claude-sonnet-5-5": _CLAUDE_SONNET_5_5_CARD,
    "anthropic/claude-opus-5.5": _CLAUDE_OPUS_5_5_CARD,
    "anthropic/claude-opus-5-5": _CLAUDE_OPUS_5_5_CARD,
    "claude-opus-5.5": _CLAUDE_OPUS_5_5_CARD,
    "claude-opus-5-5": _CLAUDE_OPUS_5_5_CARD,
    "openai/gpt-6.2-sol": _GPT_6_2_SOL_CARD,
    "gpt-6.2-sol": _GPT_6_2_SOL_CARD,
    "openai/gpt-6.1-sol": _GPT_6_1_SOL_CARD,
    "gpt-6.1-sol": _GPT_6_1_SOL_CARD,
}


def default_rate_cards() -> dict[str, RateCard]:
    """Return a mutable shallow copy of :data:`DEFAULT_RATE_CARDS`."""
    return dict(DEFAULT_RATE_CARDS)


def _validate_http_url(value: str) -> str:
    stripped = value.strip()
    if not stripped or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in stripped):
        raise ValueError(
            f"upstream_base_url must be a valid http:// or https:// URL (got {value!r})"
        )
    if "?" in stripped or "#" in stripped:
        raise ValueError(f"upstream_base_url must not include query or fragment (got {value!r})")
    try:
        parsed = urllib.parse.urlsplit(stripped)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"upstream_base_url is malformed (got {value!r}): {exc}") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(
            f"upstream_base_url must use http:// or https:// with a host (got {value!r})"
        )
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"upstream_base_url must not contain userinfo (got {value!r})")
    if parsed.netloc.endswith(":") or (port is not None and not (1 <= port <= 65535)):
        raise ValueError(f"upstream_base_url has an invalid port (got {value!r})")
    if parsed.query or parsed.fragment:
        raise ValueError(f"upstream_base_url must not include query or fragment (got {value!r})")
    return stripped.rstrip("/")


class WireMeterConfig(BaseModel):
    """Configuration for :class:`WireMeterProxy`."""

    model_config = ConfigDict(extra="forbid")

    upstream_base_url: str
    ledger_path: Path
    port: int = Field(default=0, ge=0, le=65535)
    upstream_auth_mode: Literal["bearer", "x-api-key", "passthrough"] = "bearer"
    upstream_api_key_env: str | None = None
    model_alias_map: dict[str, str] = Field(default_factory=dict)
    force_stateless_responses: bool = False
    max_usd: float | None = Field(default=None, gt=0.0)
    rate_cards: dict[str, RateCard] = Field(default_factory=default_rate_cards)
    upstream_timeout_s: float = Field(default=600.0, gt=0.0)

    @field_validator("upstream_base_url")
    @classmethod
    def _validate_upstream_base_url(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("port", mode="before")
    @classmethod
    def _validate_port(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="port")

    @field_validator("upstream_api_key_env")
    @classmethod
    def _validate_api_key_env(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not _ENV_NAME_RE.match(stripped):
            raise ValueError(
                f"upstream_api_key_env must be a valid environment variable name (got {value!r})"
            )
        return stripped

    @field_validator("max_usd", mode="before")
    @classmethod
    def _validate_max_usd(cls, value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("max_usd must be a positive finite number")
        result = float(value)
        if not math.isfinite(result) or result <= 0.0:
            raise ValueError("max_usd must be a positive finite number")
        return result

    @field_validator("upstream_timeout_s", mode="before")
    @classmethod
    def _validate_timeout(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("upstream_timeout_s must be a positive finite number")
        result = float(value)
        if not math.isfinite(result) or result <= 0.0:
            raise ValueError("upstream_timeout_s must be a positive finite number")
        return result

    @model_validator(mode="after")
    def _validate_auth_combination(self) -> WireMeterConfig:
        if self.upstream_api_key_env and self.upstream_auth_mode == "passthrough":
            raise ValueError(
                "upstream_api_key_env cannot be set when upstream_auth_mode='passthrough'"
            )
        return self


# ---------------------------------------------------------------------------
# Wire payload & SSE/JSON usage parsing helpers
# ---------------------------------------------------------------------------


def _nonneg_int(mapping: Mapping[str, Any], key: str) -> int | None:
    value = mapping.get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _finite_nonneg_float(mapping: Mapping[str, Any], key: str) -> float | None:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return parsed


def _bounded_wire_model(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    trimmed = value.strip()
    if not trimmed or len(trimmed) > _MAX_WIRE_MODEL_CHARS:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in trimmed):
        return None
    return trimmed


def _extract_served_provider(mapping: Mapping[str, Any]) -> str | None:
    """Extract an optional upstream provider name (e.g. OpenRouter ``provider``)."""
    raw = mapping.get("provider")
    if isinstance(raw, Mapping):
        raw = raw.get("name")
    return _bounded_wire_model(raw)


def _scrubbed_bounded_model(value: str | None, secrets: Sequence[str]) -> str | None:
    if value is None:
        return None
    normalized = value.encode("utf-8", errors="replace").decode("utf-8")
    return _bounded_wire_model(scrub_secrets(normalized, secrets))


def _bounded_scrubbed_error(text: str, secrets: Sequence[str]) -> str:
    # Normalize any lone surrogates before scrubbing, and ALWAYS scrub the full
    # text BEFORE truncating to MAX_ERROR_CHARS so a secret straddling the
    # truncation boundary can never survive as a plaintext prefix.
    normalized = text.encode("utf-8", errors="replace").decode("utf-8")
    cleaned = scrub_secrets(normalized, secrets).replace("\r", " ").replace("\n", " ").strip()
    if len(cleaned) <= MAX_ERROR_CHARS:
        return cleaned
    keep = max(0, MAX_ERROR_CHARS - len(_ERROR_TRUNCATION_SUFFIX))
    return cleaned[:keep] + _ERROR_TRUNCATION_SUFFIX


def _scrub_secret_from_bytes(body: bytes, secret: str | None) -> bytes:
    """Redact an upstream-injected secret from echoed 4xx/5xx error bytes."""
    if not body or not secret:
        return body
    result = body
    candidates = [secret]
    quoted = urllib.parse.quote(secret, safe="")
    if quoted and quoted != secret:
        candidates.append(quoted)
    marker_bytes = REDACTION_MARKER.encode("utf-8")
    for candidate in candidates:
        needle = candidate.encode("utf-8")
        if needle and needle in result:
            result = result.replace(needle, marker_bytes)
    return result


def _format_http_error_preview(http_status: int, body_bytes: bytes, secrets: Sequence[str]) -> str:
    """Decode a bounded error window, scrub secrets FIRST, then cap length."""
    if not body_bytes:
        return f"HTTP {http_status}"
    decoded = body_bytes[:_MAX_ERROR_SCRUB_BYTES].decode("utf-8", errors="replace")
    return _bounded_scrubbed_error(f"HTTP {http_status}: {decoded}", secrets)


def _decompress_gzip(data: bytes, max_bytes: int) -> bytes:
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            out = gz.read(max_bytes + 1)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"invalid gzip request body: {exc}") from exc
    if len(out) > max_bytes:
        raise ValueError(f"decompressed request body exceeds maximum size ({max_bytes} bytes)")
    return out


def _decompress_deflate(data: bytes, max_bytes: int) -> bytes:
    for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
        try:
            dec = zlib.decompressobj(wbits)
            out = dec.decompress(data, max_bytes + 1)
            if len(out) > max_bytes or dec.unconsumed_tail:
                raise ValueError(
                    f"decompressed request body exceeds maximum size ({max_bytes} bytes)"
                )
            out += dec.flush()
            if len(out) > max_bytes:
                raise ValueError(
                    f"decompressed request body exceeds maximum size ({max_bytes} bytes)"
                )
            if not dec.eof:
                raise ValueError("truncated deflate request body")
            return out
        except zlib.error:
            if wbits == -zlib.MAX_WBITS:
                raise ValueError("invalid deflate request body") from None
    raise ValueError("invalid deflate request body")


def _decompress_zstd(data: bytes, max_bytes: int) -> bytes:
    if _zstd_pep784 is not None:
        try:
            with _zstd_pep784.ZstdFile(io.BytesIO(data)) as zf:
                out = zf.read(max_bytes + 1)
        except Exception as exc:  # noqa: BLE001 — zstd codec errors vary across stdlib/backport
            raise ValueError(f"invalid zstd request body: {exc}") from exc
        if len(out) > max_bytes:
            raise ValueError(f"decompressed request body exceeds maximum size ({max_bytes} bytes)")
        return out
    if _zstandard_mod is not None:
        try:
            dctx = _zstandard_mod.ZstdDecompressor()
            with dctx.stream_reader(io.BytesIO(data)) as reader:
                out = reader.read(max_bytes + 1)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid zstd request body: {exc}") from exc
        if len(out) > max_bytes:
            raise ValueError(f"decompressed request body exceeds maximum size ({max_bytes} bytes)")
        return out
    raise ValueError("zstd decoder unavailable")


def _has_zstd_decoder() -> bool:
    return _zstd_pep784 is not None or _zstandard_mod is not None


def _decompress_request_body(
    raw_body: bytes,
    incoming_headers: email.message.Message,
) -> tuple[bytes | None, bool]:
    """Decode supported compressed POST bodies for inspection and forwarding.

    Returns ``(decoded_bytes, was_decompressed)``:
    - Uncompressed (no ``Content-Encoding`` or ``identity`` only): ``(raw_body, False)``.
    - Supported compression (``gzip`` / ``x-gzip`` / ``deflate`` / ``zstd``):
      decompresses in reverse coding order up to :data:`_MAX_REQUEST_BODY_BYTES`
      and returns ``(decoded_bytes, True)`` so callers strip ``Content-Encoding``.
    - Unrecognized encoding (e.g. ``br`` or custom): returns ``(None, False)``
      so callers pass ``raw_body`` and ``Content-Encoding`` through unmodified.
    """
    raw_headers = incoming_headers.get_all("Content-Encoding") or []
    codings = [tok.strip().lower() for hdr in raw_headers for tok in hdr.split(",") if tok.strip()]
    if not codings or all(c == "identity" for c in codings):
        return raw_body, False
    if not raw_body:
        return b"", False

    supported = {"identity", "gzip", "x-gzip", "deflate"}
    if _has_zstd_decoder():
        supported.add("zstd")
    if any(c not in supported for c in codings):
        return None, False

    current = raw_body
    for coding in reversed(codings):
        if coding == "identity":
            continue
        if coding in ("gzip", "x-gzip"):
            current = _decompress_gzip(current, _MAX_REQUEST_BODY_BYTES)
        elif coding == "deflate":
            current = _decompress_deflate(current, _MAX_REQUEST_BODY_BYTES)
        elif coding == "zstd":
            current = _decompress_zstd(current, _MAX_REQUEST_BODY_BYTES)
    return current, True


def _extract_sse_error_text(payload: Mapping[str, Any], *, event_name: str | None = None) -> str:
    """Format a concise diagnostic for an Anthropic or Responses SSE error frame."""
    event_type = payload.get("type")
    label = (
        str(event_type) if isinstance(event_type, str) and event_type else (event_name or "error")
    )
    err_obj = payload.get("error")
    if not isinstance(err_obj, Mapping):
        resp_obj = payload.get("response")
        if isinstance(resp_obj, Mapping) and isinstance(resp_obj.get("error"), Mapping):
            err_obj = resp_obj.get("error")
    if isinstance(err_obj, Mapping):
        err_kind = err_obj.get("type") or err_obj.get("code")
        err_msg = err_obj.get("message")
        parts: list[str] = []
        if isinstance(err_kind, str) and err_kind.strip():
            parts.append(err_kind.strip())
        if isinstance(err_msg, str) and err_msg.strip():
            parts.append(err_msg.strip())
        if parts:
            return f"sse_error ({label}): {': '.join(parts)}"
    msg = payload.get("message")
    if isinstance(msg, str) and msg.strip():
        return f"sse_error ({label}): {msg.strip()}"
    return f"sse_error ({label}): {json.dumps(dict(payload), ensure_ascii=False)}"


def _extract_tool_names(tools: Any) -> list[str]:
    if not isinstance(tools, list):
        return []
    names: list[str] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        fn_name = fn.get("name") if isinstance(fn, dict) else None
        raw_name = item.get("name") or fn_name or item.get("type")
        if isinstance(raw_name, str) and raw_name.strip():
            names.append(raw_name.strip())
    return sorted(names)


def _canonical_tools_sha256(tools: Any) -> str:
    tools_list = tools if isinstance(tools, list) else []
    encoded = json.dumps(
        tools_list,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _build_upstream_url(upstream_base_url: str, request_path: str, query: str) -> str:
    """Join ``upstream_base_url`` and ``request_path`` without doubling ``/v1``."""
    base = upstream_base_url.rstrip("/")
    path = request_path
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[3:]
    url = f"{base}{path}"
    if query:
        url = f"{url}?{query}"
    return url


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


class _WireUsageAccumulator:
    """Extracts wire served model, token counters, and provider USD from SSE or JSON."""

    def __init__(self, *, wire_family: Literal["anthropic", "responses"]) -> None:
        self.wire_family = wire_family
        self.wire_served_model: str | None = None
        self.served_provider: str | None = None
        self.input_tokens: int = 0
        self.cached_input_tokens: int = 0
        self.cache_write_5m_tokens: int = 0
        self.cache_write_1h_tokens: int = 0
        self.output_tokens: int = 0
        self.reasoning_tokens: int = 0
        self.provider_reported_usd: float | None = None
        self.usage_reported: bool = False
        self.saw_terminal_event: bool = False
        self.stream_error: str | None = None
        self._saw_anthropic_cache_split: bool = False

    def observe_sse_event(
        self, payload: Mapping[str, Any], *, event_name: str | None = None
    ) -> None:
        if self.wire_family == "anthropic":
            self._observe_anthropic_sse(payload, event_name=event_name)
        else:
            self._observe_responses_sse(payload, event_name=event_name)

    def observe_json_body(self, payload: Mapping[str, Any]) -> None:
        if self.wire_family == "anthropic":
            model = _bounded_wire_model(payload.get("model"))
            if model is not None:
                self.wire_served_model = model
            provider = _extract_served_provider(payload)
            if provider is not None:
                self.served_provider = provider
            usage = payload.get("usage")
            if isinstance(usage, Mapping):
                self._apply_anthropic_usage(usage)
            if payload.get("type") == "error":
                self.stream_error = _extract_sse_error_text(payload)
            return

        # OpenAI Responses JSON (top-level response object or wrapped under "response").
        response_obj = payload.get("response")
        target: Mapping[str, Any] = response_obj if isinstance(response_obj, Mapping) else payload
        model = _bounded_wire_model(target.get("model")) or _bounded_wire_model(
            payload.get("model")
        )
        if model is not None:
            self.wire_served_model = model
        provider = _extract_served_provider(target) or _extract_served_provider(payload)
        if provider is not None:
            self.served_provider = provider
        usage = target.get("usage")
        if not isinstance(usage, Mapping):
            usage = payload.get("usage")
        if isinstance(usage, Mapping):
            self._apply_responses_usage(usage)
        if payload.get("type") == "error" or target.get("status") == "failed":
            self.stream_error = _extract_sse_error_text(payload)

    def _observe_anthropic_sse(
        self, event: Mapping[str, Any], *, event_name: str | None = None
    ) -> None:
        top_provider = _extract_served_provider(event)
        if top_provider is not None:
            self.served_provider = top_provider
        event_type = event.get("type")
        if event_type == "message_start":
            message = event.get("message")
            if isinstance(message, Mapping):
                model = _bounded_wire_model(message.get("model"))
                if model is not None:
                    self.wire_served_model = model
                msg_provider = _extract_served_provider(message)
                if msg_provider is not None:
                    self.served_provider = msg_provider
                usage = message.get("usage")
                if isinstance(usage, Mapping):
                    self._apply_anthropic_usage(usage)
        elif event_type == "message_delta":
            usage = event.get("usage")
            if isinstance(usage, Mapping):
                self._apply_anthropic_usage(usage)
        elif event_type == "message_stop":
            self.saw_terminal_event = True
        elif event_type == "error" or event_name == "error":
            self.stream_error = _extract_sse_error_text(event, event_name=event_name)

    def _apply_anthropic_usage(self, usage: Mapping[str, Any]) -> None:
        inp = _nonneg_int(usage, "input_tokens")
        if inp is not None:
            self.input_tokens = inp
            self.usage_reported = True

        cache_read = _nonneg_int(usage, "cache_read_input_tokens")
        if cache_read is not None:
            self.cached_input_tokens = cache_read
            self.usage_reported = True

        out = _nonneg_int(usage, "output_tokens")
        if out is not None:
            self.output_tokens = out
            self.usage_reported = True

        reasoning = _nonneg_int(usage, "reasoning_tokens")
        if reasoning is not None:
            self.reasoning_tokens = reasoning
            self.usage_reported = True

        cache_creation = usage.get("cache_creation")
        has_split = isinstance(cache_creation, Mapping) and (
            "ephemeral_5m_input_tokens" in cache_creation
            or "ephemeral_1h_input_tokens" in cache_creation
        )
        if has_split and isinstance(cache_creation, Mapping):
            w5 = _nonneg_int(cache_creation, "ephemeral_5m_input_tokens")
            w1 = _nonneg_int(cache_creation, "ephemeral_1h_input_tokens")
            if w5 is not None or w1 is not None:
                self.cache_write_5m_tokens = w5 or 0
                self.cache_write_1h_tokens = w1 or 0
                self._saw_anthropic_cache_split = True
                self.usage_reported = True
        else:
            total_write = _nonneg_int(usage, "cache_creation_input_tokens")
            if total_write is not None:
                self.usage_reported = True
                # Preserve an earlier message_start 5m/1h split when a terminal
                # message_delta repeats only the aggregate total.
                if not (
                    self._saw_anthropic_cache_split
                    and total_write == self.cache_write_5m_tokens + self.cache_write_1h_tokens
                ):
                    self.cache_write_5m_tokens = total_write
                    self.cache_write_1h_tokens = 0

        cost = _finite_nonneg_float(usage, "cost")
        if cost is not None:
            self.provider_reported_usd = cost

    def _observe_responses_sse(
        self, event: Mapping[str, Any], *, event_name: str | None = None
    ) -> None:
        top_provider = _extract_served_provider(event)
        if top_provider is not None:
            self.served_provider = top_provider
        response_obj = event.get("response")
        if isinstance(response_obj, Mapping):
            model = _bounded_wire_model(response_obj.get("model"))
            if model is not None:
                self.wire_served_model = model
            resp_provider = _extract_served_provider(response_obj)
            if resp_provider is not None:
                self.served_provider = resp_provider
            usage = response_obj.get("usage")
            if isinstance(usage, Mapping):
                self._apply_responses_usage(usage)
        else:
            model = _bounded_wire_model(event.get("model"))
            if model is not None:
                self.wire_served_model = model
            usage = event.get("usage")
            if isinstance(usage, Mapping):
                self._apply_responses_usage(usage)

        event_type = event.get("type")
        if event_type in ("response.completed", "response.incomplete"):
            if isinstance(response_obj, Mapping) and response_obj.get("status") == "failed":
                self.stream_error = _extract_sse_error_text(event, event_name=event_name)
            else:
                self.saw_terminal_event = True
        elif event_type in ("response.failed", "error") or event_name == "error":
            self.stream_error = _extract_sse_error_text(event, event_name=event_name)

    def _apply_responses_usage(self, usage: Mapping[str, Any]) -> None:
        inp = _nonneg_int(usage, "input_tokens")
        if inp is not None:
            self.input_tokens = inp
            self.usage_reported = True

        out = _nonneg_int(usage, "output_tokens")
        if out is not None:
            self.output_tokens = out
            self.usage_reported = True

        input_details = usage.get("input_tokens_details")
        if isinstance(input_details, Mapping):
            cached = _nonneg_int(input_details, "cached_tokens")
            if cached is not None:
                self.cached_input_tokens = cached
                self.usage_reported = True
            cache_write = _nonneg_int(input_details, "cache_write_tokens")
            if cache_write is not None:
                self.cache_write_5m_tokens = cache_write
                self.usage_reported = True

        output_details = usage.get("output_tokens_details")
        if isinstance(output_details, Mapping):
            reasoning = _nonneg_int(output_details, "reasoning_tokens")
            if reasoning is not None:
                self.reasoning_tokens = reasoning
                self.usage_reported = True

        cost = _finite_nonneg_float(usage, "cost")
        if cost is not None:
            self.provider_reported_usd = cost


class _IncrementalSseParser:
    """Observe usage and completion independently of SSE byte relay."""

    _LINE_END = re.compile(rb"\r\n|[\r\n]")

    def __init__(self, accumulator: _WireUsageAccumulator) -> None:
        self._accumulator = accumulator
        self._buffer = b""
        self._after_cr = False
        self._data_lines: list[str] = []
        self._event_name: str | None = None
        self._first_line: bool = True
        self.completion_seen = False

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        # CR ends a line immediately: a client can dispatch on it before a
        # possible LF arrives. Skip that LF for parsing only, not for relay.
        if self._after_cr:
            chunk = chunk.removeprefix(b"\n")
        self._after_cr = chunk.endswith(b"\r")
        # Line breaks cannot occur inside a UTF-8 codepoint, so split lines
        # (and an initial BOM) can be decoded once their bytes are complete.
        data = self._buffer + chunk
        offset = 0
        for end in self._LINE_END.finditer(data):
            self._handle_line(data[offset : end.start()].decode("utf-8", errors="replace"))
            offset = end.end()
        self._buffer = data[offset:]

    def finish(self) -> None:
        if self._buffer:
            self._handle_line(self._buffer.decode("utf-8", errors="replace"))
            self._buffer = b""
        self._flush_event()

    def _handle_line(self, line: str) -> None:
        if self._first_line:
            self._first_line = False
            if line.startswith("\ufeff"):
                line = line[1:]
        if not line:
            self._flush_event()
            return
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            self._event_name = value.strip() or None
        elif field == "data":
            self._data_lines.append(value)

    def _flush_event(self) -> None:
        event_name = self._event_name
        self._event_name = None
        if not self._data_lines:
            return
        raw = "\n".join(self._data_lines).strip()
        self._data_lines.clear()
        if raw == "[DONE]" or event_name in {
            "message_stop",
            "response.completed",
            "response.incomplete",
            "response.failed",
            "error",
        }:
            # A client can stop on the SSE event name or a sentinel even when
            # the payload doesn't establish a successful provider completion.
            self.completion_seen = True
        if not raw or raw == "[DONE]":
            return
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            if event_name == "error":
                self._accumulator.stream_error = f"sse_error (error): {raw}"
            return
        if isinstance(parsed, Mapping):
            self._accumulator.observe_sse_event(parsed, event_name=event_name)
            self.completion_seen |= (
                self._accumulator.saw_terminal_event or self._accumulator.stream_error is not None
            )


def _write_sse_chunk(handler: _WireMeterRequestHandler, data: bytes) -> None:
    handler.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
    handler.wfile.flush()


# ---------------------------------------------------------------------------
# Threading loopback HTTP proxy server
# ---------------------------------------------------------------------------


class _LoopbackThreadingHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port: int, proxy: WireMeterProxy) -> None:
        self.proxy = proxy
        # Strictly bind IPv4 loopback; never 0.0.0.0.
        super().__init__(("127.0.0.1", port), _WireMeterRequestHandler)


class _WireMeterRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 — stdlib signature
        # Suppress default stderr access logging to keep CLI JSON stdout clean
        # and avoid leaking request paths/headers to stderr.
        return

    def _send_json_response(self, status: int, body: bytes) -> None:
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _read_request_body(self) -> bytes:
        te_headers = self.headers.get_all("Transfer-Encoding") or []
        te_tokens = [
            tok.strip().lower() for hdr in te_headers for tok in hdr.split(",") if tok.strip()
        ]
        if "chunked" in te_tokens:
            chunks: list[bytes] = []
            total_bytes = 0
            while True:
                size_line = self.rfile.readline(_MAX_CHUNK_LINE_BYTES)
                if not size_line:
                    raise ValueError("truncated chunked request body: missing chunk size line")
                if not size_line.endswith(b"\n"):
                    raise ValueError("chunk size line exceeds limit or missing newline")
                size_token = size_line.split(b";", 1)[0].strip()
                # Strictly require unsigned ASCII hex digits so signed values
                # such as "-1" can never reach rfile.read(-1) and hang.
                if not size_token or not _HEX_DIGITS_RE.fullmatch(size_token):
                    raise ValueError(f"invalid chunk size: {size_token!r}")
                chunk_len = int(size_token, 16)
                if chunk_len == 0:
                    while True:
                        trailer = self.rfile.readline(_MAX_CHUNK_LINE_BYTES)
                        if not trailer:
                            raise ValueError("truncated chunked request body: missing final CRLF")
                        if not trailer.endswith(b"\n"):
                            raise ValueError("chunk trailer line exceeds limit")
                        if trailer in (b"\r\n", b"\n"):
                            break
                    break
                if total_bytes + chunk_len > _MAX_REQUEST_BODY_BYTES:
                    raise ValueError(
                        f"request body exceeds maximum size ({_MAX_REQUEST_BODY_BYTES} bytes)"
                    )
                chunk_data = self.rfile.read(chunk_len)
                if len(chunk_data) < chunk_len:
                    raise ValueError("truncated chunked request body")
                chunks.append(chunk_data)
                total_bytes += chunk_len
                crlf = self.rfile.readline(_MAX_CHUNK_LINE_BYTES)
                if crlf not in (b"\r\n", b"\n"):
                    raise ValueError(f"invalid chunk terminator: {crlf!r}")
            return b"".join(chunks)

        raw_lengths = self.headers.get_all("Content-Length") or []
        if not raw_lengths:
            return b""
        normalized_lengths = [val.strip() for val in raw_lengths]
        if len(set(normalized_lengths)) > 1:
            raise ValueError(f"conflicting Content-Length headers: {raw_lengths!r}")
        raw_length = normalized_lengths[0]
        if not _UNSIGNED_INT_RE.fullmatch(raw_length):
            raise ValueError(f"invalid Content-Length header: {raw_length!r}")
        content_length = int(raw_length)
        if content_length > _MAX_REQUEST_BODY_BYTES:
            raise ValueError(f"request body exceeds maximum size ({_MAX_REQUEST_BODY_BYTES} bytes)")
        if content_length == 0:
            return b""
        data = self.rfile.read(content_length)
        if len(data) < content_length:
            raise ValueError("truncated request body")
        return data

    def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler verb
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/health":
            self._send_json_response(200, b'{"status":"ok"}')
            return
        if parsed.path in PROXIED_PATHS:
            self._send_json_response(
                405,
                b'{"type":"error","error":{"type":"method_not_allowed","message":"Use POST"}}',
            )
            return
        self._send_json_response(
            404,
            b'{"type":"error","error":{"type":"not_found","message":"Unsupported proxy path"}}',
        )

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler verb
        server = self.server
        assert isinstance(server, _LoopbackThreadingHTTPServer)
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path not in PROXIED_PATHS:
            self._send_json_response(
                404,
                b'{"type":"error","error":{"type":"not_found","message":"Unsupported proxy path"}}',
            )
            return
        server.proxy._handle_post(self, parsed)


class WireMeterProxy:
    """Transparent loopback HTTP wire-metering proxy.

    Use either as a context manager::

        with WireMeterProxy(config) as proxy:
            ...

    or via explicit :meth:`start` / :meth:`stop`.
    """

    def __init__(self, config: WireMeterConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._budget_cond = threading.Condition(self._lock)
        self._settling_sse = 0
        # Reuse the upstream connection-pool admission budget rather than
        # holding a follow-up indefinitely behind a provider's SSE tail.
        self._pool_timeout_s = min(30.0, config.upstream_timeout_s)
        self._inflight_lock = threading.Lock()
        self._inflight_cond = threading.Condition(self._inflight_lock)
        self._inflight_requests: int = 0
        self._stopping: bool = False
        self._server: _LoopbackThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._http_client: httpx.Client | None = None
        self._upstream_api_key: str | None = None
        self._seq: int = 0
        self._cumulative_usd: Fraction = Fraction(0)

    @property
    def config(self) -> WireMeterConfig:
        return self._config

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("WireMeterProxy is not running")
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def cumulative_usd(self) -> float:
        with self._lock:
            return float(self._cumulative_usd)

    def _load_existing_ledger_state(self) -> None:
        path = self._config.ledger_path
        if not path.exists():
            return
        seq = 0
        cumulative = Fraction(0)
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, Mapping):
                    continue
                row_seq = _nonneg_int(row, "seq")
                seq = max(seq + 1, row_seq or 0)
                eff = _finite_nonneg_float(row, "effective_usd")
                if eff is not None:
                    cumulative += Fraction(str(eff))
        self._seq = seq
        self._cumulative_usd = cumulative

    def start(self) -> WireMeterProxy:
        """Validate upstream credentials, bind ``127.0.0.1``, and begin serving."""
        if self._server is not None:
            return self

        api_key: str | None = None
        if self._config.upstream_api_key_env:
            raw_key = os.environ.get(self._config.upstream_api_key_env)
            if not raw_key or not raw_key.strip():
                raise RuntimeError(
                    f"Required upstream API key env var {self._config.upstream_api_key_env!r} "
                    "is missing or empty"
                )
            api_key = raw_key.strip()
        self._upstream_api_key = api_key

        self._config.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._load_existing_ledger_state()

        timeout = httpx.Timeout(
            connect=min(30.0, self._config.upstream_timeout_s),
            read=self._config.upstream_timeout_s,
            write=min(120.0, self._config.upstream_timeout_s),
            pool=self._pool_timeout_s,
        )
        # Disable ambient HTTP_PROXY env vars for loopback mock/local upstreams
        # so local tests are never hijacked by host proxy settings, and disable
        # redirects so injected auth headers can never follow a 3xx elsewhere.
        self._http_client = httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            trust_env=not _is_loopback_url(self._config.upstream_base_url),
        )
        try:
            self._server = _LoopbackThreadingHTTPServer(self._config.port, self)
        except Exception:
            self._http_client.close()
            self._http_client = None
            raise

        with self._inflight_cond:
            self._stopping = False
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name=f"wire-meter-{self.port}",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop accepting requests, drain active handlers, and close client."""
        with self._inflight_cond:
            self._stopping = True
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        # Drain in-flight handler threads before closing the shared httpx.Client
        # so active requests finish streaming and persist their final ledger row.
        deadline = time.monotonic() + _STOP_DRAIN_TIMEOUT_S
        with self._inflight_cond:
            while self._inflight_requests > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._inflight_cond.wait(timeout=remaining)
        client = self._http_client
        self._http_client = None
        if client is not None:
            client.close()

    def __enter__(self) -> WireMeterProxy:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _request_secrets(
        self, incoming_headers: email.message.Message | Mapping[str, str]
    ) -> list[str]:
        secrets: list[str] = []
        seen: set[str] = set()

        def _add(val: str | None) -> None:
            if val and val not in seen:
                seen.add(val)
                secrets.append(val)

        _add(self._upstream_api_key)
        for key, value in incoming_headers.items():
            if key.lower() in _AUTH_HEADER_NAMES:
                stripped = value.strip()
                _add(stripped)
                if stripped.lower().startswith("bearer "):
                    _add(stripped[7:].strip())
        return secrets

    def _build_forward_headers(
        self,
        incoming_headers: email.message.Message,
        *,
        strip_content_encoding: bool = False,
    ) -> list[tuple[str, str]]:
        connection_tokens: set[str] = set()
        for conn_val in incoming_headers.get_all("Connection") or ():
            for token in conn_val.split(","):
                tok = token.strip().lower()
                if tok:
                    connection_tokens.add(tok)

        strip_auth = bool(self._config.upstream_api_key_env)
        forwarded: list[tuple[str, str]] = []
        for name, value in incoming_headers.items():
            lower = name.lower()
            if lower in _HOP_BY_HOP_HEADERS or lower in connection_tokens:
                continue
            if strip_content_encoding and lower == "content-encoding":
                continue
            if strip_auth and lower in _AUTH_HEADER_NAMES:
                continue
            forwarded.append((name, value))

        # Request identity encoding from upstream so SSE/JSON parsing always
        # observes plain UTF-8 bytes and downstream chunked relay never sends
        # mismatched Content-Encoding headers.
        forwarded.append(("Accept-Encoding", "identity"))

        if self._upstream_api_key is not None:
            if self._config.upstream_auth_mode == "bearer":
                forwarded.append(("Authorization", f"Bearer {self._upstream_api_key}"))
            elif self._config.upstream_auth_mode == "x-api-key":
                forwarded.append(("x-api-key", self._upstream_api_key))
        return forwarded

    def _record_ledger_row(
        self,
        *,
        ts_start: float,
        ts_end: float,
        latency_s: float,
        path: str,
        http_status: int,
        request_model: str | None,
        upstream_model: str | None,
        wire_served_model: str | None,
        served_provider: str | None = None,
        outgoing_tools: list[str],
        outgoing_tools_sha256: str,
        input_tokens: int,
        cached_input_tokens: int,
        cache_write_5m_tokens: int,
        cache_write_1h_tokens: int,
        output_tokens: int,
        reasoning_tokens: int,
        provider_reported_usd: float | None,
        rate_card_usd: float | None,
        refused_by_cap: bool,
        error: str | None,
        secrets: Sequence[str],
        settling_sse: bool = False,
    ) -> None:
        cost_basis: Literal["provider_reported", "rate_card_list", "unknown"]
        if provider_reported_usd is not None:
            cost_basis = "provider_reported"
            effective_usd = provider_reported_usd
        elif rate_card_usd is not None:
            cost_basis = "rate_card_list"
            effective_usd = rate_card_usd
        else:
            cost_basis = "unknown"
            effective_usd = 0.0

        scrubbed_path = scrub_secrets(path, secrets)
        scrubbed_error = (
            _bounded_scrubbed_error(error, secrets) if error is not None and error != "" else None
        )
        scrubbed_request_model = _scrubbed_bounded_model(request_model, secrets)
        scrubbed_upstream_model = _scrubbed_bounded_model(upstream_model, secrets)
        scrubbed_wire_model = _scrubbed_bounded_model(wire_served_model, secrets)
        scrubbed_served_provider = _scrubbed_bounded_model(served_provider, secrets)
        row_ok = (not refused_by_cap) and (200 <= http_status < 300) and (scrubbed_error is None)

        with self._lock:
            self._seq += 1
            seq = self._seq
            self._cumulative_usd += Fraction(str(effective_usd))
            cumulative = float(self._cumulative_usd)
            row: dict[str, Any] = {
                "seq": seq,
                "ts_start": round(ts_start, 6),
                "ts_end": round(ts_end, 6),
                "latency_s": round(max(0.0, latency_s), 6),
                "path": scrubbed_path,
                "http_status": http_status,
                "ok": row_ok,
                "request_model": scrubbed_request_model,
                "upstream_model": scrubbed_upstream_model,
                "wire_served_model": scrubbed_wire_model,
                "served_provider": scrubbed_served_provider,
                "outgoing_tools": outgoing_tools,
                "outgoing_tools_sha256": outgoing_tools_sha256,
                "input_tokens": input_tokens,
                "cached_input_tokens": cached_input_tokens,
                "cache_write_5m_tokens": cache_write_5m_tokens,
                "cache_write_1h_tokens": cache_write_1h_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": reasoning_tokens,
                "provider_reported_usd": provider_reported_usd,
                "rate_card_usd": rate_card_usd,
                "cost_basis": cost_basis,
                "effective_usd": effective_usd,
                "cumulative_usd": cumulative,
                "refused_by_cap": refused_by_cap,
                "error": scrubbed_error,
            }
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            with self._config.ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
            if self._settling_sse:
                # A failed ledger append must not open admission. On success,
                # settle and notify on the same lock that guards the cap check.
                if settling_sse:
                    self._settling_sse -= 1
                self._budget_cond.notify_all()

    def _check_and_record_budget_refusal(
        self,
        *,
        ts_start: float,
        mono_start: float,
        path: str,
        request_model: str | None,
        upstream_model: str | None,
        outgoing_tools: list[str],
        outgoing_tools_sha256: str,
        secrets: Sequence[str],
    ) -> Literal[402, 503] | None:
        """Check settled spend or fail closed without contacting the upstream."""
        max_usd = self._config.max_usd
        if max_usd is None:
            return None
        cap_fraction = Fraction(str(max_usd))
        with self._budget_cond:
            self._budget_cond.wait_for(
                lambda: not self._settling_sse or self._cumulative_usd >= cap_fraction,
                timeout=self._pool_timeout_s,
            )
            if self._cumulative_usd >= cap_fraction:
                status: Literal[402, 503] = 402
                error = "budget_cap: Matched evaluation USD budget cap reached"
            elif self._settling_sse:
                status = 503
                error = "budget_pending: Previous SSE usage has not settled"
            else:
                return None
            ts_end = time.time()
            latency_s = time.monotonic() - mono_start
            self._seq += 1
            seq = self._seq
            cumulative = float(self._cumulative_usd)
            row: dict[str, Any] = {
                "seq": seq,
                "ts_start": round(ts_start, 6),
                "ts_end": round(ts_end, 6),
                "latency_s": round(max(0.0, latency_s), 6),
                "path": scrub_secrets(path, secrets),
                "http_status": status,
                "ok": False,
                "request_model": _scrubbed_bounded_model(request_model, secrets),
                "upstream_model": _scrubbed_bounded_model(upstream_model, secrets),
                "wire_served_model": None,
                "served_provider": None,
                "outgoing_tools": outgoing_tools,
                "outgoing_tools_sha256": outgoing_tools_sha256,
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_5m_tokens": 0,
                "cache_write_1h_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "provider_reported_usd": None,
                "rate_card_usd": None,
                "cost_basis": "unknown",
                "effective_usd": 0.0,
                "cumulative_usd": cumulative,
                "refused_by_cap": status == 402,
                "error": error,
            }
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            with self._config.ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
            return status

    def _compute_rate_card_usd(
        self,
        *,
        accumulator: _WireUsageAccumulator,
    ) -> float | None:
        if not accumulator.usage_reported or accumulator.wire_served_model is None:
            return None
        card = self._config.rate_cards.get(accumulator.wire_served_model)
        if card is None:
            return None
        return card.compute_usd(
            input_tokens=accumulator.input_tokens,
            cached_input_tokens=accumulator.cached_input_tokens,
            cache_write_5m_tokens=accumulator.cache_write_5m_tokens,
            cache_write_1h_tokens=accumulator.cache_write_1h_tokens,
            output_tokens=accumulator.output_tokens,
        )

    def _handle_post(
        self,
        handler: _WireMeterRequestHandler,
        parsed: urllib.parse.SplitResult,
    ) -> None:
        with self._inflight_cond:
            self._inflight_requests += 1
        try:
            self._handle_post_inner(handler, parsed)
        finally:
            with self._inflight_cond:
                self._inflight_requests = max(0, self._inflight_requests - 1)
                if self._inflight_requests == 0:
                    self._inflight_cond.notify_all()

    def _handle_post_inner(
        self,
        handler: _WireMeterRequestHandler,
        parsed: urllib.parse.SplitResult,
    ) -> None:
        ts_start = time.time()
        mono_start = time.monotonic()
        display_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        secrets = self._request_secrets(handler.headers)

        try:
            raw_body = handler._read_request_body()
            decoded_body, was_decompressed = _decompress_request_body(raw_body, handler.headers)
        except ValueError as exc:
            err_msg = _bounded_scrubbed_error(str(exc), secrets)
            self._record_ledger_row(
                ts_start=ts_start,
                ts_end=time.time(),
                latency_s=time.monotonic() - mono_start,
                path=display_path,
                http_status=400,
                request_model=None,
                upstream_model=None,
                wire_served_model=None,
                outgoing_tools=[],
                outgoing_tools_sha256=_canonical_tools_sha256([]),
                input_tokens=0,
                cached_input_tokens=0,
                cache_write_5m_tokens=0,
                cache_write_1h_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                provider_reported_usd=None,
                rate_card_usd=None,
                refused_by_cap=False,
                error=err_msg,
                secrets=secrets,
            )
            handler._send_json_response(
                400,
                json.dumps(
                    {"type": "error", "error": {"type": "invalid_request", "message": err_msg}},
                    separators=(",", ":"),
                ).encode("utf-8"),
            )
            return

        request_model: str | None = None
        upstream_model: str | None = None
        outgoing_tools: list[str] = []
        outgoing_tools_sha256 = _canonical_tools_sha256([])
        forward_body = decoded_body if was_decompressed and decoded_body is not None else raw_body
        strip_content_encoding = was_decompressed

        payload: Any = None
        if decoded_body is not None:
            try:
                payload = json.loads(decoded_body.decode("utf-8")) if decoded_body else None
            except (UnicodeDecodeError, json.JSONDecodeError):
                payload = None

        if isinstance(payload, dict):
            raw_model = payload.get("model")
            if isinstance(raw_model, str) and raw_model.strip():
                request_model = raw_model.strip()
                upstream_model = request_model
            raw_tools = payload.get("tools")
            outgoing_tools = _extract_tool_names(raw_tools)
            outgoing_tools_sha256 = _canonical_tools_sha256(raw_tools)

            modified = False
            if request_model is not None and request_model in self._config.model_alias_map:
                upstream_model = self._config.model_alias_map[request_model]
                payload["model"] = upstream_model
                modified = True
            if (
                parsed.path in OPENAI_RESPONSES_PATHS
                and self._config.force_stateless_responses
                and payload.get("store") is not False
            ):
                payload["store"] = False
                modified = True
            if modified:
                forward_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                strip_content_encoding = True

        # Controller-side USD spend stop checked under lock BEFORE upstream I/O.
        refusal_status = self._check_and_record_budget_refusal(
            ts_start=ts_start,
            mono_start=mono_start,
            path=display_path,
            request_model=request_model,
            upstream_model=upstream_model,
            outgoing_tools=outgoing_tools,
            outgoing_tools_sha256=outgoing_tools_sha256,
            secrets=secrets,
        )
        if refusal_status is not None:
            body = _BUDGET_CAP_BODY if refusal_status == 402 else _BUDGET_PENDING_BODY
            handler._send_json_response(refusal_status, body)
            return

        wire_family: Literal["anthropic", "responses"] = (
            "anthropic" if parsed.path in ANTHROPIC_MESSAGES_PATHS else "responses"
        )
        accumulator = _WireUsageAccumulator(wire_family=wire_family)
        upstream_url = _build_upstream_url(
            self._config.upstream_base_url,
            parsed.path,
            parsed.query,
        )
        forward_headers = self._build_forward_headers(
            handler.headers, strip_content_encoding=strip_content_encoding
        )
        http_status = 0
        error_text: str | None = None
        sse_2xx = False
        sse_drain_timed_out = False
        sse_headers_started = False
        sse_http_complete = False
        settling_sse = False
        downstream_error: OSError | None = None
        buffered_reply: tuple[list[tuple[str, str]], bytes] | None = None
        transport_error_body: bytes | None = None

        client = self._http_client
        if client is None:
            error_text = "WireMeterProxy HTTP client is closed"
            self._record_ledger_row(
                ts_start=ts_start,
                ts_end=time.time(),
                latency_s=time.monotonic() - mono_start,
                path=display_path,
                http_status=503,
                request_model=request_model,
                upstream_model=upstream_model,
                wire_served_model=None,
                outgoing_tools=outgoing_tools,
                outgoing_tools_sha256=outgoing_tools_sha256,
                input_tokens=0,
                cached_input_tokens=0,
                cache_write_5m_tokens=0,
                cache_write_1h_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                provider_reported_usd=None,
                rate_card_usd=None,
                refused_by_cap=False,
                error=error_text,
                secrets=secrets,
            )
            handler._send_json_response(
                503,
                b'{"type":"error","error":{"type":"proxy_closed","message":"Proxy shutting down"}}',
            )
            return

        try:
            with client.stream(
                "POST",
                upstream_url,
                headers=forward_headers,
                content=forward_body,
            ) as upstream_resp:
                http_status = upstream_resp.status_code
                header_provider = _bounded_wire_model(
                    upstream_resp.headers.get("x-openrouter-provider")
                )
                if header_provider is not None:
                    accumulator.served_provider = header_provider
                content_type = upstream_resp.headers.get("content-type", "")
                is_sse = "text/event-stream" in content_type.lower()

                resp_conn_tokens: set[str] = set()
                for conn_val in upstream_resp.headers.get_list("connection"):
                    for token in conn_val.split(","):
                        tok = token.strip().lower()
                        if tok:
                            resp_conn_tokens.add(tok)

                downstream_headers: list[tuple[str, str]] = []
                for name, value in upstream_resp.headers.multi_items():
                    lower = name.lower()
                    if (
                        lower in _RESPONSE_STRIP_HEADERS
                        or lower in resp_conn_tokens
                        or lower in _AUTH_HEADER_NAMES
                    ):
                        continue
                    downstream_headers.append((name, value))

                if is_sse and 200 <= http_status < 300:
                    sse_2xx = True
                    handler.close_connection = True
                    sse_headers_started = True
                    disconnect_deadline: float | None = None
                    drain_lock = threading.Lock()
                    drain_finished = False
                    drain_timed_out = False
                    drain_timer: threading.Timer | None = None
                    network_stream = upstream_resp.extensions.get("network_stream")
                    raw_sock = (
                        network_stream.get_extra_info("socket")
                        if network_stream is not None and hasattr(network_stream, "get_extra_info")
                        else None
                    )

                    def _disarm_drain() -> None:
                        nonlocal drain_finished, drain_timer
                        with drain_lock:
                            drain_finished = True
                            timer = drain_timer
                            drain_timer = None
                        if timer is not None:
                            timer.cancel()

                    # Disarm the stall timer BEFORE ``upstream_resp.close()``
                    # returns the keep-alive socket to ``httpx``'s pool at EOF
                    # (``iter_raw()`` calls ``self.close()`` before the loop
                    # exits), so a late timer can never shut down a socket
                    # already reused by a follow-up request.
                    original_resp_close = upstream_resp.close

                    def _close_after_disarm() -> None:
                        _disarm_drain()
                        original_resp_close()

                    upstream_resp.close = _close_after_disarm  # type: ignore[method-assign]

                    def _abort_stalled_drain() -> None:
                        nonlocal drain_timed_out
                        with drain_lock:
                            if drain_finished:
                                return
                            drain_timed_out = True
                            if raw_sock is not None:
                                try:
                                    raw_sock.shutdown(socket.SHUT_RDWR)
                                except OSError:
                                    pass

                    def _begin_disconnect_drain(exc: OSError, *, completion_seen: bool) -> None:
                        nonlocal downstream_error, disconnect_deadline, drain_timer, settling_sse
                        if downstream_error is not None:
                            return
                        downstream_error = exc
                        # Hold max_usd cap admission until this draining stream
                        # settles its spend, even when the client disconnected
                        # before semantic completion.
                        if self._config.max_usd is not None and not settling_sse:
                            with self._lock:
                                self._settling_sse += 1
                                settling_sse = True
                        # Once semantic completion was already observed, preserve
                        # post-completion late-usage settlement even when
                        # _CLIENT_DISCONNECT_DRAIN_TIMEOUT_S is 0.0.
                        if completion_seen:
                            return
                        timeout_s = max(0.0, float(_CLIENT_DISCONNECT_DRAIN_TIMEOUT_S))
                        disconnect_deadline = time.monotonic() + timeout_s
                        if timeout_s == 0.0:
                            _abort_stalled_drain()
                        else:
                            timer = threading.Timer(timeout_s, _abort_stalled_drain)
                            timer.daemon = True
                            with drain_lock:
                                if not drain_finished:
                                    drain_timer = timer
                                    timer.start()

                    try:
                        try:
                            handler.send_response(http_status)
                            for name, value in downstream_headers:
                                handler.send_header(name, value)
                            handler.send_header("Transfer-Encoding", "chunked")
                            handler.send_header("Connection", "close")
                            handler.end_headers()
                        except OSError as exc:
                            _begin_disconnect_drain(exc, completion_seen=False)

                        sse_parser = _IncrementalSseParser(accumulator)
                        try:
                            for chunk in upstream_resp.iter_bytes():
                                with drain_lock:
                                    if drain_timed_out:
                                        break
                                if (
                                    disconnect_deadline is not None
                                    and time.monotonic() >= disconnect_deadline
                                ):
                                    with drain_lock:
                                        drain_timed_out = True
                                    break
                                if not chunk:
                                    continue
                                # Account for the entire read before any downstream write
                                # can fail. Mark completion before the client can act on
                                # it, without holding back terminal or keepalive bytes.
                                sse_parser.feed(chunk)
                                if (
                                    self._config.max_usd is not None
                                    and sse_parser.completion_seen
                                    and not settling_sse
                                ):
                                    with self._lock:
                                        self._settling_sse += 1
                                        settling_sse = True
                                if downstream_error is None:
                                    try:
                                        _write_sse_chunk(handler, chunk)
                                    except OSError as exc:
                                        # Never abort consuming upstream while HTTP 200 SSE
                                        # is still streaming: draining to terminal event
                                        # (bounded by _CLIENT_DISCONNECT_DRAIN_TIMEOUT_S)
                                        # captures exact wire_served_model, usage, and cost.
                                        _begin_disconnect_drain(
                                            exc, completion_seen=sse_parser.completion_seen
                                        )
                        except (httpx.HTTPError, OSError, RuntimeError):
                            with drain_lock:
                                timed_out = drain_timed_out
                            if not timed_out:
                                raise
                        sse_parser.finish()
                    finally:
                        _disarm_drain()

                    with drain_lock:
                        sse_drain_timed_out = drain_timed_out
                    if sse_drain_timed_out and downstream_error is not None:
                        error_text = f"client_disconnect_drain_timeout: {downstream_error}"
                    elif accumulator.stream_error is not None:
                        error_text = accumulator.stream_error
                    elif not accumulator.saw_terminal_event:
                        expected = (
                            "message_stop"
                            if wire_family == "anthropic"
                            else "response.completed/response.incomplete"
                        )
                        error_text = (
                            "incomplete_sse_stream: stream ended before terminal event "
                            f"({expected})"
                        )
                else:
                    body_chunks: list[bytes] = []
                    total_bytes = 0
                    for chunk in upstream_resp.iter_bytes():
                        if not chunk:
                            continue
                        body_chunks.append(chunk)
                        total_bytes += len(chunk)
                    body_bytes = b"".join(body_chunks)

                    if is_sse:
                        body_parser = _IncrementalSseParser(accumulator)
                        body_parser.feed(body_bytes[:_MAX_JSON_INSPECT_BYTES])
                        body_parser.finish()
                    elif total_bytes <= _MAX_JSON_INSPECT_BYTES:
                        try:
                            parsed_body = json.loads(body_bytes.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            parsed_body = None
                        if isinstance(parsed_body, Mapping):
                            accumulator.observe_json_body(parsed_body)

                    if http_status >= 400:
                        # Scrub any proxy-injected upstream API key before
                        # echoing a 4xx/5xx error body back to the client and
                        # scrub the full bounded error preview BEFORE slicing
                        # to MAX_ERROR_CHARS for ledger.jsonl.
                        body_bytes = _scrub_secret_from_bytes(body_bytes, self._upstream_api_key)
                        error_text = _format_http_error_preview(http_status, body_bytes, secrets)
                    elif accumulator.stream_error is not None:
                        error_text = accumulator.stream_error

                    buffered_reply = downstream_headers, body_bytes
            sse_http_complete = sse_headers_started and downstream_error is None
            if downstream_error is not None and error_text is None:
                error_text = f"{type(downstream_error).__name__}: {downstream_error}"
        except (httpx.HTTPError, OSError, RuntimeError) as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            if not sse_headers_started:
                transport_error_body = json.dumps(
                    {
                        "type": "error",
                        "error": {
                            "type": "upstream_transport_error",
                            "message": _bounded_scrubbed_error(error_text, secrets),
                        },
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
        finally:
            ts_end = time.time()
            latency_s = time.monotonic() - mono_start
            if sse_2xx and (not accumulator.saw_terminal_event or sse_drain_timed_out):
                # Never synthesize a rate-card price from partial/incomplete or
                # drain-timed-out 2xx SSE usage (e.g. Anthropic message_start
                # reports model + output_tokens=1 before generation completes):
                # fail closed as cost_basis="unknown" unless the provider
                # explicitly reported a USD cost.
                rate_card_usd = None
            else:
                rate_card_usd = self._compute_rate_card_usd(accumulator=accumulator)
            self._record_ledger_row(
                ts_start=ts_start,
                ts_end=ts_end,
                latency_s=latency_s,
                path=display_path,
                http_status=http_status,
                request_model=request_model,
                upstream_model=upstream_model,
                wire_served_model=accumulator.wire_served_model,
                served_provider=accumulator.served_provider,
                outgoing_tools=outgoing_tools,
                outgoing_tools_sha256=outgoing_tools_sha256,
                input_tokens=accumulator.input_tokens,
                cached_input_tokens=accumulator.cached_input_tokens,
                cache_write_5m_tokens=accumulator.cache_write_5m_tokens,
                cache_write_1h_tokens=accumulator.cache_write_1h_tokens,
                output_tokens=accumulator.output_tokens,
                reasoning_tokens=accumulator.reasoning_tokens,
                provider_reported_usd=accumulator.provider_reported_usd,
                rate_card_usd=rate_card_usd,
                refused_by_cap=False,
                error=error_text,
                secrets=secrets,
                settling_sse=settling_sse,
            )

        # HTTP completion follows the ledger commit even for an empty body.
        # Socket I/O stays outside the budget lock; a final write failure
        # cannot undo the upstream result or cause a second charge.
        try:
            if transport_error_body is not None:
                handler._send_json_response(502, transport_error_body)
            elif sse_http_complete:
                handler.wfile.write(b"0\r\n\r\n")
                handler.wfile.flush()
            elif buffered_reply is not None:
                downstream_headers, buffered_body = buffered_reply
                handler.close_connection = True
                handler.send_response(http_status)
                for name, value in downstream_headers:
                    handler.send_header(name, value)
                handler.send_header("Content-Length", str(len(buffered_body)))
                handler.send_header("Connection", "close")
                handler.end_headers()
                if buffered_body:
                    handler.wfile.write(buffered_body)
                handler.wfile.flush()
        except OSError:
            # The upstream result (including its spend) is already committed.
            pass


# ---------------------------------------------------------------------------
# Ledger summary & matched-arm parity verification
# ---------------------------------------------------------------------------


def summarize_ledger(path: str | Path) -> dict[str, Any]:
    """Summarize a JSONL ledger written by :class:`WireMeterProxy`."""
    ledger_file = Path(path)
    requests = 0
    ok_requests = 0
    failed_requests = 0
    cap_refusals = 0
    unknown_cost_requests = 0
    missing_wire_model_requests = 0
    provider_reported_requests = 0
    rate_card_requests = 0

    wire_served_models: set[str] = set()
    outgoing_tool_sets: set[tuple[str, ...]] = set()
    outgoing_tools_sha256_sets: set[str] = set()

    input_tokens = 0
    cached_input_tokens = 0
    cache_write_5m_tokens = 0
    cache_write_1h_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0

    provider_reported_usd = Fraction(0)
    rate_card_usd = Fraction(0)
    effective_usd = Fraction(0)

    if ledger_file.exists():
        with ledger_file.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not isinstance(row, Mapping):
                    raise ValueError(
                        f"ledger line {line_num} in {ledger_file} is not a JSON object"
                    )
                requests += 1

                refused = bool(row.get("refused_by_cap"))
                status = int(row.get("http_status") or 0)
                has_error = bool(row.get("error"))
                explicit_ok = row.get("ok")
                accepted = not refused and 200 <= status < 300
                is_ok = accepted and not has_error and explicit_ok is not False

                req_in = _nonneg_int(row, "input_tokens") or 0
                req_cached = _nonneg_int(row, "cached_input_tokens") or 0
                req_w5 = _nonneg_int(row, "cache_write_5m_tokens") or 0
                req_w1 = _nonneg_int(row, "cache_write_1h_tokens") or 0
                req_out = _nonneg_int(row, "output_tokens") or 0
                req_reason = _nonneg_int(row, "reasoning_tokens") or 0
                total_req_tokens = req_in + req_cached + req_w5 + req_w1 + req_out + req_reason
                # A 2xx can be billable even if the stream breaks before any
                # usage arrives. For non-2xx failures, keep requiring observed
                # tokens before treating missing billing data as a parity failure.
                requires_billing_coverage = accepted or (not refused and total_req_tokens > 0)

                if refused:
                    cap_refusals += 1
                elif is_ok:
                    ok_requests += 1
                else:
                    failed_requests += 1

                wire_model = _bounded_wire_model(row.get("wire_served_model"))
                if wire_model is not None:
                    wire_served_models.add(wire_model)
                elif requires_billing_coverage:
                    missing_wire_model_requests += 1

                if not refused:
                    raw_tools = row.get("outgoing_tools")
                    if isinstance(raw_tools, list):
                        tool_tuple = tuple(sorted(str(t) for t in raw_tools if isinstance(t, str)))
                        outgoing_tool_sets.add(tool_tuple)
                    tools_hash = row.get("outgoing_tools_sha256")
                    if isinstance(tools_hash, str) and tools_hash:
                        outgoing_tools_sha256_sets.add(tools_hash)

                input_tokens += req_in
                cached_input_tokens += req_cached
                cache_write_5m_tokens += req_w5
                cache_write_1h_tokens += req_w1
                output_tokens += req_out
                reasoning_tokens += req_reason

                prov_usd = _finite_nonneg_float(row, "provider_reported_usd")
                if prov_usd is not None:
                    provider_reported_usd += Fraction(str(prov_usd))
                    provider_reported_requests += 1

                rc_usd = _finite_nonneg_float(row, "rate_card_usd")
                if rc_usd is not None:
                    rate_card_usd += Fraction(str(rc_usd))
                    rate_card_requests += 1

                eff_usd = _finite_nonneg_float(row, "effective_usd")
                if eff_usd is not None:
                    effective_usd += Fraction(str(eff_usd))

                cost_basis = row.get("cost_basis")
                if requires_billing_coverage and cost_basis == "unknown":
                    unknown_cost_requests += 1

    return {
        "requests": requests,
        "ok_requests": ok_requests,
        "failed_requests": failed_requests,
        "cap_refusals": cap_refusals,
        "wire_served_models": sorted(wire_served_models),
        "missing_wire_model_requests": missing_wire_model_requests,
        "outgoing_tool_sets": [list(t) for t in sorted(outgoing_tool_sets)],
        "outgoing_tools_sha256_sets": sorted(outgoing_tools_sha256_sets),
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "cache_write_5m_tokens": cache_write_5m_tokens,
        "cache_write_1h_tokens": cache_write_1h_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "provider_reported_usd": float(provider_reported_usd),
        "provider_reported_requests": provider_reported_requests,
        "rate_card_usd": float(rate_card_usd),
        "rate_card_requests": rate_card_requests,
        "effective_usd": float(effective_usd),
        "unknown_cost_requests": unknown_cost_requests,
    }


def check_parity(
    summary_a: Mapping[str, Any],
    summary_b: Mapping[str, Any],
    *,
    allowed_models: set[str],
    require_tool_parity: bool = True,
    require_tools_sha256_parity: bool = False,
) -> dict[str, Any]:
    """Verify served-model, cost-accounting, and tool-surface parity between two arms.

    Returns a JSON-serializable report containing ``passed`` and explicit
    machine-readable ``failures`` records (``code``, ``arm``, ``message``,
    ``details``).
    """
    failures: list[dict[str, Any]] = []
    allowed = {m.strip() for m in allowed_models if isinstance(m, str) and m.strip()}
    if not allowed:
        failures.append(
            {
                "code": "empty_allowed_models",
                "arm": "pair",
                "message": "allowed_models must contain at least one permitted wire model ID",
                "details": {},
            }
        )

    for arm_name, summary in (("a", summary_a), ("b", summary_b)):
        ok_reqs = int(summary.get("ok_requests") or 0)
        if ok_reqs <= 0:
            failures.append(
                {
                    "code": "no_ok_requests",
                    "arm": arm_name,
                    "message": f"Arm {arm_name!r} recorded zero successful HTTP 2xx requests",
                    "details": {"ok_requests": ok_reqs},
                }
            )

        missing_model = int(summary.get("missing_wire_model_requests") or 0)
        served_models = sorted(
            {str(m) for m in (summary.get("wire_served_models") or ()) if isinstance(m, str)}
        )
        if missing_model > 0 or (ok_reqs > 0 and not served_models):
            failures.append(
                {
                    "code": "missing_wire_model",
                    "arm": arm_name,
                    "message": (
                        f"Arm {arm_name!r} has {missing_model} request(s) requiring "
                        "billing coverage without a wire-reported served model"
                    ),
                    "details": {
                        "missing_wire_model_requests": missing_model,
                        "wire_served_models": served_models,
                    },
                }
            )

        disallowed = sorted(set(served_models) - allowed)
        if disallowed:
            failures.append(
                {
                    "code": "disallowed_served_model",
                    "arm": arm_name,
                    "message": (
                        f"Arm {arm_name!r} served disallowed wire model(s): {disallowed} "
                        f"(allowed: {sorted(allowed)})"
                    ),
                    "details": {
                        "disallowed_models": disallowed,
                        "wire_served_models": served_models,
                        "allowed_models": sorted(allowed),
                    },
                }
            )

        unknown_cost = int(summary.get("unknown_cost_requests") or 0)
        if unknown_cost > 0:
            failures.append(
                {
                    "code": "unknown_cost",
                    "arm": arm_name,
                    "message": (
                        f"Arm {arm_name!r} has {unknown_cost} request(s) with unknown cost "
                        "(neither provider-reported USD nor matching rate card)"
                    ),
                    "details": {"unknown_cost_requests": unknown_cost},
                }
            )

    tools_a = {
        tuple(sorted(str(t) for t in tool_set))
        for tool_set in (summary_a.get("outgoing_tool_sets") or ())
        if isinstance(tool_set, (list, tuple))
    }
    tools_b = {
        tuple(sorted(str(t) for t in tool_set))
        for tool_set in (summary_b.get("outgoing_tool_sets") or ())
        if isinstance(tool_set, (list, tuple))
    }
    hashes_a = {
        str(h) for h in (summary_a.get("outgoing_tools_sha256_sets") or ()) if isinstance(h, str)
    }
    hashes_b = {
        str(h) for h in (summary_b.get("outgoing_tools_sha256_sets") or ()) if isinstance(h, str)
    }
    tools_sha256_match = hashes_a == hashes_b

    if require_tool_parity and tools_a != tools_b:
        failures.append(
            {
                "code": "tool_surface_mismatch",
                "arm": "pair",
                "message": (
                    "Outgoing tool surfaces differ between arms: "
                    f"a={[list(t) for t in sorted(tools_a)]} vs "
                    f"b={[list(t) for t in sorted(tools_b)]}"
                ),
                "details": {
                    "arm_a_tool_sets": [list(t) for t in sorted(tools_a)],
                    "arm_b_tool_sets": [list(t) for t in sorted(tools_b)],
                },
            }
        )

    if require_tools_sha256_parity and not tools_sha256_match:
        failures.append(
            {
                "code": "tool_schema_hash_mismatch",
                "arm": "pair",
                "message": (
                    "Canonical outgoing tool schema SHA-256 digests differ between arms: "
                    f"a={sorted(hashes_a)} vs b={sorted(hashes_b)}"
                ),
                "details": {
                    "arm_a_hashes": sorted(hashes_a),
                    "arm_b_hashes": sorted(hashes_b),
                },
            }
        )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "allowed_models": sorted(allowed),
        "require_tool_parity": require_tool_parity,
        "require_tools_sha256_parity": require_tools_sha256_parity,
        "tools_sha256_match": tools_sha256_match,
    }


# ---------------------------------------------------------------------------
# CLI entrypoint (`python -m local_operator.evaluation.wire_meter`)
# ---------------------------------------------------------------------------


def _load_rate_cards_json(path: str | Path) -> dict[str, RateCard]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"rate cards file at {path} must be a JSON object mapping model -> card")
    cards = default_rate_cards()
    for model_id, card_data in raw.items():
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("rate card model key must be a non-empty string")
        cards[model_id.strip()] = RateCard.model_validate(card_data)
    return cards


def _parse_model_aliases(items: Sequence[str]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for item in items:
        src, sep, dst = item.partition("=")
        src = src.strip()
        dst = dst.strip()
        if not sep or not src or not dst:
            raise ValueError(f"invalid --model-alias {item!r}; expected SRC=DST")
        aliases[src] = dst
    return aliases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m local_operator.evaluation.wire_meter",
        description="Transparent loopback HTTP wire-metering and parity proxy.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser(
        "serve", help="Run the loopback wire-metering proxy until SIGINT/SIGTERM."
    )
    serve.add_argument("--upstream-base-url", required=True, help="Upstream API base URL.")
    serve.add_argument("--ledger", required=True, help="Path to the output JSONL wire ledger.")
    serve.add_argument("--port", type=int, default=0, help="Loopback port (default: 0 ephemeral).")
    serve.add_argument(
        "--upstream-auth-mode",
        choices=("bearer", "x-api-key", "passthrough"),
        default="bearer",
        help="Upstream authentication header mode.",
    )
    serve.add_argument(
        "--upstream-api-key-env",
        default=None,
        help="Env var holding the upstream API key (fails loudly if missing).",
    )
    serve.add_argument(
        "--model-alias",
        action="append",
        default=[],
        help="Optional SRC=DST request model alias rewrite (repeatable).",
    )
    serve.add_argument(
        "--force-stateless-responses",
        action="store_true",
        help="Force store=false on /responses requests (sets omitted or true store to false).",
    )
    serve.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="Optional controller-side cumulative USD stop cap (returns HTTP 402).",
    )
    serve.add_argument(
        "--rate-cards",
        default=None,
        help="Optional JSON file extending/overriding built-in per-model rate cards.",
    )
    serve.add_argument(
        "--ready-file",
        default=None,
        help="Optional path to atomically write bound URL/port JSON once listening.",
    )

    summarize_cmd = sub.add_parser("summarize", help="Summarize a wire-meter JSONL ledger.")
    summarize_cmd.add_argument("--ledger", required=True, help="Path to the wire ledger JSONL.")

    parity_cmd = sub.add_parser(
        "check-parity",
        help="Verify served-model, cost, and tool-surface parity across two arm ledgers.",
    )
    parity_cmd.add_argument("--ledger-a", required=True, help="Arm A JSONL ledger path.")
    parity_cmd.add_argument("--ledger-b", required=True, help="Arm B JSONL ledger path.")
    parity_cmd.add_argument(
        "--allowed-model",
        action="append",
        required=True,
        help="Permitted wire-reported served model ID (repeatable).",
    )
    parity_cmd.add_argument(
        "--no-require-tool-parity",
        action="store_true",
        help="Disable outgoing tool-name parity check (e.g. secondary native-product runs).",
    )
    parity_cmd.add_argument(
        "--require-tools-sha256-parity",
        action="store_true",
        help="Also require identical raw outgoing tool schema SHA-256 digests.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "summarize":
        try:
            summary = summarize_ledger(args.ledger)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"wire_meter: summarize failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "check-parity":
        try:
            summary_a = summarize_ledger(args.ledger_a)
            summary_b = summarize_ledger(args.ledger_b)
            report = check_parity(
                summary_a,
                summary_b,
                allowed_models=set(args.allowed_model),
                require_tool_parity=not args.no_require_tool_parity,
                require_tools_sha256_parity=bool(args.require_tools_sha256_parity),
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(
                f"wire_meter: check-parity failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 2
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["passed"] else 1

    # command == "serve"
    try:
        aliases = _parse_model_aliases(args.model_alias)
        rate_cards = (
            _load_rate_cards_json(args.rate_cards) if args.rate_cards else default_rate_cards()
        )
        config = WireMeterConfig(
            upstream_base_url=args.upstream_base_url,
            ledger_path=Path(args.ledger),
            port=args.port,
            upstream_auth_mode=args.upstream_auth_mode,
            upstream_api_key_env=args.upstream_api_key_env,
            model_alias_map=aliases,
            force_stateless_responses=bool(args.force_stateless_responses),
            max_usd=args.max_usd,
            rate_cards=rate_cards,
        )
    except Exception as exc:  # noqa: BLE001 — clean CLI error reporting
        print(f"wire_meter: invalid config: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    stop_event = threading.Event()

    def _on_signal(signum: int, _frame: Any) -> None:
        del signum
        stop_event.set()

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    try:
        with WireMeterProxy(config) as proxy:
            info = {
                "url": proxy.base_url,
                "port": proxy.port,
                "ledger": str(config.ledger_path),
                "pid": os.getpid(),
            }
            if args.ready_file:
                ready_path = Path(args.ready_file)
                ready_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(
                    ready_path,
                    json.dumps(info, indent=2, ensure_ascii=False) + "\n",
                    hidden=True,
                )
            print(json.dumps(info, ensure_ascii=False), flush=True)
            while not stop_event.is_set():
                stop_event.wait(timeout=0.25)
    except Exception as exc:  # noqa: BLE001 — clean CLI error reporting
        print(f"wire_meter: startup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGINT, prev_int)
        if prev_term is not None and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, prev_term)
    return 0


if __name__ == "__main__":
    sys.exit(main())
