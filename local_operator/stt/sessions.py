"""Shared async Radient proxy helpers for long-form transcription sessions.

Both the local FastAPI daemon (``/v1/stt/sessions*``) and the Mobile Relay
(``/api/transcribe/sessions*``) delegate through this module so credential
resolution, session-id validation, language normalization, cleanup mapping,
and upstream error translation stay identical on every surface.

Browsers and mobile clients never receive Radient credentials or dial Radient
directly: this module resolves credentials on the local host and runs the
synchronous :class:`~local_operator.clients.radient.RadientClient` methods off
the event loop via :func:`asyncio.to_thread`.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import requests
from pydantic import SecretStr

from local_operator.clients._http import APIError, scrub_secrets
from local_operator.clients.radient import RadientClient
from local_operator.env import DEFAULT_RADIENT_API_BASE_URL, resolve_radient_api_base_url
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.radient_credentials import (
    org_destination_refused_sentence,
    org_oauth_destination_allowed,
    resolve_radient_credential,
    resolve_radient_oauth_access,
)
from local_operator.stt.cleanup import normalize_language_hint, resolve_cleanup
from local_operator.stt.radient_cleanup import radient_cleanup_options

#: Strict wire grammar for Radient transcription session IDs (prevents path traversal).
TRANSCRIPTION_SESSION_ID_RE = re.compile(r"^tsess_[0-9a-fA-F-]+$")

#: Per-chunk upload ceiling matching ``agent-server``'s ``TranscriptionAdmissionGate``.
MAX_SESSION_CHUNK_BYTES = 25 * 1024 * 1024

#: Upstream HTTP statuses preserved verbatim so clients can act on dark-flag
#: rollouts (``501``), quota (``402``), missing/conflicting/expired sessions
#: (``404``/``409``/``410``), oversized chunks (``413``), rate limits (``429``),
#: and temporary outages (``503``).
_SESSION_PASSTHROUGH_STATUSES = frozenset(
    {400, 401, 402, 403, 404, 409, 410, 413, 422, 429, 501, 503}
)

_FALLBACK_CODE_BY_STATUS: dict[int, str] = {
    400: "invalid_request",
    401: "unauthorized",
    402: "insufficient_credits",
    403: "forbidden",
    404: "session_not_found",
    409: "session_conflict",
    410: "session_expired",
    413: "payload_too_large",
    422: "invalid_request",
    429: "rate_limited",
    501: "transcription_sessions_disabled",
    502: "transcription_session_upstream",
    503: "transcription_session_unavailable",
}

_HTML_OR_TRACE_RE = re.compile(
    r"(?:<!doctype\s+html|<html\b|<head\b|<body\b|traceback\s*\(most recent call last\))",
    re.IGNORECASE,
)


class TranscriptionSessionUnavailableError(RuntimeError):
    """Structured error raised when Radient transcription sessions cannot run locally."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def validate_transcription_session_id(session_id: str) -> str:
    """Validate and return a Radient transcription session ID, or raise ``ValueError``."""
    # Reject newlines explicitly because Python's ``$`` matches before a trailing ``\n``.
    if (
        not isinstance(session_id, str)
        or not session_id
        or "\n" in session_id
        or "\r" in session_id
        or not TRANSCRIPTION_SESSION_ID_RE.fullmatch(session_id)
    ):
        raise ValueError("Invalid transcription session identifier.")
    return session_id


async def resolve_radient_session_client(
    config_dir: Path,
    base_url: Optional[str] = None,
    *,
    store: Optional[AuthStore] = None,
) -> RadientClient:
    """Resolve an authenticated ``RadientClient`` for chunked transcription sessions.

    Follows the same credential hierarchy as ``_transcribe_radient`` in
    :mod:`local_operator.clients.stt`: personal OAuth bearer first (guarded by
    :func:`org_oauth_destination_allowed` so an account token never leaks to an
    unapproved custom base URL), then ``RADIENT_API_KEY`` from ``AuthStore`` or
    the environment (since ``agent-server`` accepts both personal JWTs and API
    keys for transcription sessions).
    """
    resolved_base = resolve_radient_api_base_url(base_url)

    access = await resolve_radient_oauth_access(config_dir, resolved_base, store=store)
    if access is not None and access.access_token:
        return RadientClient(api_key=SecretStr(access.access_token), base_url=resolved_base)

    api_key = await resolve_radient_credential(config_dir, resolved_base, store=store)
    value = api_key.get_secret_value() if hasattr(api_key, "get_secret_value") else ""
    if value:
        return RadientClient(api_key=api_key, base_url=resolved_base)

    if not org_oauth_destination_allowed(resolved_base):
        raise TranscriptionSessionUnavailableError(
            status_code=400,
            code="radient_destination_refused",
            message=org_destination_refused_sentence(
                resolved_base, DEFAULT_RADIENT_API_BASE_URL
            ),
        )

    raise TranscriptionSessionUnavailableError(
        status_code=503,
        code="stt_unavailable",
        message=(
            "Radient is not signed in on this machine. "
            "Run `lop login radient` or configure RADIENT_API_KEY."
        ),
    )


def _extract_code_from_body(body: Optional[str]) -> Optional[str]:
    if not body:
        return None
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, Mapping):
        return None
    for key in ("error_code", "code"):
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    detail = parsed.get("detail")
    if isinstance(detail, Mapping):
        for key in ("error_code", "code"):
            val = detail.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _extract_plain_message(exc: APIError, status_code: int) -> str:
    candidate = ""
    if exc.body:
        try:
            parsed = json.loads(exc.body)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, Mapping):
            for key in ("error", "msg", "message"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    candidate = val.strip()
                    break
            if not candidate:
                detail = parsed.get("detail")
                if isinstance(detail, str) and detail.strip():
                    candidate = detail.strip()
                elif isinstance(detail, Mapping):
                    for key in ("message", "error", "detail"):
                        val = detail.get(key)
                        if isinstance(val, str) and val.strip():
                            candidate = val.strip()
                            break
    if not candidate:
        raw = str(exc).strip()
        # Strip any appended ", Response Body: ..." tail so raw bodies never surface.
        marker = ", Response Body:"
        if marker in raw:
            raw = raw.split(marker, 1)[0].strip()
        candidate = raw

    candidate = scrub_secrets(candidate).strip()
    if not candidate or _HTML_OR_TRACE_RE.search(candidate):
        if status_code == 501:
            return "Long-form transcription sessions are not enabled on this server."
        if status_code == 503:
            return "Transcription service is temporarily unavailable."
        return "Transcription session request failed."
    if len(candidate) > 500:
        candidate = candidate[:497].rstrip() + "..."
    return candidate


def map_session_api_error(exc: APIError) -> tuple[int, str, str]:
    """Map an upstream ``APIError`` onto ``(status_code, error_code, plain_message)``.

    Preserves actionable client/server statuses (including ``501``
    ``transcription_sessions_disabled`` for dark-flag fallback) and collapses
    unknown 5xx / transport failures to ``502``. Never surfaces raw HTML,
    stack traces, or credentials.
    """
    raw_status = exc.status_code
    if raw_status in _SESSION_PASSTHROUGH_STATUSES:
        status_code = raw_status
    else:
        status_code = 502

    code = (exc.code or "").strip() or (_extract_code_from_body(exc.body) or "")
    if not code:
        code = _FALLBACK_CODE_BY_STATUS.get(status_code, "transcription_session_upstream")
    code = scrub_secrets(code).strip() or "transcription_session_upstream"

    message = _extract_plain_message(exc, status_code)
    return status_code, code, message


def _session_cleanup_flags(
    cleanup: Optional[str],
    language: Optional[str],
    provider: Optional[str],
    remove_disfluencies: Optional[bool],
    include_audio_events: Optional[bool],
) -> tuple[Optional[bool], Optional[bool]]:
    """Resolve cleanup booleans from explicit flags or the shared cleanup mode."""
    if remove_disfluencies is not None or include_audio_events is not None:
        return remove_disfluencies, include_audio_events
    if cleanup is None:
        return None, None
    opts = radient_cleanup_options(
        resolve_cleanup(cleanup),
        None,
        language,
        provider=provider,
    )
    return opts["remove_disfluencies"], opts["include_audio_events"]


async def create_session(
    client: RadientClient,
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    language: Optional[str] = None,
    vad_mode: Optional[str] = None,
    cleanup: Optional[str] = None,
    remove_disfluencies: Optional[bool] = None,
    include_audio_events: Optional[bool] = None,
    idempotency_key: Optional[str] = None,
    session_id: Optional[str] = None,
    client_request_id: Optional[str] = None,
) -> dict[str, Any]:
    """Create a Radient long-form transcription session off the event loop."""
    normalized_language = normalize_language_hint(language)
    eff_remove, eff_events = _session_cleanup_flags(
        cleanup,
        normalized_language,
        provider,
        remove_disfluencies,
        include_audio_events,
    )
    return await asyncio.to_thread(
        client.create_transcription_session,
        provider=provider,
        model=model,
        language=normalized_language,
        vad_mode=vad_mode,
        remove_disfluencies=eff_remove,
        include_audio_events=eff_events,
        idempotency_key=idempotency_key,
        session_id=session_id,
        client_request_id=client_request_id,
    )


async def append_chunk(
    client: RadientClient,
    transcription_session_id: str,
    *,
    file_path: str,
    audio_bytes: bytes,
    chunk_index: int,
    idempotency_key: str,
    content_type: Optional[str] = None,
    session_id: Optional[str] = None,
    client_request_id: Optional[str] = None,
    post: Optional[Callable[..., requests.Response]] = None,
) -> dict[str, Any]:
    """Append one complete container audio chunk to a Radient transcription session."""
    valid_id = validate_transcription_session_id(transcription_session_id)
    if len(audio_bytes) > MAX_SESSION_CHUNK_BYTES:
        if MAX_SESSION_CHUNK_BYTES >= 1024 * 1024:
            limit_label = f"{MAX_SESSION_CHUNK_BYTES // (1024 * 1024)} MiB"
        elif MAX_SESSION_CHUNK_BYTES >= 1024:
            limit_label = f"{MAX_SESSION_CHUNK_BYTES // 1024} KiB"
        else:
            limit_label = f"{MAX_SESSION_CHUNK_BYTES} bytes"
        raise ValueError(f"Audio chunk exceeds the {limit_label} limit.")
    return await asyncio.to_thread(
        client.append_transcription_session_chunk,
        valid_id,
        file_path=file_path,
        audio_bytes=audio_bytes,
        chunk_index=chunk_index,
        idempotency_key=idempotency_key,
        content_type=content_type,
        session_id=session_id,
        client_request_id=client_request_id,
        post=post,
    )


async def complete_session(
    client: RadientClient,
    transcription_session_id: str,
    *,
    session_id: Optional[str] = None,
    client_request_id: Optional[str] = None,
) -> dict[str, Any]:
    """Finalize a Radient transcription session and flush any trailing buffered speech."""
    valid_id = validate_transcription_session_id(transcription_session_id)
    return await asyncio.to_thread(
        client.complete_transcription_session,
        valid_id,
        session_id=session_id,
        client_request_id=client_request_id,
    )


async def get_session(
    client: RadientClient,
    transcription_session_id: str,
    *,
    session_id: Optional[str] = None,
    client_request_id: Optional[str] = None,
) -> dict[str, Any]:
    """Retrieve the current state and accumulated metadata of a Radient transcription session."""
    valid_id = validate_transcription_session_id(transcription_session_id)
    return await asyncio.to_thread(
        client.get_transcription_session,
        valid_id,
        session_id=session_id,
        client_request_id=client_request_id,
    )


async def cancel_session(
    client: RadientClient,
    transcription_session_id: str,
    *,
    session_id: Optional[str] = None,
    client_request_id: Optional[str] = None,
) -> dict[str, Any]:
    """Cancel an in-progress Radient transcription session and release server-side buffers."""
    valid_id = validate_transcription_session_id(transcription_session_id)
    return await asyncio.to_thread(
        client.cancel_transcription_session,
        valid_id,
        session_id=session_id,
        client_request_id=client_request_id,
    )
