"""The speech-cascade server surface.

Two routes, both gated on the managed-mode boundary like the legacy
``/v1/transcriptions`` they extend (``_LEGACY_CONTROL_PATHS`` in
``server/app.py``):

* ``GET /v1/stt/paths`` — the resolver's report: every rung in cascade order,
  whether it is available, and why; plus whether the model the caller names
  accepts audio input (that flag is what a surface reads to offer the audio
  door when no STT rung exists).
* ``POST /v1/stt/transcriptions`` — the cascade executor over one uploaded
  audio part. 200 with the text, path and per-rung attempts; 409 with the
  structured ``stt_unavailable`` payload when no STT rung was available; 402 /
  502 exactly as the legacy route maps upstream failures (the executor
  classifies with the shared mapper in ``stt/errors.py``, so the two surfaces
  cannot disagree).

The legacy ``/v1/transcriptions`` route stays the Radient-only path (rung 1),
but since LOH-5 slice 3 it shares the same pure cleanup rules and additive
provenance fields; it is not a second behaviour. Surfaces migrate to this
family when they want the cascade.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any, NoReturn, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from pydantic import BaseModel, Field, SecretStr
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.status import (
    HTTP_201_CREATED,
    HTTP_400_BAD_REQUEST,
    HTTP_403_FORBIDDEN,
    HTTP_409_CONFLICT,
    HTTP_413_CONTENT_TOO_LARGE,
    HTTP_422_UNPROCESSABLE_CONTENT,
    HTTP_500_INTERNAL_SERVER_ERROR,
    HTTP_502_BAD_GATEWAY,
    HTTP_503_SERVICE_UNAVAILABLE,
)

from local_operator.clients._http import APIError
from local_operator.clients.radient import RadientClient
from local_operator.clients.radient_cost import RadientCost
from local_operator.config import ConfigManager
from local_operator.env import (
    DEFAULT_RADIENT_API_BASE_URL,
    EnvConfig,
    resolve_radient_api_base_url,
)
from local_operator.i18n.keys import wire_errors_media as _wm
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.radient_credentials import (
    org_destination_refused_sentence,
    org_oauth_destination_allowed,
    resolve_radient_oauth_access,
)
from local_operator.server.dependencies import (
    get_config_manager,
    get_env_config,
    get_provider_auth_store,
)
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.utils.executors import run_interactive
from local_operator.server.utils.voice_spend import (
    composer_session_dir,
    emit_voice_spend,
)
from local_operator.stt import AudioPath, AudioPathResolution
from local_operator.stt import audio as stt_audio
from local_operator.stt.cascade import (
    SttUnavailable,
    resolve_audio_path,
    transcribe_audio,
)
from local_operator.stt.cleanup import InvalidCleanupMode, configured_cleanup
from local_operator.stt.voice_lock import (
    CODE_CONSENT_REQUIRED,
    CODE_ENROLLMENT_AUDIO_INVALID,
    CODE_ISOLATION_UNAVAILABLE,
    CODE_PERSONAL_AUTH_REQUIRED,
    InvalidVoiceLockConfig,
    configured_voice_lock,
    extract_radient_enrollment_error,
    resolve_voice_lock_config,
)

logger = logging.getLogger(__name__)
router = APIRouter()


class SttAttemptPayload(BaseModel):
    """One rung's attempt, as the wire reports it."""

    path: AudioPath
    outcome: str
    detail: str = ""


class SttRemovedSpanPayload(BaseModel):
    """One span our cleanup rules removed, in raw-transcript coordinates."""

    start: int
    end: int
    kind: str
    token: str


class SttSpeakerIsolationPayload(BaseModel):
    """Stage A Voice Lock filtering metadata echoed on transcription responses."""

    applied: bool
    mode: str
    outcome: str
    degraded: bool = False
    degraded_reason: Optional[str] = None
    profile_id: Optional[str] = None
    model_id: Optional[str] = None
    sensitivity: Optional[str] = None
    speakers_detected: int = 0
    target_speakers_kept: list[str] = Field(default_factory=list)
    matched_speakers: list[str] = Field(default_factory=list)
    rejected_speakers: list[str] = Field(default_factory=list)
    target_confidence: Optional[float] = None
    top_match_confidence: Optional[float] = None
    unassigned_words_dropped: int = 0
    background_words_filtered: int = 0
    filter_latency_ms: Optional[int] = None


class VoiceProfileUpdateRequest(BaseModel):
    """JSON body for ``PATCH /v1/stt/voice-profiles/{profile_id}``."""

    label: Optional[str] = None
    sensitivity: Optional[str] = None
    is_default: Optional[bool] = None


class SttTranscriptionPayload(BaseModel):
    """The 200 body: the text, the rung that produced it, and the walk."""

    text: str
    path: AudioPath
    attempts: list[SttAttemptPayload]
    duration_s: float
    # The serving vendor can differ from the ledger provider (the hub).
    provider: str = ""
    # Same details as the channel ledger, including a nullable amount. The
    # opaque claim is for unsent desktop drafts only; no session exists yet.
    spend: dict[str, Any] | None = None
    stt_receipt_id: str | None = None
    #: Cleanup provenance for ``text`` (never empty).
    cleanup: str = "none"
    #: Text before OUR rules. ``None`` means no raw copy exists; the reason is
    #: in ``raw_unavailable`` and must not be read as "nothing was removed".
    raw_text: Optional[str] = None
    raw_unavailable: str = ""
    language: Optional[str] = None
    removed: list[SttRemovedSpanPayload] = Field(default_factory=list)
    #: Stage A Voice Lock verification/filtering metadata when isolation ran.
    speaker_isolation: Optional[SttSpeakerIsolationPayload] = None


def _resolve_query_model(provider: Optional[str], model: Optional[str]) -> Any | None:
    """Build the spec for a caller-named model, or ``None`` when none was named.

    The resolver reads exactly one attribute off the model (whether it accepts
    audio input), so building the real spec — not a bespoke capability lookup —
    keeps this endpoint's answer identical to the one a session would compute
    for the same model. Both halves are required together: a provider without a
    model cannot answer the capability question, and guessing the session's
    default model here would answer about a model the caller did not name.
    """
    if not provider and not model:
        return None
    if not provider or not model:
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE_CONTENT,
            detail=_wm.provider_model_pair().envelope(),
        )
    # An unknown provider is refused by name rather than answered about:
    # ``build_model_spec`` happily returns a placeholder spec for any string,
    # and a placeholder would make this endpoint report "the selected model
    # does not accept audio" for a provider that does not exist.
    from local_operator.providers.registry import get_provider_definition

    if get_provider_definition(provider) is None:
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE_CONTENT,
            detail=_wm.unknown_provider(provider=repr(provider)).envelope(),
        )
    # Imported lazily: model/configure.py is heavy and pulls the session
    # machinery, which the health of a plain `/v1/stt/paths` call should not
    # depend on for callers that name no model.
    from local_operator.model.configure import build_model_spec

    try:
        return build_model_spec(provider, model)
    except Exception as exc:
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE_CONTENT,
            detail=_wm.unknown_model(provider=provider, model=model, error=str(exc)).envelope(),
        )


def _rung_json(rung: Any) -> dict[str, Any]:
    """The 409 payload's per-rung entry (str-typed path for wire stability)."""
    return {"path": str(rung.path), "available": rung.available, "reason": rung.reason}


@router.get(
    "/v1/stt/paths",
    response_model=CRUDResponse[AudioPathResolution],
    summary="Resolve the speech-to-text path",
    tags=["Transcription"],
)
async def stt_paths_endpoint(
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
    provider: Optional[str] = Query(None, description="Model provider to probe for audio input"),
    model: Optional[str] = Query(None, description="Model id to probe for audio input"),
    composer: bool = Query(False),
) -> CRUDResponse[AudioPathResolution]:
    """Report the cascade's rungs for this daemon, and the chosen path.

    Availability answers "a credential exists" for rungs 1-3 — a probe, not a
    promise. The per-submit truth (a refused key, an empty balance) surfaces at
    transcription time and falls forward.
    """
    resolution = await resolve_audio_path(
        config_dir=config_manager.config_dir,
        base_url=env_config.radient_api_base_url,
        model=_resolve_query_model(provider, model),
        include_groq=composer,
        store=store,
    )
    return CRUDResponse(
        status=200,
        message="Speech paths resolved",
        result=resolution,
    )


@router.post(
    "/v1/stt/transcriptions",
    response_model=CRUDResponse[SttTranscriptionPayload],
    summary="Transcribe Audio File With The Cascade",
    tags=["Transcription"],
)
async def create_stt_transcription_endpoint(
    request: Request,
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    cleanup: Optional[str] = Form(None),
    #: Optional client correlation id (PR-3): additive and tolerant — used for
    #: the spend record (analytics + the session's pending marker) and the hub
    #: correlation header on the Radient rung; never for credential lookup.
    session_id: Optional[str] = Form(None),
    composer: bool = Form(False),
    audio_duration_s: float | None = Form(None),
    #: Optional Stage A Voice Lock per-request overrides; absent, ``stt.voice_lock.*``
    #: settings supply the active mode/profile/sensitivity/fail_mode.
    speaker_isolation: Optional[str] = Form(None),
    voice_profile_id: Optional[str] = Form(None),
    isolation_sensitivity: Optional[str] = Form(None),
    isolation_fail_mode: Optional[str] = Form(None),
    provider: Optional[str] = Query(
        None,
        description=(
            "Optional; with model, decides the 409's model_audio flag for the "
            "caller's own model rather than leaving it false"
        ),
    ),
    model: Optional[str] = Query(None, description="Optional; see provider"),
) -> CRUDResponse[SttTranscriptionPayload]:
    """Transcribe one upload; composer clients also understand the final Groq rung."""
    model_spec = _resolve_query_model(provider, model)
    if composer and session_id:
        # A speculative warm may already have a directory and a live owner.
        # Never cause that owner to materialise a chat for an unsent take,
        # even if an older viewer supplied its draft ID as a correlation.
        pool = getattr(request.app.state, "desktop_sessions", None)
        if session_id in getattr(pool, "drafts", {}) or not await run_interactive(
            request.app, composer_session_dir, config_manager.config_dir, session_id
        ):
            session_id = None

    # Save the upload before transcribing; the directory is created before the
    # try so the cleanup below owns it unconditionally (the legacy route's
    # leak, whose comment explains the shape, was fixed there and is not
    # reintroduced here).
    started = time.monotonic()
    temp_dir = tempfile.mkdtemp()
    try:
        # The temp name keeps the upload's own suffix where there is one so the
        # executor's suffix fallback describes the same container the caller
        # named; the sniffer is the primary evidence, the suffix only the
        # fallback (content over extension). ``basename`` because the uploaded
        # filename is client-controlled and must not steer the write path.
        basename = os.path.basename(file.filename or "")
        suffix = os.path.splitext(basename)[1] or stt_audio.extension_for_mime(
            file.content_type or ""
        )
        temp_file_path = os.path.join(temp_dir, f"upload{suffix}")
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(
            status_code=HTTP_500_INTERNAL_SERVER_ERROR,
            detail=_wm.save_audio_failed(error=str(e)).envelope(),
        )
    finally:
        await file.close()

    try:
        # The request field wins; absent, the /settings key supplies the mode.
        requested_cleanup = cleanup if isinstance(cleanup, str) and cleanup.strip() else None
        effective_cleanup = requested_cleanup or configured_cleanup(config_manager)

        effective_voice_lock = resolve_voice_lock_config(
            configured_voice_lock(config_manager),
            mode=speaker_isolation,
            profile_id=voice_profile_id,
            sensitivity=isolation_sensitivity,
            fail_mode=isolation_fail_mode,
        )

        transcribe_kwargs: dict[str, Any] = {
            "config_dir": config_manager.config_dir,
            "base_url": env_config.radient_api_base_url,
            "store": store,
            "model": model_spec,
            "include_groq": composer,
            "language": language,
            "prompt": prompt,
            "cleanup": effective_cleanup,
            # The caller's conversation id for the hub correlation header and
            # the emitted record — attribution only; the cascade's credential
            # scope stays as it was (QA round 1, Q4).
            "correlation_session_id": str(session_id or "") or None,
        }
        # Always pass ``effective_voice_lock`` explicitly (including per-request
        # ``mode="off"`` overrides) so ``cascade.transcribe_audio`` does not
        # re-read persisted ``stt.voice_lock.*`` settings from disk and ignore the
        # caller's override.
        transcribe_kwargs["voice_lock"] = effective_voice_lock
        if effective_voice_lock.mode != "off":
            # Only an attended composer call (``composer=true``) may ever opt into
            # degraded unfiltered passthrough (RFC §10.1 / B3).
            transcribe_kwargs["attended_composer"] = bool(composer)

        outcome = await transcribe_audio(
            Path(temp_file_path),
            **transcribe_kwargs,
        )
    except InvalidVoiceLockConfig as exc:
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE_CONTENT,
            detail=_wm.media_refusal(error=str(exc)).envelope(),
        )
    except SttUnavailable as exc:
        if exc.code:
            # Terminal Voice Lock failure: preserve exact status & machine code
            # and NEVER fall through to the 409 ``model_audio`` fallback door.
            raise HTTPException(
                status_code=exc.status_code or HTTP_502_BAD_GATEWAY,
                detail=_wm.media_refusal(error=exc.detail or str(exc)).envelope(code=exc.code),
            )
        if not exc.attempts:
            # No STT rung existed at all: the structured refusal a surface
            # reads to offer the audio door (``model_audio``).
            raise HTTPException(
                status_code=HTTP_409_CONFLICT,
                detail=_wm.media_refusal(error=str(exc)).envelope(code="stt_unavailable")
                | {
                    "rungs": [_rung_json(rung) for rung in exc.resolution.rungs],
                    "model_audio": exc.resolution.model_audio_capable,
                },
            )
        # Rungs existed but every one failed: the executor already classified
        # the chosen failure with the shared mapper (402 for quota, 502 for
        # upstream/transport), exactly as the legacy route maps them.
        raise HTTPException(
            status_code=exc.status_code or HTTP_502_BAD_GATEWAY,
            detail=_wm.media_refusal(error=exc.detail or str(exc)).envelope(),
        )
    except InvalidCleanupMode as exc:
        # A cleanup mode this build cannot execute is a client error, not the
        # prompt-length 400 arm below. The typed class keeps the two apart.
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE_CONTENT,
            detail=_wm.media_refusal(error=str(exc)).envelope(),
        )
    except ValueError as ve:  # A client-side validation error (e.g. prompt length)
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST, detail=_wm.media_refusal(error=str(ve)).envelope()
        )
    except Exception as e:
        raise HTTPException(
            status_code=HTTP_500_INTERNAL_SERVER_ERROR,
            detail=_wm.transcription_unexpected(error=str(e)).envelope(),
        )
    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)

    # The hub's cost.units (including explicit zero) wins in the record
    # builder. The hub rounds audio up to whole seconds. Never meter on
    # duration_s below: it measures the network and processing, NOT audio.
    radient = outcome.path == AudioPath.PROVIDER_STT_RADIENT
    seconds = outcome.audio_duration_s
    if seconds is None and composer and not radient:
        # MediaRecorder WebM need not carry a duration. A recorded length
        # can price a BYOK estimate, never create/replace a hub charge.
        seconds = audio_duration_s
    if seconds is not None:
        if not math.isfinite(seconds) or seconds < 0:
            seconds = None
        elif radient:
            seconds = math.ceil(seconds)
    cost = outcome.cost if isinstance(outcome.cost, RadientCost) else None
    _rung_providers = {
        AudioPath.PROVIDER_STT_ELEVENLABS.value: "elevenlabs",
        AudioPath.PROVIDER_STT_OPENAI.value: "openai",
        AudioPath.PROVIDER_STT_GROQ.value: "groq",
    }
    record = emit_voice_spend(
        config_manager=config_manager,
        channel="stt",
        # The envelope's own provider field outranks the path label (QA round
        # 1, Q3): an amount-less older hub still names the vendor it used, and
        # the cost object — when one was stated — wins inside the builder.
        provider=outcome.provider or _rung_providers.get(outcome.path.value, ""),
        units=seconds,
        unit="seconds",
        model=outcome.model,
        composer_radient=radient if composer else None,
        cost=cost,
        session_id=str(session_id or ""),
        request_id="",
    )
    receipt_id = None
    if composer and record is not None:
        from local_operator.server.routes.desktop_sessions import receipts

        try:
            record, receipt_id = await run_interactive(
                request.app, receipts(request).issue_stt, record, session_id
            )
        except Exception:  # noqa: BLE001 — never lose a paid transcript over accounting
            logger.warning("could not store desktop transcription receipt", exc_info=True)

    speaker_isolation_payload = (
        SttSpeakerIsolationPayload(**outcome.speaker_isolation.to_dict())
        if outcome.speaker_isolation is not None
        else None
    )

    return CRUDResponse(
        status=200,
        message="Transcription created successfully",
        result=SttTranscriptionPayload(
            text=outcome.text,
            path=outcome.path,
            attempts=[
                SttAttemptPayload(path=attempt.path, outcome=attempt.outcome, detail=attempt.detail)
                for attempt in outcome.attempts
            ],
            duration_s=round(time.monotonic() - started, 3),
            provider=outcome.provider,
            spend=record.to_details() if record is not None else None,
            stt_receipt_id=receipt_id,
            cleanup=outcome.cleanup,
            raw_text=outcome.raw_text,
            raw_unavailable=outcome.raw_unavailable,
            language=outcome.language,
            removed=[
                SttRemovedSpanPayload(
                    start=span.start, end=span.end, kind=span.kind, token=span.token
                )
                for span in outcome.removed
            ],
            speaker_isolation=speaker_isolation_payload,
        ),
    )


# ---------------------------------------------------------------------------
# Thin personal-JWT proxy routes for Stage A Voice Lock profiles (RFC §5.2)
# ---------------------------------------------------------------------------

#: Per-file memory ceiling matching ``agent-server``'s 10 MiB enrollment cap.
_VOICE_PROFILE_MAX_FILE_BYTES = 10 * 1024 * 1024
_VOICE_PROFILE_MAX_ENROLL_FILES = 2
#: Multipart framing/field overhead slack above the per-file audio budget.
_VOICE_PROFILE_MULTIPART_SLACK = 256 * 1024
_VOICE_PROFILE_PASSTHROUGH_STATUSES = frozenset({400, 401, 403, 404, 409, 413, 422, 429, 503})


class _VoiceProfileBodyTooLarge(Exception):
    """Raised when a voice-profile multipart upload exceeds the RAM ceiling."""


def _voice_profile_too_large() -> HTTPException:
    return HTTPException(
        status_code=HTTP_413_CONTENT_TOO_LARGE,
        detail=_wm.media_refusal(error="Audio file exceeds the 10 MiB limit.").envelope(
            code="payload_too_large"
        ),
    )


class _BoundedMemoryFile(io.BytesIO):
    """Strict in-memory buffer for voice-profile audio clips (RFC §5.2 B4).

    Biometric enrollment clips up to 10 MiB must never roll over to ``/tmp``.
    Setting ``_rolled = False`` and ``_max_size = 0`` keeps Starlette's
    ``UploadFile._in_memory`` true (zero temp files, zero threadpool rollover)
    and aborts immediately if any single file exceeds ``max_bytes``.
    """

    _rolled = False
    _max_size = 0

    def __init__(self, max_bytes: int) -> None:
        super().__init__()
        self._limit = max_bytes

    def write(self, b: Any) -> int:
        with memoryview(b) as view:
            nbytes = view.nbytes
        if self.tell() + nbytes > self._limit:
            raise _VoiceProfileBodyTooLarge
        return super().write(b)


async def _voice_lock_radient_client(
    config_manager: ConfigManager,
    env_config: EnvConfig,
    store: AuthStore,
) -> RadientClient:
    """Resolve a personal-OAuth ``RadientClient`` for biometric voice-profile calls.

    Strictly person-scoped (RFC §5.1 / B1): org/tenant API keys and env
    ``RADIENT_API_KEY`` are never accepted.
    """
    base_url = resolve_radient_api_base_url(env_config.radient_api_base_url)
    access = await resolve_radient_oauth_access(config_manager.config_dir, base_url, store=store)
    if access is None:
        if not org_oauth_destination_allowed(base_url):
            raise HTTPException(
                status_code=HTTP_400_BAD_REQUEST,
                detail=_wm.media_refusal(
                    error=org_destination_refused_sentence(base_url, DEFAULT_RADIENT_API_BASE_URL)
                ).envelope(code=CODE_PERSONAL_AUTH_REQUIRED),
            )
        raise HTTPException(
            status_code=HTTP_403_FORBIDDEN,
            detail=_wm.media_refusal(
                error=(
                    "Voice Lock requires a signed-in personal Radient account "
                    "(organization API keys are not permitted). Run `lop login radient`."
                )
            ).envelope(code=CODE_PERSONAL_AUTH_REQUIRED),
        )
    return RadientClient(api_key=SecretStr(access.access_token), base_url=base_url)


def _upstream_error_message(exc: APIError) -> str:
    """Extract a clean human error sentence from a Radient error response."""
    if exc.body:
        try:
            parsed = json.loads(exc.body)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            for key in ("error", "msg", "message"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            detail = parsed.get("detail")
            if isinstance(detail, str) and detail.strip():
                return detail.strip()
            if isinstance(detail, dict):
                for key in ("message", "error", "detail"):
                    val = detail.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
    return str(exc)


def _raise_voice_profile_api_error(exc: APIError) -> NoReturn:
    """Map an upstream Radient voice-profile ``APIError`` onto an ``HTTPException``."""
    code, sample_index = extract_radient_enrollment_error(exc)
    raw_status = exc.status_code
    if raw_status in _VOICE_PROFILE_PASSTHROUGH_STATUSES:
        status_code = raw_status
    elif raw_status is None or code == CODE_ISOLATION_UNAVAILABLE:
        status_code = HTTP_503_SERVICE_UNAVAILABLE
    else:
        status_code = HTTP_502_BAD_GATEWAY
    effective_code = code or (
        CODE_ISOLATION_UNAVAILABLE if status_code == HTTP_503_SERVICE_UNAVAILABLE else ""
    )
    envelope = (
        _wm.media_refusal(error=_upstream_error_message(exc)).envelope(code=effective_code)
        if effective_code
        else _wm.media_refusal(error=_upstream_error_message(exc)).envelope()
    )
    if sample_index is not None:
        # Forward the 0-based failing sample index so Desktop/Mobile enrollment
        # walkthroughs can point to the exact phrase alongside the promoted code.
        envelope.setdefault("params", {})["sample_index"] = sample_index
    raise HTTPException(status_code=status_code, detail=envelope)


async def _read_bounded_audio_uploads(
    request: Request,
    *,
    max_files: int,
) -> tuple[dict[str, str], list[tuple[str, bytes, str]]]:
    """Read multipart form fields and 1..``max_files`` audio clips strictly in bounded RAM.

    Matches ``notification_sounds.py``'s two-layer size ceiling (declared
    ``Content-Length`` pre-check + counted ``request.stream()`` feeding
    ``MultiPartParser``) and additionally replaces Starlette's 1 MiB
    ``SpooledTemporaryFile`` with :class:`_BoundedMemoryFile` so 2–10 MiB
    biometric enrollment clips never touch ``/tmp``.
    """
    from starlette.formparsers import MultiPartException, MultiPartParser

    limit = max_files * _VOICE_PROFILE_MAX_FILE_BYTES + _VOICE_PROFILE_MULTIPART_SLACK
    declared = (request.headers.get("content-length") or "").strip()
    if declared.isdigit() and int(declared) > limit:
        raise _voice_profile_too_large()
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=_wm.media_refusal(
                error="Request Content-Type must be multipart/form-data."
            ).envelope(code=CODE_ENROLLMENT_AUDIO_INVALID),
        )

    async def counted():  # type: ignore[no-untyped-def]
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise _VoiceProfileBodyTooLarge
            yield chunk

    class _InMemoryMultiPartParser(MultiPartParser):
        spool_max_size = _VOICE_PROFILE_MAX_FILE_BYTES + 1

        def on_headers_finished(self) -> None:
            super().on_headers_finished()
            upload = self._current_part.file
            if upload is not None:
                old_file = upload.file
                bounded = _BoundedMemoryFile(_VOICE_PROFILE_MAX_FILE_BYTES)
                upload.file = bounded  # type: ignore[assignment]
                upload._max_mem_size = 0
                if self._files_to_close_on_error and self._files_to_close_on_error[-1] is old_file:
                    self._files_to_close_on_error[-1] = bounded  # type: ignore[assignment]
                else:
                    self._files_to_close_on_error.append(bounded)  # type: ignore[arg-type]
                old_file.close()

    parser = _InMemoryMultiPartParser(
        request.headers,
        counted(),
        max_files=max_files,
        max_fields=16,
        max_part_size=65536,
    )
    try:
        form = await parser.parse()
    except _VoiceProfileBodyTooLarge:
        raise _voice_profile_too_large() from None
    except MultiPartException as exc:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=_wm.media_refusal(error=str(exc) or "Malformed multipart upload.").envelope(
                code=CODE_ENROLLMENT_AUDIO_INVALID
            ),
        ) from None

    try:
        fields: dict[str, str] = {}
        uploads: list[StarletteUploadFile] = []
        for key, value in form.multi_items():
            if isinstance(value, StarletteUploadFile):
                if key in ("files", "file") or value.filename:
                    uploads.append(value)
            else:
                fields[key] = str(value)

        if not uploads:
            raise HTTPException(
                status_code=HTTP_400_BAD_REQUEST,
                detail=_wm.media_refusal(error="At least one audio file is required.").envelope(
                    code=CODE_ENROLLMENT_AUDIO_INVALID
                ),
            )
        if len(uploads) > max_files:
            raise HTTPException(
                status_code=HTTP_400_BAD_REQUEST,
                detail=_wm.media_refusal(
                    error=f"At most {max_files} audio file(s) may be uploaded."
                ).envelope(code=CODE_ENROLLMENT_AUDIO_INVALID),
            )
        files: list[tuple[str, bytes, str]] = []
        for upload in uploads:
            raw = await upload.read(_VOICE_PROFILE_MAX_FILE_BYTES + 1)
            if len(raw) > _VOICE_PROFILE_MAX_FILE_BYTES:
                raise _voice_profile_too_large()
            if len(raw) == 0:
                raise HTTPException(
                    status_code=HTTP_400_BAD_REQUEST,
                    detail=_wm.media_refusal(error="Uploaded audio file is empty.").envelope(
                        code=CODE_ENROLLMENT_AUDIO_INVALID
                    ),
                )
            raw_name = os.path.basename((upload.filename or "").replace("\\", "/"))
            filename = raw_name if raw_name and raw_name not in (".", "..") else "sample.wav"
            content_type = (upload.content_type or "").split(";", 1)[0].strip() or (
                "application/octet-stream"
            )
            files.append((filename, raw, content_type))
        return fields, files
    finally:
        await form.close()


@router.get(
    "/v1/stt/voice-profiles/consent",
    response_model=CRUDResponse[dict[str, Any]],
    summary="Get Voice Lock biometric consent disclosure",
    tags=["Transcription"],
)
async def get_voice_profile_consent_endpoint(
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
) -> CRUDResponse[dict[str, Any]]:
    client = await _voice_lock_radient_client(config_manager, env_config, store)
    try:
        result = await asyncio.to_thread(client.get_voice_profile_consent)
    except APIError as exc:
        _raise_voice_profile_api_error(exc)
    return CRUDResponse(
        status=200,
        message="Voice Lock consent disclosure retrieved",  # i18n: ignore api error message
        result=result,
    )


@router.get(
    "/v1/stt/voice-profiles",
    response_model=CRUDResponse[dict[str, Any]],
    summary="List enrolled Voice Lock profiles",
    tags=["Transcription"],
)
async def list_voice_profiles_endpoint(
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
) -> CRUDResponse[dict[str, Any]]:
    client = await _voice_lock_radient_client(config_manager, env_config, store)
    try:
        result = await asyncio.to_thread(client.list_voice_profiles)
    except APIError as exc:
        _raise_voice_profile_api_error(exc)
    return CRUDResponse(
        status=200,
        message="Voice profiles retrieved successfully",  # i18n: ignore api error message
        result=result,
    )


@router.post(
    "/v1/stt/voice-profiles",
    status_code=HTTP_201_CREATED,
    response_model=CRUDResponse[dict[str, Any]],
    summary="Enroll a new Voice Lock profile",
    tags=["Transcription"],
)
async def create_voice_profile_endpoint(
    request: Request,
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
) -> CRUDResponse[dict[str, Any]]:
    client = await _voice_lock_radient_client(config_manager, env_config, store)
    fields, files = await _read_bounded_audio_uploads(
        request, max_files=_VOICE_PROFILE_MAX_ENROLL_FILES
    )
    if fields.get("consent_accepted", "").strip() != "true":
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=_wm.media_refusal(error='consent_accepted must literally be "true".').envelope(
                code=CODE_CONSENT_REQUIRED
            ),
        )
    consent_version = fields.get("consent_version", "").strip()
    if not consent_version:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=_wm.media_refusal(error="consent_version is required.").envelope(
                code=CODE_CONSENT_REQUIRED
            ),
        )
    is_default: Optional[bool] = None
    raw_default = fields.get("is_default", "").strip()
    if raw_default:
        if raw_default == "true":
            is_default = True
        elif raw_default == "false":
            is_default = False
        else:
            raise HTTPException(
                status_code=HTTP_400_BAD_REQUEST,
                detail=_wm.media_refusal(error="is_default must be true or false.").envelope(),
            )
    try:
        result = await asyncio.to_thread(
            client.create_voice_profile,
            files,
            consent_accepted=True,
            consent_version=consent_version,
            label=fields.get("label") or None,
            sensitivity=fields.get("sensitivity") or None,
            is_default=is_default,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=_wm.media_refusal(error=str(exc)).envelope(),
        )
    except APIError as exc:
        _raise_voice_profile_api_error(exc)
    return CRUDResponse(
        status=HTTP_201_CREATED,
        message="Voice profile created successfully",  # i18n: ignore api error message
        result=result,
    )


@router.patch(
    "/v1/stt/voice-profiles/{profile_id}",
    response_model=CRUDResponse[dict[str, Any]],
    summary="Update a Voice Lock profile",
    tags=["Transcription"],
)
async def update_voice_profile_endpoint(
    profile_id: str,
    body: VoiceProfileUpdateRequest,
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
) -> CRUDResponse[dict[str, Any]]:
    client = await _voice_lock_radient_client(config_manager, env_config, store)
    try:
        result = await asyncio.to_thread(
            client.update_voice_profile,
            profile_id,
            label=body.label,
            sensitivity=body.sensitivity,
            is_default=body.is_default,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=_wm.media_refusal(error=str(exc)).envelope(),
        )
    except APIError as exc:
        _raise_voice_profile_api_error(exc)
    return CRUDResponse(
        status=200,
        message="Voice profile updated successfully",  # i18n: ignore api error message
        result=result,
    )


@router.post(
    "/v1/stt/voice-profiles/{profile_id}/samples",
    response_model=CRUDResponse[dict[str, Any]],
    summary="Add a calibration sample to a Voice Lock profile",
    tags=["Transcription"],
)
async def add_voice_profile_sample_endpoint(
    profile_id: str,
    request: Request,
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
) -> CRUDResponse[dict[str, Any]]:
    client = await _voice_lock_radient_client(config_manager, env_config, store)
    _fields, files = await _read_bounded_audio_uploads(request, max_files=1)
    filename, audio_bytes, content_type = files[0]
    try:
        result = await asyncio.to_thread(
            client.add_voice_profile_sample,
            profile_id,
            filename=filename,
            audio_bytes=audio_bytes,
            content_type=content_type,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=_wm.media_refusal(error=str(exc)).envelope(),
        )
    except APIError as exc:
        _raise_voice_profile_api_error(exc)
    return CRUDResponse(
        status=200,
        message="Calibration sample added successfully",  # i18n: ignore api error message
        result=result,
    )


@router.delete(
    "/v1/stt/voice-profiles/{profile_id}",
    response_model=CRUDResponse[dict[str, Any]],
    summary="Delete a Voice Lock profile",
    tags=["Transcription"],
)
async def delete_voice_profile_endpoint(
    profile_id: str,
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
) -> CRUDResponse[dict[str, Any]]:
    client = await _voice_lock_radient_client(config_manager, env_config, store)
    try:
        result = await asyncio.to_thread(client.delete_voice_profile, profile_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=_wm.media_refusal(error=str(exc)).envelope(),
        )
    except APIError as exc:
        _raise_voice_profile_api_error(exc)
    return CRUDResponse(
        status=200,
        message="Voice profile deleted successfully",  # i18n: ignore api error message
        result=result,
    )


@router.post(
    "/v1/stt/voice-profiles/{profile_id}/test",
    response_model=CRUDResponse[dict[str, Any]],
    summary="Test an audio clip against a Voice Lock profile",
    tags=["Transcription"],
)
async def test_voice_profile_endpoint(
    profile_id: str,
    request: Request,
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
) -> CRUDResponse[dict[str, Any]]:
    client = await _voice_lock_radient_client(config_manager, env_config, store)
    fields, files = await _read_bounded_audio_uploads(request, max_files=1)
    filename, audio_bytes, content_type = files[0]
    try:
        result = await asyncio.to_thread(
            client.test_voice_profile,
            profile_id,
            filename=filename,
            audio_bytes=audio_bytes,
            content_type=content_type,
            sensitivity=fields.get("sensitivity") or None,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail=_wm.media_refusal(error=str(exc)).envelope(),
        )
    except APIError as exc:
        _raise_voice_profile_api_error(exc)
    return CRUDResponse(
        status=200,
        message="Voice profile test completed",  # i18n: ignore api error message
        result=result,
    )
