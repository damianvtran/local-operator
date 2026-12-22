"""The cascade resolver and executor.

**Resolver** (:func:`resolve_audio_path`) — the frozen decision order, first
match wins (manager decisions, 2026-09-28):

1. ``provider_stt_radient`` — Radient credentials resolve non-empty, through
   the same :func:`resolve_radient_credential` the daemon's legacy route uses,
   so the resolver and the executor cannot disagree about what "signed in"
   means.
2. ``provider_stt_elevenlabs`` — a stored ElevenLabs key exists.
3. ``provider_stt_openai`` — a stored OpenAI API key exists: an ``api_key`` row in
   the ``openai-key`` namespace (``/login openai-key``) or the legacy
   ``OPENAI_API_KEY`` provider-class store row. A ChatGPT OAuth login does NOT
   count (its token is not valid at the audio endpoint).

"Stored" means PERSISTED ROWS ONLY for all three rungs (cascade-lane sign-off,
2026-10-01): rows in the encrypted store, and never a runtime/config override,
the process environment or the fallback resolver. See :func:`_probe_key` and
``AuthStore.has_persisted_credential``. Rungs 1-2 bind the probe only; the
executor's call-time key fetch keeps the full cascade. Rung 3's call-time key
follows its probe onto the same credential class (:func:`_openai_stt_key`).
4. ``provider_stt_superwhisper`` — reserved; ALWAYS unavailable, and no code
   path returns it (unit-pinned).
5. ``model_audio_sidecar`` — the selected model accepts audio input.
6. ``none`` — no path; the reason enumerates what is missing.

The credential probes are ``read_only=True`` everywhere: a probe must not
rotate account stickiness (or decide routing) for what is only a question.

**Availability caveat, deliberately loud:** rungs 1-3 answer "a credential
exists", NOT "the call will succeed". A refused key, an empty balance or a
model the account cannot reach all surface at call time — that is what the
executor's fall-forward is for.

**Executor** (:func:`transcribe_audio`) — walks the available STT rungs
(1→3) in order over one read of the audio, records an :class:`~local_operator.stt.SttAttempt`
per rung, and falls forward on every failure. When every available rung fails
it raises :class:`SttUnavailable` carrying the resolution, the attempts, and
the classified failure the route should report. When NO rung was available it
raises the same exception with no attempts — the route maps that case to the
structured 409 the surface reads to offer the audio door.

**Token executor** (:func:`transcribe_backend`) — the same run for ONE NAMED
rung over in-memory bytes, with no walk and no fall-forward: the mobile
bridge's dispatch (``clients/stt.py``), where the surface already decided —
and advertised — which token runs. Settled against that bridge at the PR
convergence round; see the function for its failure contract.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from local_operator.clients._http import APIError, scrub_secrets
from local_operator.clients.radient import RadientClient
from local_operator.env import (
    DEFAULT_RADIENT_API_BASE_URL,
    resolve_radient_api_base_url,
)
from local_operator.i18n.keys import wire_voice_availability as _vk
from local_operator.i18n.messages import render_resolved
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.radient_credentials import (
    has_persisted_radient_credential,
    org_destination_refused_sentence,
    org_oauth_destination_allowed,
    resolve_radient_credential,
    resolve_radient_oauth_access,
)
from local_operator.stt import (
    AudioPath,
    AudioPathResolution,
    RungAvailability,
    SpeakerIsolationResult,
    SttAttempt,
    SttOutcome,
    VoiceLockConfig,
)
from local_operator.stt import audio as stt_audio
from local_operator.stt.cleanup import (
    CLIENT_RULES_PROVENANCE,
    CleanupMode,
    RemovedSpan,
    apply_client_rules,
    choose_cleanup_language,
    elevenlabs_cleanup_options,
    normalize_language_hint,
    resolve_cleanup,
)
from local_operator.stt.clients import (
    DEFAULT_TRANSCRIBE_TIMEOUT_S,
    GROQ_STT_BASE_URL,
    GROQ_STT_MODEL,
    ElevenLabsSttClient,
    OpenAiSttClient,
)
from local_operator.stt.errors import failure_status_and_detail
from local_operator.stt.radient_cleanup import (
    normalize_radient_cleanup,
    radient_cleanup_options,
    stt_cleanup_prompt,
)
from local_operator.stt.voice_lock import (
    CODE_ISOLATION_UNACKNOWLEDGED,
    CODE_ISOLATION_UNAVAILABLE,
    CODE_PERSONAL_AUTH_REQUIRED,
    CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER,
    DEGRADED_PASSTHROUGH_OUTCOME,
    RAW_UNAVAILABLE_VOICE_LOCK_FILTERED,
    TERMINAL_EMPTY_OUTCOMES,
    VoiceLockRejection,
    classify_voiceprint_api_error,
    configured_voice_lock,
    degraded_reason_for_fail_open_error,
    degraded_reason_for_voiceprint_api_error,
    degraded_reason_for_voiceprint_error,
    validate_voiceprint_response,
)

if TYPE_CHECKING:
    from local_operator.clients.stt import RadientSttTransport

logger = logging.getLogger(__name__)

# Process-wide lazy keep-alive transport for Radient STT calls.
# Pools ONLY the underlying requests ``HTTPAdapter`` TCP/TLS connection pool —
# never a ``Session``, cookies, or ``Authorization`` headers — so rotating
# personal OAuth tokens or different callers can never share credentials.
_RADIENT_STT_TRANSPORT_LOCK = threading.Lock()
_RADIENT_STT_TRANSPORT: RadientSttTransport | None = None


def _get_radient_stt_transport() -> RadientSttTransport:
    """Return the process-wide lazy ``RadientSttTransport`` for Radient STT."""
    global _RADIENT_STT_TRANSPORT
    with _RADIENT_STT_TRANSPORT_LOCK:
        if _RADIENT_STT_TRANSPORT is None:
            from local_operator.clients.stt import RadientSttTransport

            _RADIENT_STT_TRANSPORT = RadientSttTransport()
        return _RADIENT_STT_TRANSPORT


def close_radient_stt_transport() -> None:
    """Close and clear the shared Radient STT keep-alive transport, if created."""
    global _RADIENT_STT_TRANSPORT
    with _RADIENT_STT_TRANSPORT_LOCK:
        transport, _RADIENT_STT_TRANSPORT = _RADIENT_STT_TRANSPORT, None
    if transport is not None:
        transport.close()


# Availability reasons are DISPLAY text the desktop Settings page prints verbatim
# (it never compares them), so they are keyed in the deferred
# ``wire.voice_availability`` namespace and rendered at call time, in the language
# the config resolves (``render_resolved``). The ``APIError`` messages further
# down are diagnostics that flow into tool results and logs, so they stay English.

#: One STT rung's wire-call bound. The executor passes ``min`` of this and the
#: overall budget remaining, so a late rung never outlives the deadline.
STT_ATTEMPT_TIMEOUT_S = DEFAULT_TRANSCRIBE_TIMEOUT_S

#: The whole cascade's bound (three attempts, worst case). Rungs the deadline
#: can no longer fund are recorded as ``skipped`` rather than attempted.
STT_OVERALL_TIMEOUT_S = 120.0

#: The STT rungs, in cascade order. Deliberately NOT including SuperWhisper
#: (never emitted) or the model-audio rung (not an STT call).
STT_RUNG_PATHS = (
    AudioPath.PROVIDER_STT_RADIENT,
    AudioPath.PROVIDER_STT_ELEVENLABS,
    AudioPath.PROVIDER_STT_OPENAI,
)

#: Rung 4, reached only when the caller passes ``include_groq=True`` (the voice
#: routes). Kept out of :data:`STT_RUNG_PATHS` and out of the default resolver
#: output: the UI parses ``GET /v1/stt/paths`` strictly and rejects a provider it
#: does not know (session-voice-groq D1).
GROQ_STT_RUNG = AudioPath.PROVIDER_STT_GROQ

#: Why the reserved rung reads unavailable. Kept as a constant because it is
#: surfaced verbatim and a test pins it.
SUPERWHISPER_REASON = (
    "SuperWhisper is reserved but unavailable: it has no non-interactive "
    "transcription interface."
)


@dataclass(frozen=True)
class _RungResult:
    """One rung's successful output, before the walk builds ``SttOutcome``.

    A dataclass rather than a longer tuple: the cleanup work adds three fields
    (raw text, its absence reason, the detected language) and a bare
    five-tuple would make every call site count positions. ``cost``/``provider``
    keep the PR-3 meanings they had.
    """

    text: str
    cost: Any = None
    provider: str = ""
    raw_text: str | None = None
    raw_unavailable: str = ""
    language: str | None = None
    cleanup: str = "none"
    removed: tuple[RemovedSpan, ...] = ()
    model: str = ""
    audio_duration_s: float | None = None
    speaker_isolation: SpeakerIsolationResult | None = None


class SttUnavailable(RuntimeError):
    """The cascade could not produce text.

    Carries everything each caller class needs:

    * ``resolution`` — the full rung report. ``attempts`` being empty means no
      STT rung was available at all, which is the route's 409 case; the surface
      then reads ``resolution.model_audio_capable`` to offer the audio door.
    * ``attempts`` — one entry per rung the walk actually spent (plus any the
      budget skipped).
    * ``error`` / ``status_code`` / ``detail`` / ``code`` — the chosen failure
      among the attempts, already classified by the shared mapper (or by the
      Voice Lock fail-closed state machine when ``code`` is set).
    """

    def __init__(
        self,
        message: str,
        *,
        resolution: AudioPathResolution,
        attempts: tuple[SttAttempt, ...] = (),
        error: Optional[APIError] = None,
        status_code: int | None = None,
        detail: str | None = None,
        code: str = "",
        fallback_exhausted: bool = False,
    ) -> None:
        super().__init__(message)
        self.resolution = resolution
        self.attempts = attempts
        self.error = error
        self.status_code = status_code
        self.detail = detail
        self.code = code
        self.fallback_exhausted = fallback_exhausted


def _ensure_store(config_dir: Path | None, store: AuthStore | None) -> tuple[AuthStore, bool]:
    """The caller's store, or one this call owns (and must close).

    Mirrors ``resolve_radient_credential``'s ownership rule: a store created
    here is closed here. The db path mirrors it too (``config_dir/auth.db``).
    """
    if store is not None:
        return store, False
    db_path = (config_dir / "auth.db") if config_dir is not None else None
    return AuthStore(db_path, config_dir=config_dir), True


#: The credential namespace rung 3 reads: the ``openai-key`` login's own, holding
#: a platform API key. NOT ``openai`` -- that provider's only logins are ChatGPT
#: OAuth grants, and a ChatGPT token is not valid at ``/v1/audio/*``, so probing
#: it advertised a rung that could only 401 while the very key the speech login
#: stores never lit it (voicing S0 review round 1, MAJOR / S-1).
OPENAI_STT_NAMESPACE = "openai-key"

#: Rung 3 accepts API-key rows only, at probe AND call time. One constant so the
#: two cannot drift: an availability answer about one credential class and a
#: request sent with another is the defect this closes.
OPENAI_STT_KINDS = frozenset({"api_key"})


async def _openai_stt_key(store: AuthStore, session_id: str | None) -> str | None:
    """The API key rung 3 would send: ``openai-key`` rows, else the legacy store row.

    The legacy fallback is the provider-class STORE row ``lop credential update
    OPENAI_API_KEY`` writes (named by the registry's ``legacy_store_keys`` for
    ``openai-key``), kept so nobody who set the rung up that way loses it. It is an
    encrypted persisted secret, never the process environment. A ChatGPT OAuth row
    never answers (``OPENAI_STT_KINDS``).

    Never raises: ``None`` is "no key", which the probe reads as unavailable and
    the executor reports as the rung's own refusal.
    """
    return await store.get_persisted_api_key(
        OPENAI_STT_NAMESPACE, session_id, kinds=OPENAI_STT_KINDS
    )


#: The ``groq`` login's own namespace. Persisted ``api_key`` rows only: an
#: exported ``GROQ_API_KEY`` never lights the rung (session-voice-groq D5).
GROQ_STT_NAMESPACE = "groq"


async def _groq_stt_key(store: AuthStore, session_id: str | None) -> str | None:
    """The Groq key the rung would send; the probe and the call read this one row."""
    return await store.get_persisted_api_key(GROQ_STT_NAMESPACE, session_id, kinds=OPENAI_STT_KINDS)


async def _probe_key(store: AuthStore, provider: str, session_id: str | None) -> bool:
    """Whether ``provider`` is LOGGED IN, without letting a probe take the mic down.

    PERSISTED ROWS ONLY (cascade-lane sign-off, 2026-10-01): the question this
    answers is "advertise this rung?", and the 7-tier ``get_api_key`` it used to
    call answers a different one -- "what would a request authenticate with?" --
    so a runtime/config override or an exported ``OPENAI_API_KEY`` lit a rung the
    user never signed in to. :meth:`AuthStore.has_persisted_credential` reads
    stored rows (OAuth and ``api_key``) only, is ``read_only`` (the probe decides
    nothing, see module docstring) and never raises; the guard below is for a
    non-``AuthStore`` seam, and means the same thing: cannot tell -> unavailable.

    ONLY this probe changed for rungs 1-2: the executor's call-time fetch
    (``_run_radient_rung``, ``_run_elevenlabs_rung`` -> the full cascade) is
    untouched, so an operator's own export still runs a call that a signed-in rung
    would. RUNG 3 is the one deliberate exception (refinement of that split, cascade
    lane re-ack): its probe AND its call-time key both go through
    :func:`_openai_stt_key`, because a ChatGPT OAuth token is available to the
    full cascade but is not a credential the audio endpoint accepts.
    """
    try:
        return await store.has_persisted_credential(provider, session_id)
    except Exception:
        logger.warning("stt probe for %s failed; reporting the rung unavailable", provider)
        return False


def _model_capable(model: object | None) -> bool:
    """Whether the selected model accepts audio input.

    ``getattr`` on purpose: ``supports_audio_input`` lands on ``ModelSpec`` in
    phase 1 of this feature, and a resolver imported before that must read a
    missing attribute as "cannot take audio" (the safe direction), never crash
    a mic.
    """
    return model is not None and bool(getattr(model, "supports_audio_input", False))


async def resolve_audio_path(
    *,
    config_dir: Path | None,
    base_url: str | None = None,
    model: object | None = None,
    session_id: str | None = None,
    store: AuthStore | None = None,
    include_groq: bool = False,
) -> AudioPathResolution:
    """Decide which speech path a submission would take. See module docstring.

    ``include_groq`` adds the Groq rung (rung 4, after OpenAI). It defaults off
    so the generic paths route keeps its exact payload.
    """
    radient_base = resolve_radient_api_base_url(base_url)
    store, owned = _ensure_store(config_dir, store)
    try:
        try:
            # Persisted-only, like rungs 2-3 below (see ``_probe_key``): the
            # call-time ``resolve_radient_credential`` stays the executor's.
            radient_available = await has_persisted_radient_credential(
                config_dir, radient_base, store=store
            )
        except Exception:
            logger.warning("stt probe for radient failed; reporting the rung unavailable")
            radient_available = False
        elevenlabs_available = await _probe_key(store, "elevenlabs", session_id)
        try:
            openai_available = bool(await _openai_stt_key(store, session_id))
        except Exception:  # a non-AuthStore seam; the real store never raises
            logger.warning("stt probe for openai failed; reporting the rung unavailable")
            openai_available = False
        groq_available = False
        if include_groq:
            try:
                groq_available = bool(await _groq_stt_key(store, session_id))
            except Exception:  # a non-AuthStore seam; the real store never raises
                logger.warning("stt probe for groq failed; reporting the rung unavailable")
    finally:
        if owned:
            store.close()

    model_capable = _model_capable(model)
    rungs = (
        RungAvailability(
            AudioPath.PROVIDER_STT_RADIENT,
            radient_available,
            (
                render_resolved(_vk.radient_signed_in())
                if radient_available
                else render_resolved(_vk.radient_signed_out())
            ),
        ),
        RungAvailability(
            AudioPath.PROVIDER_STT_ELEVENLABS,
            elevenlabs_available,
            (
                render_resolved(_vk.elevenlabs_stored())
                if elevenlabs_available
                else render_resolved(_vk.elevenlabs_missing())
            ),
        ),
        RungAvailability(
            AudioPath.PROVIDER_STT_OPENAI,
            openai_available,
            (
                render_resolved(_vk.openai_stored())
                if openai_available
                else render_resolved(_vk.openai_missing())
            ),
        ),
        *(
            (
                RungAvailability(
                    AudioPath.PROVIDER_STT_GROQ,
                    groq_available,
                    (
                        "A Groq API key is stored."
                        if groq_available
                        else "No Groq API key is stored."
                    ),
                ),
            )
            if include_groq
            else ()
        ),
        RungAvailability(AudioPath.PROVIDER_STT_SUPERWHISPER, False, SUPERWHISPER_REASON),
        RungAvailability(
            AudioPath.MODEL_AUDIO_SIDECAR,
            model_capable,
            (
                "The selected model accepts audio input."
                if model_capable
                else "The selected model does not accept audio input."
            ),
        ),
    )
    available = next((rung for rung in rungs if rung.available), None)
    if available is not None:
        return AudioPathResolution(
            path=available.path,
            reason=available.reason,
            rungs=rungs,
            model_audio_capable=model_capable,
        )
    if model is None:
        reason = (
            "No transcription provider is available and no model is selected " "for the audio path."
        )
    else:
        reason = (
            "No transcription provider is available and the selected model does "
            "not accept audio."
        )
    return AudioPathResolution(
        path=AudioPath.NONE, reason=reason, rungs=rungs, model_audio_capable=model_capable
    )


def _rung_label(path: AudioPath) -> str:
    return {
        AudioPath.PROVIDER_STT_RADIENT: "Radient",
        AudioPath.PROVIDER_STT_ELEVENLABS: "ElevenLabs",
        AudioPath.PROVIDER_STT_OPENAI: "OpenAI",
        AudioPath.PROVIDER_STT_GROQ: "Groq",
    }.get(path, str(path))


def _review_metadata_valid(raw: Any, isolation: SpeakerIsolationResult) -> bool:
    # The common parser is tolerant of malformed optional display fields. In
    # Computer these fields can veto a draft, so don't silently coerce them
    # into an empty list or zero. Never derive draft eligibility from prose.
    if not isinstance(raw, dict) or raw.get("degraded_reason") != isolation.degraded_reason:
        return False
    for key in ("speakers_detected", "background_words_filtered", "unassigned_words_dropped"):
        value = raw.get(key, 0)
        if type(value) is not int or value < 0:
            return False
    for key in ("rejected_speakers", "matched_speakers", "target_speakers_kept"):
        items = raw.get(key, [])
        if not isinstance(items, list) or not all(isinstance(s, str) and s.strip() for s in items):
            return False
    return True


async def _run_radient_rung(
    audio_path: Path,
    *,
    config_dir: Path | None,
    base_url: str,
    store: AuthStore,
    language: str | None,
    prompt: str | None,
    correlation_session_id: str | None = None,
    cleanup: CleanupMode = "auto",
    voice_lock: VoiceLockConfig | None = None,
    attended_composer: bool = False,
    computer_review_draft: bool = False,
    voice_lock_fail_open: bool = False,
) -> _RungResult:
    """Rung 1: the existing Radient route path, off the event loop.

    Wrapped in ``asyncio.to_thread`` because ``RadientClient`` is sync
    ``requests``; the legacy route calls it from an async handler directly,
    which is existing behaviour — new code does not block the loop. The
    executor's own ``wait_for`` bounds this call (a thread cannot be
    cancelled, but the cascade stops waiting on it either way).

    Returns ``_RungResult`` preserving ``cost``, ``provider``, ``model``,
    ``audio_duration_s``, cleanup fields, and ``speaker_isolation`` metadata.

    When ``voice_lock.mode == "voiceprint"``, authentication uses ONLY the
    person-scoped OAuth resolver (:func:`resolve_radient_oauth_access`), never
    falling back to an org/tenant API key (RFC §5.1 / B1), and response
    acceptance is enforced by :func:`validate_voiceprint_response` (RFC §10.1 /
    B3).
    """
    from pydantic import SecretStr

    from local_operator.clients.radient import new_correlation_id
    from local_operator.clients.radient_cost import cost_from_payload

    vl_mode = voice_lock.mode if voice_lock is not None else "off"
    extra_kwargs: dict[str, Any] = {}
    if vl_mode == "voiceprint":
        assert voice_lock is not None
        access = await resolve_radient_oauth_access(config_dir, base_url, store=store)
        if access is None:
            if not org_oauth_destination_allowed(base_url):
                raise VoiceLockRejection(
                    code=CODE_PERSONAL_AUTH_REQUIRED,
                    status_code=400,
                    detail=org_destination_refused_sentence(base_url, DEFAULT_RADIENT_API_BASE_URL),
                )
            raise VoiceLockRejection(
                code=CODE_PERSONAL_AUTH_REQUIRED,
                status_code=403,
                detail=(
                    "Voice Lock requires a signed-in personal Radient account "
                    "(organization API keys are not permitted for biometric voiceprints). "
                    "Run `lop login radient`."
                ),
            )
        credential = SecretStr(access.access_token)
        # Pass ``isolation_fail_mode="degraded_passthrough"`` whenever the
        # caller authorizes degraded passthrough (attended composer, review
        # draft, or fail-open desktop voice); keep strict ``"closed"``
        # otherwise or when the user explicitly configured ``fail_mode="closed"``.
        allow_degraded = attended_composer or computer_review_draft or voice_lock_fail_open
        effective_fail_mode = voice_lock.fail_mode if allow_degraded else "closed"
        extra_kwargs = {
            "speaker_isolation": "voiceprint",
            "voice_profile_id": voice_lock.profile_id,
            "isolation_sensitivity": voice_lock.sensitivity,
            "isolation_fail_mode": effective_fail_mode,
        }
    else:
        credential = await resolve_radient_credential(config_dir, base_url, store=store)
        if vl_mode == "first_speaker":
            extra_kwargs = {"speaker_isolation": "first_speaker"}

    client = RadientClient(api_key=credential, base_url=base_url)
    result = await asyncio.to_thread(
        client.create_transcription,
        file_path=str(audio_path),
        model=None,  # Radient's own configured default governs (legacy rule)
        response_format="json",
        temperature=0.0,
        language=normalize_language_hint(language),
        provider=None,
        session_id=str(correlation_session_id or "") or None,
        client_request_id=new_correlation_id(),
        post=_get_radient_stt_transport().post,
        **radient_cleanup_options(cleanup, prompt, language),
        **extra_kwargs,
    )

    speaker_isolation: SpeakerIsolationResult | None = None
    if vl_mode == "voiceprint":
        assert voice_lock is not None
        allow_degraded = attended_composer or computer_review_draft or voice_lock_fail_open
        speaker_isolation = validate_voiceprint_response(
            getattr(result, "speaker_isolation", None),
            fail_mode=voice_lock.fail_mode,
            attended_composer=allow_degraded,
        )
        if voice_lock_fail_open and (result.status != "completed" or result.error):
            raise VoiceLockRejection(
                CODE_ISOLATION_UNACKNOWLEDGED,
                status_code=502,
                detail=CODE_ISOLATION_UNACKNOWLEDGED,
            )
        if computer_review_draft and (
            result.status != "completed"
            or result.error
            or (
                speaker_isolation.degraded
                and not _review_metadata_valid(result.speaker_isolation, speaker_isolation)
            )
        ):
            raise VoiceLockRejection(
                CODE_ISOLATION_UNACKNOWLEDGED,
                status_code=502,
                detail=CODE_ISOLATION_UNACKNOWLEDGED,
            )
    elif vl_mode == "first_speaker":
        speaker_isolation = SpeakerIsolationResult.from_mapping(
            getattr(result, "speaker_isolation", None)
        )

    cost = None
    try:
        cost = cost_from_payload(result.model_dump())
    except Exception:  # noqa: BLE001 — a cost parse must not fail a transcript
        cost = None
    provider = str(getattr(result, "provider", "") or "")
    normalized = normalize_radient_cleanup(result, cleanup, caller_language=language)

    text = normalized.text
    raw_text = normalized.raw_text
    raw_unavailable = normalized.raw_unavailable
    removed = normalized.removed
    if speaker_isolation is not None and (
        speaker_isolation.applied
        or speaker_isolation.background_words_filtered > 0
        or speaker_isolation.unassigned_words_dropped > 0
    ):
        # S-2 / S-4: never resurrect raw_text whenever Voice Lock filtered
        # bystander or unassigned words (including mixed-cluster degraded
        # passthrough where applied=False). Bystander-only / insufficient-audio
        # verified outcomes remain terminal empty success.
        raw_text = None
        raw_unavailable = raw_unavailable or RAW_UNAVAILABLE_VOICE_LOCK_FILTERED
        if speaker_isolation.applied and speaker_isolation.outcome in TERMINAL_EMPTY_OUTCOMES:
            text = ""
            removed = ()

    return _RungResult(
        text=text,
        cost=cost,
        provider=provider,
        model=getattr(result, "model", None) or "",
        audio_duration_s=getattr(result, "duration", None),
        raw_text=raw_text,
        raw_unavailable=raw_unavailable,
        language=normalized.language,
        cleanup=normalized.cleanup,
        removed=removed,
        speaker_isolation=speaker_isolation,
    )


async def _run_elevenlabs_rung(
    audio: bytes,
    *,
    mime: str,
    store: AuthStore,
    session_id: str | None,
    language: str | None,
    prompt: str | None,
    cleanup: CleanupMode = "auto",
    timeout_s: float,
    voice_lock: VoiceLockConfig | None = None,
) -> _RungResult:
    """Rung 2: the user's own ElevenLabs key.

    ``cleanup`` is resolved by the caller; this runner only translates it into
    the provider's request fields. ``auto``/``provider`` turn on Scribe v2/v3's
    native no-verbatim switch (and suppress audio-event tags); ``off`` sends
    neither field, so the request stays byte-identical to the pre-cleanup
    client. When ``voice_lock.mode == "first_speaker"``, Scribe v3 diarization
    runs with word timestamps and keeps only the first detected speaker's tokens.
    """
    key = await store.get_api_key("elevenlabs", session_id, read_only=True)
    if not key:
        raise APIError("No ElevenLabs API key is stored.", status_code=None)
    options = elevenlabs_cleanup_options(cleanup)
    client = ElevenLabsSttClient(key)
    transcribe_kwargs: dict[str, Any] = {
        "mime": mime,
        # ISO-639-1 only: a BCP-47 tag or an unmapped 3-letter label must not
        # reach the provider, where it is a validation error rather than a hint.
        "language": normalize_language_hint(language),
        "prompt": prompt,
        "no_verbatim": options.no_verbatim,
        "tag_audio_events": options.tag_audio_events,
        "timeout_s": timeout_s,
    }
    if voice_lock is not None and voice_lock.mode == "first_speaker":
        transcribe_kwargs["first_speaker_only"] = True
    result = await client.transcribe(audio, **transcribe_kwargs)
    # No cost object on a BYO leg: the vendor is not the hub and reports no
    # charge in this family, and the envelope that would name it is the hub's
    # only — the route knows this leg from the path itself (PR-3).
    speaker_isolation = getattr(result, "speaker_isolation", None)
    cleaned = None
    if cleanup == "client" and result.text:
        detected = getattr(result, "language", None)
        cleaned = apply_client_rules(
            result.text,
            language=choose_cleanup_language(
                language, detected, getattr(result, "language_probability", None)
            ),
        )
    isolated = speaker_isolation is not None and (
        speaker_isolation.applied
        or speaker_isolation.background_words_filtered > 0
        or speaker_isolation.unassigned_words_dropped > 0
    )
    raw_text = None if isolated else (result.text if cleaned else getattr(result, "raw_text", None))
    raw_unavailable = (
        getattr(result, "raw_unavailable", "") or RAW_UNAVAILABLE_VOICE_LOCK_FILTERED
        if isolated
        else ("" if cleaned else getattr(result, "raw_unavailable", ""))
    )
    return _RungResult(
        text=cleaned.text if cleaned else result.text,
        model=getattr(result, "model", None) or "",
        audio_duration_s=getattr(result, "audio_duration_s", None),
        raw_text=raw_text,
        raw_unavailable=raw_unavailable,
        language=getattr(result, "language", None),
        cleanup=(
            CLIENT_RULES_PROVENANCE if cleaned else (getattr(result, "cleanup", "none") or "none")
        ),
        removed=cleaned.removed if cleaned else (),
        speaker_isolation=speaker_isolation,
    )


async def _run_openai_rung(
    audio: bytes,
    *,
    mime: str,
    store: AuthStore,
    session_id: str | None,
    language: str | None,
    prompt: str | None,
    cleanup: CleanupMode = "auto",
    timeout_s: float,
) -> _RungResult:
    """Rung 3: the user's own OpenAI API key (``openai-key`` rows, never ChatGPT OAuth).

    OpenAI's transcription endpoint has no native no-verbatim switch; the
    ``cleanup`` argument is accepted so the token executor can call every rung
    uniformly, and client rules (a later slice) are the only lever here.
    """
    key = await _openai_stt_key(store, session_id)
    if not key:
        raise APIError("No OpenAI API key is stored.", status_code=None)
    client = OpenAiSttClient(key)
    result = await client.transcribe(
        audio,
        mime=mime,
        language=normalize_language_hint(language),
        prompt=stt_cleanup_prompt(cleanup, prompt, language),
        timeout_s=timeout_s,
    )
    # See the ElevenLabs rung: no cost object for a BYO leg, and no provider
    # for the route to read — the path names it. OpenAI has no native switch,
    # so ``auto``/``client`` use the same deterministic rules as Radient.
    cleaned = None
    if cleanup in ("auto", "client"):
        cleaned = apply_client_rules(
            result.text,
            language=choose_cleanup_language(language, getattr(result, "language", None), None),
        )
    return _RungResult(
        text=cleaned.text if cleaned else result.text,
        model=getattr(result, "model", None) or "",
        audio_duration_s=getattr(result, "audio_duration_s", None),
        raw_text=(result.text if cleaned else getattr(result, "raw_text", result.text)),
        raw_unavailable=("" if cleaned else getattr(result, "raw_unavailable", "")),
        language=getattr(result, "language", None),
        cleanup=(
            CLIENT_RULES_PROVENANCE if cleaned else (getattr(result, "cleanup", "none") or "none")
        ),
        removed=cleaned.removed if cleaned else (),
    )


async def _run_groq_rung(
    audio: bytes,
    *,
    mime: str,
    store: AuthStore,
    session_id: str | None,
    language: str | None,
    prompt: str | None,
    cleanup: CleanupMode = "auto",
    timeout_s: float,
    client: Any | None = None,
) -> _RungResult:
    """Rung 4: the user's own Groq key, through the OpenAI-compatible client.

    The model is pinned, so the OpenAI fallback id is never tried. WAV passes
    through untouched (Groq accepts it natively).
    """
    key = await _groq_stt_key(store, session_id)
    if not key:
        raise APIError("No Groq API key is stored.", status_code=None)
    groq = OpenAiSttClient(key, base_url=GROQ_STT_BASE_URL, label="Groq", client=client)
    result = await groq.transcribe(
        audio,
        mime=mime,
        model=GROQ_STT_MODEL,
        language=normalize_language_hint(language),
        prompt=prompt,
        timeout_s=timeout_s,
    )
    cleaned = None
    if cleanup in ("auto", "client"):
        cleaned = apply_client_rules(
            result.text,
            language=choose_cleanup_language(language, getattr(result, "language", None), None),
        )
    return _RungResult(
        text=cleaned.text if cleaned else result.text,
        model=getattr(result, "model", None) or "",
        audio_duration_s=getattr(result, "audio_duration_s", None),
        raw_text=(result.text if cleaned else getattr(result, "raw_text", result.text)),
        raw_unavailable=("" if cleaned else getattr(result, "raw_unavailable", "")),
        language=getattr(result, "language", None),
        cleanup=(
            CLIENT_RULES_PROVENANCE if cleaned else (getattr(result, "cleanup", "none") or "none")
        ),
        removed=cleaned.removed if cleaned else (),
    )


def _failed_attempt(path: AudioPath, exc: BaseException) -> SttAttempt:
    """One failed rung, with the shared mapper's sentence as the detail."""
    if isinstance(exc, APIError):
        _status, detail = failure_status_and_detail(exc, "upstream", rung=path)
    else:
        detail = str(exc) or exc.__class__.__name__
    return SttAttempt(path=path, outcome="failed", detail=detail)


def _choose_final_failure(
    failures: list[tuple[AudioPath, Optional[APIError]]],
) -> Optional[tuple[AudioPath, APIError]]:
    """Which rung's failure the all-failed report should carry.

    A payment refusal (402-class) wins over everything: it is the one failure
    whose remedy is rung-independent — the user tops up once and the whole
    cascade heals — so surfacing a per-rung key problem instead would send them
    to fix the wrong thing. With no payment refusal, the LAST failure is
    reported: the freshest rung is the one closest to "what happened when we
    tried". The rung travels with the error because the classification
    vocabulary is per-rung (Radient relay vs direct BYO).
    """
    for path, error in failures:
        if error is None:
            continue
        status, _detail = failure_status_and_detail(error, "upstream", rung=path)
        if status == 402:
            return path, error
    for path, error in reversed(failures):
        if error is not None:
            return path, error
    return None


async def transcribe_audio(
    audio_path: Path,
    *,
    config_dir: Path | None,
    base_url: str | None = None,
    session_id: str | None = None,
    store: AuthStore | None = None,
    model: object | None = None,
    language: str | None = None,
    prompt: str | None = None,
    correlation_session_id: str | None = None,
    cleanup: str | None = None,
    include_groq: bool = False,
    groq_client: Any | None = None,
    only: AudioPath | None = None,
    voice_lock: VoiceLockConfig | None = None,
    attended_composer: bool = False,
    computer_review_draft: bool = False,
    voice_lock_fail_open: bool = False,
) -> SttOutcome:
    """Run the STT cascade over one audio file. See module docstring.

    ``include_groq`` adds rung 4 (Groq) to the walk; ``groq_client`` is the
    test seam that attaches ``httpx.MockTransport``.

    ``only`` PINS the walk to one rung (bring-your-own-key voice): every other
    rung is skipped even when available, and a pinned rung with no key is
    :class:`SttUnavailable` with no attempt made, so a stored Radient login can
    never serve (or be billed for) a request pinned to the user's own key.

    ``voice_lock`` enforces the Stage A Voice Lock state machine (RFC §10.1):
    when ``voice_lock.mode == "voiceprint"``, execution attempts the
    personal-JWT Radient rung first. Under ``fail_mode == "closed"`` or
    whenever ``attended_composer is False`` (the default for autonomous or
    unattended callers), any failure is strictly terminal with **zero** BYOK
    fall-forward and **zero** ``model_audio_sidecar`` fallback. Only when
    ``fail_mode == "degraded_passthrough"`` and ``attended_composer is True``
    may a verified zero-prior-spend Voice Lock failure fall back to the
    standard cascade (with ``voice_lock=VoiceLockConfig(mode="off")``),
    returning ``speaker_isolation`` marked ``degraded=True`` with a closed
    ``degraded_reason`` (and still **zero** re-uploads on timeouts, transport
    errors, quota/billing errors, or unacknowledged responses, and **zero**
    ``model_audio_sidecar`` fallback).

    ``computer_review_draft`` allows an explicit degraded *response* from the
    pinned personal voiceprint call only. It never enables the composer walk
    after an error. The Computer route must quarantine it from admission.

    ``correlation_session_id`` (PR-3) is the CALLER's conversation id for the
    hub's client correlation header and the emitted spend record — deliberately
    NOT the ``session_id`` above: that one scopes credential lookup, a
    different question answered by the store (QA round 1, Q4).

    ``cleanup`` is validated before any network call (an unknown or
    not-yet-implemented mode raises ValueError, which the routes map to 422).
    """
    mode = resolve_cleanup(cleanup)
    radient_base = resolve_radient_api_base_url(base_url)
    store, owned = _ensure_store(config_dir, store)
    try:
        resolution = await resolve_audio_path(
            config_dir=config_dir,
            base_url=radient_base,
            model=model,
            session_id=session_id,
            store=store,
            include_groq=include_groq,
        )

        # Resolve persisted Voice Lock settings when the caller omitted
        # ``voice_lock`` so direct/unattended callers (including Desktop Voice
        # Mode) cannot silently bypass ``stt.voice_lock.mode == "voiceprint"``.
        effective_voice_lock = (
            voice_lock
            if voice_lock is not None
            else (configured_voice_lock(config_dir) if config_dir is not None else None)
        )

        # --- Voiceprint path (strict fail-closed, attended best-effort, or desktop fail-open) --
        fallback_degraded_reason: str | None = None
        fallback_origin: tuple[int, str, str, APIError | None] | None = None
        voiceprint_attempts: list[SttAttempt] = []
        fail_open_desktop = False
        if effective_voice_lock is not None and effective_voice_lock.mode == "voiceprint":
            best_effort_attended = (
                effective_voice_lock.fail_mode == "degraded_passthrough"
                and attended_composer is True
            )
            fail_open_desktop = (
                effective_voice_lock.fail_mode == "degraded_passthrough"
                and voice_lock_fail_open is True
            )
            if only is not None and only != AudioPath.PROVIDER_STT_RADIENT:
                detail = (
                    "Voice Lock (voiceprint) requires personal Radient transcription "
                    "and cannot run on a non-Radient BYOK provider."
                )
                if best_effort_attended or fail_open_desktop:
                    logger.warning(
                        "Voice Lock voiceprint falling back to standard cascade "
                        "(degraded_reason=%s)",
                        "unsupported_provider",
                    )
                    fallback_degraded_reason = "unsupported_provider"
                    fallback_origin = (
                        400,
                        CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER,
                        detail,
                        None,
                    )
                else:
                    raise SttUnavailable(
                        detail,
                        resolution=resolution,
                        attempts=(
                            SttAttempt(
                                path=AudioPath.PROVIDER_STT_RADIENT,
                                outcome="failed",
                                detail=detail,
                            ),
                        ),
                        status_code=400,
                        detail=detail,
                        code=CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER,
                    )
            else:
                try:
                    rung = await asyncio.wait_for(
                        _run_radient_rung(
                            audio_path,
                            config_dir=config_dir,
                            base_url=radient_base,
                            store=store,
                            language=language,
                            prompt=prompt,
                            correlation_session_id=correlation_session_id,
                            cleanup=mode,
                            voice_lock=effective_voice_lock,
                            # Only this one paid request has an attended review
                            # surface; best_effort_attended above stays false.
                            attended_composer=attended_composer,
                            computer_review_draft=(
                                computer_review_draft is True
                                and only == AudioPath.PROVIDER_STT_RADIENT
                                and effective_voice_lock.fail_mode == "degraded_passthrough"
                            ),
                            voice_lock_fail_open=fail_open_desktop,
                        ),
                        timeout=STT_ATTEMPT_TIMEOUT_S,
                    )
                except VoiceLockRejection as exc:
                    detail = scrub_secrets(exc.detail)
                    if fail_open_desktop:
                        reason = (
                            degraded_reason_for_fail_open_error(exc.code, exc.status_code)
                            or "verifier_unavailable"
                        )
                    elif best_effort_attended:
                        reason = degraded_reason_for_voiceprint_error(exc.code, exc.status_code)
                    else:
                        reason = None
                    if reason is not None:
                        logger.warning(
                            "Voice Lock voiceprint falling back to standard cascade "
                            "(degraded_reason=%s)",
                            reason,
                        )
                        fallback_degraded_reason = reason
                        fallback_origin = (exc.status_code, exc.code, detail, None)
                        voiceprint_attempts.append(
                            SttAttempt(
                                path=AudioPath.PROVIDER_STT_RADIENT,
                                outcome="failed",
                                detail=detail,
                            )
                        )
                    else:
                        raise SttUnavailable(
                            detail,
                            resolution=resolution,
                            attempts=(
                                SttAttempt(
                                    path=AudioPath.PROVIDER_STT_RADIENT,
                                    outcome="failed",
                                    detail=detail,
                                ),
                            ),
                            status_code=exc.status_code,
                            detail=detail,
                            code=exc.code,
                        ) from None
                except asyncio.TimeoutError:
                    detail = (
                        f"Radient Voice Lock did not respond within {STT_ATTEMPT_TIMEOUT_S:.0f} s."
                    )
                    timeout_err = APIError(detail, status_code=None)
                    if fail_open_desktop:
                        logger.warning(
                            "Voice Lock voiceprint timed out; falling back to standard cascade"
                        )
                        fallback_degraded_reason = "verifier_unavailable"
                        fallback_origin = (503, CODE_ISOLATION_UNAVAILABLE, detail, timeout_err)
                        voiceprint_attempts.append(
                            SttAttempt(
                                path=AudioPath.PROVIDER_STT_RADIENT,
                                outcome="failed",
                                detail=detail,
                            )
                        )
                    else:
                        raise SttUnavailable(
                            detail,
                            resolution=resolution,
                            attempts=(
                                SttAttempt(
                                    path=AudioPath.PROVIDER_STT_RADIENT,
                                    outcome="failed",
                                    detail=detail,
                                ),
                            ),
                            error=timeout_err,
                            status_code=503,
                            detail=detail,
                            code=CODE_ISOLATION_UNAVAILABLE,
                        ) from None
                except APIError as exc:
                    status_code, err_code, detail = classify_voiceprint_api_error(exc)
                    detail = scrub_secrets(detail)
                    if fail_open_desktop:
                        reason = degraded_reason_for_fail_open_error(err_code, status_code, exc=exc)
                    elif best_effort_attended:
                        reason = degraded_reason_for_voiceprint_api_error(exc)
                    else:
                        reason = None
                    if reason is not None:
                        logger.warning(
                            "Voice Lock voiceprint falling back to standard cascade "
                            "(degraded_reason=%s)",
                            reason,
                        )
                        fallback_degraded_reason = reason
                        fallback_origin = (status_code, err_code, detail, exc)
                        voiceprint_attempts.append(
                            SttAttempt(
                                path=AudioPath.PROVIDER_STT_RADIENT,
                                outcome="failed",
                                detail=detail,
                            )
                        )
                    else:
                        raise SttUnavailable(
                            detail,
                            resolution=resolution,
                            attempts=(
                                SttAttempt(
                                    path=AudioPath.PROVIDER_STT_RADIENT,
                                    outcome="failed",
                                    detail=detail,
                                ),
                            ),
                            error=exc,
                            status_code=status_code,
                            detail=detail,
                            code=err_code,
                        ) from None
                except ValueError as exc:
                    # Client-side request validation failures (e.g. prompt > 1000
                    # chars) are 400 bad_request, not a 503 verifier outage.
                    detail = scrub_secrets(str(exc) or "Invalid transcription request.")
                    raise SttUnavailable(
                        detail,
                        resolution=resolution,
                        attempts=(
                            SttAttempt(
                                path=AudioPath.PROVIDER_STT_RADIENT,
                                outcome="failed",
                                detail=detail,
                            ),
                        ),
                        status_code=400,
                        detail=detail,
                        code="bad_request",
                    ) from None
                except Exception as exc:
                    detail = scrub_secrets(str(exc) or exc.__class__.__name__)
                    if fail_open_desktop:
                        logger.warning(
                            "Voice Lock voiceprint raised %s; falling back to standard cascade",
                            type(exc).__name__,
                        )
                        fallback_degraded_reason = "verifier_unavailable"
                        fallback_origin = (503, CODE_ISOLATION_UNAVAILABLE, detail, None)
                        voiceprint_attempts.append(
                            SttAttempt(
                                path=AudioPath.PROVIDER_STT_RADIENT,
                                outcome="failed",
                                detail=detail,
                            )
                        )
                    else:
                        raise SttUnavailable(
                            detail,
                            resolution=resolution,
                            attempts=(
                                SttAttempt(
                                    path=AudioPath.PROVIDER_STT_RADIENT,
                                    outcome="failed",
                                    detail=detail,
                                ),
                            ),
                            status_code=503,
                            detail=detail,
                            code=CODE_ISOLATION_UNAVAILABLE,
                        ) from None
                else:
                    return SttOutcome(
                        text=rung.text,
                        path=AudioPath.PROVIDER_STT_RADIENT,
                        attempts=(SttAttempt(path=AudioPath.PROVIDER_STT_RADIENT, outcome="ok"),),
                        cost=rung.cost,
                        provider=rung.provider,
                        model=rung.model,
                        audio_duration_s=rung.audio_duration_s,
                        raw_text=rung.raw_text,
                        raw_unavailable=rung.raw_unavailable,
                        language=rung.language,
                        cleanup=rung.cleanup,
                        removed=rung.removed,
                        speaker_isolation=rung.speaker_isolation,
                    )

        # Standard cascade walk: when falling back from attended best-effort
        # or desktop fail-open voiceprint, NEVER pass voiceprint to fallback
        # rungs (mode="off").
        walk_voice_lock = (
            VoiceLockConfig(mode="off")
            if fallback_degraded_reason is not None
            else effective_voice_lock
        )

        walkable = (*STT_RUNG_PATHS, GROQ_STT_RUNG) if include_groq else STT_RUNG_PATHS
        if fail_open_desktop and fallback_degraded_reason is not None:
            # Desktop fail-open tries the caller's chosen provider first without
            # Voice Lock, then falls forward across the remaining available
            # cascade rungs so a Radient outage/auth gap still transcribes.
            available_walkable = [
                rung.path for rung in resolution.rungs if rung.available and rung.path in walkable
            ]
            if only is not None and only in available_walkable:
                candidates = [only, *[p for p in available_walkable if p != only]]
            else:
                candidates = available_walkable
        else:
            candidates = [
                rung.path
                for rung in resolution.rungs
                if rung.available and rung.path in walkable and (only is None or rung.path == only)
            ]
        if not candidates:
            if fallback_degraded_reason is not None and fallback_origin is not None:
                # S-5: when best-effort fallback finds no executable fallback
                # rungs, preserve the Voice Lock attempt record and original
                # machine code/status so routes never emit 409 with
                # ``model_audio: true``.
                orig_status, orig_code, orig_detail, orig_error = fallback_origin
                fallback_attempts = tuple(voiceprint_attempts) or (
                    SttAttempt(
                        path=AudioPath.PROVIDER_STT_RADIENT,
                        outcome="failed",
                        detail=orig_detail,
                    ),
                )
                raise SttUnavailable(
                    orig_detail,
                    resolution=resolution,
                    attempts=fallback_attempts,
                    error=orig_error,
                    status_code=orig_status,
                    detail=orig_detail,
                    code=orig_code,
                    fallback_exhausted=True,
                )
            pinned = next((r for r in resolution.rungs if r.path == only), None) if only else None
            raise SttUnavailable(
                str(pinned.reason if pinned is not None else resolution.reason),
                resolution=resolution,
            )

        deadline = time.monotonic() + STT_OVERALL_TIMEOUT_S
        attempts: list[SttAttempt] = list(voiceprint_attempts)
        failures: list[tuple[AudioPath, Optional[APIError]]] = []
        audio: bytes | None = None
        mime = ""

        for path in candidates:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                attempts.append(
                    SttAttempt(
                        path=path,
                        outcome="skipped",
                        detail=(
                            "The overall transcription budget was spent before this "
                            "provider was reached."
                        ),
                    )
                )
                continue
            attempt_timeout = min(STT_ATTEMPT_TIMEOUT_S, remaining)
            try:
                if path == AudioPath.PROVIDER_STT_RADIENT:
                    radient_kwargs: dict[str, Any] = {
                        "config_dir": config_dir,
                        "base_url": radient_base,
                        "store": store,
                        "language": language,
                        "prompt": prompt,
                        "correlation_session_id": correlation_session_id,
                        "cleanup": mode,
                    }
                    if walk_voice_lock is not None and walk_voice_lock.mode != "off":
                        radient_kwargs["voice_lock"] = walk_voice_lock
                        radient_kwargs["attended_composer"] = attended_composer
                    attempt = _run_radient_rung(audio_path, **radient_kwargs)
                else:
                    if audio is None:
                        audio = audio_path.read_bytes()
                        # CONTENT over extension (``media.py``'s own rule): the
                        # header is the stronger evidence of what the bytes
                        # are, and the suffix is only the fallback for a header
                        # the sniffer could not name — this upload is
                        # first-party, unlike an admission-gate block.
                        sniffed = stt_audio.sniff_audio(audio)
                        mime = (
                            sniffed.mime_type
                            if sniffed is not None
                            else stt_audio.mime_for_path(audio_path)
                        )
                    if path == AudioPath.PROVIDER_STT_ELEVENLABS:
                        el_kwargs: dict[str, Any] = {
                            "mime": mime,
                            "store": store,
                            "session_id": session_id,
                            "language": language,
                            "prompt": prompt,
                            "cleanup": mode,
                            "timeout_s": attempt_timeout,
                        }
                        if walk_voice_lock is not None and walk_voice_lock.mode != "off":
                            el_kwargs["voice_lock"] = walk_voice_lock
                        attempt = _run_elevenlabs_rung(audio, **el_kwargs)
                    elif path == AudioPath.PROVIDER_STT_GROQ:
                        attempt = _run_groq_rung(
                            audio,
                            mime=mime,
                            store=store,
                            session_id=session_id,
                            language=language,
                            prompt=prompt,
                            cleanup=mode,
                            timeout_s=attempt_timeout,
                            client=groq_client,
                        )
                    else:
                        attempt = _run_openai_rung(
                            audio,
                            mime=mime,
                            store=store,
                            session_id=session_id,
                            language=language,
                            prompt=prompt,
                            cleanup=mode,
                            timeout_s=attempt_timeout,
                        )
                # ONE bound for every rung, whatever the rung does with its own
                # timeouts: the deadline is the executor's promise, and a
                # client that outlived its own timeout must not be able to
                # extend the cascade.
                rung = await asyncio.wait_for(attempt, timeout=attempt_timeout)
            except asyncio.TimeoutError:
                # A timeout never reached an upstream status; it behaves like a
                # transport failure (502, text passed through).
                exc: BaseException = APIError(
                    f"{_rung_label(path)} did not respond within {attempt_timeout:.0f} s.",
                    status_code=None,
                )
                attempts.append(_failed_attempt(path, exc))
                failures.append((path, exc))
                continue
            except Exception as exc:
                attempts.append(_failed_attempt(path, exc))
                failures.append((path, exc if isinstance(exc, APIError) else None))
                continue
            attempts.append(SttAttempt(path=path, outcome="ok"))
            outcome_speaker_isolation = rung.speaker_isolation
            if fallback_degraded_reason is not None and effective_voice_lock is not None:
                outcome_speaker_isolation = SpeakerIsolationResult(
                    applied=False,
                    mode="voiceprint",
                    outcome=DEGRADED_PASSTHROUGH_OUTCOME,
                    degraded=True,
                    profile_id=effective_voice_lock.profile_id,
                    sensitivity=effective_voice_lock.sensitivity,
                    degraded_reason=fallback_degraded_reason,
                )
            return SttOutcome(
                text=rung.text,
                path=path,
                attempts=tuple(attempts),
                cost=rung.cost,
                provider=rung.provider,
                model=rung.model,
                audio_duration_s=rung.audio_duration_s,
                raw_text=rung.raw_text,
                raw_unavailable=rung.raw_unavailable,
                language=rung.language,
                cleanup=rung.cleanup,
                removed=rung.removed,
                speaker_isolation=outcome_speaker_isolation,
            )

        chosen = _choose_final_failure(failures)
        status_code: int | None = None
        detail: str | None = None
        chosen_error: Optional[APIError] = None
        if chosen is not None:
            chosen_path, chosen_error = chosen
            status_code, detail = failure_status_and_detail(
                chosen_error, "upstream", rung=chosen_path
            )
        raise SttUnavailable(
            "The speech cascade could not produce a transcription.",
            resolution=resolution,
            attempts=tuple(attempts),
            error=chosen_error,
            status_code=status_code,
            detail=detail,
            fallback_exhausted=fallback_degraded_reason is not None,
        )
    finally:
        if owned:
            store.close()


#: The rungs :func:`transcribe_backend` can run over IN-MEMORY bytes — the
#: mobile bridge's dispatch targets. The Radient leg is deliberately absent:
#: its caller (``clients/stt.py``) owns that adapter against ``RadientClient``
#: directly (the phone's Radient path needs no cascade machinery), and the
#: file-based :func:`transcribe_audio` remains the routes' whole-cascade entry.
_TOKEN_RUNNERS = {
    AudioPath.PROVIDER_STT_ELEVENLABS: _run_elevenlabs_rung,
    AudioPath.PROVIDER_STT_OPENAI: _run_openai_rung,
}


async def transcribe_backend(
    backend: str,
    audio: bytes,
    mime: str,
    *,
    config_dir: Path | None,
    session_id: str | None = None,
    store: AuthStore | None = None,
    language: str | None = None,
    prompt: str | None = None,
    cleanup: str | None = None,
    voice_lock: VoiceLockConfig | None = None,
) -> SttOutcome:
    """Run ONE named rung over in-memory bytes — the mobile bridge's executor.

    THE SETTLED HALF OF THE #1734 SEAM (agents review convergence, B1): the
    phone dispatches the exact token its availability answer named
    (``clients/stt.py::transcribe_with_backend``), so this executor runs THAT
    rung and nothing else — a whole-cascade walk here would let a call land on
    a rung the surface never advertised. The file-based
    :func:`transcribe_audio` keeps owning fall-forward, budgets and the
    409-worthy no-rung report; this function serves callers that already hold
    the bytes and the decision.

    Availability is re-checked first through the same
    :func:`resolve_audio_path` the surface read, so a missing credential keeps
    the phone's typed "voice input isn't available" answer (this raises
    :class:`SttUnavailable`, which the bridge converts to its 503 class)
    instead of a bare provider 401 — while a credential deleted AFTER this
    check still surfaces the rung's own honest failure. An attempted rung's
    upstream failure propagates as its typed
    :class:`~local_operator.clients._http.APIError` (the phone's shared
    classifier maps 402/502 from it), and a hung rung is bounded by
    :data:`STT_ATTEMPT_TIMEOUT_S` exactly as the walk bounds it — as a
    transport failure, never a status.

    No ``model`` argument: the model-audio rung is not an STT call (see
    :data:`STT_RUNG_PATHS`), and the phone has no session model to offer.
    """
    mode = resolve_cleanup(cleanup)
    if voice_lock is not None and voice_lock.mode == "voiceprint":
        raise VoiceLockRejection(
            code=CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER,
            status_code=400,
            detail=(
                "Voice Lock (voiceprint) requires personal Radient transcription "
                "and cannot run on a BYOK provider."
            ),
        )
    try:
        path = AudioPath(backend)
    except ValueError:
        # Not a token this cascade knows. The NONE member keeps the walk's
        # lookups total (no rung matches it) while the sentence still quotes
        # the caller's own token.
        path = AudioPath.NONE
    runner = _TOKEN_RUNNERS.get(path)

    store, owned = _ensure_store(config_dir, store)
    try:
        resolution = await resolve_audio_path(
            config_dir=config_dir,
            model=None,
            session_id=session_id,
            store=store,
        )
        rung = next((r for r in resolution.rungs if r.path == path), None)
        if rung is None or runner is None or not rung.available:
            if rung is not None and not rung.available:
                reason = rung.reason
            else:
                reason = f"The speech-to-text cascade cannot run the {backend!r} path."
            raise SttUnavailable(reason, resolution=resolution)
        try:
            # The token runners return ``_RungResult`` like the walk's rungs
            # (PR-3); cost and provider are dropped here because this
            # executor's caller (the mobile bridge) records no spend channel yet
            # — the phone's route is not an emitter in this slice, and pretending
            # a cost it never records would be worse than not carrying it.
            runner_kwargs: dict[str, Any] = {
                "mime": mime,
                "store": store,
                "session_id": session_id,
                "language": language,
                "prompt": prompt,
                "cleanup": mode,
                "timeout_s": STT_ATTEMPT_TIMEOUT_S,
            }
            if (
                path == AudioPath.PROVIDER_STT_ELEVENLABS
                and voice_lock is not None
                and voice_lock.mode == "first_speaker"
            ):
                runner_kwargs["voice_lock"] = voice_lock
            rung_result = await asyncio.wait_for(
                runner(audio, **runner_kwargs),
                timeout=STT_ATTEMPT_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            # The walk's own convention: a timeout never reached an upstream
            # status, so it reads as a transport failure to the classifiers.
            raise APIError(
                f"{_rung_label(path)} did not respond within {STT_ATTEMPT_TIMEOUT_S:.0f} s.",
                status_code=None,
            ) from None
    finally:
        if owned:
            store.close()
    return SttOutcome(
        text=rung_result.text,
        path=path,
        attempts=(SttAttempt(path=path, outcome="ok"),),
        model=rung_result.model,
        audio_duration_s=rung_result.audio_duration_s,
        raw_text=rung_result.raw_text,
        raw_unavailable=rung_result.raw_unavailable,
        language=rung_result.language,
        cleanup=rung_result.cleanup,
        removed=rung_result.removed,
        speaker_isolation=rung_result.speaker_isolation,
    )
