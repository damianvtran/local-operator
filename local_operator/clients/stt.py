"""Speech-to-text backends the mobile daemon can reach — a TABLE, not a code path.

One row per path token in the cascade resolver's vocabulary (``provider_stt_*``
plus the native ``model_audio_sidecar``), and this table is the single dispatch
surface: adding a provider is adding a row, never a new branch in the daemon
route. Nothing here invents a token spelling; the resolver owns the vocabulary
and the ordering, this module only answers "can THIS token execute in THIS tree".

Two things this module deliberately does NOT do:

* It does not rank or choose a path. Priority belongs to the cascade resolver
  (``local_operator.stt.cascade``, owned by the STT-cascade session); the daemon
  asks the resolver what is available and only asks here whether that token is
  executable.
* It does not carry HTTP clients for the bring-your-own providers. The single
  implementation of the ElevenLabs and OpenAI transcription calls lives in the
  cascade session's ``local_operator/stt/clients.py`` and is reached through the
  ONE lazy-import probe below (:func:`byo_executor`). A tree that predates that
  module cannot execute those rungs at all, and :func:`backend_ready` says so —
  rather than importing the executor at module scope or duplicating it (the
  duplicated-client failure mode this boundary exists to prevent).

The Radient rung IS implemented here, against the shipped ``RadientClient`` —
the live path, independent of the cascade module.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

from local_operator.stt import RemovedSpan, SpeakerIsolationResult, VoiceLockConfig
from local_operator.stt.cleanup import normalize_language_hint, resolve_cleanup
from local_operator.stt.radient_cleanup import (
    normalize_radient_cleanup,
    radient_cleanup_options,
)
from local_operator.stt.voice_lock import (
    CODE_PERSONAL_AUTH_REQUIRED,
    CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER,
    RAW_UNAVAILABLE_VOICE_LOCK_FILTERED,
    TERMINAL_EMPTY_OUTCOMES,
    VoiceLockRejection,
    validate_voiceprint_response,
)

if TYPE_CHECKING:
    from requests import Response
    from requests.adapters import HTTPAdapter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SttOutcome:
    """One successful transcription, in the shape every surface reads.

    ``path`` is the token that ACTUALLY ran, echoed by the daemon in the HTTP
    answer so the web stores it as ``input_path`` without re-deriving it from a
    cached availability (a TTL race would then record a path that did not run).

    Field names are deliberately the ones the cascade's ``SttOutcome`` carries
    (``text``/``provider``/``model``) so the daemon route reads either object
    the same way; see :func:`_adopt_outcome`.

    The cleanup fields mirror the cascade's exactly (and are copied by
    ``_adopt_outcome``): ``raw_text`` is the text before OUR rules, ``None``
    only when ``raw_unavailable`` names why no raw copy exists, ``removed`` is
    what our layer deleted, and ``cleanup`` is the provenance token. A caller
    must not present an "original" view when ``raw_unavailable`` is set.
    """

    text: str
    provider: str
    model: Optional[str] = None
    path: str = ""
    raw_text: Optional[str] = None
    raw_unavailable: str = ""
    language: Optional[str] = None
    cleanup: str = "none"
    removed: tuple[RemovedSpan, ...] = ()
    speaker_isolation: Optional[SpeakerIsolationResult] = None


@dataclass(frozen=True)
class SttBackend:
    """One row: a resolver token, its provider, and how this tree executes it.

    ``servable`` is a property of the MOBILE surface (not of the provider):
    ``False`` means the phone must never execute this token, whatever the
    resolver says about machine-wide availability — the daemon filters the
    resolver's answer through it and advertises the row's ``reason`` instead.

    ``executor`` names HOW a call for this row is made:
    ``"radient"`` — the adapter below (live);
    ``"cascade"`` — the cascade session's executor, present only once their
        module is in the tree (:func:`byo_executor`);
    ``"none"`` — nothing executes this row anywhere on this surface.
    """

    path: str
    provider: str
    servable: bool
    reason: str = ""
    executor: str = "none"


#: Cascade order is the operator-fixed one (Radient → ElevenLabs → SuperWhisper
#: (excluded) → native model-audio + sidecar); the dict order documents it. The
#: resolver owns the actual priority — nothing here reads this order.
#:
#: `provider_stt_openai` is the frozen resolver token; the rung exists because a
#: BYO OpenAI key is storable today, and it lights up only when the cascade
#: executor lands.
STT_BACKENDS: Mapping[str, SttBackend] = {
    "provider_stt_radient": SttBackend(
        path="provider_stt_radient",
        provider="radient",
        servable=True,
        executor="radient",
    ),
    "provider_stt_elevenlabs": SttBackend(
        path="provider_stt_elevenlabs",
        provider="elevenlabs",
        servable=True,
        executor="cascade",
    ),
    "provider_stt_openai": SttBackend(
        path="provider_stt_openai",
        provider="openai",
        servable=True,
        executor="cascade",
    ),
    "provider_stt_superwhisper": SttBackend(
        # Excluded by research (2026-09-28): SuperWhisper ships no
        # audio-in→transcript-out API at all (its public API is org stats only;
        # the CLI/MCP surface reads the local database). The row stays so the
        # token resolves to an HONEST sentence rather than "unknown path".
        path="provider_stt_superwhisper",
        provider="superwhisper",
        servable=False,
        reason="SuperWhisper has no transcription API.",
    ),
    "model_audio_sidecar": SttBackend(
        # Pending by design: whether the daemon can obtain TEXT through the
        # native model-audio + sidecar path is not settled, and a mic that
        # appears and fails is worse than one that does not. Flips in one place
        # when the cascade answers the mobile contract.
        path="model_audio_sidecar",
        provider="",
        servable=False,
        reason="Voice input here is only available in the desktop app for now.",
    ),
}

#: The probe's two constants. The freeze the cascade session was settling is
#: SETTLED here (agents review convergence, B1): the executor is the cascade's
#: token-targeted ``transcribe_backend`` — it runs the ONE rung the dispatch
#: names, over bytes, and raises the rung's own typed failures.
BYO_EXECUTOR_MODULE = "local_operator.stt.cascade"
BYO_EXECUTOR_ATTR = "transcribe_backend"


class SttBackendUnavailable(RuntimeError):
    """A token cannot execute on this surface right now.

    Carries ``path`` (when one was named) and ``reason`` so the route can answer
    the fixed 503 sentence and a log reader can see which rung was asked for.
    """

    def __init__(self, message: str, *, path: str = "", reason: str = "") -> None:
        super().__init__(message)
        self.path = path
        self.reason = reason or message


def _token_text(value: Any) -> Optional[str]:
    """A token's text, tolerating an enum/str-enum member.

    The cascade's ``AudioPath`` type is theirs to shape; a plain ``Enum`` would
    render as ``AudioPath.provider_stt_radient`` under ``str()``, and its
    ``.value``/``.name`` both carry the token for the StrEnum spelling. Reading
    through this seam is what keeps that freeze out of every call site.
    """
    if isinstance(value, str):
        return value
    for attr in ("value", "name"):
        candidate = getattr(value, attr, None)
        if isinstance(candidate, str):
            return candidate
    return None


def resolve_backend_key(backend: Any) -> Optional[str]:
    """The ``STT_BACKENDS`` key a resolver token (or provider name) names.

    Tolerant on purpose: the wire may carry the token, the bare provider id
    (``elevenlabs``), or an enum member of the cascade's own type. An unknown
    value answers ``None`` — "not executable here" is a claim only a resolved
    row may make.
    """
    token = _token_text(backend)
    if not token:
        return None
    token = token.strip().lower()
    if token in STT_BACKENDS:
        return token
    prefixed = f"provider_stt_{token}"
    if prefixed in STT_BACKENDS:
        return prefixed
    for key, row in STT_BACKENDS.items():
        if row.provider and row.provider == token:
            return key
    return None


def byo_executor() -> Optional[Callable[..., Any]]:
    """The cascade session's transcription executor, or ``None`` when absent.

    THE ONE PROBE. The executor is the single implementation of the BYO HTTP
    calls (ElevenLabs/OpenAI); this repo's copy of it lands with the cascade
    session's PR, so a tree that predates that module must advertise those rungs
    as non-executable rather than failing at call time. ANY exception during the
    probe reads as absent (fail-closed): availability advertising must never
    raise, and a half-importable executor is not one this build can vouch for.
    """
    try:
        module = __import__(BYO_EXECUTOR_MODULE, fromlist=[BYO_EXECUTOR_ATTR])
        executor = getattr(module, BYO_EXECUTOR_ATTR, None)
    except Exception as exc:  # noqa: BLE001 — deliberately fail-closed
        logger.debug("BYO STT executor unavailable: %s", exc)
        return None
    return executor if callable(executor) else None


def backend_ready(path: str) -> bool:
    """Whether this build can EXECUTE ``path`` right now (executability only).

    Radient is ready wherever the daemon runs (the adapter below is shipped);
    the BYO rungs are ready only when the cascade executor is in the tree. This
    is deliberately separate from credential checks and from the resolver's
    priority: it answers "does the code to run this exist", nothing else.
    """
    row = STT_BACKENDS.get(path)
    if row is None or not row.servable:
        return False
    if row.executor == "radient":
        return True
    if row.executor == "cascade":
        return byo_executor() is not None
    return False


#: File suffix per upload mime. The Radient client posts the audio as a
#: multipart file whose name reaches the upstream decoder, so a neutral
#: ``audio.bin`` is worse than the container's own extension; the mapping is the
#: daemon's allowlist, and anything else keeps `.bin` (the upstream then decides
#: by content, which is what would happen with no extension at all).
_SUFFIX_BY_MIME = {
    "audio/mp4": ".mp4",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
}


def _suffix_for_mime(mime: str) -> str:
    base = (mime or "").split(";", 1)[0].strip().lower()
    return _SUFFIX_BY_MIME.get(base, ".bin")


class RadientSttTransport:
    """Keep one idle connection pool for the lifetime of the phone relay.

    Lease only the adapter, never the Session (cookies, auth, headers). Overlapping
    takes use their own adapters rather than queueing behind a long upload or
    racing on requests' proxy managers. No lock spans network I/O.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._idle: HTTPAdapter | None = None
        self._closed = False

    def post(self, url: str, **kwargs: Any) -> Response:
        from requests import Session
        from requests.adapters import HTTPAdapter

        # A fresh Session still applies the current proxy and CA environment.
        # Keep requests' default zero retries: a failed POST may already be billed.
        prefix = url.partition(":")[0].lower() + "://"
        with Session() as session:
            with self._lock:
                if self._idle is not None and prefix in session.adapters:
                    session.mount(prefix, self._idle)
                    self._idle = None
            response = session.post(url, **kwargs)
            adapter = session.adapters.get(prefix)
            # Leave failed, proxied (may carry proxy credentials), and surplus
            # transports to Session.close(). A cancelled to_thread worker can
            # return after shutdown and must not repopulate the idle slot.
            if isinstance(adapter, HTTPAdapter) and not adapter.proxy_manager:
                with self._lock:
                    if not self._closed and self._idle is None:
                        del session.adapters[prefix]
                        self._idle = adapter
            return response

    def close(self) -> None:
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, None
        if idle is not None:
            idle.close()


def _transcribe_radient_sync(
    audio: bytes,
    mime: str,
    *,
    api_key: Any,
    base_url: str,
    language: Optional[str],
    prompt: Optional[str],
    model: Optional[str],
    cleanup: Optional[str] = None,
    caller_language: Optional[str] = None,
    transport: RadientSttTransport | None = None,
    voice_lock: VoiceLockConfig | None = None,
    attended_composer: bool = False,
) -> SttOutcome:
    """Post the already-buffered clip on a worker; never spool it a second time."""
    from local_operator.clients.radient import RadientClient

    client = RadientClient(api_key=api_key, base_url=base_url)
    vl_mode = voice_lock.mode if voice_lock is not None else "off"
    extra_kwargs: dict[str, Any] = {}
    if vl_mode == "voiceprint":
        assert voice_lock is not None
        effective_fail_mode = voice_lock.fail_mode if attended_composer else "closed"
        extra_kwargs = {
            "speaker_isolation": "voiceprint",
            "voice_profile_id": voice_lock.profile_id,
            "isolation_sensitivity": voice_lock.sensitivity,
            "isolation_fail_mode": effective_fail_mode,
        }
    elif vl_mode == "first_speaker":
        extra_kwargs = {"speaker_isolation": "first_speaker"}

    result = client.create_transcription(
        file_path=f"audio{_suffix_for_mime(mime)}",
        audio_bytes=audio,
        post=transport.post if transport is not None else None,
        model=model,
        language=language,
        **radient_cleanup_options(resolve_cleanup(cleanup), prompt, language),
        **extra_kwargs,
    )

    speaker_isolation: SpeakerIsolationResult | None = None
    if vl_mode == "voiceprint":
        assert voice_lock is not None
        speaker_isolation = validate_voiceprint_response(
            getattr(result, "speaker_isolation", None),
            fail_mode=voice_lock.fail_mode,
            attended_composer=attended_composer,
        )
    elif vl_mode == "first_speaker":
        speaker_isolation = SpeakerIsolationResult.from_mapping(
            getattr(result, "speaker_isolation", None)
        )

    normalized = normalize_radient_cleanup(
        result,
        resolve_cleanup(cleanup),
        caller_language=caller_language if caller_language is not None else language,
    )
    text = normalized.text
    raw_text = normalized.raw_text
    raw_unavailable = normalized.raw_unavailable
    removed = normalized.removed
    if speaker_isolation is not None and (
        speaker_isolation.applied
        or speaker_isolation.background_words_filtered > 0
        or speaker_isolation.unassigned_words_dropped > 0
    ):
        raw_text = None
        raw_unavailable = raw_unavailable or RAW_UNAVAILABLE_VOICE_LOCK_FILTERED
        if speaker_isolation.applied and speaker_isolation.outcome in TERMINAL_EMPTY_OUTCOMES:
            text = ""
            removed = ()

    return SttOutcome(
        text=text,
        provider=str(getattr(result, "provider", "") or "radient"),
        model=getattr(result, "model", None) or model,
        path="provider_stt_radient",
        raw_text=raw_text,
        raw_unavailable=raw_unavailable,
        language=normalized.language,
        cleanup=normalized.cleanup,
        removed=removed,
        speaker_isolation=speaker_isolation,
    )


async def _transcribe_radient(
    audio: bytes,
    mime: str,
    *,
    language: Optional[str],
    prompt: Optional[str],
    model: Optional[str],
    cleanup: Optional[str],
    config_root: Any,
    store: Any,
    transport: RadientSttTransport | None,
    voice_lock: VoiceLockConfig | None = None,
    attended_composer: bool = False,
) -> SttOutcome:
    """Resolve the Radient credential, then transcribe off the event loop.

    When ``voice_lock.mode == "voiceprint"``, resolves ONLY the person-scoped
    OAuth token via :func:`resolve_radient_oauth_access` (RFC §5.1 / B1) and
    never falls back to an org/tenant API key.
    """
    from pydantic import SecretStr

    from local_operator.env import (
        DEFAULT_RADIENT_API_BASE_URL,
        resolve_radient_api_base_url,
    )
    from local_operator.paths import config_dir as default_config_dir
    from local_operator.providers.radient_credentials import (
        org_destination_refused_sentence,
        org_oauth_destination_allowed,
        resolve_radient_credential,
        resolve_radient_oauth_access,
    )

    root = config_root if config_root is not None else default_config_dir()
    base_url = resolve_radient_api_base_url()
    if voice_lock is not None and voice_lock.mode == "voiceprint":
        access = await resolve_radient_oauth_access(root, base_url, store=store)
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
                    "Voice Lock requires a signed-in personal Radient account. "
                    "Run `lop login radient`."
                ),
            )
        api_key: Any = SecretStr(access.access_token)
    else:
        api_key = await resolve_radient_credential(root, base_url, store=store)
        value = api_key.get_secret_value() if hasattr(api_key, "get_secret_value") else ""
        if not value:
            # Availability normally prevents reaching here (the phone-facing filter
            # requires a persisted credential, and the persisted credential is what
            # this resolver reads); a race — the row deleted between the repaint and
            # the tap — still lands on an honest sentence instead of a 500.
            raise SttBackendUnavailable(
                "Radient is not signed in on this machine.",
                path="provider_stt_radient",
                reason="Sign in to Radient to use voice input on the phone.",
            )
    return await asyncio.to_thread(
        _transcribe_radient_sync,
        audio,
        mime,
        api_key=api_key,
        base_url=base_url,
        language=normalize_language_hint(language),
        prompt=prompt,
        model=model,
        cleanup=cleanup,
        caller_language=language,
        transport=transport,
        voice_lock=voice_lock,
        attended_composer=attended_composer,
    )


def _adopt_outcome(raw: Any, path: str) -> SttOutcome:
    """Normalise whatever an executor returned into :class:`SttOutcome`.

    The cascade's ``SttOutcome`` is their type; reading the fields it carries
    (plus an optional path/provider of its own) instead of importing the class
    keeps this boundary thin — if their shape ever moves, this function is the
    single edit. Their outcome has no ``provider`` (the rung IS the provider),
    so an absent one falls back to the dispatched row's provider id rather
    than answering the phone with an empty string.
    """
    if raw is None:
        raise SttBackendUnavailable("The transcription executor returned no result.", path=path)
    text = getattr(raw, "text", None)
    if not isinstance(text, str):
        raise SttBackendUnavailable(
            "The transcription executor returned an unreadable result.", path=path
        )
    provider = str(getattr(raw, "provider", "") or "")
    if not provider:
        row = STT_BACKENDS.get(path)
        provider = (row.provider if row is not None else "") or ""
    speaker_isolation = SpeakerIsolationResult.from_mapping(getattr(raw, "speaker_isolation", None))
    raw_text = getattr(raw, "raw_text", None)
    raw_unavailable = str(getattr(raw, "raw_unavailable", "") or "")
    if speaker_isolation is not None and (
        speaker_isolation.applied
        or speaker_isolation.background_words_filtered > 0
        or speaker_isolation.unassigned_words_dropped > 0
    ):
        raw_text = None
        raw_unavailable = raw_unavailable or RAW_UNAVAILABLE_VOICE_LOCK_FILTERED
    return SttOutcome(
        text=text,
        provider=provider,
        model=getattr(raw, "model", None),
        path=str(getattr(raw, "path", "") or path),
        raw_text=raw_text,
        raw_unavailable=raw_unavailable,
        language=getattr(raw, "language", None),
        cleanup=str(getattr(raw, "cleanup", "none") or "none"),
        removed=tuple(getattr(raw, "removed", ()) or ()),
        speaker_isolation=speaker_isolation,
    )


async def _transcribe_via_cascade(
    token: str,
    audio: bytes,
    mime: str,
    *,
    language: Optional[str],
    prompt: Optional[str],
    cleanup: Optional[str] = None,
    config_root: Any,
    store: Any,
    voice_lock: VoiceLockConfig | None = None,
) -> SttOutcome:
    """Run the ONE rung ``token`` names through the cascade executor.

    THE SETTLED CALL (agents review convergence, B1): token first, then the
    audio BYTES and their mime — the executor re-checks the rung's availability
    through the same resolver the surface read and runs exactly that rung, so
    the phone cannot silently land on a path it never advertised. The phone's
    ``model`` form field is deliberately NOT forwarded: it is an STT-model
    hint the Radient adapter honors, and the BYO rungs run the fixed model ids
    their clients own (see ``stt/clients.py``).

    The executor may be a coroutine function or a blocking one. Wrapping the
    call in ``to_thread`` handles the blocking case without parking the loop,
    and a returned awaitable is awaited on the loop (it has not started yet, so
    nothing was lost by running the CALL off-thread).

    A :class:`~local_operator.stt.cascade.SttUnavailable` — the rung cannot
    serve (no stored key at dispatch time, or a token the cascade does not
    run) — is RE-RAISED as this surface's typed
    :class:`SttBackendUnavailable` (the route answers 503), never left to fall
    into the route's generic ``RuntimeError`` arm and answer 500. Upstream
    failures keep their own typing (``APIError``) so the shared classifier
    still maps 402/502.
    """
    executor = byo_executor()
    if executor is None:
        raise SttBackendUnavailable(
            "Bring-your-own voice providers are not available in this build yet.",
            path=token,
        )
    from local_operator.paths import config_dir as default_config_dir
    from local_operator.stt.cascade import SttUnavailable

    root = config_root if config_root is not None else default_config_dir()
    call_kwargs: dict[str, Any] = {
        "config_dir": root,
        "store": store,
        "language": language,
        "prompt": prompt,
        "cleanup": cleanup,
    }
    if voice_lock is not None and voice_lock.mode != "off":
        call_kwargs["voice_lock"] = voice_lock
    try:
        result = await asyncio.to_thread(
            executor,
            token,
            audio,
            mime,
            **call_kwargs,
        )
        if inspect.isawaitable(result):
            result = await result
    except SttUnavailable as exc:
        raise SttBackendUnavailable(str(exc), path=token, reason=str(exc)) from None
    return _adopt_outcome(result, token)


async def transcribe_with_backend(
    path: str,
    audio: bytes,
    mime: str,
    *,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    model: Optional[str] = None,
    cleanup: Optional[str] = None,
    config_root: Any = None,
    store: Any = None,
    radient_transport: RadientSttTransport | None = None,
    voice_lock: VoiceLockConfig | None = None,
    attended_composer: bool = False,
) -> SttOutcome:
    """Dispatch one clip to the backend ``path`` names. The dispatch seam.

    Raises :class:`SttBackendUnavailable` for a token this surface cannot
    execute (unknown, unservable, executor absent); upstream failures from the
    clients raise their own typed errors (:class:`APIError` for Radient, or
    :class:`VoiceLockRejection` for fail-closed Voice Lock refusals) and
    pass through for the route to classify.
    """
    # Validate before the token lookup so a direct caller of this seam gets the
    # same 422 sentence as the daemon route, including on the Radient branch.
    resolve_cleanup(cleanup)
    key = resolve_backend_key(path)
    if key is None:
        raise SttBackendUnavailable(f"Unknown voice path '{path}'.", path=str(path))
    row = STT_BACKENDS[key]
    if not row.servable:
        raise SttBackendUnavailable(
            row.reason or "This voice path is not available.", path=key, reason=row.reason
        )
    if voice_lock is not None and voice_lock.mode == "voiceprint" and row.executor != "radient":
        raise VoiceLockRejection(
            code=CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER,
            status_code=400,
            detail=(
                "Voice Lock (voiceprint) requires personal Radient transcription "
                "and cannot fall back to a BYOK provider."
            ),
        )
    if row.executor == "radient":
        return await _transcribe_radient(
            audio,
            mime,
            language=language,
            prompt=prompt,
            model=model,
            cleanup=cleanup,
            config_root=config_root,
            store=store,
            transport=radient_transport,
            voice_lock=voice_lock,
            attended_composer=attended_composer,
        )
    if row.executor == "cascade":
        return await _transcribe_via_cascade(
            key,
            audio,
            mime,
            language=language,
            prompt=prompt,
            cleanup=cleanup,
            config_root=config_root,
            store=store,
            voice_lock=voice_lock,
        )
    raise SttBackendUnavailable(
        "This voice path is not available here.", path=key, reason=row.reason
    )
