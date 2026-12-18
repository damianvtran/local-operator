"""HTTP clients for the BYO speech-to-text rungs (ElevenLabs, OpenAI).

Why hand-rolled and not the provider stack: the chat provider machinery speaks
*messages*; these endpoints take an uploaded audio part and answer with text.
They are small, sync-free and independent of chat routing/failover decisions —
the cascade (``stt/cascade.py``) owns the ordering and the fall-forward, and
these clients own exactly one ``POST`` each.

Shapes verified 2026-09-28: ElevenLabs against the live API (the research
session's POC transcribed four fixtures through ``POST /v1/speech-to-text``
with ``model_id=scribe_v2`` and header ``xi-api-key``; scribe_v1 also 200)
and the OpenAI reference docs (``POST /v1/audio/transcriptions``, multipart
``file`` + ``model``, ``gpt-4o-transcribe`` current with ``whisper-1`` as the
long-lived fallback). Both base URLs are constructor arguments so tests can
point them at a local fake — the repo's established pattern.

Every failure is an :class:`~local_operator.clients._http.APIError` carrying
the upstream status and the designed error string, so the shared mapper in
``stt/errors.py`` classifies a rung failure exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import httpx

from local_operator.clients._http import APIError, scrub_secrets
from local_operator.stt import audio as stt_audio
from local_operator.stt.cleanup import RAW_UNAVAILABLE_PROVIDER_NO_VERBATIM
from local_operator.stt.errors import api_error_from_httpx_response
from local_operator.stt.voice_lock import (
    RAW_UNAVAILABLE_NO_VERBATIM_AND_VOICE_LOCK_FILTERED,
    RAW_UNAVAILABLE_VOICE_LOCK_FILTERED,
    SpeakerIsolationResult,
    reconstruct_first_speaker,
)

#: The hosts. Overridable per instance for tests; the OpenAI default carries
#: the ``/v1`` the API reference uses, the ElevenLabs default does not (its
#: paths are ``/v1/...`` themselves).
ELEVENLABS_STT_BASE_URL = "https://api.elevenlabs.io"
OPENAI_STT_BASE_URL = "https://api.openai.com/v1"
#: Groq serves the OpenAI audio wire at its own host (session-voice-groq D1).
GROQ_STT_BASE_URL = "https://api.groq.com/openai/v1"

#: The models. Scribe v3 is the default transcription model for the BYO
#: ElevenLabs rung (Voice Lock Stage A RFC §10.1): identical $0.20/hr batch
#: pricing to v2 with improved diarization and quiet/overlapping speaker recall.
#: The daemon must not choose silently per request, so the constant is the
#: default and the caller may pin another id.
ELEVENLABS_STT_MODEL = "scribe_v3"
OPENAI_STT_MODEL = "gpt-4o-transcribe"

#: The long-lived OpenAI transcription model, used ONLY when the primary id is
#: refused as unavailable to the account (404 / ``model_not_found``). Accounts
#: that predate `gpt-4o-transcribe` access still transcribe; a caller that pins
#: a model explicitly gets exactly that model, no substitution.
OPENAI_STT_FALLBACK_MODEL = "whisper-1"

#: The Groq transcription model; always PINNED by the rung, so the OpenAI
#: fallback list never applies to it.
GROQ_STT_MODEL = "whisper-large-v3-turbo"

#: Default bound for one wire call. The executor always passes its own
#: remaining-budget value; standalone users get this.
DEFAULT_TRANSCRIBE_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class SttClientResult:
    """One successful transcription from one provider.

    ``raw_text`` is the text before OUR cleanup layer, when a copy exists.
    ``None`` with ``raw_unavailable`` set means the provider removed at source
    (Scribe's ``no_verbatim``); ``None`` with an empty reason would be a bug.
    ``cleanup`` is the provider-side provenance this call actually asked for.
    """

    text: str
    #: The model id the provider actually ran (the fallback id when it fired).
    model: str
    provider: str
    #: Text before our cleanup rules; see the class docstring.
    raw_text: str | None = None
    #: Why ``raw_text`` is absent; empty when a raw copy exists.
    raw_unavailable: str = ""
    #: The provider-detected language when it reports one.
    language: str | None = None
    #: The provider's confidence in ``language``, when it reports one. The
    #: client rules require this (or a caller-supplied hint) before trusting a
    #: detected label; a bare label is unstable across takes.
    language_probability: float | None = None
    #: Provider-side cleanup provenance (``"none"`` when no switch was sent).
    cleanup: str = "none"
    audio_duration_s: float | None = None
    #: Stage A speaker isolation metadata when BYOK ``first_speaker`` filtering ran.
    speaker_isolation: SpeakerIsolationResult | None = None


def _audio_seconds(payload: dict[str, Any]) -> float | None:
    # OpenAI duration-based usage is the meter. A word's last timestamp
    # isn't a duration: silent stretches also count on the vendor's clock.
    usage = payload.get("usage")
    seconds = usage.get("seconds") if isinstance(usage, dict) else None
    if seconds is None:
        seconds = payload.get("duration")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return None
    try:
        return float(seconds)
    except OverflowError:
        return None


async def _post(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    files: dict[str, Any],
    data: dict[str, Any],
    timeout_s: float,
    label: str,
    secrets: list[str],
) -> tuple[httpx.Response, dict[str, Any]]:
    """One multipart POST, with the package's error shape on any failure."""
    try:
        response = await client.post(
            url, headers=headers, files=files, data=data, timeout=httpx.Timeout(timeout_s)
        )
    except httpx.HTTPError as exc:
        # A transport failure never reached the upstream: no status, no body;
        # the client's own text is the whole diagnostic (legacy shape). h11 quotes
        # the WHOLE header value in its "Illegal header value" message, so the
        # text is scrubbed of the key like a body.
        raise APIError(
            scrub_secrets(f"{label} request failed: {exc}", secrets), status_code=None
        ) from exc
    if response.status_code >= 400:
        raise api_error_from_httpx_response(
            response,
            fallback_message=f"{label} refused the transcription request",
            secrets=secrets,
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise APIError(
            f"{label} returned a response that is not JSON (HTTP {response.status_code}).",
            status_code=response.status_code,
        ) from exc
    if not isinstance(payload, dict):
        raise APIError(
            f"{label} returned a {type(payload).__name__} where a JSON object was expected.",
            status_code=response.status_code,
        )
    return response, payload


async def _post_owned(
    client: Optional[httpx.AsyncClient],
    url: str,
    *,
    headers: dict[str, str],
    files: dict[str, Any],
    data: dict[str, Any],
    timeout_s: float,
    label: str,
    secrets: list[str],
) -> tuple[httpx.Response, dict[str, Any]]:
    """:func:`_post` on an injected client, or on one this call owns.

    The injected-client seam is how tests attach ``httpx.MockTransport``
    without a network; production call sites leave it ``None`` and pay one
    client per call (these calls are rare and already bounded).
    """
    if client is not None:
        return await _post(
            client,
            url,
            headers=headers,
            files=files,
            data=data,
            timeout_s=timeout_s,
            label=label,
            secrets=secrets,
        )
    async with httpx.AsyncClient() as owned:
        return await _post(
            owned,
            url,
            headers=headers,
            files=files,
            data=data,
            timeout_s=timeout_s,
            label=label,
            secrets=secrets,
        )


class ElevenLabsSttClient:
    """``POST /v1/speech-to-text`` with the user's own ElevenLabs key."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str | None = None,
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = (base_url or ELEVENLABS_STT_BASE_URL).rstrip("/")
        self._client = client

    async def transcribe(
        self,
        audio: bytes,
        *,
        mime: str,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        no_verbatim: bool | None = None,
        tag_audio_events: bool | None = None,
        diarize: bool | None = None,
        timestamps_granularity: str | None = None,
        first_speaker_only: bool = False,
        timeout_s: float = DEFAULT_TRANSCRIBE_TIMEOUT_S,
    ) -> SttClientResult:
        """Transcribe ``audio``; raise :class:`APIError` on any upstream refusal.

        ``prompt`` is accepted for the shared client interface and deliberately
        NOT sent: Scribe has no prompt field (API reference, 2026-09-28); its
        closest knob, ``transcript_edit``, is a billed post-edit and out of
        scope for v1. Refusing the whole rung over an optional hint would
        disable the fallback chain for a nicety, so the hint is simply not
        forwarded.

        ``no_verbatim`` is Scribe v2/v3's native filler/disfluency switch. It is
        only sent for ``scribe_v2*`` / ``scribe_v3*`` models; a caller that
        pinned ``scribe_v1`` gets no field rather than an upstream 422.
        ``tag_audio_events`` is sent only when explicitly asked for: the field
        has no documented default, so a verbatim caller must not inherit a value
        we guessed.

        When ``first_speaker_only=True`` (Voice Lock ``first_speaker`` mode on
        BYOK ElevenLabs), this requests ``diarize=true`` and
        ``timestamps_granularity="word"`` and reconstructs only the first
        detected speaker's tokens in original token order, suppressing
        ``raw_text`` so bystander speech never leaks back in the payload.
        """
        model_id = model or ELEVENLABS_STT_MODEL
        data: dict[str, str] = {"model_id": model_id}
        if language:
            data["language_code"] = language
        sends_no_verbatim = no_verbatim is not None and model_id.startswith(
            ("scribe_v2", "scribe_v3")
        )
        if sends_no_verbatim:
            data["no_verbatim"] = "true" if no_verbatim else "false"
        if tag_audio_events is not None:
            data["tag_audio_events"] = "true" if tag_audio_events else "false"
        effective_diarize = True if first_speaker_only else diarize
        if effective_diarize is not None:
            data["diarize"] = "true" if effective_diarize else "false"
        effective_granularity = (
            timestamps_granularity
            if timestamps_granularity is not None
            else ("word" if first_speaker_only else None)
        )
        if effective_granularity:
            data["timestamps_granularity"] = effective_granularity
        files = {"file": (stt_audio.filename_for_mime(mime), audio, mime)}
        response, payload = await _post_owned(
            self._client,
            f"{self._base_url}/v1/speech-to-text",
            headers={"xi-api-key": self._api_key},
            files=files,
            data=data,
            timeout_s=timeout_s,
            label="ElevenLabs",
            secrets=[self._api_key],
        )
        text = payload.get("text")
        if not isinstance(text, str):
            raise APIError(
                "ElevenLabs returned a response without transcript text.",
                status_code=response.status_code,
            )
        # A provider-side removal leaves no raw copy: the response's ``text``
        # and ``words`` are already cleaned (measured 2026-10-18). Record the
        # reason explicitly so a caller cannot read ``None`` as "nothing was
        # removed". ``no_verbatim=False`` does return the verbatim text, so the
        # raw copy is the text itself on that path.
        provider_removed = bool(sends_no_verbatim and no_verbatim)
        detected = payload.get("language_code")
        probability = payload.get("language_probability")
        duration_s = _audio_seconds(payload)

        speaker_isolation: SpeakerIsolationResult | None = None
        raw_text: str | None = None if provider_removed else text
        raw_unavailable = RAW_UNAVAILABLE_PROVIDER_NO_VERBATIM if provider_removed else ""

        if first_speaker_only:
            words = payload.get("words")
            if isinstance(words, list):
                text, speaker_isolation = reconstruct_first_speaker(
                    words,
                    include_audio_events=bool(tag_audio_events),
                    audio_duration_s=duration_s,
                )
            elif not text.strip():
                text = ""
                speaker_isolation = SpeakerIsolationResult(
                    applied=True,
                    mode="first_speaker",
                    outcome="no_target_speech",
                    degraded=False,
                )
            else:
                raise APIError(
                    "ElevenLabs returned no diarized word tokens for first_speaker isolation.",
                    status_code=response.status_code,
                )
            # Suppress raw_text whenever speaker isolation filtered the take so
            # unfiltered bystander words never ride back in the payload (RFC §5.3).
            raw_text = None
            raw_unavailable = (
                RAW_UNAVAILABLE_NO_VERBATIM_AND_VOICE_LOCK_FILTERED
                if provider_removed
                else RAW_UNAVAILABLE_VOICE_LOCK_FILTERED
            )

        return SttClientResult(
            text=text,
            model=model_id,
            provider="elevenlabs",
            audio_duration_s=duration_s,
            raw_text=raw_text,
            raw_unavailable=raw_unavailable,
            language=detected if isinstance(detected, str) else None,
            language_probability=(
                float(probability) if isinstance(probability, (int, float)) else None
            ),
            cleanup="elevenlabs.no_verbatim" if provider_removed else "none",
            speaker_isolation=speaker_isolation,
        )


class OpenAiSttClient:
    """``POST /v1/audio/transcriptions`` with the user's own OpenAI key."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str | None = None,
        client: Optional[httpx.AsyncClient] = None,
        label: str = "OpenAI",
    ) -> None:
        self._api_key = api_key
        self._base_url = (base_url or OPENAI_STT_BASE_URL).rstrip("/")
        self._client = client
        # Names the vendor in failures, so an OpenAI-compatible host (Groq) is
        # never reported as OpenAI.
        self._label = label

    async def transcribe(
        self,
        audio: bytes,
        *,
        mime: str,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        timeout_s: float = DEFAULT_TRANSCRIBE_TIMEOUT_S,
    ) -> SttClientResult:
        """Transcribe ``audio``, with one bounded model fallback.

        When ``model`` is None the default id is tried first; if the account
        cannot use it (404 / ``model_not_found``) the fallback constant is
        tried once. A pinned ``model`` is used as given — the caller asked for
        that model by name, and silently running another would be worse than
        the refusal.
        """
        candidates = (model,) if model else (OPENAI_STT_MODEL, OPENAI_STT_FALLBACK_MODEL)
        last: APIError | None = None
        for position, model_id in enumerate(candidates):
            data: dict[str, str] = {"model": model_id, "response_format": "json"}
            if language:
                data["language"] = language
            if prompt:
                data["prompt"] = prompt
            files = {"file": (stt_audio.filename_for_mime(mime), audio, mime)}
            try:
                response, payload = await _post_owned(
                    self._client,
                    f"{self._base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    files=files,
                    data=data,
                    timeout_s=timeout_s,
                    label=self._label,
                    secrets=[self._api_key],
                )
            except APIError as exc:
                if model is None and position < len(candidates) - 1 and _model_unavailable(exc):
                    last = exc
                    continue
                raise
            text = payload.get("text")
            if not isinstance(text, str):
                raise APIError(
                    f"{self._label} returned a response without transcript text.",
                    status_code=response.status_code,
                )
            return SttClientResult(
                text=text,
                model=model_id,
                provider=self._label.lower(),
                audio_duration_s=_audio_seconds(payload),
                raw_text=text,
                language=None,
                cleanup="none",
            )
        # Only reachable when every candidate was skipped as model-unavailable.
        raise last or APIError(f"{self._label} transcription failed on every model candidate.")


def _model_unavailable(exc: APIError) -> bool:
    """Whether a refusal says "this account cannot use this model".

    OpenAI answers 404 with ``model_not_found`` for an id the account cannot
    reach; anything else (401, 429, 500) is a failure the fallback id would
    inherit, and retrying it would only spend a second call to reach the same
    answer.
    """
    return exc.status_code == 404 or exc.code == "model_not_found"


__all__ = [
    "DEFAULT_TRANSCRIBE_TIMEOUT_S",
    "ELEVENLABS_STT_BASE_URL",
    "ELEVENLABS_STT_MODEL",
    "OPENAI_STT_BASE_URL",
    "OPENAI_STT_FALLBACK_MODEL",
    "OPENAI_STT_MODEL",
    "ElevenLabsSttClient",
    "OpenAiSttClient",
    "SttClientResult",
]
