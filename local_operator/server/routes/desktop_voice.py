"""Per-session voice mode: the desktop surface (docs/design/qwen-voice.md).

The frozen contract, which both repositories build against:

    GET  /v1/desktop/voice
        200 {active: {session_id, enabled_at} | null, settings: {max_spoken_chars}}
    POST /v1/desktop/voice             body {op: enable|disable, session_id}
        200 {active, replaced}; 404 unknown_session; 409 voice_store_busy
    POST /v1/desktop/voice/utterance   form session_id, request_id (dashed UUID),
                                       EXACTLY ONE of file (a recording) | text,
                                       text_origin? (qwen_s2s; text door only),
                                       review_draft? ("true" on Computer audio only),
                                       require_voiceprint? ("true" on live fallback audio)
        200 {text, path, admission, speaker_isolation?}; 409 voice_not_enabled
        (slot preflight only) | voice_capture_stale (terminal, no words;
        never re-enable the slot or replay this recording) | approval_pending |
        session_syncing (cannot yet tell whether a card waits; retry) |
        stt_unavailable | voice_provider_unset (a recording, and no
        ``speech.provider`` chosen); 413 voice_upload_too_large; 429
        voice_rate_limited; 402 stt_unavailable (an out-of-credit provider, the
        cascade's own status under this one code); 502 stt_unavailable (every
        rung failed); 422 invalid_voice_request | empty_transcript |
        voice_lock_filtered | voice_lock_insufficient_audio
    POST /v1/desktop/voice/text        body {session_id, source}
        source {kind: message, message_id} | {kind: gate, request_id}
        200 {text, spoken_chars, truncated, segments, full_text, spoken_source};
        409 voice_not_enabled;
        404 unknown_source
    POST /v1/desktop/voice/speech      body {session_id, source, segment}
        source {kind: message, message_id} | {kind: gate, request_id} |
               {kind: phrase, key}
        200 audio/mpeg or audio/wav (X-Voice-Path, X-Voice-Spoken-Chars); 404 unknown_source |
        unknown_segment; 409 voice_not_enabled | voice_unavailable |
        voice_provider_unset; 402 voice_credit_low; 502 voice_provider_rejected
        (a rejected key, never 401) | voice_upstream_failed; 503
        voice_temporarily_unavailable; 429 voice_rate_limited
        {scope: day|minute|null, retry_after_s, remaining_requests, rung}; ``scope``
        is null when the provider named no window (the text then quotes it)

and the ``type: "voice"`` frame on ``GET /v1/desktop/events`` (published by
``server/utils/desktop_feed.py``), ``{active}``, on every slot change.

Refusals use the i18n envelope with a machine ``code``, the shape
``desktop_aida.py`` uses: a client classifies by ``detail.code`` and shows
``detail.text``.

NO DUPLICATE SPEECH CODE (session-voice-groq D1, which replaces Q10). Hearing
and speaking are the harness cascades': ``transcribe_audio`` and
``synthesize_speech``, both with ``include_groq=True`` (the Groq rung is opt-in
so the generic ``/v1/stt/paths`` and ``/v1/tts/paths`` stay unchanged). This
module adds no rung, no client and no retry of its own.

ONE CHOSEN PROVIDER (qwen-voice V17). Every call is pinned (``only=``) to the
rung of the user's ``speech.provider`` (``radient`` or ``elevenlabs``), read from
disk per request. With none chosen the routes refuse ``voice_provider_unset``
before any credential probe. The old client ``provider`` field is accepted and
ignored. ``GET /v1/desktop/voice`` reports ``provider`` and, per provider,
``{ready, reason}`` from stored credentials alone.

ONE SESSION AT A TIME (V3). Every route but the status read refuses a session
that is not in the slot, so a stale renderer cannot keep talking to the
conversation another window switched away from. A slot whose conversation was
deleted reads as EMPTY: the delete route clears it, and a read that finds the
directory gone (a delete from another surface) treats it as cleared.

THE UTTERANCE IS AN ORDINARY PROMPT (V5). It is admitted through the same door
and the same owner op as ``POST /v1/desktop/sessions/{id}/messages``: the pool's
``session()``, the receipt journal under the same ``session_id:request_id``
key family, and ``bridge.remote.admit_prompt``. It is marked
``input_mode="dictated"``, with ``input_path`` naming the ``text_origin`` when
the caller gave one. The steer-or-prompt choice is ``admit_receipt_request``'s
own rule (``desktop_sessions.py``): steer while the session is streaming, else
prompt.

V7, A HARD RULE: THIS MODULE NEVER ANSWERS A GATE. It has no import of, and no
call to, ``answer_gate`` or the ``/answers`` handler. The operator approves on
screen through the existing presence-gated card.

V13: NO UTTERANCE WHILE A CARD IS PENDING. A steer is not an answer, but it is
not harmless either: an INTERRUPTIBLE tool's card (``bash``'s approval, and a
BLOCKING ask under ``LOP_ASK_NONBLOCKING=0``) is cancelled by a steer ("Tool call
skipped: interrupted by steering."), so a word heard at the card would make it
vanish. The utterance route therefore refuses with 409 ``approval_pending``
while the slot session has ANY pending card — EXCEPT a bare stop/cancel command
(design §4.8: stopping must always work; ``_is_stop_command``), which is
admitted so it can withdraw the card and stop the turn instead of being refused
by it. A queued ask (the default) parks no card, so it never refuses.

KNOWN RACE, ACCEPTED: the check reads the facade, and the steer is a separate
owner op. A card that parks between the two (milliseconds; reproduced at 1-4 ms)
is not seen, and the steer cancels it, exactly as a typed steer would today.
Nothing is approved and the tool does not run. Closing it needs an owner-side
"refuse if a card is pending" flag carried through six layers plus a capability
flag (design V13), so it is deferred; the race is pinned, not hidden, by
``tests/unit/voice/test_utterance_during_approval.py``.
``tests/unit/server/test_desktop_voice.py`` pins the static absence of any
answer path.

THE SERVER DECIDES WHAT IS SPOKEN (V8, amended by Q10). ``/voice/text`` takes a
source reference, never text: a message id resolved from the session's own
durable journal (an ASSISTANT row only), or the pending approval card as the
server resolves it (its title and description). That description is the tool's
own approval summary, which can quote MODEL-WRITTEN arguments (a bash command, a
path), so it is not host-authored prose; it is the same text the card shows on
screen. Every source goes through ``voice/speakable.py`` (no code blocks, no
URLs, a cap) and the cleaned text is RETURNED for the rig to speak verbatim. A
MESSAGE source is first narrowed to the agent's own ``Spoken:`` paragraph when
it wrote one (``spoken_source``); a gate never is. Selection is a pure function
of the message text, so ``/text`` and each ``/speech`` segment always agree.

RADIENT VOICE LOCK STAGE B — THE LIVE LOOPBACK (RFC §7 Rev 5 item 2). The
frozen contract between the desktop app (Electron main) and this daemon; the
daemon is in turn the client of the hub's Hop 1 (``stt/radient_live.py``). It
mirrors Hop 1's framing so the bridge forwards frames rather than re-encoding:

    GET  /v1/desktop/voice  adds  voice_lock_live_supported: bool
        true when this daemon would attempt a live stream: ``LOP_VOICE_LOCK_LIVE``
        is not 0/false/no/off AND ``stt.voice_lock.mode`` is ``voiceprint``. It
        does NOT say the hub has live enabled; that is learned from the stream
        (close 4501). false/absent: use ``POST /v1/desktop/voice/utterance``.
    WS   /v1/desktop/voice/live?session_id=<slot session id>
        handshake: ``Authorization: Bearer <desktop token>`` (the same bearer,
        Origin and Host rules as every desktop route); a refused handshake is
        closed before accept (HTTP 403) and says nothing more.
        desktop -> daemon (exactly Hop 1's client frames):
          binary  [uint64 LE client_sample_offset][16 kHz mono PCM16 LE]
                  (even length, <= 64 KiB PCM, offsets never decrease)
          text    {"type":"audio.silence_gap","duration_ms":>0,"pcm_offset_samples":>=last}
                  {"type":"session.flush"}
                  {"type":"ping","ts_ms":<int>}   answered HERE with ``pong``
          a frame that breaks these rules closes 4400 ``protocol_error``
        daemon -> desktop (text JSON):
          {"type":"session.ready","session_id","live_session_id","sensitivity",
           "heartbeat_interval_ms","max_duration_secs","resumed"}
          {"type":"status","state":listening|speech_detected|verifying|
           filtered_bystander|insufficient_audio,"episode_id","reason"?}
           (UI cue, zero words). ``reason`` rides only the turn watchdog's
           visible outcome: ``turn_timeout`` past the turn deadline
           (``_LIVE_TURN_DEADLINE_S`` = the 8 s STT deadline of design §4.8,
           covering the hub's transcript AND the insufficient_audio fallback
           STT over buffered PCM). The outcome fires only when no transcript
           can arrive anymore: a transcript that still lands for an ended turn
           is dropped, never admitted as a ghost turn. A hub reconnect
           (``session.reconnecting`` -> ``session.ready``) carries an open
           verifying turn across it with the same deadline, so the utterance
           still admits its transcript once after the resume or still ends
           with this visible outcome when none can arrive.
          {"type":"transcript.admitted","segment_seq","episode_id","text","path":
           "radient_voice_lock_live","admission":{...MessageAdmission},
           "speaker_isolation":{...}}   (unverified when no verdict rode with it)
          {"type":"transcript.refused","segment_seq","episode_id","status","code":
           approval_pending|session_syncing|invalid_voice_request|voice_not_enabled|
           admission_failed|admission_timeout|admission_queue_full|...,
           "text"?: <refusal, never the words>}
          {"type":"session.reconnecting","reason","close_code","attempt"}  (info)
          {"type":"pong","ts_ms"}
          {"type":"session.closed","reason","close_code","fallback":"stage_a"|null}
          then the socket closes with ``close_code``:
            1000 normal | 4400 protocol_error | 4401 live_ticket_invalid |
            4402 insufficient_credits | 4403 personal_auth_required,
            profile_deleted, account_deleted | 4404 voice_profile_not_found |
            4408 heartbeat_timeout | 4409 voice_not_enabled,
            voice_lock_not_configured, voice_profile_recalibration_required,
            superseded | 4429 stream_limit_reached | 4501
            live_transcription_disabled, live_disabled_locally | 4503
            isolation_unavailable, isolation_unacknowledged, upstream_error,
            live_transport_unavailable
          Under ``fail_mode == "degraded_passthrough"`` (the default), any
          Voice Lock / verifier / live-service unavailability or upstream error
          sets ``fallback="stage_a"`` so the desktop transitions cleanly into
          Stage A listening without killing the microphone; strict
          ``fail_mode == "closed"`` keeps only 4501 and daemon-verified 4503
          ``live_transport_unavailable`` eligible for Stage A fallback.

Only ``transcript.verified`` text is ever admitted, and through the SAME seam as
the utterance route: ``require_slot`` (V3), ``_card_pending`` (V7/V13, except a
bare stop/cancel command), and ``_admit`` (receipt journal +
``admit_receipt_request``'s steer rule) with
``request_id = uuid5(VOICE_LOCK_LIVE_NS, dedupe_key)`` so a re-delivered segment
replays its receipt instead of being admitted twice. One live stream per
daemon: a new connection supersedes the old (4409 ``superseded``), so two
windows can never each admit the same sentence under different hub sessions.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import io
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, Literal, Optional, Sequence

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import Response
from fastapi.routing import APIRoute
from pydantic import TypeAdapter, ValidationError

from local_operator.clients._http import APIError
from local_operator.clients.radient_cost import RadientCost, cost_from_headers
from local_operator.config import ConfigManager
from local_operator.env import EnvConfig
from local_operator.i18n.keys import wire_voice as _wv
from local_operator.i18n.text import active_locale
from local_operator.mobile.attach_client import ACK_TIMEOUT_S as _OWNER_ACK_TIMEOUT_S
from local_operator.providers.auth_store import AuthStore
from local_operator.redaction_shapes import is_credential_name
from local_operator.server.dependencies import (
    get_config_manager,
    get_env_config,
    get_provider_auth_store,
)
from local_operator.server.desktop import require_desktop
from local_operator.server.models.desktop_sessions import MessageAdmission
from local_operator.server.models.desktop_voice import (
    VoiceActive,
    VoiceByok,
    VoiceControl,
    VoiceControlResult,
    VoiceProviders,
    VoiceProviderState,
    VoiceSettings,
    VoiceSpeechRequest,
    VoiceStatus,
    VoiceText,
    VoiceTextRequest,
    VoiceUtteranceResult,
)
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes.desktop_sessions import (
    ADMISSION_ACK_TIMEOUT_STATE_ATTR,
    Prompt,
    RequestID,
    errors,
    host,
)
from local_operator.server.routes.desktop_sessions import prompt as messages_route
from local_operator.server.routes.desktop_sessions import receipts, reply
from local_operator.server.utils.desktop_receipts import DesktopReceipts
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.server.utils.executors import run_interactive
from local_operator.server.utils.shared_reads import shared_reads
from local_operator.server.utils.voice_spend import emit_voice_spend
from local_operator.stt import AudioPath, SpeakerIsolationResult, VoiceLockConfig
from local_operator.stt import audio as stt_audio
from local_operator.stt.errors import finite_non_negative
from local_operator.stt.voice_lock import (
    CODE_ISOLATION_UNAVAILABLE,
    DEGRADED_PASSTHROUGH_OUTCOME,
    VOICE_LOCK_FAIL_OPEN_ERROR_CODES,
    VoiceLockRejection,
    configured_voice_lock,
    degraded_reason_for_fail_open_error,
)
from local_operator.tts import VoicePath
from local_operator.voice import provider as speech_provider
from local_operator.voice import segments as voice_segments
from local_operator.voice import slot as voice_slot
from local_operator.voice import speakable as voice_speakable
from local_operator.voice.provider_text import redact_provider_text, secrets_in_play

logger = logging.getLogger("local_operator.server.routes.desktop_voice")


class _UploadCeilingRoute(APIRoute):
    """Refuse an oversized body from ``Content-Length`` before the form is parsed.

    Starlette spools every multipart part to disk while parsing, ahead of any
    handler code, so the post-read check in :func:`_save_upload` fires only after
    the whole upload is on disk. A route class is the one hook that runs first.
    The header can be absent or understated (chunked bodies); the post-read check
    stays as the backstop. The form's text fields add a little to the length, so
    the ceiling here only needs to be a lower bound on the file part.
    """

    def get_route_handler(self) -> Any:
        original = super().get_route_handler()

        async def handler(request: Request) -> Response:
            declared = request.headers.get("content-length", "")
            if (
                request.url.path.endswith("/utterance")
                and declared.isdigit()
                and int(declared) > MAX_UPLOAD_BYTES
            ):
                raise _refuse(
                    413,
                    "voice_upload_too_large",
                    _wv.upload_too_large(limit_mib=str(MAX_UPLOAD_BYTES // (1024 * 1024))),
                )
            return await original(request)

        return handler


router = APIRouter(
    tags=["Voice"], dependencies=[Depends(require_desktop)], route_class=_UploadCeilingRoute
)


_REQUEST_ID = TypeAdapter(RequestID)

#: Words from the Stage B live loopback: a ``transcript.verified`` segment the
#: hub matched to the enrolled voiceprint.
LIVE_TEXT_ORIGIN = "radient_voice_lock_live"

#: Where a caller's words came from, when it names that (R3, kept by Q2): the
#: rig's Parakeet final. Recorded as the message's ``input_path``. CLOSED, so an
#: origin is a vocabulary the session's history can be read by, not free text.
TEXT_ORIGINS = frozenset({"qwen_s2s", LIVE_TEXT_ORIGIN})

#: Origins only a daemon route may stamp. The text door takes words from the
#: client as given, so letting it claim ``radient_voice_lock_live`` would label
#: unverified text as voiceprint-verified in the session's history.
_ROUTE_ONLY_TEXT_ORIGINS = frozenset({LIVE_TEXT_ORIGIN})

#: The recording door's ceiling. Larger than ``/messages``' audio block because
#: this is a multipart upload that never reaches the owner: only the transcript does.
MAX_UPLOAD_BYTES = 16 * 1024 * 1024

#: The containers the door accepts, by SNIFFED bytes, never the client's label.
ACCEPTED_AUDIO = frozenset({"audio/wav", "audio/webm", "audio/ogg", "audio/mp4"})

#: The STT rungs' vendor labels for the spend record.
_STT_PROVIDERS = {
    AudioPath.PROVIDER_STT_RADIENT.value: "radient",
    AudioPath.PROVIDER_STT_ELEVENLABS.value: "elevenlabs",
    AudioPath.PROVIDER_STT_OPENAI.value: "openai",
    AudioPath.PROVIDER_STT_GROQ.value: "groq",
}

#: Every voice TTS call asks for MP3, the cascade's own default. Radient's hub
#: accepts no ``wav`` (HTTP 400 on ``SpeechRequest.ResponseFormat``), and
#: ElevenLabs answers MP3 whatever is asked. Only the Groq rung answers WAV,
#: and it takes no format at all. ``TtsOutcome`` carries no format, so the
#: route fixes the request and labels the answer by sniffing its bytes.
VOICE_AUDIO_FORMAT = "mp3"
VOICE_AUDIO_MIME = "audio/mpeg"

#: Hearing and speaking are pinned to the user's ONE chosen provider
#: (``speech.provider``, ``voice/provider.py``): no ordering, no fallthrough.
#: The fixed spoken phrases: key -> catalogue message. CLOSED: ``/speech``
#: resolves a phrase only through this table, so any other key (or free text in
#: its place) is ``unknown_source``. ``truncated`` is ``speakable``'s closing
#: sentence, which the segmenter makes its own final segment so it is served
#: from the phrase cache instead of a paid request.
PHRASES = {
    "on_screen_first": _wv.phrase_on_screen_first,
    "voice_off": _wv.phrase_voice_off,
    "switched": _wv.phrase_switched,
    "failed": _wv.phrase_failed,
    "still_working": _wv.phrase_still_working,
    "truncated": _wv.phrase_truncated,
}

#: A 429 with no ``remaining_requests`` falls back to the size of ``retry-after``
#: (D4): a wait longer than this is a daily limit, not a minute one.
_DAY_SCOPE_RETRY_S = 60.0
#: How much of the provider's own message goes into a user-facing sentence.
_PROVIDER_SENTENCE_CHARS = 200


def _refuse(status: int, code: str, message: Any) -> HTTPException:
    """A declared refusal: the i18n envelope with the contract's machine code."""
    return HTTPException(status, message.envelope(code=code))


def _config_dir(request: Request) -> Path:
    return Path(request.app.state.config_manager.config_dir)


def _chosen_provider(request: Request) -> speech_provider.SpeechProvider:
    """The provider the user chose, read from disk now; refuse when none is chosen.

    Voice never picks for the user. Nothing chosen is a refusal that costs
    nothing, and it is checked BEFORE any credential probe or provider call, so
    a stored Radient login cannot be billed for a request nobody asked it to
    serve.
    """
    chosen = speech_provider.configured_provider(_config_dir(request))
    if chosen is None:
        raise _refuse(409, "voice_provider_unset", _wv.provider_unset())
    return chosen


def _max_spoken_chars(config_manager: ConfigManager) -> int:
    """The cap as it is on DISK now, not as this process loaded it.

    The section is LIVE, and the write usually happens in another process (the
    TUI's settings page, ``lop config edit``), which never refreshes this
    server's in-memory copy. A fresh read is one small YAML parse per spoken
    reply, the same trade ``GET /v1/settings`` makes. An unreadable file reads
    as the default: voice never fails on this setting.
    """
    from local_operator import settings_io

    try:
        value = settings_io.read_setting(
            ConfigManager(config_manager.config_dir), settings_io.BY_KEY["voice.max_spoken_chars"]
        )
    except Exception:  # noqa: BLE001 - a hand-broken config.yml must not break voice
        value = voice_speakable.DEFAULT_MAX_SPOKEN_CHARS
    return voice_speakable.normalise_max_chars(value)


def _live_slot(config_dir: Path) -> voice_slot.VoiceSlot | None:
    """The slot, or ``None`` when it names a conversation that no longer exists.

    The delete route clears the slot, but a conversation can also be removed by
    another surface (the TUI, ``lop``) that knows nothing about voice. A slot
    left naming it must not keep answering ``active``, so the read treats a
    missing ``sessions/<id>`` as an empty slot. The stale file stays until the
    next enable or disable rewrites it: a read never writes.
    """
    current = voice_slot.read_slot(config_dir)
    if current is None or not _session_exists(config_dir, current.session_id):
        return None
    return current


def _active(config_dir: Path) -> VoiceActive | None:
    current = _live_slot(config_dir)
    return VoiceActive(**current.public()) if current is not None else None


def require_slot(config_dir: Path, session_id: str) -> voice_slot.VoiceSlot:
    """Return the exact activation, so a disable/re-enable also fences stale audio."""
    current = _live_slot(config_dir)
    if current is None or current.session_id != session_id:
        raise _refuse(409, "voice_not_enabled", _wv.not_enabled())
    return current


def _session_exists(config_dir: Path, session_id: str) -> bool:
    """Whether ``session_id`` names a LOCAL conversation directory.

    Voice is device-local in v1: the slot, the microphone and the speaker are
    on this machine, so a peer's conversation is refused as unknown rather than
    enabled and then failing on its first utterance. The id rule is the
    catalogue's own (``session_directory_name``), so an id cannot step outside
    ``sessions/``.
    """
    from local_operator.session.catalog import session_directory_name

    if not session_directory_name(session_id):
        return False
    return (config_dir / "sessions" / session_id).is_dir()


# -- GET /v1/desktop/voice -----------------------------------------------------


@router.get("/v1/desktop/voice", response_model=CRUDResponse[VoiceStatus])
async def voice_status(
    request: Request,
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
) -> CRUDResponse[VoiceStatus]:
    """The slot, the cap, the chosen provider, and whether each provider can serve.

    Never writes anything and never calls a provider: readiness is the cascades'
    own stored-credential probe, asked PINNED to each provider (``only=``), so a
    login for the other provider cannot make this one read ready. A provider is
    ready only when it can both hear and speak. ``byok`` is the older ElevenLabs
    answer, kept for the app that predates ``provider``/``providers``.
    """
    from local_operator.stt import cascade as stt_cascade
    from local_operator.tts import cascade as tts_cascade

    config_dir = _config_dir(request)
    base_url = env_config.radient_api_base_url

    async def probe() -> Any:
        speaking = {
            name: await tts_cascade.resolve_voice_path(
                config_dir=config_dir,
                base_url=base_url,
                store=store,
                only=speech_provider.PINNED_TTS[name],
            )
            for name in speech_provider.PROVIDERS
        }
        hearing = await stt_cascade.resolve_audio_path(
            config_dir=config_dir, base_url=base_url, store=store
        )
        return speaking, hearing

    # Every open window polls this, and one probe is about ten credential reads.
    # Shared, but never with a probe that began before this request: a login is
    # followed at once by a re-read, which must see it.
    speaking, hearing = await shared_reads(request.app).run(
        ("voice-status", str(config_dir), base_url), probe
    )
    heard_by = {rung.path: rung for rung in hearing.rungs}

    def state(name: speech_provider.SpeechProvider) -> VoiceProviderState:
        spoke = speaking[name]
        if not spoke.servable:
            return VoiceProviderState(ready=False, reason=str(spoke.reason))
        heard = heard_by.get(speech_provider.PINNED_STT[name])
        if heard is None or not heard.available:
            return VoiceProviderState(
                ready=False, reason=str(heard.reason if heard is not None else hearing.reason)
            )
        return VoiceProviderState(ready=True, reason=None)

    byok = speaking["elevenlabs"]

    def assemble() -> VoiceStatus:
        # The slot file and three config reads, each a fresh parse by contract.
        return VoiceStatus(
            active=_active(config_dir),
            settings=VoiceSettings(max_spoken_chars=_max_spoken_chars(config_manager)),
            byok=VoiceByok(
                provider="elevenlabs",
                ready=byok.servable,
                reason=str(byok.reason),
            ),
            provider=speech_provider.configured_provider(config_dir),
            providers=VoiceProviders(radient=state("radient"), elevenlabs=state("elevenlabs")),
            voice_lock_live_supported=_live_supported(config_manager),
        )

    return reply(await run_interactive(request.app, assemble))


# -- POST /v1/desktop/voice ----------------------------------------------------


@router.post("/v1/desktop/voice", response_model=CRUDResponse[VoiceControlResult])
async def voice_control(
    body: VoiceControl,
    request: Request,
) -> CRUDResponse[VoiceControlResult]:
    """Enable (switching the slot to this session) or disable voice.

    No speech precondition (Q10): hearing and speaking are the desktop rig's,
    so the server has nothing to probe before the slot moves.

    ``disable`` of a session that does not hold the slot is a no-op that answers
    the slot as it is. A stale window cannot switch off the conversation another
    window just enabled.
    """
    from local_operator.wakes.lock import WakeLockBusy, WakeLockUnavailable

    config_dir = _config_dir(request)
    if body.op == "enable":
        if not _session_exists(config_dir, body.session_id):
            raise _refuse(404, "unknown_session", _wv.unknown_session(session_id=body.session_id))
    try:
        if body.op == "enable":
            change = await asyncio.to_thread(
                voice_slot.enable,
                config_dir,
                body.session_id,
                instance_id=str(getattr(request.app.state, "instance_id", "") or ""),
            )
        else:
            change = await asyncio.to_thread(voice_slot.disable, config_dir, body.session_id)
    except (WakeLockBusy, WakeLockUnavailable) as exc:
        logger.info("voice slot write refused: %s", exc)
        raise _refuse(409, "voice_store_busy", _wv.store_busy()) from None
    # A deleted conversation is not a slot holder (B3): neither the slot it left
    # behind nor a "replaced" naming it is news the renderer can act on.
    active = change.active
    if active is not None and not _session_exists(config_dir, active.session_id):
        active = None
    pinned_fallback = getattr(request.app.state, _LIVE_FALLBACK_ATTR, None)
    if isinstance(pinned_fallback, _CaptureAuthority) and pinned_fallback.slot != active:
        setattr(request.app.state, _LIVE_FALLBACK_ATTR, None)
    replaced = change.replaced
    if replaced is not None and not _session_exists(config_dir, replaced):
        replaced = None
    return reply(
        VoiceControlResult(
            active=VoiceActive(**active.public()) if active is not None else None,
            replaced=replaced,
        ),
    )


# -- 429 -> voice_rate_limited (D4) ---------------------------------------------


def _rate_limit_scope(
    details: dict[str, Any],
) -> tuple[str | None, float | None, int | None]:
    """``(scope, retry_after_s, remaining_requests)`` from ``APIError.details``.

    ``day`` when the provider reports ZERO requests left today; with no count the
    size of ``retry-after`` decides. Tolerant of a count that arrives as a string.
    ``None`` when the details carry neither number: Groq sends them as headers, but
    ElevenLabs does not, and a window the provider never named is not one to claim.
    """
    retry = finite_non_negative(details.get("retry_after_s"))
    remaining_number = finite_non_negative(details.get("remaining_requests"))
    remaining = int(remaining_number) if remaining_number is not None else None
    if remaining is not None:
        scope: str | None = "day" if remaining <= 0 else "minute"
    elif retry is not None:
        scope = "day" if retry > _DAY_SCOPE_RETRY_S else "minute"
    else:
        scope = None
    return scope, retry, remaining


#: ``/speech``'s upstream refusals as this API's contract: the status the client
#: sees and the machine ``detail.code`` it classifies by. A rejected provider key
#: is 502, never 401, exactly as the STT twin folds it
#: (``PROVIDER_REJECTION_STATUSES``): a 401 from a desktop route is what
#: ``require_desktop`` answers for a bad APP token, and the client must not read
#: "your ElevenLabs key was refused" as "sign in to the app again".
_SPEECH_REFUSAL_CONTRACT: dict[int, tuple[int, str]] = {
    401: (502, "voice_provider_rejected"),
    402: (402, "voice_credit_low"),
    502: (502, "voice_upstream_failed"),
    503: (503, "voice_temporarily_unavailable"),
}


def _voice_refusal(refusal: HTTPException) -> HTTPException:
    """``speech.py``'s refusal, re-shaped to the voice contract (status and ``detail.code``).

    The sentence (``detail.text``) and its params are the designed one, untouched;
    only the machine ``code`` changes, so a client branches on it the way it does
    for ``voice_unavailable`` and ``voice_rate_limited``.
    """
    contract = _SPEECH_REFUSAL_CONTRACT.get(refusal.status_code)
    if contract is None or not isinstance(refusal.detail, dict):
        return refusal
    status, code = contract
    return HTTPException(status, {**refusal.detail, "code": code})


def _provider_sentence(error: BaseException, secrets: Sequence[str] = ()) -> str:
    """The provider's own sentence for a failure, cut to ``_PROVIDER_SENTENCE_CHARS``.

    The client keeps a refusal's message only for the hub's ``{"error": ...}``
    envelope; ElevenLabs answers ``{"detail": {"status", "message"}}`` (or a bare
    ``{"detail": "..."}``), which the client files under its generic fallback and
    keeps only in ``APIError.body`` (already scrubbed of the caller's key). Read
    the sentence from there, then fall back to the error's own text: an empty or
    HTML body says nothing worth quoting, and the status line the client wrote is
    all that is known.

    ``secrets`` are every key the request could have sent. The client masked only
    the whole key, so a provider's PARTIAL echo (a prefix, ``abcd...wxyz``, a key
    split by spaces) is removed here, before the sentence is cut: this is the one
    place the sentence is built for a response body AND a log line.
    """
    sentence = ""
    body = getattr(error, "body", None)
    if isinstance(body, str) and body.strip():
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            for holder in (parsed.get("detail"), parsed.get("error"), parsed):
                candidate = holder.get("message") if isinstance(holder, dict) else holder
                if isinstance(candidate, str) and candidate.strip():
                    sentence = candidate
                    break
    sentence = " ".join(redact_provider_text(sentence or str(error), secrets).split())
    if len(sentence) > _PROVIDER_SENTENCE_CHARS:
        sentence = sentence[: _PROVIDER_SENTENCE_CHARS - 1].rstrip() + "\u2026"
    return sentence


def _redacted(value: Any, secrets: Sequence[str]) -> Any:
    """``value`` with every string in it redacted; the shape of a refusal's ``detail``."""
    if isinstance(value, str):
        return redact_provider_text(value, secrets)
    if isinstance(value, dict):
        return {key: _redacted(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [_redacted(item, secrets) for item in value]
    return value


def _log_upstream_failure(
    channel: str,
    error: BaseException | None,
    *,
    rung: Any,
    request_id: str,
    session_id: str,
    audio_bytes: int | None = None,
    audio_mime: str | None = None,
    attempts: Any = (),
    secrets: Sequence[str] = (),
) -> None:
    """One WARNING for a pinned provider's failure, with what it said.

    Before this the daemon logged nothing about an upstream refusal, so a real take
    that failed where a scripted one did not left no evidence at all. The sentence
    comes from :func:`_provider_sentence` (the body the client already scrubbed of
    its key); ``details`` is logged as KEY NAMES plus the two rate-limit numbers,
    never the values of anything that could be a credential, and never the audio,
    the key or a header.
    """
    details = dict(getattr(error, "details", None) or {})
    keys = sorted(str(k) for k in details if not is_credential_name(str(k)))
    logger.warning(
        "voice %s upstream failure: rung=%s status=%s code=%s error_type=%s request_id=%s "
        "session_id=%s bytes=%s mime=%s retry_after_s=%s remaining_requests=%s details=%s "
        "attempts=%s message=%s",
        channel,
        getattr(rung, "value", rung),
        getattr(error, "status_code", None),
        getattr(error, "code", None),
        type(error).__name__ if error is not None else None,
        request_id,
        session_id,
        audio_bytes,
        audio_mime,
        details.get("retry_after_s"),
        details.get("remaining_requests"),
        keys,
        [f"{getattr(a.path, 'value', a.path)}:{a.outcome}" for a in attempts],
        _provider_sentence(error, secrets) if error is not None else None,
    )


def _rate_limited(
    error: BaseException | None, rung: Any, secrets: Sequence[str] = ()
) -> HTTPException | None:
    """The 429 refusal built from the error's ``details``, or ``None`` for any other error.

    Built BEFORE ``_speech_refusal`` / the STT classifier, because their 429 arm
    is a fixed sentence that carries no ``retry_after_s``, and the app needs the
    number to decide between waiting once and stopping for the day.

    The minute/day sentences are for the details that prove a window. With none,
    ``scope`` is ``None`` and the sentence quotes the provider instead of
    guessing which limit it hit (a concurrency cap and a per-minute cap look
    alike from here, and are not the same remedy).
    """
    if not isinstance(error, APIError) or error.status_code != 429:
        return None
    scope, retry, remaining = _rate_limit_scope(dict(error.details or {}))
    if scope == "day":
        message = _wv.rate_limited_day()
    elif scope == "minute":
        message = _wv.rate_limited_minute()
    else:
        message = _wv.rate_limited_unknown(detail=_provider_sentence(error, secrets))
    detail = message.envelope(code="voice_rate_limited")
    detail.update(
        {
            "scope": scope,
            "retry_after_s": retry,
            "remaining_requests": remaining,
            "rung": getattr(rung, "value", rung),
        }
    )
    headers = {"Retry-After": str(max(1, math.ceil(retry)))} if retry is not None else None
    return HTTPException(429, detail, headers=headers)


# -- POST /v1/desktop/voice/utterance -------------------------------------------

#: Overall budget for ONE utterance request, from handler entry to admission
#: (design §4.8: STT 8 s — "every stage has a deadline"). The Electron host
#: POSTs the recording with ``AbortSignal.timeout(15_000)``; a route that
#: outlives that abort hands the speaker the generic "Could not send
#: instruction" card (``transport_failed``) and the words are lost. Answering
#: with our own typed refusal well inside those 15 s keeps the retry in the
#: app's hands.
_UTTERANCE_DEADLINE_S = 8.0


def _utterance_deadline() -> float:
    """The one absolute deadline (loop clock) every stage of an utterance shares."""
    return asyncio.get_running_loop().time() + _UTTERANCE_DEADLINE_S


def _utterance_timeout(stage: str) -> HTTPException:
    """The typed refusal for a stage that outlived the utterance's budget.

    504 ``stt_timeout`` carrying the design §4.8 retry sentence ("I didn't catch
    that."), so the pill returns to listening instead of spinning. The stage
    that ran out is logged for the operator and never put on the wire.
    """
    logger.warning(
        "Desktop voice: utterance %s outlived the %.1f s budget", stage, _UTTERANCE_DEADLINE_S
    )
    return _refuse(504, "stt_timeout", _wv.phrase_failed())


@contextlib.asynccontextmanager
async def _within_utterance_budget(deadline: float, stage: str) -> AsyncIterator[None]:
    """Bound one awaited voice stage by the utterance's shared deadline.

    The clock starts at handler entry, so the card reads, STT (with its
    fail-open retries), and admission all draw from ONE budget: a slow STT
    leaves the rest only the remainder, and an exhausted budget refuses before
    the stage starts rather than admitting late. On expiry the stage is
    CANCELLED — its own ``finally`` cleans up (the upload temp dir, upstream
    connections) — and the refusal is raised only for OUR deadline: a
    ``TimeoutError`` raised by the stage itself propagates untouched.
    """
    if deadline - asyncio.get_running_loop().time() <= 0:
        raise _utterance_timeout(stage)
    timeout = asyncio.timeout_at(deadline)
    try:
        async with timeout:
            yield
    except TimeoutError:
        if not timeout.expired():
            raise
        raise _utterance_timeout(stage) from None


async def _save_upload(file: UploadFile) -> tuple[str, Path]:
    """Copy the upload to a private temp dir, bounded at ``MAX_UPLOAD_BYTES``.

    Returns ``(sniffed mime, path)``; the temp dir is the caller's to remove.
    The client's filename and content type never steer the path or the format.
    """
    temp_dir = tempfile.mkdtemp(prefix="lop-voice-")
    try:
        head = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(head) > MAX_UPLOAD_BYTES:
            raise _refuse(
                413,
                "voice_upload_too_large",
                _wv.upload_too_large(limit_mib=str(MAX_UPLOAD_BYTES // (1024 * 1024))),
            )
        info = stt_audio.sniff_audio(head)
        if info is None or info.mime_type not in ACCEPTED_AUDIO:
            raise _refuse(422, "invalid_voice_request", _wv.unsupported_audio())
        path = Path(temp_dir) / f"utterance{stt_audio.extension_for_mime(info.mime_type)}"
        path.write_bytes(head)
        return info.mime_type, path
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    finally:
        await file.close()


def _computer_session(root: Path, session_id: str) -> bool:
    """Trust only Computer's own on-disk shape and allowed origin, never form data."""
    from local_operator.computer_use.session_registry import SessionRegistryError
    from local_operator.server.routes.desktop_computer import _ensure_computer_shape

    try:
        # Read-only validation rejects non-Computer, corrupt and foreign markers.
        # Proven deletion is not an error there, so exclude it explicitly.
        _ensure_computer_shape(root, session_id, repair=False)
        return _session_exists(root, session_id)
    except SessionRegistryError:
        return False


# Design §4.8 (voice pipeline v2): the ambient wordlist (``_SOUND_MODIFIERS``,
# ``_SOUND_NOUNS``, ``_SOUND_EVENT_RE``, ``_is_sound_cue`` and ``_ambient_speech``)
# is gone. It dropped plausible utterances on a canned-phrase/filler list; the
# words are admitted as spoken until a model fork replaces the decision.


@dataclass(frozen=True)
class _CaptureAuthority:
    """Bind a take to the exact slot generation and policy that authorized it."""

    slot: voice_slot.VoiceSlot
    provider: speech_provider.SpeechProvider | None
    policy: VoiceLockConfig
    computer: bool

    @classmethod
    def read(cls, root: Path, slot: voice_slot.VoiceSlot) -> _CaptureAuthority:
        return cls(
            slot,
            speech_provider.configured_provider(root),
            configured_voice_lock(root),
            _computer_session(root, slot.session_id),
        )

    def current(self, root: Path) -> bool:
        return _live_slot(root) == self.slot and self.read(root, self.slot) == self

    def require_current(self, root: Path) -> None:
        if not self.current(root):
            # voice_not_enabled authorizes some hosts to restore the slot and
            # resend the SAME audio. A paid take must never cross this boundary.
            raise HTTPException(409, {"code": "voice_capture_stale"})


def _unverified_isolation(capture: _CaptureAuthority | None) -> SpeakerIsolationResult:
    """The recorded outcome when a transcript is admitted without a verdict.

    Design §4.8: Voice Lock verification is advisory. A segment admitted after
    the verify budget (or carrying no verdict at all) is recorded on the
    transcript as degraded passthrough with ``degraded_reason="verifier_unavailable"``
    — the same marker the Stage A fail-open path uses — never as verified.
    """
    policy = capture.policy if capture is not None else VoiceLockConfig()
    return SpeakerIsolationResult(
        applied=False,
        mode=policy.mode,
        outcome=DEGRADED_PASSTHROUGH_OUTCOME,
        degraded=True,
        profile_id=policy.profile_id,
        sensitivity=policy.sensitivity,
        degraded_reason="verifier_unavailable",
    )


def _live_fallback_stt_only(capture: _CaptureAuthority) -> AudioPath:
    """Resolve the pinned STT rung for live Voice Lock and Computer voiceprint Stage A paths.

    Preserves an explicit ``speech.provider`` choice (V17). When unset, pins to
    ``AudioPath.PROVIDER_STT_RADIENT`` because both ``/v1/desktop/voice/live``
    and Computer sessions with ``stt.voice_lock.mode == "voiceprint"`` are
    already enrolled on and authenticated against Radient OAuth.
    """
    if capture.provider is not None:
        return speech_provider.PINNED_STT[capture.provider]
    return AudioPath.PROVIDER_STT_RADIENT


def _is_voice_lock_fail_open_error(exc: Exception) -> bool:
    """Return True when ``exc`` is a Voice Lock/isolation/upstream error eligible to fail open."""
    if isinstance(exc, VoiceLockRejection):
        return True
    err_code = str(getattr(exc, "code", "") or "")
    status_code = getattr(exc, "status_code", None)
    underlying = getattr(exc, "error", None)
    return degraded_reason_for_fail_open_error(err_code, status_code, exc=underlying) is not None


async def _transcribe(
    file: UploadFile,
    *,
    session_id: str,
    request_id: str,
    config_manager: ConfigManager,
    env_config: EnvConfig,
    store: AuthStore,
    voice_lock: VoiceLockConfig | None = None,
    only: AudioPath | None = None,
    review_draft: bool = False,
) -> tuple[str, str, SpeakerIsolationResult | None]:
    """Return ``(text, path token, speaker_isolation)``.

    ``only`` pins the walk to one rung (bring-your-own-key voice). When Voice
    Lock is active under the default ``fail_mode == "degraded_passthrough"``,
    Voice Lock acts as a background-noise/bystander filter rather than a hard
    security gate: degraded passthrough responses are admitted directly and any
    Voice Lock / isolation / upstream failure silently falls back to standard
    unfiltered STT across the normal cascade. Explicit ``fail_mode == "closed"``
    preserves strict fail-closed refusal.

    The walk includes the Groq rung (``include_groq=True``). Refuses with
    ``voice_rate_limited`` (429) when the chosen failure is a 429, with
    ``stt_unavailable`` (409) when no rung exists, and with the cascade's own
    classified status when every rung failed. Spend goes through
    ``emit_voice_spend`` with the session id.
    """
    from local_operator.stt.cascade import SttUnavailable, transcribe_audio

    del review_draft  # Legacy form parameter; degraded passthrough now admits directly.
    mime, path = await _save_upload(file)
    upload_bytes = path.stat().st_size
    effective_voice_lock = (
        voice_lock if voice_lock is not None else configured_voice_lock(config_manager)
    )
    allow_fail_open = (
        effective_voice_lock.is_voiceprint
        and effective_voice_lock.fail_mode == "degraded_passthrough"
    )
    speaker_isolation_override: SpeakerIsolationResult | None = None
    try:
        try:
            try:
                outcome = await transcribe_audio(
                    path,
                    config_dir=config_manager.config_dir,
                    base_url=env_config.radient_api_base_url,
                    store=store,
                    correlation_session_id=session_id,
                    include_groq=True,
                    only=only,
                    voice_lock=effective_voice_lock,
                    attended_composer=False,
                    voice_lock_fail_open=allow_fail_open,
                )
            except (VoiceLockRejection, SttUnavailable) as exc:
                if (
                    allow_fail_open
                    and not getattr(exc, "fallback_exhausted", False)
                    and _is_voice_lock_fail_open_error(exc)
                ):
                    logger.warning(
                        "Desktop voice: Voice Lock failed (%s); silently falling back to "
                        "unfiltered STT",
                        getattr(exc, "code", "") or type(exc).__name__,
                    )
                    outcome = await transcribe_audio(
                        path,
                        config_dir=config_manager.config_dir,
                        base_url=env_config.radient_api_base_url,
                        store=store,
                        correlation_session_id=session_id,
                        include_groq=True,
                        only=only,
                        voice_lock=VoiceLockConfig(mode="off"),
                        attended_composer=False,
                    )
                else:
                    raise
            if (
                allow_fail_open
                and not (outcome.text or "").strip()
                and outcome.speaker_isolation is not None
                and outcome.speaker_isolation.outcome == "insufficient_audio"
            ):
                # Short utterances (<0.8s voiced speech, e.g. "Open Steam") cannot be
                # verified by CAM++ voiceprint matching. Under default fail_mode ==
                # "degraded_passthrough", silently fall back to unfiltered STT on the
                # exact same audio and pinned provider instead of dropping the command;
                # bystander filtering (no_target_speech) and explicit fail_mode="closed"
                # remain strictly enforced.
                logger.info(
                    "Desktop voice: Voice Lock returned insufficient_audio; "
                    "silently falling back to unfiltered STT"
                )
                prior_iso = outcome.speaker_isolation
                if isinstance(outcome.cost, RadientCost):
                    emit_voice_spend(
                        config_manager=config_manager,
                        channel="stt",
                        provider=outcome.provider or _STT_PROVIDERS.get(outcome.path.value, ""),
                        units=None,
                        unit="seconds",
                        cost=outcome.cost,
                        session_id=session_id,
                        request_id=f"{request_id}-{uuid.uuid4().hex[:12]}",
                    )
                outcome = await transcribe_audio(
                    path,
                    config_dir=config_manager.config_dir,
                    base_url=env_config.radient_api_base_url,
                    store=store,
                    correlation_session_id=session_id,
                    include_groq=True,
                    only=only,
                    voice_lock=VoiceLockConfig(mode="off"),
                    attended_composer=False,
                )
                # Match validate_voiceprint_response / cascade.py contract:
                # degraded_passthrough (unfiltered STT) MUST report applied=False.
                speaker_isolation_override = SpeakerIsolationResult(
                    applied=False,
                    mode=effective_voice_lock.mode,
                    outcome=DEGRADED_PASSTHROUGH_OUTCOME,
                    degraded=True,
                    profile_id=prior_iso.profile_id or effective_voice_lock.profile_id,
                    model_id=prior_iso.model_id,
                    sensitivity=prior_iso.sensitivity or effective_voice_lock.sensitivity,
                    degraded_reason="insufficient_audio",
                )
        except VoiceLockRejection as exc:
            raise _refuse(
                exc.status_code or 503,
                exc.code or CODE_ISOLATION_UNAVAILABLE,
                _wv.stt_unavailable(reason=exc.detail or str(exc)),
            ) from None
        except SttUnavailable as exc:
            # Read only now that something failed: the success path pays nothing.
            secrets = await secrets_in_play(
                store,
                config_dir=config_manager.config_dir,
                base_url=env_config.radient_api_base_url,
                session_id=session_id,
            )
            if exc.attempts:
                _log_upstream_failure(
                    "stt",
                    exc.error,
                    rung=exc.attempts[-1].path,
                    request_id=request_id,
                    session_id=session_id,
                    audio_bytes=upload_bytes,
                    audio_mime=mime,
                    attempts=exc.attempts,
                    secrets=secrets,
                )
            limited = _rate_limited(
                exc.error, exc.attempts[-1].path if exc.attempts else None, secrets
            )
            if limited is not None:
                raise limited from None
            if exc.code:
                raise _refuse(
                    exc.status_code or 502,
                    exc.code,
                    _wv.stt_unavailable(
                        reason=redact_provider_text(exc.detail or str(exc), secrets)
                    ),
                ) from None
            if not exc.attempts:
                # A pinned walk's message IS the pinned rung's own gap ("No
                # ElevenLabs API key is stored."); ``resolution.reason`` is the
                # reason of whichever OTHER rung would have won, which would tell
                # a user who chose ElevenLabs that Radient is signed in.
                reason = str(exc) if only is not None else exc.resolution.reason
                raise _refuse(
                    409,
                    "stt_unavailable",
                    _wv.stt_unavailable(reason=redact_provider_text(reason, secrets)),
                ) from None
            raise _refuse(
                exc.status_code or 502,
                "stt_unavailable",
                _wv.stt_unavailable(reason=redact_provider_text(exc.detail or str(exc), secrets)),
            ) from None
    finally:
        shutil.rmtree(path.parent, ignore_errors=True)
    cost = outcome.cost if isinstance(outcome.cost, RadientCost) else None
    emit_voice_spend(
        config_manager=config_manager,
        channel="stt",
        provider=outcome.provider or _STT_PROVIDERS.get(outcome.path.value, ""),
        units=None,
        unit="seconds",
        cost=cost,
        session_id=session_id,
        # One record per PAID transcription. A client retrying the same
        # ``request_id`` (after a post-STT 409 or 422) pays STT again, and a
        # record id derived from the bare client id would dedup that second
        # charge away for a BYO rung (no hub ``usage_record_id`` to key on).
        request_id=f"{request_id}-{uuid.uuid4().hex[:12]}",
    )
    effective_isolation = (
        speaker_isolation_override
        if speaker_isolation_override is not None
        else outcome.speaker_isolation
    )
    return outcome.text, outcome.path.value, effective_isolation


@router.post("/v1/desktop/voice/utterance", response_model=CRUDResponse[VoiceUtteranceResult])
async def voice_utterance(
    request: Request,
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
    session_id: str = Form(..., min_length=1, max_length=128),
    request_id: str = Form(...),
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None, max_length=200_000),
    text_origin: Optional[str] = Form(None, max_length=64),
    review_draft: Optional[str] = Form(None),
    require_voiceprint: Optional[str] = Form(None),
    # LEGACY and IGNORED: kept so an older app that still sends it is not refused
    # for a field it was told to send. The provider is ``speech.provider``.
    provider: Optional[Literal["radient", "elevenlabs"]] = Form(None),
) -> CRUDResponse[VoiceUtteranceResult]:
    """Transcribe a recording (or take ``text``) and admit it to the slot's session.

    Exactly one of ``file`` and ``text``. The text door has the same authority
    as ``/messages``: the slot check, the pool's door and the receipt journal all
    apply; only the STT step is skipped. ``text_origin`` names the text door's
    source and becomes the message's ``input_path``; it is refused with a
    recording, whose ``input_path`` is the STT rung's token.

    V13 is checked BEFORE STT (a refused recording must cost nothing) and again
    after it: STT takes seconds, a card can park inside them, and the money is
    spent by then but the card is not.

    Every awaited stage shares ONE deadline that starts at handler entry
    (``_UTTERANCE_DEADLINE_S``): a stage that outlives it is cancelled and
    answered with ``504 stt_timeout`` instead of letting the client's own 15 s
    abort turn the speech into the generic send-failed card.
    """
    deadline = _utterance_deadline()
    try:
        _REQUEST_ID.validate_python(request_id)
    except ValidationError:
        raise _refuse(422, "invalid_voice_request", _wv.invalid_request_id()) from None
    if (file is None) == (text is None):
        raise _refuse(422, "invalid_voice_request", _wv.invalid_request())
    if text_origin is not None and (
        file is not None
        or text_origin not in TEXT_ORIGINS
        or text_origin in _ROUTE_ONLY_TEXT_ORIGINS
    ):
        raise _refuse(422, "invalid_voice_request", _wv.invalid_text_origin())
    if require_voiceprint is not None and (
        require_voiceprint not in {"true", "false"}
        or (require_voiceprint == "true" and file is None)
    ):
        raise _refuse(422, "invalid_voice_request", _wv.invalid_request())
    root = _config_dir(request)
    if require_voiceprint == "true":
        slot = _live_slot(root)
        if slot is None or slot.session_id != session_id:
            raise HTTPException(409, {"code": "voice_capture_stale"})
    else:
        slot = require_slot(root, session_id)
    # Pin before the first await; never re-resolve a weaker lock for this WAV.
    capture = _CaptureAuthority.read(root, slot) if file is not None else None
    if require_voiceprint == "true":
        # Live -> Stage A fallback is pinned to the exact authority that ended
        # the live session. Refuse before STT if lock, provider, slot, policy,
        # or Computer origin drifted since the handoff; enforce Radient/voiceprint
        # /Computer-only gating strictly only when ``fail_mode == "closed"``.
        pinned = getattr(request.app.state, _LIVE_FALLBACK_ATTR, None)
        if not isinstance(pinned, _CaptureAuthority) or capture is None or pinned != capture:
            raise HTTPException(409, {"code": "voice_capture_stale"})
        if capture.policy.fail_mode == "closed" and (
            not capture.computer
            or capture.provider != "radient"
            or not capture.policy.is_voiceprint
        ):
            raise HTTPException(409, {"code": "voice_capture_stale"})
    async with _within_utterance_budget(deadline, "card_check"):
        card_pending = await _card_pending(request, session_id)
    if card_pending and not (text is not None and _is_stop_command(text)):
        # V13 refuses ordinary speech at a parked card before paying for STT; a
        # spoken stop/cancel command is admitted (design §4.8: stopping must
        # always work). A recording's words are unknown until transcribed, so the
        # post-STT check below applies to it.
        raise _refuse(409, "approval_pending", _wv.approval_pending())

    speaker_isolation: SpeakerIsolationResult | None = None
    if file is not None:
        # Hearing is the chosen provider's alone. Read before the upload is
        # touched, so a refusal costs nothing; the text door needs no provider.
        # Computer sessions with Voice Lock (voiceprint) enabled are already
        # enrolled on Radient, so Stage A fail-open paths (which intentionally
        # clear require_voiceprint) and pinned live -> Stage A handoffs
        # (require_voiceprint == "true" with active voiceprint lock) default to
        # Radient STT when speech.provider is unset instead of failing with 409
        # voice_provider_unset, while plain chat sessions and voice_lock.mode ==
        # "off" sessions still strictly require an explicit speech.provider (V17).
        assert capture is not None
        if capture.provider is None and not (
            capture.policy.is_voiceprint and (capture.computer or require_voiceprint == "true")
        ):
            raise _refuse(409, "voice_provider_unset", _wv.provider_unset())
        async with _within_utterance_budget(deadline, "stt"):
            transcription = await _transcribe(
                file,
                session_id=session_id,
                request_id=request_id,
                config_manager=config_manager,
                env_config=env_config,
                store=store,
                voice_lock=capture.policy,
                only=_live_fallback_stt_only(capture),
                review_draft=review_draft == "true" and capture.computer,
            )
        async with _within_utterance_budget(deadline, "card_check"):
            pending = await _card_pending(request, session_id)
        capture.require_current(root)
        spoken, path, speaker_isolation = transcription
        if pending and not _is_stop_command(spoken):
            raise _refuse(409, "approval_pending", _wv.approval_pending())
    else:
        spoken, path = text or "", text_origin
    if (
        capture is not None
        and capture.policy.fail_mode == "closed"
        and speaker_isolation is not None
        and (
            speaker_isolation.degraded or speaker_isolation.outcome == DEGRADED_PASSTHROUGH_OUTCOME
        )
    ):
        # Explicit fail_mode="closed" defense-in-depth: refuse degraded/unverified
        # speech only when the user explicitly opted into strict fail-closed mode.
        raise _refuse(
            503,
            CODE_ISOLATION_UNAVAILABLE,
            _wv.stt_unavailable(
                reason=(
                    "Voice Lock rejected degraded unverified speech under " "fail_mode='closed'."
                )
            ),
        )
    spoken = spoken.strip()
    if not spoken:
        # When Voice Lock silently filtered bystander speech or saw too little
        # audio to verify the speaker, return a distinct machine code + wire
        # metadata on the existing empty_transcript envelope so continuous
        # listening clients stay quiet without admitting a message.
        if speaker_isolation is not None and speaker_isolation.applied:
            if speaker_isolation.outcome == "no_target_speech":
                envelope = _wv.empty_transcript().envelope(code="voice_lock_filtered")
                envelope["speaker_isolation"] = speaker_isolation.to_dict()
                raise HTTPException(422, envelope)
            if speaker_isolation.outcome == "insufficient_audio":
                envelope = _wv.empty_transcript().envelope(code="voice_lock_insufficient_audio")
                envelope["speaker_isolation"] = speaker_isolation.to_dict()
                raise HTTPException(422, envelope)
        raise _refuse(422, "empty_transcript", _wv.empty_transcript())

    async with _within_utterance_budget(deadline, "admission"):
        admission = await _admit(request, session_id, request_id, spoken, path, capture=capture)
    return reply(
        VoiceUtteranceResult(
            text=spoken,
            path=path,
            admission=MessageAdmission.model_validate(admission),
            speaker_isolation=(
                speaker_isolation.to_dict() if speaker_isolation is not None else None
            ),
        ),
    )


def _bridge_card_pending(remote: Any) -> bool:
    """V13 check against an already-acquired bridge remote."""
    try:
        gate = remote.pending_gate if remote is not None else None
        queued = bool(remote is not None and remote.queued_engine_live)
    except RuntimeError:
        raise _refuse(409, "session_syncing", _wv.session_syncing()) from None
    if gate is None:
        return False
    return not (getattr(gate, "kind", None) == "ask" and queued)


async def _card_pending(request: Request, session_id: str) -> bool:
    """V13: does the session have a card (an approval, or a blocking ask) parked now?

    An approval counts, and so does a BLOCKING ask (``LOP_ASK_NONBLOCKING=0``):
    both hold the turn and a steer withdraws them. A QUEUED ask does not. It is
    mirrored onto ``pending_gate`` for one release so an old client can answer
    it, but the agent is continuing, so it parks nothing; counting it refused
    every spoken request until the ask was answered (2026-11-17). The queued
    engine is told apart by the capability the wire documents, read here as
    ``queued_engine_live``.

    Read through the CONTROL door for ``_streaming``'s reason: a cold read-door
    answer would report a parked card as absent. A facade whose frontend state
    has not synchronized yet cannot say, and FAILS CLOSED: a wrong "no card"
    would let a steer cancel an approval ("Tool call skipped"), while a wrong
    "card" costs one refused sentence, so a bounded 409 asks the speaker to try
    again. Nothing reaches the owner either way (the second read follows STT, so
    that retry pays for a second transcription, as a card parked during STT does).
    The window that remains is the millisecond between this read and the owner's own steer
    handling (the accepted race of the design record).
    """
    async with errors(request):
        pool = host(request)
        session_cm = (
            pool.session(session_id, join_warm=True)
            if isinstance(pool, DesktopSessions)
            else pool.session(session_id)
        )
        async with session_cm as bridge:
            return _bridge_card_pending(bridge.remote)


#: A bare stop/cancel utterance (design §4.8: stopping must always work).
#: Deliberately narrow: fullmatch only, so a sentence that merely contains
#: "stop" is still governed by V13. The Phase 2 model fork replaces this.
_STOP_COMMAND_RE = re.compile(
    r"^(?:please\s+)?(?:(?:stop|cancel|abort)(?:\s+(?:it|that|this|now|please|thanks|"
    r"everything|all|the\s+(?:turn|task|run|job)))*|never\s*mind)$"
)


def _is_stop_command(text: str) -> bool:
    """True when ``text`` is a bare stop/cancel command.

    Design §4.8: stopping must always work. V13 refuses an ordinary utterance
    while a card is parked, because a steer withdraws an interruptible tool's
    card ("Tool call skipped: interrupted by steering."); a spoken stop/cancel is
    the one utterance whose whole purpose is to end the turn, so it is admitted
    and stops the card instead of being refused by it.
    """
    normalized = " ".join(
        re.sub(r"[.,!?;:\u2014\u2026-]", " ", text.casefold().replace("\u2019", "'")).split()
    )
    return bool(_STOP_COMMAND_RE.fullmatch(normalized))


async def _streaming(request: Request, session_id: str) -> bool:
    """``admit_receipt_request``'s steer rule: is the session's turn streaming now?

    Read through the CONTROL door (not ``read=True``): ``/messages`` binds the
    runtime anyway, and a read-door answer that came back cold would report a
    busy owner as idle.
    """
    async with errors(request):
        pool = host(request)
        session_cm = (
            pool.session(session_id, join_warm=True)
            if isinstance(pool, DesktopSessions)
            else pool.session(session_id)
        )
        async with session_cm as bridge:
            return bool(getattr(bridge.remote, "is_streaming", False))


def _has_active_computer_worker(session_id: str) -> bool:
    """True when ``session_id`` owns at least one active non-terminal ComputerUseWorker."""
    from local_operator.computer_use.worker import find_active_workers_for_session

    return bool(find_active_workers_for_session(session_id))


async def _with_recorded_or_current_mode(
    request: Request,
    session_id: str,
    body: Prompt,
    *,
    is_streaming: bool | None = None,
) -> Prompt:
    """Pick ``body.mode``, keeping a retry's body the one its first attempt had.

    ``/messages`` fingerprints the body, including ``mode`` and the words, but
    tolerates changes in rendering support. Voice chooses the mode from the
    turn's state (steer while streaming OR while an active ComputerUseWorker is
    running), and that state moves between a client's attempt and its retry: a
    prompt that started the turn retries as a steer, a steer whose turn ended
    retries as a prompt. Either would be refused "Request ID was already used
    with different input" for a message that was admitted. So a recorded
    request id keeps the mode whose body matches the recorded fingerprint, and
    replays; one that matches neither mode (other words under a reused id)
    falls through to the state's pick and is refused by the journal as it
    should be.
    """
    recorded = await asyncio.to_thread(
        receipts(request).recorded_fingerprint, f"{session_id}:{body.request_id}"
    )
    if recorded is not None:
        for mode in ("prompt", "steer"):
            candidate = body.model_copy(update={"mode": mode})
            if recorded in DesktopReceipts.prompt_fingerprints(candidate.model_dump()):
                return candidate
    if _has_active_computer_worker(session_id):
        return body.model_copy(update={"mode": "steer"})
    streaming = is_streaming if is_streaming is not None else await _streaming(request, session_id)
    if streaming:
        return body.model_copy(update={"mode": "steer"})
    return body


async def _admit(
    request: Request,
    session_id: str,
    request_id: str,
    text: str,
    path: str | None,
    *,
    check_card: bool = False,
    capture: _CaptureAuthority | None = None,
    owner_ack_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Admit ``text`` THROUGH the ``/messages`` handler itself (V5).

    Not a copy of it: the handler is called with a ``Prompt`` body, so the
    viewer acknowledgement, the pool's door, the receipt journal (same
    ``session_id:request_id`` key, so a request id reused across the two routes
    with different bodies is refused as on ``/messages``), the slash-command
    refusal and the owner op are all the one implementation.

    ``mode`` is the only input this route decides, and it decides it with
    ``admit_receipt_request``'s rule (steer while streaming or while an active
    ComputerUseWorker is running), because ``/messages`` itself takes the mode
    from its client. When ``check_card=True`` (used by live voice admission),
    V13 card check, streaming probe, and ``messages_route`` share ONE bridge
    acquisition via ``join_warm=True`` for <10ms warm voice admission.

    The ``Prompt`` is built BEFORE the streaming read, so a body ``/messages``
    would refuse (a transcript that IS a slash command, an oversize frame) is a
    declared 422 ``invalid_voice_request`` naming the validator's own reason,
    and is refused before any owner op (the generic "invalid fields" 422 the
    app's shaper would otherwise publish named nothing the speaker could fix).

    V7: the owner op this reaches is ``prompt``/``steer``. Neither settles a
    gate: gate futures are resolved only by the owner's answer ops, which the
    ``/answers`` route reaches and this module does not.

    ON-SCREEN TURN: an utterance admitted into Local Operator Computer's own
    voice slot is a computer-surface request — the operator spoke to the
    Option+Space HUD and is watching the screen — so the ``Prompt`` carries
    ``on_screen=True`` and the turn is carried out on screen with the
    ``computer`` tool (the session adds its on-screen directive and withholds
    the off-screen surfaces for that turn only). The witness is the durable
    Computer shape of the voice slot's session (``capture.computer`` — the same
    witness ``_CaptureAuthority`` already records; for the text door, where no
    capture authority is built, ``_computer_session``): ``lop_input_surface``
    cannot say this, because the HUD and the desktop composer both arrive on
    the ``desktop`` connection. A voice turn in an ordinary chat session keeps
    ``on_screen=False`` and is untouched.

    ``owner_ack_timeout_s`` is the owner-ACK budget for THIS admission, set on
    ``request.state`` for the ``messages_route`` call below and always removed
    in the ``finally``: ``_socket_request`` derives every Request from a
    shallow copy of the websocket scope, whose ``state`` dict is shared, so a
    value left behind would ride the next request on this socket. ``None``
    (the HTTP utterance route) leaves the generic ``ACK_TIMEOUT_S`` (15 s) in
    place; live voice passes its own short budget.
    """
    on_screen = (
        capture.computer
        if capture is not None
        else _computer_session(_config_dir(request), session_id)
    )
    try:
        body = Prompt(
            request_id=request_id,
            text=text,
            mode="prompt",
            input_mode="dictated",
            input_path=path,
            on_screen=on_screen,
        )
    except ValidationError as exc:
        # A fixed, keyed sentence: the validator's own text is English prose, and
        # embedding it would speak English in every locale. Its reasons (over the
        # size limit, or a whole line that is a slash command) are the two the
        # sentence names; the detail stays in the log.
        logger.info("voice utterance refused by the message validator: %s", exc.error_count())
        raise _refuse(422, "invalid_voice_request", _wv.invalid_message()) from None
    # Acquire the bridge ONCE (join_warm=True) across V13 + streaming + /messages
    # so warm voice admission avoids repeated acquire/release round trips.
    async with errors(request):
        pool = host(request)
        session_cm = (
            pool.session(session_id, join_warm=True)
            if isinstance(pool, DesktopSessions)
            else pool.session(session_id)
        )
        async with session_cm as bridge:
            if check_card and _bridge_card_pending(bridge.remote) and not _is_stop_command(text):
                # V13 refuses an ordinary utterance while a card is parked, but a
                # spoken stop/cancel command is always admitted (design §4.8:
                # stopping must always work) so it can withdraw the card.
                raise _refuse(409, "approval_pending", _wv.approval_pending())
            streaming = bool(getattr(bridge.remote, "is_streaming", False))
            body = await _with_recorded_or_current_mode(
                request,
                session_id,
                body,
                is_streaming=streaming,
            )
            # Both bridge acquisition and receipt lookup can yield after STT.
            if capture is not None:
                capture.require_current(_config_dir(request))
            # Scope the owner-ACK budget to THIS admission only (see the
            # docstring): ``desktop_sessions.prompt`` reads it for
            # ``admit_prompt`` and every other caller sees the default. Cleared
            # on every exit, including ``asyncio.wait_for``'s cancellation.
            if owner_ack_timeout_s is not None:
                setattr(request.state, ADMISSION_ACK_TIMEOUT_STATE_ATTR, owner_ack_timeout_s)
            try:
                admitted = await messages_route(session_id, body, request)
            finally:
                if owner_ack_timeout_s is not None:
                    # Starlette's State.__delattr__ raises KeyError when absent.
                    with contextlib.suppress(AttributeError, KeyError):
                        delattr(request.state, ADMISSION_ACK_TIMEOUT_STATE_ATTR)
            return dict(admitted.result or {})


# -- WS /v1/desktop/voice/live (Voice Lock Stage B) -----------------------------

#: A SEPARATE router: the module router's ``Depends(require_desktop)`` takes a
#: ``Request``, which FastAPI cannot inject into a WebSocket route, so the same
#: bearer/Origin/Host rules are applied by hand in :func:`_socket_admitted`.
live_router = APIRouter(tags=["Voice"])

#: ``LOP_VOICE_LOCK_LIVE`` values that switch the live path off locally. The same
#: closed falsy set as ``LOP_ASK_NONBLOCKING``: a typo leaves the default on, and
#: the hub's own 501 still keeps the feature dark until it is enabled there.
_LIVE_OFF_VALUES = frozenset({"0", "false", "no", "off"})
_LIVE_STREAM_ATTR = "voice_live_stream"
_LIVE_LATEST_ATTR = "voice_live_latest"
_LIVE_LOCK_ATTR = "voice_live_lock"
_LIVE_FALLBACK_ATTR = "voice_live_fallback"


def _live_lock(app: Any) -> asyncio.Lock:
    """Per-app, loop-bound lock serializing live stream registration and supersede."""
    running = asyncio.get_running_loop()
    pair = getattr(app.state, _LIVE_LOCK_ATTR, None)
    if isinstance(pair, tuple) and len(pair) == 2 and pair[0] is running:
        return pair[1]
    lock = asyncio.Lock()
    setattr(app.state, _LIVE_LOCK_ATTR, (running, lock))
    return lock


def _live_supported(config_manager: ConfigManager) -> bool:
    """``voice_lock_live_supported``: local override not off, Voice Lock = voiceprint.

    Read per call (environment and config file), like the rest of this route's
    settings: the app polls the status read, and a ``lop config`` edit in another
    process must not wait for a daemon restart.
    """
    if os.environ.get("LOP_VOICE_LOCK_LIVE", "").strip().lower() in _LIVE_OFF_VALUES:
        return False
    try:
        return configured_voice_lock(ConfigManager(config_manager.config_dir)).is_voiceprint
    except Exception:  # noqa: BLE001 - a hand-broken config reads as "not live"
        return False


def _socket_request(websocket: WebSocket) -> Request:
    """An HTTP-shaped view of the handshake for the shared helpers.

    ``require_desktop``, ``_card_pending`` and ``_admit`` (and the ``/messages``
    handler behind it) read only ``.app``, ``.headers`` and ``.path_params``, all
    of which live in the scope. Built over a COPY with ``type: http`` and no
    ``receive``: anything that tried to read a request body would fail loudly
    instead of consuming the socket's frames.
    """
    return Request({**websocket.scope, "type": "http", "method": "GET"})


async def _socket_admitted(websocket: WebSocket) -> bool:
    """The desktop plane's handshake rules, applied to a WebSocket upgrade.

    ``HostAdmissionMiddleware`` and the router dependency both skip WebSocket
    scopes, so this repeats them: the DNS-rebinding ``Host`` rule, then
    :func:`require_desktop` (plane open, Origin/``Sec-Fetch-Site``, bearer).
    """
    from local_operator.server import registry as serve_registry
    from local_operator.server.desktop import require_desktop
    from local_operator.server.utils.static_roots import host_is_acceptable

    announced = getattr(websocket.app.state, serve_registry.ANNOUNCED_STATE_ATTR, None)
    if not host_is_acceptable(websocket.headers.get("host"), announced[0] if announced else None):
        return False
    try:
        await require_desktop(_socket_request(websocket))
    except HTTPException:
        return False
    return True


#: Stage B live short-utterance fallback PCM buffer bounds (16 kHz mono Int16 LE).
#: Strictly memory-only (never persisted to disk while streaming) and scrubbed on
#: every episode resolution and stream close.
_LIVE_PCM_SAMPLE_RATE_HZ = 16_000
_LIVE_PCM_BYTES_PER_SAMPLE = 2
_LIVE_PCM_BUFFER_MAX_BYTES = _LIVE_PCM_SAMPLE_RATE_HZ * _LIVE_PCM_BYTES_PER_SAMPLE * 6  # 6 s
_LIVE_INSUFFICIENT_AUDIO_MIN_BYTES = (
    _LIVE_PCM_SAMPLE_RATE_HZ * _LIVE_PCM_BYTES_PER_SAMPLE * 160 // 1000
)  # 160 ms = 5,120 B
#: Speech-end -> transcript deadline (design §4.8: STT 8 s). Bounds the
#: unfiltered fallback transcription of buffered live PCM so a stalled STT
#: stage yields the visible ``insufficient_audio`` outcome instead of a spinner.
_LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S = 8.0
#: Outer safety cap for one live voice turn admission. Backstop only: live
#: voice now asks the owner for its acknowledgement inside
#: ``_LIVE_OWNER_ACK_TIMEOUT_S`` (0.5 s), so a busy owner's ``OwnerAckTimeout``
#: reaches ``desktop_sessions.prompt``'s durable inbox spooling
#: (``_queue_or_refuse``) long before this cap. It still strictly exceeds
#: ``attach_client.ACK_TIMEOUT_S`` (15 s) for any path that keeps the generic
#: envelope, plus bind/spool headroom.
_LIVE_ADMIT_TIMEOUT_S = _OWNER_ACK_TIMEOUT_S + 5.0
#: Owner-ACK budget for ONE live voice admission (the envelope: the STT turn
#: deadline is 8 s, then this ack budget, then the EXISTING spool fallback
#: carries the words — the owner is alive but busy, ``OwnerAckTimeout`` ->
#: ``_queue_or_refuse`` -> ``queued`` receipt, and the owner's live inbox drain
#: runs them when the turn frees; the command-id dedupe keeps it at-most-once).
#: The generic 15 s ``attach_client.ACK_TIMEOUT_S`` made a loaded host's ~17 s
#: acknowledgement stall the HUD for 15.1 s before the spool even answered
#: (2026-12-25, "Open Slack."). The 20 s ``_LIVE_ADMIT_TIMEOUT_S`` stays as
#: the outer backstop for everything else on the admission path.
#:
#: WHY 0.5 s AND NOT 2 s (measured 2026-12-27 12:07, host load 41-78 on 14
#: cores). This budget is the ONLY gate on the HUD's visible reaction: the
#: desktop receives ``transcript.admitted`` (voice_flow ``admitted`` ->
#: ``dispatch`` -> ``working_applied`` -> ``first_hud``) only when ``_admit``
#: returns, so a budget longer than the owner's real ACK stretches the first
#: visible reaction by the whole budget. Measured live: speech end 22.613 ->
#: ack budget expired 24.761 ("voice live: admission 2.04s ... status=queued")
#: -> ``working_applied`` 24.766 / ``first_hud`` 24.831 — 2.2 s to the first
#: visible reaction, while the owner's own durable append landed at 27.458
#: (its reply at 27.558 was discarded as "reply for unknown request 96").
#: The ack is an ACK, not a delivery guarantee: on expiry the words are
#: already durable in the owner's inbox (``SPOOL_RECEIPT_LIVE``) and the
#: socket copy is deduplicated by ``command_id`` (measured in the same
#: incident: "spooled prompt already in the transcript; not steering it twice",
#: 27.559). A budget inside the measured healthy owner ACK keeps the fast path
#: for an idle owner and bounds the receipt for a loaded one at 0.5 s, which
#: puts the visible reaction inside the 1-2 s target after speech end.
_LIVE_OWNER_ACK_TIMEOUT_S = 0.5
#: A live admission slower than this — or one answered ``queued`` — is logged
#: at WARNING: the desktop backend logs WARNING and above, so an INFO line for
#: a stalled spoken command would never be seen.
_LIVE_ADMISSION_SLOW_WARN_S = 1.0
_LIVE_ADMIT_QUEUE_MAXSIZE = 64
#: Turn deadline / watchdog (design §4.8: STT 8 s; every stage has a deadline;
#: a visible outcome must mean the turn is over). One absolute budget from
#: ``verifying`` (speech end) covers the WHOLE turn: the hub's transcript or
#: the ``insufficient_audio`` fallback STT over buffered PCM, whose own bound
#: is :data:`_LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S`. The watchdog's visible
#: outcome (``status: listening`` + ``reason: turn_timeout``) fires only when
#: no transcript can arrive anymore; a transcript that still lands for an ended
#: turn is dropped, never admitted as a ghost turn (it used to fire at 1.5 s,
#: ~6 s before a slow fallback transcript was admitted anyway).
_LIVE_TURN_DEADLINE_S = _LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S
#: How many ended-turn generations stay closed so a late transcript (a fallback
#: STT finishing at the deadline, a hub transcript arriving after the outcome)
#: can never be admitted as a turn.
_LIVE_CLOSED_TURNS_MAX = 32
_LIVE_MAX_CONCURRENT_FALLBACKS = 4
_LIVE_FALLBACK_SEGMENT_SEQ_BASE = 1_000_000


class _LiveStream:
    """One accepted loopback socket and the hub client behind it."""

    def __init__(self, websocket: WebSocket, session_id: str) -> None:
        self.websocket = websocket
        self.session_id = session_id
        self.stream_uid = uuid.uuid4().hex[:12]
        self.live_session_id: str | None = None
        self.capture: _CaptureAuthority | None = None
        self.client: Any = None
        self.closed = False
        self._desktop_disconnected = False
        self._desktop_disconnect_event = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self.live_state: str = "listening"
        self._pcm_buffer = bytearray()
        # The desktop pump keeps receiving PCM while the hub scores a committed
        # segment. Only the bytes sealed at verifying can belong to that verdict.
        # At most one additional rolling-buffer's worth, never persisted.
        self._verifying_pcm = bytearray()
        self._gap_pending_reset = False
        self._fallback_tasks: set[asyncio.Task[None]] = set()
        self._all_tasks: set[asyncio.Task[Any]] = set()
        # Bounded ordered FIFO admission queue so slow messages_route admissions
        # never stall client.events() and pathological floods cannot grow memory
        # unboundedly.
        self._admit_queue: asyncio.Queue[tuple[WebSocket, Any, int | None]] = asyncio.Queue(
            maxsize=_LIVE_ADMIT_QUEUE_MAXSIZE
        )
        self._admit_worker_task: asyncio.Task[None] | None = None
        self._pending_admissions: int = 0
        self._admissions_idle = asyncio.Event()
        self._admissions_idle.set()
        # Per-episode generation tracking so a stale verifying watchdog or late
        # fallback/admission from an earlier episode never clobbers a newer
        # speech_detected / verifying / reconnecting state.
        self._episode_gen: int = 0
        self._active_episode_id: int | None = None
        self._client_state: str = "listening"
        self._suppressed_listening: bool = False
        self._suppressed_listening_episode_id: int | None = None
        self._verifying_watchdog_task: asyncio.Task[None] | None = None
        self._verifying_watchdog_gen: int = 0
        #: Generation of the open verifying turn carried across a hub reconnect
        #: (``None`` when no turn is carried). While set the client cue is
        #: ``reconnecting``, but the turn's generation, active episode, absolute
        #: deadline and armed watchdog stay bound so the utterance can still be
        #: admitted once the hub resumes, or still ends with the visible
        #: ``turn_timeout`` outcome when none can arrive (``note_reconnecting`` /
        #: ``note_ready``).
        self._carried_turn_gen: int | None = None
        #: Absolute ``time.monotonic()`` deadline of the open turn (from
        #: ``verifying`` / speech end), or None when no turn is open. The
        #: fallback STT budget is whatever remains of it, so the turn watchdog
        #: and the STT stage end at the same instant.
        self._turn_deadline_at: float | None = None
        #: Ended-turn generations (``_episode_gen`` -> episode id) closed by a
        #: visible outcome. A transcript bound to one of them is dropped: the
        #: client was already returned to listening / shown the retry cue.
        self._closed_turns: dict[int, int] = {}
        self._fallback_turns: dict[asyncio.Task[None], tuple[int, int | None]] = {}
        self._max_segment_seq: int = 0
        self._fallback_seq_counter: int = 0

    def mark_desktop_disconnected(self) -> None:
        """Record that the desktop loopback socket disconnected or erred.

        Wakes any bounded ``LiveEnded`` drain wait immediately so teardown never
        blocks waiting to send frames to a closed desktop socket.
        """
        self._desktop_disconnected = True
        self._desktop_disconnect_event.set()

    def append_pcm_frame(self, frame: bytes) -> None:
        """Append validated Hop 1 binary frame PCM16 payload into the rolling memory buffer."""
        from local_operator.stt.radient_live import AUDIO_HEADER_BYTES

        if self.closed or len(frame) <= AUDIO_HEADER_BYTES:
            return
        if self._gap_pending_reset and self.live_state != "speech_detected":
            self._scrub_pcm(self._pcm_buffer)
        self._gap_pending_reset = False
        pcm = frame[AUDIO_HEADER_BYTES:]
        if len(pcm) >= _LIVE_PCM_BUFFER_MAX_BYTES:
            keep = _LIVE_PCM_BUFFER_MAX_BYTES - (_LIVE_PCM_BUFFER_MAX_BYTES % 2)
            self._pcm_buffer[:] = pcm[-keep:]
            return
        self._pcm_buffer.extend(pcm)
        overflow = len(self._pcm_buffer) - _LIVE_PCM_BUFFER_MAX_BYTES
        if overflow > 0:
            overflow += overflow % 2
            del self._pcm_buffer[:overflow]

    def note_silence_gap(self) -> None:
        """Mark an idle silence gap so stale pre-gap audio does not bleed into a later episode."""
        if self.live_state != "speech_detected":
            self._gap_pending_reset = True

    def honor_pending_silence_gap(self) -> None:
        """Discard stale pre-gap audio when a speech episode opens.

        A silence gap is noted while idle; frames that arrive before
        ``speech_detected`` already clear the buffer in :meth:`append_pcm_frame`.
        A gap still pending here means no audio arrived since it, so everything
        buffered predates the gap and must not bleed into this episode.
        """
        if self._gap_pending_reset:
            self.clear_rolling_pcm()

    @staticmethod
    def _scrub_pcm(pcm: bytearray) -> None:
        if pcm:
            pcm[:] = bytes(len(pcm))
            pcm.clear()

    def clear_rolling_pcm(self) -> None:
        """Discard uncommitted audio without disturbing a numbered segment in verification."""
        self._scrub_pcm(self._pcm_buffer)
        self._gap_pending_reset = False

    def clear_pcm_buffer(self) -> None:
        """Scrub both sides of the speech-end boundary on teardown or rejection."""
        self.clear_rolling_pcm()
        self._scrub_pcm(self._verifying_pcm)

    def take_pcm_snapshot(self) -> bytearray:
        """Transfer one segment to its caller, which owns scrubbing the bytes.

        A bare verdict without a preceding commit still uses the rolling buffer.
        An empty committed segment must never borrow later audio to fill it.
        """
        if self._client_state == "verifying":
            snapshot, self._verifying_pcm = self._verifying_pcm, bytearray()
        else:
            snapshot, self._pcm_buffer = self._pcm_buffer, bytearray()
            self._gap_pending_reset = False
        return snapshot

    def discard_verdict_pcm(self) -> None:
        """A hub transcript or refusal consumes only its own segment."""
        self._scrub_pcm(self.take_pcm_snapshot())

    def record_segment_seq(self, segment_seq: int) -> None:
        if segment_seq > self._max_segment_seq:
            self._max_segment_seq = segment_seq

    def next_fallback_segment_seq(self) -> int:
        """Allocate a positive, non-colliding segment_seq for a fallback transcript."""
        self._fallback_seq_counter += 1
        seq = max(
            _LIVE_FALLBACK_SEGMENT_SEQ_BASE + self._fallback_seq_counter,
            self._max_segment_seq + 1,
        )
        self._max_segment_seq = seq
        return seq

    def _track_task(self, task: asyncio.Task[Any]) -> None:
        """Keep a strong reference to every stream-owned task until completion."""
        self._all_tasks.add(task)
        task.add_done_callback(self._all_tasks.discard)

    def register_fallback_task(
        self, task: asyncio.Task[None], *, episode_gen: int | None = None
    ) -> None:
        self._fallback_tasks.add(task)
        if episode_gen is not None:
            self._fallback_turns[task] = (episode_gen, self._active_episode_id)
        task.add_done_callback(self._forget_fallback_task)
        self._track_task(task)

    def _forget_fallback_task(self, task: asyncio.Task[None]) -> None:
        self._fallback_tasks.discard(task)
        self._fallback_turns.pop(task, None)

    def cancel_fallback_tasks(self, *, episode_gen: int | None = None) -> None:
        """Cancel in-flight fallback STT tasks (optionally only one turn's)."""
        current = asyncio.current_task()
        for task in list(self._fallback_tasks):
            if task is current or task.done():
                continue
            turn = self._fallback_turns.get(task)
            if episode_gen is not None and (turn is None or turn[0] != episode_gen):
                continue
            task.cancel()

    def _drain_admit_queue_nowait(self) -> None:
        while True:
            try:
                self._admit_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self._admit_queue.task_done()
        self._pending_admissions = 0
        self._admissions_idle.set()

    def cancel_admit_worker(self) -> None:
        """Drop pending queued admissions and cancel the admission worker if external.

        Never self-cancels when invoked from inside ``_admit_worker`` (for
        example when ``_admit_live`` closes the stream on ``voice_not_enabled``),
        so ``session.closed`` and ``client.close()`` finish cleanly.
        """
        self._drain_admit_queue_nowait()
        task = self._admit_worker_task
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()

    def cancel_background_tasks(self) -> None:
        """Cancel all stream-owned background tasks (watchdog, fallbacks, admit worker)."""
        self.disarm_verifying_watchdog()
        self.cancel_fallback_tasks()
        self.cancel_admit_worker()
        current = asyncio.current_task()
        for task in list(self._all_tasks):
            if task is not current and not task.done():
                task.cancel()

    async def await_background_tasks(self, *, timeout: float | None = None) -> None:
        """Await stream-owned background tasks (excluding caller) to avoid task leaks."""
        current = asyncio.current_task()
        pending = [
            task for task in list(self._all_tasks) if task is not current and not task.done()
        ]
        if not pending:
            return
        if timeout is None:
            for task in pending:
                with contextlib.suppress(BaseException):
                    await task
            return
        done, _ = await asyncio.wait(pending, timeout=timeout)
        for task in done:
            with contextlib.suppress(BaseException):
                task.result()

    def begin_speech_episode(self, episode_id: int | None) -> int:
        """Start a new speech episode; cancels any older verifying watchdog and
        supersedes any previously suppressed ``listening`` frame."""
        self._scrub_pcm(self._verifying_pcm)
        self._drop_carried_turn()
        self._episode_gen += 1
        self._active_episode_id = episode_id
        self._client_state = "speech_detected"
        self._suppressed_listening = False
        self._suppressed_listening_episode_id = None
        self._turn_deadline_at = None
        self.disarm_verifying_watchdog()
        return self._episode_gen

    def begin_verifying_episode(self, episode_id: int | None) -> int:
        """Enter verifying (speech end) and arm the turn's ONE deadline.

        Design §4.8: every stage has a deadline and a visible outcome must mean
        the turn is over. The whole turn — the hub's transcript, or the
        ``insufficient_audio`` fallback STT over buffered PCM — gets
        ``_LIVE_TURN_DEADLINE_S`` from here. Voice Lock's verdict is advisory
        (design §4.8: verify <= 500 ms in parallel, admitted as unverified when
        it misses), never a visible outcome, so no earlier cue is emitted while
        a transcript can still arrive; the watchdog's ``listening`` +
        ``reason: turn_timeout`` fires only at the deadline, when none can.
        """
        if self._client_state == "verifying" and self._matches_episode(episode_id):
            # A repeated commit (including after resume) is not a second speech
            # boundary. Only a consumed verdict plus fresh PCM can start another
            # same-id segment without an intervening speech_detected or resolution.
            if not self._pcm_buffer or not self.verdict_pending(self._episode_gen):
                return self._episode_gen
        self._scrub_pcm(self._verifying_pcm)
        self._verifying_pcm, self._pcm_buffer = self._pcm_buffer, bytearray()
        self._gap_pending_reset = False
        if not (self._client_state == "speech_detected" and self._matches_episode(episode_id)):
            self._drop_carried_turn()
            self._episode_gen += 1
            self._active_episode_id = episode_id
        self._client_state = "verifying"
        self._suppressed_listening = False
        self._suppressed_listening_episode_id = None
        self._turn_deadline_at = time.monotonic() + _LIVE_TURN_DEADLINE_S
        self.arm_verifying_watchdog(
            self._episode_gen,
            episode_id,
            deadline_s=_LIVE_TURN_DEADLINE_S,
            reason="turn_timeout",
        )
        return self._episode_gen

    def begin_fallback_episode(self, episode_id: int | None) -> int:
        """Hold back ``insufficient_audio`` for fallback STT under the SAME turn deadline.

        The fallback transcribes buffered PCM inside the turn's existing budget
        (set at :meth:`begin_verifying_episode`): it never extends it, and the
        turn watchdog stays armed for whatever remains. So the visible outcome
        fires exactly when the fallback STT can no longer yield — never while
        its ``_LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S`` budget still has time left.
        """
        if not (self._client_state == "verifying" and self._matches_episode(episode_id)):
            self._drop_carried_turn()
            self._episode_gen += 1
            self._active_episode_id = episode_id
            self._client_state = "verifying"
            self._turn_deadline_at = time.monotonic() + _LIVE_TURN_DEADLINE_S
        self._suppressed_listening = False
        self._suppressed_listening_episode_id = None
        remaining = self.turn_budget_remaining(self._episode_gen)
        if remaining is None:
            remaining = _LIVE_TURN_DEADLINE_S
        self.arm_verifying_watchdog(
            self._episode_gen,
            episode_id,
            deadline_s=max(remaining, 0.001),
            reason="turn_timeout",
        )
        return self._episode_gen

    def turn_budget_remaining(self, episode_gen: int | None = None) -> float | None:
        """Seconds left in the open turn's deadline (None when no turn is open)."""
        if episode_gen is not None and episode_gen != self._episode_gen:
            return None
        if self._turn_deadline_at is None:
            return None
        return max(0.0, self._turn_deadline_at - time.monotonic())

    def note_turn_over(self, episode_gen: int | None, episode_id: int | None) -> None:
        """Record that a visible outcome ended this turn; late transcripts drop.

        The client was returned to listening / shown a retry cue, so the turn
        is over: a fallback STT finishing at the deadline or a hub transcript
        arriving afterwards must not be admitted as a ghost turn.
        """
        if episode_gen is None:
            return
        # LiveTranscript uses 0 for an omitted id, including after a timeout.
        self._closed_turns[episode_gen] = episode_id or 0
        while len(self._closed_turns) > _LIVE_CLOSED_TURNS_MAX:
            self._closed_turns.pop(next(iter(self._closed_turns)))

    def turn_is_over(self, episode_gen: int | None, episode_id: int | None) -> bool:
        """True when a visible outcome already ended the turn a transcript belongs to.

        A transcript captured for a verifying generation (``episode_gen``) is
        closed when that generation ended. A transcript that arrived with no
        live verifying generation is matched by its ``episode_id`` against the
        ended turns — unless a fresh, still-open episode is in flight for it
        (hysteresis reuses an episode id across turns, and a live episode's own
        transcript is never a ghost).
        """
        if not self._closed_turns:
            return False
        if episode_gen is not None:
            return episode_gen in self._closed_turns
        if episode_id is None:
            return False
        live_episode = (
            self._client_state in {"speech_detected", "verifying"}
            and self._episode_gen not in self._closed_turns
            and self._matches_episode(episode_id)
        )
        if live_episode:
            return False
        return episode_id in self._closed_turns.values()

    def _matches_episode(self, episode_id: int | None) -> bool:
        """Missing status id (None) and transcript id (0) match only one another."""
        return (self._active_episode_id or 0) == (episode_id or 0)

    def fallback_gen(self, episode_id: int | None) -> int | None:
        """A numbered hub verdict can race a previous turn's still-running STT."""
        if not episode_id:
            return None
        matches = [
            gen for gen, pending_id in self._fallback_turns.values() if pending_id == episode_id
        ]
        # Hysteresis can reuse an episode id. Don't guess between generations.
        return matches[0] if len(matches) == 1 else None

    def episode_gen_for_transcript(self, episode_id: int | None) -> int | None:
        """Bind competing hub and fallback transcripts to the same admission fence."""
        if self._client_state == "verifying" and self._matches_episode(episode_id):
            return self._episode_gen
        return self.fallback_gen(episode_id)

    def verdict_pending(self, episode_gen: int | None) -> bool:
        """A repeated short-audio cue must not end an STT or admission in progress."""
        if episode_gen is None or self._client_state != "verifying":
            return False
        # Enqueueing ends the STT deadline before the admission worker runs.
        return self._turn_deadline_at is None or any(
            gen == episode_gen for gen, _ in self._fallback_turns.values()
        )

    def conflicts_with_episode(self, episode_id: int | None) -> bool:
        """The hub omits the id for pre-gate rejections, not as a wildcard."""
        return self._client_state in {"speech_detected", "verifying"} and not self._matches_episode(
            episode_id
        )

    def episode_gen_for_status(self, episode_id: int | None) -> int | None:
        """Return the active episode generation if ``episode_id`` matches it.

        Prevents a stale/out-of-order ``filtered_bystander`` or ineligible
        ``insufficient_audio`` from an older episode from disarming a newer
        episode's active ``speech_detected`` / ``verifying`` state or watchdog.
        """
        if self._client_state not in {"speech_detected", "verifying"}:
            return None
        if self._matches_episode(episode_id):
            return self._episode_gen
        return None

    def _drop_carried_turn(self, episode_gen: int | None = None) -> None:
        """Forget a turn carried across a hub reconnect (optionally one generation)."""
        if self._carried_turn_gen is None:
            return
        if episode_gen is not None and self._carried_turn_gen != episode_gen:
            return
        self._carried_turn_gen = None

    def resolve_episode(self, episode_gen: int | None, episode_id: int | None) -> None:
        """Close the original generation, but change the HUD only if it is still current.

        Sets ``_client_state`` to ``"resolved"`` (not ``"listening"``) so we
        distinguish terminal cues like ``insufficient_audio`` /
        ``transcript.admitted`` from an actually emitted ``status: listening``,
        preserving ``_suppressed_listening`` replay semantics. The generation is
        also recorded as an ended turn: a transcript that still lands for it is
        dropped, never admitted twice or after a refusal.
        """
        # A new speech cue may arrive before an older admission finishes.
        # The older receipt still fences out a duplicate hub transcript.
        self.note_turn_over(episode_gen, episode_id)
        if episode_gen is None or self._episode_gen != episode_gen:
            return
        self.disarm_verifying_watchdog(only_gen=episode_gen)
        self._scrub_pcm(self._verifying_pcm)
        self._turn_deadline_at = None
        self._drop_carried_turn(episode_gen)
        self._client_state = "resolved"

    def note_suppressed_listening(self, episode_id: int | None) -> None:
        """Record a Hub ``listening`` transition suppressed while fallbacks are in flight.

        Skip scheduling a replay if the client is already in ``listening`` (for
        example, because the turn watchdog already emitted ``listening``) or
        currently ``reconnecting``.
        """
        if self._client_state in {"listening", "reconnecting"}:
            return
        self._suppressed_listening = True
        self._suppressed_listening_episode_id = episode_id

    def note_listening_emitted(self) -> None:
        """Reset client state when Hub ``status: listening`` is emitted to desktop.

        Not a timeout outcome: the hub's idle cue can arrive while a transcript
        it already sent is still being admitted, so the open turn stays open.
        """
        self._scrub_pcm(self._verifying_pcm)
        self._client_state = "listening"
        self._turn_deadline_at = None
        self._suppressed_listening = False
        self._suppressed_listening_episode_id = None
        self._drop_carried_turn()
        self.disarm_verifying_watchdog()

    async def note_reconnecting(self) -> None:
        """Transition client state to ``reconnecting`` atomically under ``_send_lock``.

        Clears suppressed ``listening`` so neither a stale timer nor a finishing
        fallback can emit ``status: listening`` over the client's ``reconnecting``
        HUD state while the upstream hub socket is down.

        Without an open turn, any pre-disconnect verifying watchdog is disarmed
        and ``_episode_gen`` is bumped. An open verifying turn that has not
        settled (its hub transcript or fallback STT is still in flight) is
        carried across the reconnect instead: its generation, active episode,
        absolute deadline and armed watchdog stay bound while the cue is
        ``reconnecting``, so the utterance can still be admitted once the hub
        resumes and, when none can arrive, the turn deadline still ends it with
        the visible ``turn_timeout`` outcome. The reconnect itself never extends
        the deadline; a replayed ``status: verifying`` on resume preserves
        the pending commit and its original watchdog.
        """
        async with self._send_lock:
            self._suppressed_listening = False
            self._suppressed_listening_episode_id = None
            if self._client_state == "reconnecting":
                # A repeated reconnect attempt keeps the carried turn (same
                # generation, deadline and watchdog) untouched.
                return
            if self._client_state == "verifying" and self._episode_gen not in self._closed_turns:
                self._carried_turn_gen = self._episode_gen
                self._client_state = "reconnecting"
                return
            self._carried_turn_gen = None
            self._episode_gen += 1
            self._active_episode_id = None
            self._client_state = "reconnecting"
            self._turn_deadline_at = None
            self.disarm_verifying_watchdog()

    def note_ready(self) -> None:
        """Reset client UI state on ``session.ready`` (initial or resumed).

        Desktop resets its HUD cue to ``listening`` unconditionally on
        ``session.ready``, so any stale pre-reconnect watchdog or suppressed
        ``listening`` must be cleared even if an earlier fallback task is still
        running in the background.

        A verifying turn carried across the reconnect (``note_reconnecting``)
        stays open in ``verifying``: its generation, active episode, absolute
        deadline and watchdog survived the reconnect unextended, so a transcript
        that still lands (a resumed hub redelivery or the fallback STT in
        flight) is admitted once and the turn deadline still emits the visible
        ``turn_timeout`` outcome when none can.
        """
        self._suppressed_listening = False
        self._suppressed_listening_episode_id = None
        carried = self._carried_turn_gen
        self._carried_turn_gen = None
        if (
            carried is not None
            and not self.closed
            and self._episode_gen == carried
            and carried not in self._closed_turns
        ):
            self._client_state = "verifying"
            return
        self._episode_gen += 1
        self._active_episode_id = None
        self._client_state = "listening"
        self._turn_deadline_at = None
        self.disarm_verifying_watchdog()

    def arm_verifying_watchdog(
        self,
        episode_gen: int,
        episode_id: int | None,
        *,
        deadline_s: float | None = None,
        reason: str = "turn_timeout",
    ) -> None:
        """Arm (or re-arm) the per-episode turn watchdog for what is left of the deadline.

        ``deadline_s`` is the remaining turn budget (the whole turn when it
        starts at ``verifying``, whatever is left of it when a fallback takes
        over); ``reason`` rides the visible outcome frame so the pill can tell
        a timeout from an idle return to ``listening`` (design §4.8: every
        stage has a deadline, and a visible outcome means the turn is over).
        """
        self.disarm_verifying_watchdog()
        if self.closed:
            return
        timeout_s = _LIVE_TURN_DEADLINE_S if deadline_s is None else deadline_s
        if timeout_s <= 0:
            return
        self._verifying_watchdog_gen = episode_gen
        task = asyncio.create_task(
            self._verifying_watchdog(episode_gen, episode_id, timeout_s, reason),
            name=f"voice-live-verifying-watchdog-{self.stream_uid}-{episode_gen}",
        )
        self._verifying_watchdog_task = task
        self._track_task(task)

    def disarm_verifying_watchdog(self, *, only_gen: int | None = None) -> None:
        """Cancel the verifying watchdog (optionally only if bound to ``only_gen``)."""
        if only_gen is not None and self._verifying_watchdog_gen != only_gen:
            return
        task = self._verifying_watchdog_task
        self._verifying_watchdog_task = None
        self._verifying_watchdog_gen = 0
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _verifying_watchdog(
        self, episode_gen: int, episode_id: int | None, timeout_s: float, reason: str
    ) -> None:
        try:
            await asyncio.sleep(timeout_s)
            if self._verifying_watchdog_gen != episode_gen:
                return
            await self.emit_turn_timeout(
                episode_gen, episode_id, reason=reason, timeout_s=timeout_s
            )
        except asyncio.CancelledError:
            raise

    def _turn_open_for_outcome(self, episode_gen: int) -> bool:
        """True when ``episode_gen`` is the open turn a visible outcome may end.

        ``verifying`` is the live turn state; a turn carried across a hub
        reconnect (``reconnecting`` with ``_carried_turn_gen``) is still the same
        open turn, so its deadline watchdog may still end it with the visible
        outcome instead of letting it vanish behind the reconnecting cue.
        """
        if self._client_state == "verifying":
            return True
        return self._client_state == "reconnecting" and self._carried_turn_gen == episode_gen

    async def emit_turn_timeout(
        self,
        episode_gen: int,
        episode_id: int | None,
        *,
        reason: str = "turn_timeout",
        timeout_s: float | None = None,
    ) -> bool:
        """Emit the turn's visible timeout outcome once; ends the turn.

        Design §4.8: every stage has a deadline, and a visible outcome must mean
        the turn is over. Fired by the turn watchdog at ``_LIVE_TURN_DEADLINE_S``
        (or by the fallback STT stage when its own budget is spent): the client
        returns to ``listening`` with ``reason`` (additive; older clients ignore
        it) so the pill shows retry / "didn't catch that" instead of a spinner.
        The generation is closed — a transcript that still lands is dropped,
        never admitted as a ghost turn — and the fallback STT still running on
        the expired budget is cancelled. Returns True when this call emitted it.
        """
        frame: dict[str, Any] = {
            "type": "status",
            "state": "listening",
            "reason": reason,
        }
        if episode_id is not None:
            frame["episode_id"] = episode_id
        # Re-verify invariants under ``_send_lock`` so a concurrent
        # ``speech_detected`` / ``verifying`` frame can never be overtaken by
        # a stale recovery ``listening`` frame on the wire.
        async with self._send_lock:
            if (
                self.closed
                or self._episode_gen != episode_gen
                or episode_gen in self._closed_turns
                or not self._turn_open_for_outcome(episode_gen)
            ):
                return False
            self._verifying_watchdog_task = None
            self._verifying_watchdog_gen = 0
            self._client_state = "listening"
            self._turn_deadline_at = None
            self._suppressed_listening = False
            self._suppressed_listening_episode_id = None
            self._drop_carried_turn(episode_gen)
            # The turn is over: close its generation (a transcript that
            # still lands is dropped, never admitted) and cancel the
            # fallback STT still running inside the expired budget.
            self.note_turn_over(episode_gen, episode_id)
            self._scrub_pcm(self._verifying_pcm)
            self.cancel_fallback_tasks(episode_gen=episode_gen)
            logger.warning(
                "voice live: turn watchdog fired after %.2fs (episode_id=%s, reason=%s); "
                "returning client to listening with a visible outcome",
                timeout_s if timeout_s is not None else _LIVE_TURN_DEADLINE_S,
                episode_id,
                reason,
            )
            with contextlib.suppress(Exception):
                await self.websocket.send_text(json.dumps(frame))
            return True

    async def maybe_flush_suppressed_listening(self) -> None:
        """Deliver a suppressed ``status: listening`` once fallbacks and admissions drain.

        ``_suppressed_listening`` is cleared synchronously by any newer
        ``speech_detected`` / ``verifying`` / fallback episode, so checking it
        under ``_send_lock`` guarantees we never clobber an active speech cue.
        """
        if (
            self.closed
            or not self._suppressed_listening
            or self._fallback_tasks
            or self._pending_admissions > 0
        ):
            return
        async with self._send_lock:
            if (
                self.closed
                or not self._suppressed_listening
                or self._fallback_tasks
                or self._pending_admissions > 0
            ):
                return
            episode_id = self._suppressed_listening_episode_id
            self._suppressed_listening = False
            self._suppressed_listening_episode_id = None
            self._client_state = "listening"
            self._turn_deadline_at = None
            self._drop_carried_turn()
            self.disarm_verifying_watchdog()
            frame: dict[str, Any] = {"type": "status", "state": "listening"}
            if episode_id is not None:
                frame["episode_id"] = episode_id
            with contextlib.suppress(Exception):
                await self.websocket.send_text(json.dumps(frame))

    def enqueue_admission(
        self,
        websocket: WebSocket,
        event: Any,
        *,
        episode_gen: int | None = None,
    ) -> bool:
        """Enqueue a transcript for strict FIFO admission without blocking ``client.events()``.

        Returns ``True`` when accepted into the queue, or ``False`` if the stream
        is closed or the bounded queue is full.
        """
        if self.closed:
            return False
        if episode_gen is not None and episode_gen == self._episode_gen:
            # The transcript is in hand inside the turn deadline: the turn now
            # ends through admission (or its refusal), never through the turn
            # watchdog, which must not fire while an admission is in flight.
            self.disarm_verifying_watchdog(only_gen=episode_gen)
            self._turn_deadline_at = None
        try:
            self._admit_queue.put_nowait((websocket, event, episode_gen))
        except asyncio.QueueFull:
            return False
        self._pending_admissions += 1
        self._admissions_idle.clear()
        if self._admit_worker_task is None or self._admit_worker_task.done():
            task = asyncio.create_task(
                self._admit_worker(),
                name=f"voice-live-admit-worker-{self.stream_uid}",
            )
            self._admit_worker_task = task
            self._track_task(task)
        return True

    async def enqueue_or_refuse_admission(
        self,
        websocket: WebSocket,
        event: Any,
        *,
        episode_gen: int | None = None,
    ) -> bool:
        """Enqueue synchronously on the happy path; emit 429 refusal if queue is saturated."""
        if self.closed:
            return False
        if self.turn_is_over(episode_gen, getattr(event, "episode_id", None)):
            # The visible outcome already ended this turn (the client was
            # returned to listening / shown the retry cue): this transcript is
            # a late arrival and must never dispatch a ghost turn.
            logger.info(
                "voice live: dropping late transcript seq=%s episode_id=%s (turn already over)",
                getattr(event, "segment_seq", None),
                getattr(event, "episode_id", None),
            )
            return False
        if self.enqueue_admission(websocket, event, episode_gen=episode_gen):
            return True
        logger.warning(
            "voice live: admission queue full (maxsize=%d); refusing segment seq=%s",
            self._admit_queue.maxsize,
            event.segment_seq,
        )
        self.resolve_episode(episode_gen, event.episode_id)
        await self.send(
            {
                "type": "transcript.refused",
                "segment_seq": event.segment_seq,
                "episode_id": event.episode_id,
                "status": 429,
                "code": "admission_queue_full",
                "text": None,
            }
        )
        return False

    async def wait_admissions_idle(
        self,
        *,
        timeout: float | None = None,
        abort_on_disconnect: bool = False,
    ) -> None:
        """Wait until queued/in-flight admissions drain (bounded, disconnect-aware)."""
        if self._admissions_idle.is_set() or self.closed:
            return
        if abort_on_disconnect and self._desktop_disconnected:
            return
        idle_wait = asyncio.create_task(self._admissions_idle.wait())
        waiters: list[asyncio.Task[Any]] = [idle_wait]
        if abort_on_disconnect:
            waiters.append(asyncio.create_task(self._desktop_disconnect_event.wait()))
        try:
            await asyncio.wait(waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                if not waiter.done():
                    waiter.cancel()
                    with contextlib.suppress(BaseException):
                        await waiter

    async def wait_fallbacks_idle(
        self,
        *,
        timeout: float | None = None,
        abort_on_disconnect: bool = False,
    ) -> None:
        """Wait for active fallback STT tasks to finish (bounded, disconnect-aware)."""
        if self.closed or not self._fallback_tasks:
            return
        if abort_on_disconnect and self._desktop_disconnected:
            return
        tasks = [t for t in list(self._fallback_tasks) if not t.done()]
        if not tasks:
            return

        async def _wait_all() -> None:
            await asyncio.wait(tasks)

        all_done = asyncio.create_task(_wait_all())
        waiters: list[asyncio.Task[Any]] = [all_done]
        if abort_on_disconnect:
            waiters.append(asyncio.create_task(self._desktop_disconnect_event.wait()))
        try:
            await asyncio.wait(waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                if not waiter.done():
                    waiter.cancel()
                    with contextlib.suppress(BaseException):
                        await waiter

    async def _admit_worker(self) -> None:
        """Drain ``_admit_queue`` sequentially in strict FIFO order."""
        try:
            while not self.closed:
                websocket, event, episode_gen = await self._admit_queue.get()
                try:
                    if not self.closed:
                        await _admit_live(self, websocket, event, episode_gen=episode_gen)
                finally:
                    self._admit_queue.task_done()
                    if self._pending_admissions > 0:
                        self._pending_admissions -= 1
                    if self._pending_admissions == 0:
                        self._admissions_idle.set()
                if not self.closed:
                    await self.maybe_flush_suppressed_listening()
        except asyncio.CancelledError:
            raise
        finally:
            if self._admit_worker_task is asyncio.current_task():
                self._admit_worker_task = None
            if self.closed:
                self._drain_admit_queue_nowait()

    async def send(self, frame: dict[str, Any]) -> None:
        if self.closed:
            return
        async with self._send_lock:
            if self.closed:
                return
            with contextlib.suppress(Exception):
                await self.websocket.send_text(json.dumps(frame))

    async def end(self, close_code: int, reason: str, *, fallback: bool = False) -> None:
        """Send ``session.closed`` and close the loopback with ``close_code`` (once)."""
        if self.closed:
            return
        # Flip BEFORE any await so concurrent ``end()`` calls become no-ops and
        # neither ``send()`` nor ``_admit_live()`` can slip through while the
        # close frame is on the wire.
        self.closed = True
        self._desktop_disconnect_event.set()
        self._suppressed_listening = False
        self._suppressed_listening_episode_id = None
        self.clear_pcm_buffer()
        self.cancel_background_tasks()
        async with self._send_lock:
            with contextlib.suppress(Exception):
                await self.websocket.send_text(
                    json.dumps(
                        {
                            "type": "session.closed",
                            "reason": reason,
                            "close_code": close_code,
                            "fallback": "stage_a" if fallback else None,
                        }
                    )
                )
            with contextlib.suppress(Exception):
                await self.websocket.close(code=close_code)
        # Reap cancelled async helpers promptly without risking a deadlock if a
        # thread-backed STT call takes longer (``_close_live`` finishes the rest).
        await self.await_background_tasks(timeout=1.0)


@live_router.websocket("/v1/desktop/voice/live")
async def voice_live(websocket: WebSocket) -> None:
    """Stream desktop PCM to Radient live Voice Lock; admit only verified text.

    See the module docstring for the loopback contract. Spend is recorded once
    per HUB session (``LiveSettled``), because the hub bills forwarded seconds
    per session, not per segment.
    """
    from local_operator.stt import radient_live

    if not await _socket_admitted(websocket):
        await websocket.close(code=1008)  # before accept: the client sees HTTP 403
        return
    app = websocket.app
    config_manager: ConfigManager = app.state.config_manager
    config_dir = Path(config_manager.config_dir)
    session_id = websocket.query_params.get("session_id", "")
    await websocket.accept()
    stream = _LiveStream(websocket, session_id)

    if os.environ.get("LOP_VOICE_LOCK_LIVE", "").strip().lower() in _LIVE_OFF_VALUES:
        slot = _live_slot(config_dir)
        if slot is not None and slot.session_id == session_id:
            fallback_capture = _CaptureAuthority.read(config_dir, slot)
            if fallback_capture.policy.fail_mode != "closed" or (
                fallback_capture.computer
                and fallback_capture.provider == "radient"
                and fallback_capture.policy.is_voiceprint
            ):
                setattr(app.state, _LIVE_FALLBACK_ATTR, fallback_capture)
        await stream.end(radient_live.CLOSE_LIVE_DISABLED, "live_disabled_locally", fallback=True)
        return
    slot = _live_slot(config_dir)
    if slot is None or slot.session_id != session_id:
        await stream.end(radient_live.CLOSE_CONFLICT, "voice_not_enabled")
        return
    stream.capture = _CaptureAuthority.read(config_dir, slot)
    voice_lock = stream.capture.policy
    if not voice_lock.is_voiceprint:
        if voice_lock.fail_mode != "closed":
            setattr(app.state, _LIVE_FALLBACK_ATTR, stream.capture)
            await stream.end(
                radient_live.CLOSE_CONFLICT, "voice_lock_not_configured", fallback=True
            )
            return
        await stream.end(radient_live.CLOSE_CONFLICT, "voice_lock_not_configured")
        return

    base_url = app.state.env_config.radient_api_base_url

    async def bearer() -> str | None:
        # Person-scoped ONLY (RFC §5.1 / B1): an API-key login resolves to None
        # and the stream ends 4403 without a request being sent.
        from local_operator.providers.radient_credentials import (
            resolve_radient_oauth_access,
        )

        access = await resolve_radient_oauth_access(config_dir, base_url)
        return access.access_token if access is not None else None

    # Announce ourselves BEFORE awaiting the supersede lock: if a third
    # connection C arrives while B is waiting for A to close, B observes it is
    # no longer the latest stream and closes 4409 without ever minting a ticket
    # or starting an orphaned hub stream.
    setattr(app.state, _LIVE_LATEST_ATTR, stream)
    async with _live_lock(app):
        if stream.closed or getattr(app.state, _LIVE_LATEST_ATTR, None) is not stream:
            await stream.end(radient_live.CLOSE_CONFLICT, "superseded")
            return
        previous = getattr(app.state, _LIVE_STREAM_ATTR, None)
        if isinstance(previous, _LiveStream) and previous is not stream:
            await previous.end(radient_live.CLOSE_CONFLICT, "superseded")
            if previous.client is not None:
                await previous.client.close()
            if getattr(app.state, _LIVE_STREAM_ATTR, None) is previous:
                setattr(app.state, _LIVE_STREAM_ATTR, None)
        # Re-check after awaiting ``previous`` teardown: another connection may
        # have superseded us while ``previous`` was closing.
        if stream.closed or getattr(app.state, _LIVE_LATEST_ATTR, None) is not stream:
            await stream.end(radient_live.CLOSE_CONFLICT, "superseded")
            return
        client = radient_live.RadientLiveClient(
            base_url=base_url,
            access_resolver=bearer,
            profile_id=voice_lock.profile_id,
            sensitivity=voice_lock.sensitivity,
            correlation_session_id=session_id,
        )
        stream.client = client
        setattr(app.state, _LIVE_FALLBACK_ATTR, None)
        setattr(app.state, _LIVE_STREAM_ATTR, stream)
        client.start()
    pump = asyncio.create_task(_pump_desktop(stream, client), name="voice-live-desktop")
    try:
        async for event in client.events():
            await _on_live_event(stream, websocket, config_manager, event)
            if isinstance(event, radient_live.LiveEnded):
                break
    finally:
        # SYNCHRONOUS FIRST: this block also runs when the handler is cancelled
        # (daemon shutdown, a server that cancels on disconnect), and a
        # cancelled task gets no further awaits. Spend and the slot registry
        # must not depend on one; the socket teardown is handed to a task.
        pump.cancel()
        stream.clear_pcm_buffer()
        stream.cancel_background_tasks()
        for event in client.stop_nowait():
            if isinstance(event, radient_live.LiveSettled):
                _record_live_spend(config_manager, session_id, event)
        if getattr(app.state, _LIVE_STREAM_ATTR, None) is stream:
            setattr(app.state, _LIVE_STREAM_ATTR, None)
        if getattr(app.state, _LIVE_LATEST_ATTR, None) is stream:
            setattr(app.state, _LIVE_LATEST_ATTR, None)
        closer = asyncio.get_running_loop().create_task(_close_live(stream, client, pump))
        _LIVE_CLOSERS.add(closer)
        closer.add_done_callback(_LIVE_CLOSERS.discard)


#: Teardown tasks outliving their handler (strong refs until done).
_LIVE_CLOSERS: set[asyncio.Task[None]] = set()


async def _close_live(stream: _LiveStream, client: Any, pump: asyncio.Task[None]) -> None:
    stream.clear_pcm_buffer()
    stream.cancel_background_tasks()
    with contextlib.suppress(BaseException):
        await pump
    await stream.await_background_tasks()
    await client.close()
    await stream.end(1000, "normal")


def _pcm16_to_wav_bytes(
    pcm: bytes | bytearray,
    *,
    sample_rate_hz: int = _LIVE_PCM_SAMPLE_RATE_HZ,
) -> bytes:
    """Wrap 16 kHz mono Int16 LE PCM into an in-memory RIFF/WAVE payload."""
    even_len = len(pcm) - (len(pcm) % _LIVE_PCM_BYTES_PER_SAMPLE)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(_LIVE_PCM_BYTES_PER_SAMPLE)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(memoryview(pcm)[:even_len])
    return buf.getvalue()


async def _resolve_live_auth_store(
    websocket: WebSocket, config_manager: ConfigManager
) -> AuthStore:
    """Resolve ``AuthStore`` for a live WebSocket fallback, honoring FastAPI overrides."""
    app = websocket.app
    override = getattr(app, "dependency_overrides", {}).get(get_provider_auth_store)
    if override is not None:
        params = inspect.signature(override).parameters
        if not params:
            result = override()
        elif len(params) == 1:
            result = override(_socket_request(websocket))
        else:
            result = override(_socket_request(websocket), config_manager)
        if inspect.isawaitable(result):
            result = await result
        return result
    desktop_auth = getattr(app.state, "desktop_auth", None)
    if desktop_auth is not None and getattr(desktop_auth, "store", None) is not None:
        return desktop_auth.store
    return await get_provider_auth_store(_socket_request(websocket), manager=config_manager)


async def _run_insufficient_audio_fallback(
    stream: _LiveStream,
    websocket: WebSocket,
    config_manager: ConfigManager,
    capture: _CaptureAuthority,
    pcm_snapshot: bytearray,
    episode_id: int | None,
    *,
    episode_gen: int | None = None,
) -> None:
    """Fail open on Stage B ``insufficient_audio`` via buffered PCM -> unfiltered STT.

    Runs in a tracked, cancellable task so ``client.events()`` is never blocked.
    Enforces V3 (slot/capture authority), V13 (pending approval card fence), and
    pinned provider (``only=``), then enqueues the transcript onto the stream's
    ordered admission queue so fallback slots free immediately after STT.
    The STT stage spends only what is LEFT of the turn deadline
    (``_LIVE_TURN_DEADLINE_S`` from ``verifying``, bounded by
    ``_LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S``) so the turn watchdog's visible
    outcome never fires while this STT can still yield; when the budget runs
    out the watchdog owns the outcome and this task simply ends — its late
    transcript would be dropped, never admitted after the client went back to
    listening. On empty text, refusal, or any error, quietly emits
    ``status: insufficient_audio`` with zero error frames and zero stream
    closure, and flushes any suppressed ``status: listening`` once no fallbacks
    or admissions remain.
    """
    from local_operator.stt.radient_live import LiveTranscript

    started_at = time.monotonic()
    cancelled = False
    timed_out = False

    async def _emit_insufficient() -> None:
        if stream.closed or stream.turn_is_over(episode_gen, episode_id):
            # The turn watchdog already ended this turn with its visible
            # outcome: a second cue would clobber it and an admission now
            # would be a ghost turn.
            return
        stream.resolve_episode(episode_gen, episode_id)
        await stream.send(
            {"type": "status", "state": "insufficient_audio", "episode_id": episode_id}
        )

    def _turn_closed() -> bool:
        return stream.turn_is_over(episode_gen, episode_id)

    try:
        if stream.closed or _turn_closed():
            return
        root = Path(config_manager.config_dir)
        request = _socket_request(websocket)
        if _live_slot(root) != capture.slot or not capture.current(root):
            await _emit_insufficient()
            return
        if await _card_pending(request, stream.session_id):
            await _emit_insufficient()
            return

        budget = stream.turn_budget_remaining(episode_gen)
        if budget is None:
            budget = _LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S
        budget = min(_LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S, budget)
        if budget <= 0 or _turn_closed():
            # The turn deadline is spent: the watchdog emits the visible
            # outcome; no STT spend is started for a turn already over.
            return

        wav_bytes = _pcm16_to_wav_bytes(pcm_snapshot)
        env_config: EnvConfig = websocket.app.state.env_config
        store = await _resolve_live_auth_store(websocket, config_manager)
        upload = UploadFile(
            file=io.BytesIO(wav_bytes),
            filename="live-short-utterance.wav",
        )
        try:
            spoken, _path, _iso = await asyncio.wait_for(
                _transcribe(
                    upload,
                    session_id=stream.session_id,
                    request_id=str(uuid.uuid4()),
                    config_manager=config_manager,
                    env_config=env_config,
                    store=store,
                    voice_lock=VoiceLockConfig(mode="off"),
                    only=_live_fallback_stt_only(capture),
                    review_draft=False,
                ),
                timeout=budget,
            )
        except asyncio.TimeoutError:
            # The STT stage's budget is spent: the turn's visible timeout
            # outcome ends it (same single owner as the turn watchdog, first
            # caller wins), so nothing is admitted and no second cue is sent.
            timed_out = True
            logger.info(
                "voice live: insufficient_audio fallback outlived the %.2fs turn budget "
                "(episode_id=%s)",
                budget,
                episode_id,
            )
            await stream.emit_turn_timeout(
                episode_gen if episode_gen is not None else stream._episode_gen,
                episode_id,
                reason="turn_timeout",
                timeout_s=budget,
            )
            return
        if stream.closed:
            return
        if _turn_closed():
            logger.info(
                "voice live: dropping fallback transcript for episode_id=%s (turn already over)",
                episode_id,
            )
            return
        if _live_slot(root) != capture.slot or not capture.current(root):
            await _emit_insufficient()
            return
        if await _card_pending(request, stream.session_id):
            await _emit_insufficient()
            return

        text = spoken.strip()
        if not text:
            await _emit_insufficient()
            return
        logger.warning(
            "voice live: insufficient_audio fallback STT returned %d chars in %.2fs "
            "(episode_id=%s)",
            len(text),
            time.monotonic() - started_at,
            episode_id,
        )

        fallback_seq = stream.next_fallback_segment_seq()
        live_sid = stream.live_session_id or stream.session_id
        ep_num = episode_id if episode_id is not None else 0
        ep_token = str(episode_id) if episode_id is not None else "none"
        # Always include fallback_seq so multiple short commands within the same
        # hysteresis episode_id get distinct receipt-journal request_ids.
        dedupe_key = (
            f"live-insufficient-audio:{live_sid}:{stream.stream_uid}:{ep_token}:{fallback_seq}"
        )
        transcript = LiveTranscript(
            session_id=live_sid,
            segment_seq=fallback_seq,
            episode_id=ep_num,
            segment_index=0,
            dedupe_key=dedupe_key,
            text=text,
            # Unfiltered degraded_passthrough MUST report applied=False per
            # validate_voiceprint_response / cascade.py / desktop bridge contract.
            speaker_isolation=SpeakerIsolationResult(
                applied=False,
                mode=capture.policy.mode,
                outcome=DEGRADED_PASSTHROUGH_OUTCOME,
                degraded=True,
                profile_id=capture.policy.profile_id,
                sensitivity=capture.policy.sensitivity,
                degraded_reason="insufficient_audio",
            ),
            forwarded_secs_total=None,
        )
        # Enqueue rather than awaiting _admit_live inline so this fallback slot
        # frees immediately after transcription and admissions stay strictly FIFO.
        await stream.enqueue_or_refuse_admission(websocket, transcript, episode_gen=episode_gen)
    except asyncio.CancelledError:
        cancelled = True
        raise
    except Exception as exc:  # noqa: BLE001 - quiet fallback must never close stream
        logger.info(
            "voice live: insufficient_audio fallback did not admit (%s)",
            getattr(exc, "status_code", None) or type(exc).__name__,
        )
        await _emit_insufficient()
    finally:
        if pcm_snapshot:
            pcm_snapshot[:] = bytes(len(pcm_snapshot))
            pcm_snapshot.clear()
        # Discard synchronously before checking suppressed listening (the
        # task's done_callback runs only after this coroutine returns).
        current = asyncio.current_task()
        if current is not None:
            stream._forget_fallback_task(current)
        if not cancelled and not timed_out and not stream.closed:
            await stream.maybe_flush_suppressed_listening()


async def _pump_desktop(stream: _LiveStream, client: Any) -> None:
    """Desktop frames -> the hub client, validated as the hub would (4400 locally)."""
    from local_operator.stt.radient_live import CLOSE_PROTOCOL_ERROR, LiveProtocolError

    websocket = stream.websocket
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            data = message.get("bytes")
            try:
                if data is not None:
                    client.send_audio_frame(data)
                    stream.append_pcm_frame(data)
                    continue
                frame = json.loads(message.get("text") or "")
                kind = frame.get("type") if isinstance(frame, dict) else None
                if kind == "audio.silence_gap":
                    client.send_silence_gap(
                        frame.get("duration_ms"), frame.get("pcm_offset_samples")
                    )
                    stream.note_silence_gap()
                elif kind == "session.flush":
                    client.flush()
                elif kind == "ping":
                    await stream.send({"type": "pong", "ts_ms": frame.get("ts_ms")})
                else:
                    raise LiveProtocolError("unknown_frame")
            except (LiveProtocolError, ValueError) as exc:
                logger.info(
                    "voice live: desktop frame refused (%s)", getattr(exc, "reason", "json")
                )
                await stream.end(CLOSE_PROTOCOL_ERROR, "protocol_error")
                break
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        # The desktop is gone (or broke the protocol, or the server closed the
        # socket): mark desktop disconnected before stopping the hub client so
        # ``LiveEnded`` aborts any admission drain immediately instead of
        # waiting on a closed loopback socket.
        stream.mark_desktop_disconnected()
        await client.close()


async def _on_live_event(
    stream: _LiveStream, websocket: WebSocket, config_manager: ConfigManager, event: Any
) -> None:
    from local_operator.stt import radient_live as rl

    if isinstance(event, rl.LiveReady):
        stream.live_session_id = event.session_id
        stream.live_state = "listening"
        stream.note_ready()
        await stream.send(
            {
                "type": "session.ready",
                "session_id": stream.session_id,
                "live_session_id": event.session_id,
                "sensitivity": event.sensitivity,
                "heartbeat_interval_ms": event.heartbeat_interval_ms,
                "max_duration_secs": event.max_duration_secs,
                "resumed": event.resumed,
            }
        )
    elif isinstance(event, rl.LiveStatus):
        if event.state == "speech_detected":
            # NOTE: no pre-speech trim here. The hub can sit ~2 s behind the
            # live edge on the first utterance (the 20.48 s companion pre-roll
            # drained into the stream at /voice/stream), so trimming to the last
            # 1.5 s cut the speech onset and the fallback STT heard only the tail
            # ("Go to Slack" -> "Black", session b78fd6119b59). The 6 s buffer
            # cap and the silence-gap reset already bound what fallback sees.
            if stream.live_state != "speech_detected":
                stream.honor_pending_silence_gap()
            stream.live_state = event.state
            stream.begin_speech_episode(event.episode_id)
            await stream.send(
                {"type": "status", "state": event.state, "episode_id": event.episode_id}
            )
        elif event.state in {"filtered_bystander", "insufficient_audio"} and (
            stream.conflicts_with_episode(event.episode_id)
        ):
            # A known older verdict owns no current audio. An unfamiliar id
            # may instead reject the *next* burst already in the rolling buffer.
            # Only a distinct numbered commit is safe to keep across that cue.
            previous = stream.fallback_gen(event.episode_id)
            if previous is not None:
                if event.state == "filtered_bystander":
                    stream.resolve_episode(previous, event.episode_id)
            elif not event.episode_id or not stream._active_episode_id:
                stream.clear_pcm_buffer()
            elif not stream.turn_is_over(None, event.episode_id):
                stream.clear_rolling_pcm()
            await stream.send(
                {"type": "status", "state": event.state, "episode_id": event.episode_id}
            )
        elif event.state == "filtered_bystander" or (
            event.state == "insufficient_audio" and not event.episode_id
        ):
            # Unnumbered insufficient_audio is a pre-gate rejection, even at
            # idle. It never grants permission to transcribe unowned rolling PCM.
            stream.live_state = event.state
            stream.clear_pcm_buffer()
            status_gen = stream.episode_gen_for_status(event.episode_id)
            # A pre-gate cue cannot veto a verified transcript already queued
            # without an id. Its admission owns the outcome, not the next burst.
            if event.episode_id or not stream.verdict_pending(status_gen):
                stream.resolve_episode(status_gen, event.episode_id)
            logger.info(
                "voice live: %s episode_id=%s; pcm scrubbed, no fallback",
                event.state,
                event.episode_id,
            )
            await stream.send(
                {"type": "status", "state": event.state, "episode_id": event.episode_id}
            )
        elif event.state == "insufficient_audio":
            status_gen = stream.episode_gen_for_status(event.episode_id)
            if stream.verdict_pending(status_gen):
                return
            if stream.turn_is_over(status_gen, event.episode_id):
                # Late hub cue for a turn the watchdog already ended with its
                # visible outcome: the client is back in listening, so reopening
                # the episode would send a ghost turn after it.
                logger.info(
                    "voice live: dropping late insufficient_audio for episode_id=%s (turn over)",
                    event.episode_id,
                )
                return
            stream.live_state = event.state
            capture = stream.capture
            eligible = (
                capture is not None
                and capture.policy.is_voiceprint
                and capture.policy.fail_mode == "degraded_passthrough"
                and len(stream._fallback_tasks) < _LIVE_MAX_CONCURRENT_FALLBACKS
            )
            if not eligible:
                stream.discard_verdict_pcm()
                stream.resolve_episode(status_gen, event.episode_id)
                await stream.send(
                    {"type": "status", "state": event.state, "episode_id": event.episode_id}
                )
            else:
                assert capture is not None
                pcm_snapshot = stream.take_pcm_snapshot()
                if len(pcm_snapshot) >= _LIVE_INSUFFICIENT_AUDIO_MIN_BYTES and any(pcm_snapshot):
                    # Hold back status: insufficient_audio so Desktop stays calmly in
                    # verifying while unfiltered STT resolves the short command.
                    remaining = stream.turn_budget_remaining(status_gen)
                    verified_for = (
                        max(_LIVE_TURN_DEADLINE_S - remaining, 0.0)
                        if remaining is not None
                        else 0.0
                    )
                    # WARNING on purpose: the desktop backend logs WARNING and above,
                    # so an INFO line here leaves nothing in the daemon log for a turn
                    # the operator watched sit in ``verifying`` (2026-12-29 14:19:
                    # 3.1 s from speech end to the hub's insufficient_audio verdict,
                    # then 0.3 s to the fallback admission).
                    logger.warning(
                        "voice live: hub insufficient_audio for episode_id=%s after %.2fs of "
                        "verification (%.0f ms buffered PCM); falling back to unfiltered STT",
                        event.episode_id,
                        verified_for,
                        1000.0
                        * len(pcm_snapshot)
                        / (_LIVE_PCM_SAMPLE_RATE_HZ * _LIVE_PCM_BYTES_PER_SAMPLE),
                    )
                    ep_gen = stream.begin_fallback_episode(event.episode_id)
                    task = asyncio.create_task(
                        _run_insufficient_audio_fallback(
                            stream,
                            websocket,
                            config_manager,
                            capture,
                            pcm_snapshot,
                            event.episode_id,
                            episode_gen=ep_gen,
                        ),
                        name=f"voice-live-short-fallback-{event.episode_id}",
                    )
                    stream.register_fallback_task(task, episode_gen=ep_gen)
                else:
                    if pcm_snapshot:
                        pcm_snapshot[:] = bytes(len(pcm_snapshot))
                        pcm_snapshot.clear()
                    stream.resolve_episode(status_gen, event.episode_id)
                    await stream.send(
                        {"type": "status", "state": event.state, "episode_id": event.episode_id}
                    )
        else:
            stream.live_state = event.state
            if event.state == "verifying":
                stream.begin_verifying_episode(event.episode_id)
            elif event.state == "listening":
                if stream._fallback_tasks:
                    # Suppress premature idle listening flicker while short-utterance
                    # fallback STT is resolving; record it so fallback/admit completion
                    # replays listening and never strands the client in verifying.
                    stream.note_suppressed_listening(event.episode_id)
                    return
                stream.note_listening_emitted()
            await stream.send(
                {"type": "status", "state": event.state, "episode_id": event.episode_id}
            )
    elif isinstance(event, rl.LiveTranscript):
        stream.record_segment_seq(event.segment_seq)
        # Enqueue asynchronously so slow messages_route admission never blocks
        # client.events() from processing the next phrase in parallel.
        ep_gen = stream.episode_gen_for_transcript(event.episode_id)
        if stream.turn_is_over(ep_gen, event.episode_id):
            # A visible outcome already ended this episode's turn: the client
            # was returned to listening, so a late transcript is dropped rather
            # than admitted as a ghost turn (and a retry's steer onto nothing).
            logger.info(
                "voice live: dropping late transcript seq=%s episode_id=%s (turn already over)",
                event.segment_seq,
                event.episode_id,
            )
            return
        if not stream.conflicts_with_episode(event.episode_id):
            stream.live_state = "listening"
            stream.discard_verdict_pcm()
        await stream.enqueue_or_refuse_admission(websocket, event, episode_gen=ep_gen)
    elif isinstance(event, rl.LiveReconnecting):
        # Clear suppressed listening and either carry the open verifying turn
        # (its watchdog keeps the original deadline, so the visible turn_timeout
        # outcome still lands) or disarm the stale watchdog, BEFORE draining and
        # sending session.reconnecting, so a settled turn never emits a bare
        # status: listening over the client's reconnecting HUD cue.
        await stream.note_reconnecting()
        # Drain already-queued transcripts from the rotating socket before
        # emitting session.reconnecting, bounded so slow admissions never stall.
        await stream.wait_admissions_idle(
            timeout=min(1.0, _LIVE_ADMIT_TIMEOUT_S),
            abort_on_disconnect=True,
        )
        await stream.send(
            {
                "type": "session.reconnecting",
                "reason": event.reason,
                "close_code": event.close_code,
                "attempt": event.attempt,
            }
        )
    elif isinstance(event, rl.LiveSettled):
        _record_live_spend(config_manager, stream.session_id, event)
    elif isinstance(event, rl.LiveEnded):
        stream.clear_pcm_buffer()
        # Hub-initiated close (e.g., max_duration 1000, post-flush normal close,
        # or 4402 after the last billable segment): drain already-queued/in-flight
        # verified transcripts before closing the loopback socket so final paid
        # utterances are never dropped. Desktop-initiated disconnects skip drain
        # immediately (and disconnect during drain aborts via _desktop_disconnect_event).
        if not stream.closed and not stream._desktop_disconnected:
            stream.disarm_verifying_watchdog()
            stream._suppressed_listening = False
            stream._suppressed_listening_episode_id = None
            if event.close_code == rl.CLOSE_NORMAL and stream._fallback_tasks:
                await stream.wait_fallbacks_idle(
                    timeout=_LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S + 1.0,
                    abort_on_disconnect=True,
                )
            if (
                not stream.closed
                and not stream._desktop_disconnected
                and stream._pending_admissions > 0
            ):
                drain_budget = min(_LIVE_ADMIT_TIMEOUT_S * max(1, stream._pending_admissions), 60.0)
                await stream.wait_admissions_idle(
                    timeout=drain_budget,
                    abort_on_disconnect=True,
                )
        stream.cancel_background_tasks()
        root = Path(config_manager.config_dir)
        capture = stream.capture
        fallback_capture: _CaptureAuthority | None = capture
        fallback = event.fallback and event.close_code == rl.CLOSE_LIVE_DISABLED
        live_fail_open_reasons = VOICE_LOCK_FAIL_OPEN_ERROR_CODES | frozenset(
            {
                "profile_deleted",
                "account_deleted",
                "upstream_error",
                "upstream_unreachable",
                rl.CODE_TRANSPORT_UNAVAILABLE,
                rl.CODE_LIVE_DISABLED,
                "heartbeat_timeout",
                "live_ticket_invalid",
                "stream_limit_reached",
                "voice_lock_not_configured",
            }
        )
        live_fail_open_codes = frozenset(
            {
                rl.CLOSE_UNAVAILABLE,
                rl.CLOSE_LIVE_DISABLED,
                rl.CLOSE_FORBIDDEN,
                rl.CLOSE_PROFILE_NOT_FOUND,
                rl.CLOSE_HEARTBEAT_TIMEOUT,
                rl.CLOSE_TICKET_INVALID,
                rl.CLOSE_STREAM_LIMIT,
            }
        )
        if not fallback and capture is not None:
            slot_still_live = _live_slot(root) == capture.slot
            if capture.policy.fail_mode == "closed":
                if (
                    event.fallback
                    and event.close_code == rl.CLOSE_UNAVAILABLE
                    and event.reason == rl.CODE_TRANSPORT_UNAVAILABLE
                ):
                    # Explicit fail_mode="closed": recheck that Stage A is still
                    # the same verified personal Radient Computer authority.
                    fallback = (
                        capture.computer
                        and capture.provider == "radient"
                        and capture.current(root)
                        and _live_supported(config_manager)
                    )
            elif slot_still_live:
                current_capture = _CaptureAuthority.read(root, capture.slot)
                is_fail_open_close = (
                    event.close_code in live_fail_open_codes
                    or event.reason in live_fail_open_reasons
                )
                if (
                    is_fail_open_close
                    and current_capture.policy.fail_mode != "closed"
                    and current_capture.computer == capture.computer
                ):
                    fallback = True
                    fallback_capture = current_capture
        if fallback and fallback_capture is not None:
            setattr(websocket.app.state, _LIVE_FALLBACK_ATTR, fallback_capture)
        await stream.end(event.close_code, event.reason, fallback=fallback)


async def _admit_live(
    stream: _LiveStream,
    websocket: WebSocket,
    event: Any,
    *,
    episode_gen: int | None = None,
) -> None:
    """Admit ONE verified segment through the utterance route's own seam.

    V3 (``require_slot``) and V13 (``_card_pending``) are checked right before
    admission: the words are already transcribed and paid for, so a refusal
    costs nothing more, and nothing reaches the owner. V7: ``_admit`` reaches
    only ``prompt``/``steer``, never a gate answer. Bounded by
    ``_LIVE_ADMIT_TIMEOUT_S`` so a slow or wedged admission never stalls the
    ordered admission queue indefinitely.
    """
    if stream.closed:
        return
    if stream.turn_is_over(episode_gen, getattr(event, "episode_id", None)):
        # The turn's visible outcome already went out (client returned to
        # listening / retry cue): this transcript belongs to an ended turn and
        # must never dispatch.
        logger.info(
            "voice live: dropping late admission seq=%s episode_id=%s (turn already over)",
            event.segment_seq,
            event.episode_id,
        )
        return
    request = _socket_request(websocket)
    admission_outcome: dict[str, Any] = {}
    request.state._admission_outcome = admission_outcome
    base = {"segment_seq": event.segment_seq, "episode_id": event.episode_id}
    config_dir = Path(request.app.state.config_manager.config_dir)
    request_id = ""
    try:
        if (
            stream.capture is None
            or require_slot(config_dir, stream.session_id) != stream.capture.slot
        ):
            raise _refuse(409, "voice_not_enabled", _wv.not_enabled())
        if stream.closed:
            return
        from local_operator.stt.radient_live import live_request_id

        request_id = live_request_id(event.dedupe_key)
        admission_started = time.monotonic()
        admission = await asyncio.wait_for(
            _admit(
                request,
                stream.session_id,
                request_id,
                event.text.strip(),
                LIVE_TEXT_ORIGIN,
                check_card=True,
                capture=stream.capture,
                # Short owner-ACK budget: a busy owner's OwnerAckTimeout reaches
                # the inbox spool (``queued``) in ~0.5 s instead of 15 s, so the
                # spoken words are answered promptly and run when the turn frees.
                owner_ack_timeout_s=_LIVE_OWNER_ACK_TIMEOUT_S,
            ),
            timeout=_LIVE_ADMIT_TIMEOUT_S,
        )
        admission_elapsed_s = time.monotonic() - admission_started
    except HTTPException as refusal:
        if stream.closed:
            return
        detail = refusal.detail if isinstance(refusal.detail, dict) else {}
        code = str(detail.get("code") or "admission_failed")
        logger.info(
            "voice live: segment seq=%s refused status=%s code=%s",
            event.segment_seq,
            refusal.status_code,
            code,
        )
        stream.resolve_episode(episode_gen, event.episode_id)
        await stream.send(
            {
                "type": "transcript.refused",
                **base,
                "status": refusal.status_code,
                "code": code,
                **({} if code in {"voice_capture_stale"} else {"text": detail.get("text")}),
            }
        )
        if code in {"voice_not_enabled", "voice_capture_stale"}:
            # The slot or policy moved: this stream can take no more words.
            from local_operator.stt.radient_live import CLOSE_CONFLICT

            await stream.end(CLOSE_CONFLICT, code)
            if stream.client is not None:
                await stream.client.close()
        return
    except asyncio.TimeoutError:
        if stream.closed:
            return
        logger.warning(
            "voice live: segment seq=%s admission timed out after %.1fs",
            event.segment_seq,
            _LIVE_ADMIT_TIMEOUT_S,
        )
        # ``asyncio.wait_for`` cancels ``messages_route`` with ``CancelledError``,
        # which ``_refusal_resolves_the_acknowledgement`` intentionally skips.
        # Resolve any published ``admission.accepted`` acknowledgement now so
        # mounted viewers are never left holding a dangling promise.
        if (
            request_id
            and admission_outcome.get("announced")
            and not admission_outcome.get("admitted")
            and not admission_outcome.get("failed_announced")
        ):
            with contextlib.suppress(Exception):
                await host(request).announce_admission_failure(
                    stream.session_id,
                    request_id=request_id,
                    mode=str(admission_outcome.get("mode") or "prompt"),
                    detail="failed; the owner did not answer in time",
                )
        stream.resolve_episode(episode_gen, event.episode_id)
        await stream.send(
            {
                "type": "transcript.refused",
                **base,
                "status": 504,
                "code": "admission_timeout",
                "text": None,
            }
        )
        return
    except Exception as exc:  # noqa: BLE001 - one bad admission must not kill listening
        if stream.closed:
            return
        logger.warning("voice live: admission failed (%s)", type(exc).__name__)
        stream.resolve_episode(episode_gen, event.episode_id)
        await stream.send(
            {
                "type": "transcript.refused",
                **base,
                "status": 500,
                "code": "admission_failed",
                "text": None,
            }
        )
        return
    if stream.closed:
        return
    # Observability: the backend logs WARNING and above, so a slow or queued
    # live admission is surfaced here — durations and ids only, never the
    # transcript text. A ``queued`` receipt means the owner did not ack inside
    # the short live budget and the words sit in its inbox until the turn frees.
    admission_status = str(admission.get("status", ""))
    if admission_elapsed_s > _LIVE_ADMISSION_SLOW_WARN_S or admission_status == "queued":
        logger.warning(
            "voice live: admission %.2fs episode_id=%s seq=%s status=%s",
            admission_elapsed_s,
            event.episode_id,
            event.segment_seq,
            admission_status,
        )
    stream.resolve_episode(episode_gen, event.episode_id)
    isolation = event.speaker_isolation
    if isolation is None:
        # Verification is advisory (design §4.8): admitted without a verdict is
        # recorded unverified, never as voiceprint-verified.
        isolation = _unverified_isolation(stream.capture)
    await stream.send(
        {
            "type": "transcript.admitted",
            **base,
            "text": event.text.strip(),
            "path": LIVE_TEXT_ORIGIN,
            "admission": MessageAdmission.model_validate(admission).model_dump(mode="json"),
            "speaker_isolation": isolation.to_dict(),
        }
    )


def _record_live_spend(config_manager: ConfigManager, session_id: str, settled: Any) -> None:
    """One spend record per hub socket, keyed by ``usage_record_id`` or socket id."""
    seq = getattr(settled, "connection_seq", 1)
    fallback_id = settled.session_id if seq <= 1 else f"{settled.session_id}:{seq}"
    emit_voice_spend(
        config_manager=config_manager,
        channel="stt",
        provider="radient",
        units=settled.forwarded_secs,
        unit="seconds",
        cost=settled.cost,
        session_id=session_id,
        request_id=fallback_id,
    )


# -- POST /v1/desktop/voice/text ----------------------------------------------


async def _message_text(request: Request, session_id: str, message_id: str) -> str | None:
    """The assistant message ``message_id``'s text, from the durable journal.

    The anchored history read (``around_id``, design §D4) with no context rows,
    so the cost is the locator plus one row, through the same bridge reader
    ``/history`` uses (``desktop_sessions.py`` ``history``). Only an ASSISTANT
    message is speakable: a user row, a tool row or a custom row reads as an
    unknown source, so the route cannot be made to read anything aloud except
    words the agent wrote.
    """
    async with errors(request):
        async with host(request).session(session_id, read=True) as bridge:
            page = await bridge.history(around_id=message_id, before=0, after=0, limit=1)
    for entry in page.get("entries") or []:
        if entry.get("id") != message_id or entry.get("type") != "message":
            continue
        payload = entry.get("payload") or {}
        if payload.get("role") != "assistant":
            return None
        blocks = payload.get("content") or []
        return "".join(
            str(block.get("text") or "")
            for block in blocks
            if isinstance(block, dict) and block.get("type", "text") == "text"
        )
    return None


async def _gate_text(
    request: Request, session_id: str, gate_request_id: str, locale: str
) -> str | None:
    """The pending APPROVAL card's text as the server resolves it, or ``None``.

    Read-only: the pending gate is read off the facade, never answered. The
    title is the tool name; the detail is the tool's approval summary, which can
    quote model-written arguments (the command, the path). That is the same
    text the card shows on screen, so speaking it reveals nothing new, but it is
    not host-authored prose. Only an approval is spoken in slice 1; an ask is
    not spoken.
    """
    async with errors(request):
        async with host(request).session(session_id, read=True) as bridge:
            remote = bridge.remote
            try:
                # A card kept from a stream that has ended is not the pending one: the
                # owner may have settled it, or no longer share this conversation.
                if remote is None or bridge.awaits_owner:
                    return None
                gate = remote.pending_gate
            except RuntimeError:
                gate = None
    if gate is None or getattr(gate, "request_id", None) != gate_request_id:
        return None
    if getattr(gate, "kind", "") != "approval":
        return None
    title = str(getattr(gate, "title", "") or "").strip()
    detail = str(getattr(gate, "detail", "") or "").strip()
    needed = (
        _wv.spoken_approval_needed(title=title) if title else _wv.spoken_approval_needed_untitled()
    )
    sentence = needed.envelope(locale=locale)["text"]
    return f"{sentence} {detail}".strip() if detail else sentence


@router.post("/v1/desktop/voice/text", response_model=CRUDResponse[VoiceText])
async def voice_text(
    body: VoiceTextRequest,
    request: Request,
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
) -> CRUDResponse[VoiceText]:
    """The words to speak for one SOURCE the server resolves itself (V8, Q10).

    Never free text: the body names a message or a pending gate, and the text
    comes from the session's own journal or card. The result is ``speakable``'s
    output, so the rig speaks exactly what this returns and nothing else.

    ``truncated`` is ``speakable``'s own report, forwarded rather than recomputed:
    only it knows whether the cap actually cut this reply at this request's
    ``voice.max_spoken_chars``.
    """
    require_slot(_config_dir(request), body.session_id)
    # Read once, before any await, so every spoken word of this reply is one language.
    locale = active_locale()
    source = body.source
    if source.kind == "message":
        raw = await _message_text(request, body.session_id, source.message_id)
    else:
        raw = await _gate_text(request, body.session_id, source.request_id, locale)
    if raw is None:
        raise _refuse(404, "unknown_source", _wv.unknown_source())
    words = _spoken_words(locale)
    spoken = voice_segments.speak_segments(
        raw,
        max_chars=_max_spoken_chars(config_manager),
        summary=source.kind == "message",
        **words,
    )
    if not spoken.text:
        raise _refuse(404, "unknown_source", _wv.unknown_source())
    return reply(
        VoiceText(
            text=spoken.text,
            spoken_chars=len(spoken.text),
            truncated=spoken.truncated,
            segments=list(spoken.segments),
            full_text=voice_speakable.display_text(raw, code_omitted=words["code_omitted"]),
            spoken_source=spoken.source,
        )
    )


# -- POST /v1/desktop/voice/speech -----------------------------------------------


def _spoken_words(locale: str) -> dict[str, str]:
    """The words ``speak_segments`` speaks that are not the reply's own, in ``locale``.

    ``tail`` is ``speakable``'s closing sentence, the same envelope the
    ``truncated`` phrase source speaks, so the tail segment, its cache hit and
    ``PHRASES["truncated"]`` stay one sentence. ``code_omitted`` and ``link`` are
    the stand-ins for a skipped code block and a web address. English when the
    locale is unshipped; ``speakable`` stays pure and is handed these.
    """
    return {
        "tail": _wv.phrase_truncated().envelope(locale=locale)["text"],
        "code_omitted": _wv.spoken_code_omitted().envelope(locale=locale)["text"],
        "link": _wv.spoken_link().envelope(locale=locale)["text"],
    }


def _phrase_cache_file(config_dir: Path, rung: str, descriptor: Any, locale: str, key: str) -> Path:
    """``<config>/voice/phrase-cache/<rung>-<voice>-<locale>-<key>-<hash>.<mp3|wav>``.

    The locale is in the name because a phrase's text follows the active
    locale: without it a phrase cached before a language switch would be
    replayed in the old language. ``hash`` is a short digest of everything the
    descriptor sends the provider (tone, pace, accent, expressiveness, language,
    instructions, and the resolved gender again), so changing a ``speech.voice.*``
    setting misses the cache instead of replaying the old rendering. Files from
    before either joined the name simply never match and are left alone.

    The extension is the container the rung answers (:func:`_phrase_cache_format`),
    so a cached phrase is named for what it is. ``key`` is always a member of
    :data:`PHRASES` and ``rung``/``voice``/``locale`` are closed vocabularies
    (the locale is the process's active one), and ``hash`` is hex, so no caller
    text reaches the path.
    """
    ext, _ = _phrase_cache_format(rung)
    rendering = hashlib.sha256(
        json.dumps(descriptor.to_wire(), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:8]
    voice = descriptor.resolved_gender()
    return (
        config_dir / "voice" / "phrase-cache" / f"{rung}-{voice}-{locale}-{key}-{rendering}.{ext}"
    )


def _phrase_cache_format(rung: str) -> tuple[str, str]:
    """The (extension, mime) a rung's phrase is cached as: Groq answers WAV, the rest MP3."""
    if rung == VoicePath.PROVIDER_TTS_GROQ.value:
        return "wav", "audio/wav"
    return "mp3", "audio/mpeg"


def _store_phrase(path: Path, audio: bytes) -> None:
    """Write the cache file atomically; a cache that cannot be written is only a miss."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_bytes(audio)
        os.replace(tmp, path)
    except OSError:
        logger.warning("voice phrase cache write failed", exc_info=True)


def _audio_headers(rung: str, chars: int, *, cache: str | None = None) -> dict[str, str]:
    headers = {
        "X-Voice-Path": rung,
        "X-Voice-Spoken-Chars": str(chars),
        "Cache-Control": "no-store",
    }
    if cache is not None:
        headers["X-Voice-Cache"] = cache
    return headers


@router.post("/v1/desktop/voice/speech")
async def voice_speech(
    body: VoiceSpeechRequest,
    request: Request,
    config_manager: Annotated[ConfigManager, Depends(get_config_manager)],
    env_config: Annotated[EnvConfig, Depends(get_env_config)],
    store: Annotated[AuthStore, Depends(get_provider_auth_store)],
) -> Response:
    """Synthesise ONE segment of a source the server resolves itself (V8, D3).

    The server re-resolves the source and re-segments it, so ``segment`` is an
    index and no free text crosses. A phrase source is one segment (index 0). A
    segment that is a fixed phrase (a catalogue phrase, or ``speakable``'s
    closing sentence) is served from the phrase cache and costs no cascade call
    on a hit.

    200 carries the rung's audio, labelled by its sniffed bytes (the cascade is
    asked for MP3, see :data:`VOICE_AUDIO_FORMAT`; Groq answers WAV) with
    ``X-Voice-Path`` (the TTS rung that served) and ``X-Voice-Spoken-Chars``. A 429
    is ``voice_rate_limited``.
    """
    from local_operator.tts import cascade as tts_cascade
    from local_operator.tts.adapters import Legacy
    from local_operator.tts.descriptor import descriptor_from_config

    config_dir = _config_dir(request)
    require_slot(config_dir, body.session_id)
    # Before the phrase cache too: a cached phrase is still speech nobody chose.
    pinned = speech_provider.PINNED_TTS[_chosen_provider(request)]
    source = body.source
    phrase_key: str | None = None
    # Read before any await: the phrase text below (unpinned on purpose, see the
    # envelope ratchet) and its cache name are then the same locale even if the
    # language is switched while this request awaits the cascade.
    locale = active_locale()
    if source.kind == "phrase":
        phrase = PHRASES.get(source.key)
        if phrase is None or body.segment != 0:
            raise _refuse(404, "unknown_source", _wv.unknown_source())
        phrase_key = source.key
        text = phrase().envelope()["text"]
    else:
        if source.kind == "message":
            raw = await _message_text(request, body.session_id, source.message_id)
        else:
            raw = await _gate_text(request, body.session_id, source.request_id, locale)
        if raw is None:
            raise _refuse(404, "unknown_source", _wv.unknown_source())
        words = _spoken_words(locale)
        tail = words["tail"]
        spoken = voice_segments.speak_segments(
            raw,
            max_chars=_max_spoken_chars(config_manager),
            summary=source.kind == "message",
            **words,
        )
        if not spoken.text:
            raise _refuse(404, "unknown_source", _wv.unknown_source())
        if body.segment >= len(spoken.segments):
            raise _refuse(404, "unknown_segment", _wv.unknown_segment())
        text = spoken.segments[body.segment]
        if spoken.truncated and text == tail:
            phrase_key = "truncated"

    descriptor = descriptor_from_config(config_manager)
    cache_file: Path | None = None
    if phrase_key is not None:
        # The rung that WOULD serve decides the cache name: a phrase is paid once
        # per rung and voice (D3). A fall-forward to another rung is a miss, then
        # stored under the rung that actually served.
        resolution = await tts_cascade.resolve_voice_path(
            config_dir=config_dir,
            base_url=env_config.radient_api_base_url,
            store=store,
            include_groq=True,
            only=pinned,
        )
        if resolution.servable:
            cache_file = _phrase_cache_file(
                config_dir, resolution.path.value, descriptor, locale, phrase_key
            )
            try:
                cached = cache_file.read_bytes()
            except OSError:
                cached = b""
            cached_info = stt_audio.sniff_audio(cached) if cached else None
            if cached and cached_info is None:
                # A truncated or corrupt file must not be served for ever: drop
                # it and fall through to a paid regeneration, which re-stores it.
                cache_file.unlink(missing_ok=True)
                cached = b""
            if cached and cached_info is not None:
                return Response(
                    content=cached,
                    media_type=cached_info.mime_type,
                    headers=_audio_headers(resolution.path.value, len(text), cache="hit"),
                )

    # The uuid suffix keeps two segments spoken inside one millisecond from
    # sharing a correlation id on the spend row.
    request_id = f"voice-{body.session_id}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:12]}"
    try:
        outcome = await tts_cascade.synthesize_speech(
            text,
            config_dir=config_dir,
            base_url=env_config.radient_api_base_url,
            store=store,
            descriptor=descriptor,
            legacy=Legacy(),
            response_format=VOICE_AUDIO_FORMAT,
            correlation_session_id=body.session_id,
            client_request_id=request_id,
            include_groq=True,
            only=pinned,
        )
    except tts_cascade.TtsUnavailable as unavailable:
        secrets = await secrets_in_play(
            store,
            config_dir=config_dir,
            base_url=env_config.radient_api_base_url,
            session_id=body.session_id,
        )
        if unavailable.error is None:
            raise _refuse(
                409, "voice_unavailable", _wv.unavailable(reason=unavailable.resolution.reason)
            ) from None
        _log_upstream_failure(
            "tts",
            unavailable.error,
            rung=unavailable.failed_path,
            request_id=request_id,
            session_id=body.session_id,
            attempts=unavailable.attempts,
            secrets=secrets,
        )
        limited = _rate_limited(unavailable.error, unavailable.failed_path, secrets)
        if limited is not None:
            raise limited from None
        from local_operator.server.routes.speech import _speech_refusal

        if isinstance(unavailable.error, APIError):
            refusal = _voice_refusal(
                _speech_refusal(unavailable.error, rung=unavailable.failed_path)
            )
            refusal.detail = _redacted(refusal.detail, secrets)
            raise refusal from None
        # The error's text, redacted, and not ``exc_info``: a traceback prints the
        # message as written, which is where a transport error quotes a header.
        reason = redact_provider_text(str(unavailable.error), secrets)
        logger.error("voice speech failed: %s: %s", type(unavailable.error).__name__, reason)
        raise _refuse(409, "voice_unavailable", _wv.unavailable(reason=reason)) from None

    emit_voice_spend(
        config_manager=config_manager,
        channel="tts",
        provider=outcome.provider,
        units=float(len(text)),
        unit="chars",
        cost=cost_from_headers(outcome.cost_headers),
        session_id=body.session_id,
        request_id=request_id,
    )
    if cache_file is not None:
        info = stt_audio.sniff_audio(outcome.audio)
        if info is not None and info.mime_type == _phrase_cache_format(outcome.path.value)[1]:
            served = _phrase_cache_file(
                config_dir, outcome.path.value, descriptor, locale, phrase_key or ""
            )
            await asyncio.to_thread(_store_phrase, served, outcome.audio)
    # The label follows the bytes: a Groq answer is WAV but the others answer
    # MP3, and calling an MP3 "audio/wav" is how a page ends up decoding it as
    # PCM. An unrecognised container keeps the contract's MP3 label.
    sniffed = stt_audio.sniff_audio(outcome.audio)
    return Response(
        content=outcome.audio,
        media_type=sniffed.mime_type if sniffed is not None else VOICE_AUDIO_MIME,
        headers=_audio_headers(outcome.path.value, len(text)),
    )
