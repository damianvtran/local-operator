"""Radient Voice Lock Stage B: the daemon's live, speaker-isolated STT client.

The frozen Hop 1 contract this module is the CLIENT of lives in the Stage B
plan (``radient-ml/agent-server`` ``docs/VOICE-LOCK-STAGE-B-PLAN.md`` §3.1, RFC
§7 Rev 5). In short:

    POST /v1/tools/transcriptions/live-ticket   (personal OAuth bearer ONLY)
        body {voice_profile_id, sensitivity, language_code, remove_disfluencies,
              include_audio_events, resume_session_id}
        200 {result: {ticket, ws_url, session_id, expires_at, ttl_secs, billing}}
        501 live_transcription_disabled | 404 voice_profile_not_found |
        409 voice_profile_recalibration_required | 402 insufficient_credits |
        429 stream_limit_reached | 403 personal_auth_required
    GET  /v1/tools/transcriptions/live          (WSS, ``X-Radient-Live-Ticket``)
        client -> server: binary ``[uint64 LE offset][PCM16 LE]``,
                          ``audio.silence_gap`` / ``session.flush`` / ``ping``
        server -> client: ``session.ready``, ``status``, ``transcript.verified``,
                          ``session.draining`` (then 1012), ``session.closed``
                          (then 1000/44xx/45xx), ``pong``

WHY THE DAEMON OWNS THIS (Rev 5 item 2). Neither Electron nor the Swift
companion holds Radient credentials; ``local-operator`` already owns the
personal OAuth login, the V3/V7/V13 fence and the receipt journal. Keeping the
WSS client here keeps credentials in one process and adds no new dependency
(``websockets`` and ``httpx`` are already required).

FAIL CLOSED, NEVER FALL FORWARD (RFC §10.1 / B3). Only ``transcript.verified``
frames whose ``speaker_isolation`` acknowledges a voiceprint match are surfaced
as text; ``status`` frames are UI cues with zero words. Only the operator's
``live_transcription_disabled`` switch (HTTP 501 on mint or upgrade) and a
locally identified network outage can offer Stage A for FUTURE audio. Neither
an upstream 4503 nor a reason string grants that permission. Nothing here
replays audio to Stage A, reaches a BYOK rung or requests unfiltered STT.

CREDENTIALS. The mint is authenticated with the person-scoped OAuth access
from :func:`resolve_radient_oauth_access` — an organization API key is refused
server-side (``RequirePersonalJWTCredential``) and is never even resolved here.
The single-use ticket travels ONLY in the ``X-Radient-Live-Ticket`` header,
never in a query string (the hub rejects ``?ticket=`` so tickets never reach
ALB logs). Neither the bearer nor the ticket is ever logged; log lines carry
codes, session ids and sequence numbers only — never transcript text.

No ML weights or runtimes live here (RFC §2/§10.2): Silero VAD and CAM++ run
server-side only.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import struct
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from local_operator.clients.radient_cost import RadientCost, cost_from_payload
from local_operator.stt.voice_lock import (
    SpeakerIsolationResult,
    extract_radient_error_code,
)

#: ``_on_verified`` verdicts. Verification is advisory (design §4.8): a segment
#: is admitted with its isolation recorded, or — only on a POSITIVE mismatch
#: (the enrolled voice was rejected) — refused; only a frame that is not a
#: transcript at all is ``malformed`` (fail-closed, the stream ends).
VERDICT_ADMITTED = "admitted"
VERDICT_REFUSED = "refused"
VERDICT_MALFORMED = "malformed"
#: The one voiceprint outcome that is a positive MISMATCH: applied, not
#: degraded, and the enrolled voice was not among the speakers heard.
MISMATCH_OUTCOME = "no_target_speech"

__all__ = [
    "AUDIO_HEADER_BYTES",
    "LIVE_TICKET_PATH",
    "MAX_PCM_BYTES",
    "TICKET_HEADER",
    "VOICE_LOCK_LIVE_NS",
    "LiveEnded",
    "LiveEvent",
    "LiveProtocolError",
    "LiveReady",
    "LiveReconnecting",
    "LiveSettled",
    "LiveStatus",
    "LiveTicket",
    "LiveTranscript",
    "RadientLiveClient",
    "live_request_id",
    "pack_audio_frame",
]

logger = logging.getLogger("local_operator.stt.radient_live")
#: The logger handed to ``websockets``. Its DEBUG output prints every handshake
#: header ("> X-Radient-Live-Ticket: vlt_..."), so this logger is pinned at INFO:
#: a daemon run with root DEBUG logging must still never write a ticket.
_WIRE_LOGGER = logging.getLogger("local_operator.stt.radient_live.wire")
_WIRE_LOGGER.setLevel(logging.INFO)

#: Relative to the VERSIONED hub root (``EnvConfig.radient_api_base_url`` is
#: ``https://api.radienthq.com/v1``), exactly as ``RadientClient`` joins its paths.
LIVE_TICKET_PATH = "/tools/transcriptions/live-ticket"
TICKET_HEADER = "X-Radient-Live-Ticket"

#: ``[uint64 LE client_sample_offset]`` ahead of every PCM chunk (§3.1).
AUDIO_HEADER_BYTES = 8
#: The hub's per-frame PCM ceiling (``<= 64 KiB``; nominal 40 ms = 1,280 B).
MAX_PCM_BYTES = 64 * 1024
SAMPLE_RATE_HZ = 16_000
_BYTES_PER_SAMPLE = 2

#: The namespace ``request_id = uuid5(VOICE_LOCK_LIVE_NS, dedupe_key)`` is
#: derived in (§3.4 item 5). PINNED as a literal: changing it would re-key every
#: admission and let a retried segment be admitted twice across an upgrade. It
#: is ``uuid5(NAMESPACE_URL, "https://radienthq.com/ns/voice-lock-live")``.
VOICE_LOCK_LIVE_NS = uuid.UUID("1119f092-762f-53d1-b4a7-e97afaf0f3e9")

#: §3.4 item 5: the bounded LRU of seen ``dedupe_key``s that survives ``1012``
#: reconnects. 256 verified segments is far more than one rotation can replay.
DEDUPE_LRU_SIZE = 256

#: §3.1 close table: ``4408 heartbeat_timeout`` -> bounded backoff reconnect,
#: "max 3 attempts", then fail closed. Transport loss the table does not name
#: (1006 abnormal, 1001, 1011, a local keepalive miss) takes the same bounded
#: path: reconnecting to the SAME filtered service is not falling forward.
MAX_RECONNECT_ATTEMPTS = 3
#: Delays before reconnect attempt 1, 2, 3 (seconds). Short because the hub's
#: own ticket TTL is 30 s and Gate 1 row 6 expects reconnects in < 2 s.
RECONNECT_BACKOFF_S = (0.5, 1.0, 2.0)
#: Upper bound on server-supplied ``session.draining.reconnect_after_ms`` (30 s,
#: matching the ticket TTL so a malformed frame can neither spin nor stall).
MAX_RECONNECT_AFTER_MS = 30_000

#: Client keepalive, matching the hub's own 25 s Ping / 10 s Pong budget so a
#: half-open socket is noticed on the same clock the server uses.
_PING_INTERVAL_S = 25.0
_PING_TIMEOUT_S = 10.0
#: HTTP + WS-upgrade bound. The mint and the upgrade are each one round trip.
_HTTP_TIMEOUT_S = 10.0
_OPEN_TIMEOUT_S = 10.0
#: Audio queued while no socket is ready (initial connect, a 1012 rotation, a
#: bounded reconnect). Derived, not tuned: it holds the worst case a reconnect
#: that succeeds at all can take — one mint timeout plus one open timeout
#: (10 s + 10 s) — of 16 kHz PCM16, so a successful rotation drops no audio.
#: Beyond it the OLDEST audio is dropped (offsets stay monotonic).
MAX_PENDING_AUDIO_BYTES = int((_HTTP_TIMEOUT_S + _OPEN_TIMEOUT_S) * SAMPLE_RATE_HZ * 2)
#: Server frames are small JSON; anything larger is not this protocol.
_MAX_SERVER_FRAME = 1 << 20

#: Close codes (§3.1). ``4404``/``4409``/``4501`` are not sent by the hub: the
#: daemon uses them for MINT-time refusals so its loopback (``desktop_voice``)
#: can mirror one table. See that module's loopback contract.
CLOSE_NORMAL = 1000
CLOSE_SERVICE_RESTART = 1012
CLOSE_PROTOCOL_ERROR = 4400
CLOSE_TICKET_INVALID = 4401
CLOSE_INSUFFICIENT_CREDITS = 4402
CLOSE_FORBIDDEN = 4403
CLOSE_PROFILE_NOT_FOUND = 4404
CLOSE_HEARTBEAT_TIMEOUT = 4408
CLOSE_CONFLICT = 4409
CLOSE_STREAM_LIMIT = 4429
CLOSE_LIVE_DISABLED = 4501
CLOSE_UNAVAILABLE = 4503

#: The hub's dark/rollback switch and a daemon-only network classification.
CODE_LIVE_DISABLED = "live_transcription_disabled"
CODE_TRANSPORT_UNAVAILABLE = "live_transport_unavailable"

#: Hub close code -> the reason token used when no ``session.closed`` named one.
_FAIL_CLOSED_CODES: dict[int, str] = {
    CLOSE_PROTOCOL_ERROR: "protocol_error",
    CLOSE_INSUFFICIENT_CREDITS: "insufficient_credits",
    CLOSE_FORBIDDEN: "profile_deleted",
    CLOSE_STREAM_LIMIT: "stream_limit_reached",
    CLOSE_UNAVAILABLE: "isolation_unavailable",
}

#: Mint HTTP status -> (loopback close code, default reason) when the body named
#: no code. A 401 on the mint is the OAuth bearer refused, so the remedy is to
#: sign in again: it folds into 4403 ``personal_auth_required``.
_MINT_STATUS: dict[int, tuple[int, str]] = {
    400: (CLOSE_PROTOCOL_ERROR, "protocol_error"),
    401: (CLOSE_FORBIDDEN, "personal_auth_required"),
    402: (CLOSE_INSUFFICIENT_CREDITS, "insufficient_credits"),
    403: (CLOSE_FORBIDDEN, "personal_auth_required"),
    404: (CLOSE_PROFILE_NOT_FOUND, "voice_profile_not_found"),
    409: (CLOSE_CONFLICT, "voice_profile_recalibration_required"),
    429: (CLOSE_STREAM_LIMIT, "stream_limit_reached"),
}

#: ``status`` states that are UI cues (zero words). Anything else is dropped.
STATUS_STATES = frozenset(
    {"listening", "speech_detected", "verifying", "filtered_bystander", "insufficient_audio"}
)


def live_request_id(dedupe_key: str) -> str:
    """The admission ``request_id`` for one verified segment (§3.4 item 5).

    Deterministic, so the receipt journal (``session_id:request_id``) replays a
    segment delivered twice — across a ``1012`` rotation, a daemon retry or a
    restart that outlived the in-memory LRU — instead of admitting it again.
    """
    return str(uuid.uuid5(VOICE_LOCK_LIVE_NS, dedupe_key))


def pack_audio_frame(offset_samples: int, pcm: bytes) -> bytes:
    """``[uint64 LE client_sample_offset][PCM16 LE]`` — one Hop 1 binary frame."""
    return struct.pack("<Q", offset_samples) + pcm


class LiveProtocolError(ValueError):
    """A frame the CALLER handed us that the hub would close ``4400`` for.

    Refused locally, before it is queued, so a buggy desktop bridge is told
    exactly what was wrong and the upstream socket never sees the bad frame.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# -- events ---------------------------------------------------------------------


@dataclass(frozen=True)
class LiveTicket:
    """The mint's ``result`` (the ticket itself is never logged or repr'd)."""

    ticket: str = field(repr=False)
    ws_url: str
    session_id: str
    ttl_secs: int | None = None
    billing: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LiveReady:
    session_id: str
    profile_id: str
    model_id: str
    sensitivity: str
    heartbeat_interval_ms: int | None
    max_duration_secs: int | None
    resumed: bool


@dataclass(frozen=True)
class LiveStatus:
    state: str
    episode_id: int | None


@dataclass(frozen=True)
class LiveTranscript:
    """One verified segment: the ONLY executable text, with its advisory verdict.

    ``speaker_isolation`` is the verdict that rode with the frame, or ``None``
    when none did (missing, degraded or unparseable metadata): such a segment is
    admitted UNVERIFIED (design §4.8: verification is advisory, a timeout or
    error never blocks the turn) and the daemon records the unverified marker.
    """

    session_id: str
    segment_seq: int
    episode_id: int
    segment_index: int
    dedupe_key: str
    text: str = field(repr=False)
    speaker_isolation: SpeakerIsolationResult | None
    forwarded_secs_total: float | None


@dataclass(frozen=True)
class LiveReconnecting:
    """The client is rotating sockets; no action is needed from the caller."""

    reason: str
    close_code: int
    attempt: int


@dataclass(frozen=True)
class LiveSettled:
    """One hub socket's billing settlement, for ``emit_voice_spend``.

    ``cost`` is the hub's ``cost`` object from ``session.draining`` /
    ``session.closed``, or ``None`` when the socket ended without one (the hub's
    crash sweep settles it); ``forwarded_secs`` is the last
    ``forwarded_secs_total`` seen on this socket, the client-side fallback
    count. ``connection_seq`` counts the socket generation (1, 2, …) so two
    sockets sharing a resumed ``session_id`` each record their own settlement.
    """

    session_id: str
    cost: RadientCost | None
    forwarded_secs: float | None
    connection_seq: int = 1


@dataclass(frozen=True)
class LiveEnded:
    """Terminal. Only the local client can authorize fallback, never a hub frame."""

    close_code: int
    reason: str
    fallback: bool = False
    status: int | None = None
    last_settled_seq: int | None = None


LiveEvent = LiveReady | LiveStatus | LiveTranscript | LiveReconnecting | LiveSettled | LiveEnded


class _Ended(Exception):
    """Internal: carry a terminal :class:`LiveEnded` out of the run loop."""

    def __init__(self, ended: LiveEnded) -> None:
        super().__init__(ended.reason)
        self.ended = ended


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _finite_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def _default_ws_connect(*args: Any, **kwargs: Any) -> Any:
    """``websockets.asyncio.client.connect`` with HTTP 3xx redirects disabled.

    ``websockets`` follows 3xx upgrade responses by default and only scrubs
    ``Authorization``/``Cookie``/``Proxy-Authorization`` across origins, so a
    302 from the hub would forward ``X-Radient-Live-Ticket`` to an unvalidated
    host or query string. Returning ``exc`` from ``process_redirect`` turns
    every 3xx into ``InvalidStatus``, which :meth:`RadientLiveClient._open`
    fails closed.
    """
    from websockets.asyncio.client import connect

    class _NoRedirectConnect(connect):
        def process_redirect(self, exc: Exception) -> Exception:
            return exc

    return _NoRedirectConnect(*args, **kwargs)


@dataclass(frozen=True)
class _ServeOutcome:
    """Result of reading one upstream WebSocket to its close."""

    close_code: int
    reason: str
    ready: bool
    reconnect_after_s: float = 0.0
    transport_lost: bool = False


# -- the client -----------------------------------------------------------------


AccessResolver = Callable[[], Awaitable[str | None]]


class RadientLiveClient:
    """One always-on live stream: mint, connect, rotate, and fail closed.

    Usage: ``start()`` once; feed audio with :meth:`send_audio_frame` /
    :meth:`send_silence_gap` / :meth:`flush`; consume :meth:`events` until it
    yields a :class:`LiveEnded`; ``close()`` to stop. Sends never block on the
    network: frames queue (bounded, see ``MAX_PENDING_AUDIO_BYTES``) and a
    writer drains them onto whichever socket is currently ready, which is what
    lets a ``1012`` rotation keep the caller's audio.
    """

    def __init__(
        self,
        *,
        base_url: str,
        access_resolver: AccessResolver,
        profile_id: str,
        sensitivity: str,
        language_code: str | None = None,
        remove_disfluencies: bool = True,
        include_audio_events: bool = False,
        correlation_session_id: str | None = None,
        http_transport: Any = None,
        ws_connect: Callable[..., Any] | None = None,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        from local_operator.env import normalize_radient_api_base_url

        # The versioned root (``.../v1``); a bare host gets ``/v1`` like every
        # other hub client, so the mint can never be addressed at ``/v1/v1``.
        self._base_url = normalize_radient_api_base_url(base_url)
        self._access_resolver = access_resolver
        self._profile_id = profile_id
        self._sensitivity = sensitivity
        self._language_code = language_code
        self._remove_disfluencies = remove_disfluencies
        self._include_audio_events = include_audio_events
        self._correlation_session_id = correlation_session_id
        self._http_transport = http_transport
        if ws_connect is None:
            ws_connect = _default_ws_connect
        self._ws_connect: Callable[..., Any] = ws_connect
        self._sleep = sleep

        self._events: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self._outbound: deque[str | bytes] = deque()
        self._outbound_audio_bytes = 0
        self._outbound_ready = asyncio.Event()
        self._socket_ready = asyncio.Event()
        self._ws: Any = None
        self._run_task: asyncio.Task[None] | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._closing = False
        self._ended = False
        # A subsequent socket error cannot turn a refusal or an ambiguous
        # disconnect into permission for a different transport.
        self._transport_only = True

        #: The caller's sample clock high-water mark; the hub closes 4400 on a
        #: non-monotonic offset, so we refuse one locally instead.
        self._last_offset = -1
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._session_id: str | None = None
        self._ever_ready = False
        self._conn_seq = 0
        # Per-socket settlement guard: reset at the start of every ``_serve`` so
        # a hub that reuses ``session_id`` across a 1012 resume still records
        # the resumed socket's settlement, while double-recording on the same
        # socket stays impossible. Starts True before any socket opens.
        self._conn_settled = True
        self._conn_forwarded_secs: float | None = None
        self._last_settled_seq: int | None = None
        self.dropped_audio_bytes = 0
        self.duplicates_dropped = 0

    # -- public surface ---------------------------------------------------------

    @property
    def session_id(self) -> str | None:
        """The hub's current ``vls_…`` session id (``None`` before the first mint)."""
        return self._session_id

    def start(self) -> None:
        if self._run_task is None:
            self._run_task = asyncio.create_task(self._run(), name="radient-live-run")
            self._writer_task = asyncio.create_task(self._writer(), name="radient-live-writer")

    async def events(self) -> AsyncIterator[LiveEvent]:
        """Every event in order, ending after the one :class:`LiveEnded`."""
        while True:
            event = await self._events.get()
            yield event
            if isinstance(event, LiveEnded):
                return

    def stop_nowait(self) -> list[LiveEvent]:
        """Begin stopping WITHOUT awaiting; return every event not yet consumed.

        For a caller that may be cancelled (its ``finally`` gets no awaits): the
        local settlement (forwarded seconds seen so far) is queued now and handed
        back with anything else unread, so spend is recorded synchronously.
        :meth:`close` still has to run (from a task) to close the socket.
        """
        self._closing = True
        self._settle(None)
        drained: list[LiveEvent] = []
        while not self._events.empty():
            drained.append(self._events.get_nowait())
        return drained

    def send_audio_frame(self, frame: bytes) -> None:
        """Queue one ``[uint64 LE offset][PCM16 LE]`` frame, validated as the hub would."""
        if len(frame) < AUDIO_HEADER_BYTES + _BYTES_PER_SAMPLE:
            raise LiveProtocolError("audio_frame_too_short")
        pcm_len = len(frame) - AUDIO_HEADER_BYTES
        if pcm_len % _BYTES_PER_SAMPLE:
            raise LiveProtocolError("audio_frame_odd_length")
        if pcm_len > MAX_PCM_BYTES:
            raise LiveProtocolError("audio_frame_too_large")
        (offset,) = struct.unpack_from("<Q", frame, 0)
        self._advance(offset)
        self._enqueue(bytes(frame), audio=True)

    def send_silence_gap(self, duration_ms: Any, pcm_offset_samples: Any) -> None:
        """Queue an ``audio.silence_gap`` (client-squelched room silence)."""
        duration = _finite_or_none(duration_ms)
        offset = _int_or_none(pcm_offset_samples)
        if duration is None or duration <= 0:
            raise LiveProtocolError("silence_gap_duration_invalid")
        if offset is None or offset < 0:
            raise LiveProtocolError("silence_gap_offset_invalid")
        self._advance(offset)
        wire_duration = int(duration) if float(duration).is_integer() else duration
        self._enqueue(
            json.dumps(
                {
                    "type": "audio.silence_gap",
                    "duration_ms": wire_duration,
                    "pcm_offset_samples": offset,
                }
            ),
            audio=False,
        )

    def flush(self) -> None:
        """Queue a ``session.flush`` (commit the open burst now)."""
        self._enqueue(json.dumps({"type": "session.flush"}), audio=False)

    async def close(self) -> None:
        """Stop: close the socket ``1000`` and end the event stream (idempotent)."""
        self._closing = True
        ws = self._ws
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close(CLOSE_NORMAL)
        for task in (self._run_task, self._writer_task):
            if task is not None and not task.done():
                task.cancel()
        for task in (self._run_task, self._writer_task):
            if task is not None:
                with contextlib.suppress(BaseException):
                    await task
        # A local stop races the hub's ``session.closed`` (and its ``cost``): record
        # the forwarded seconds we saw so the money is never silent locally. The
        # hub's own settlement is authoritative either way.
        self._settle(None)
        self._finish(LiveEnded(CLOSE_NORMAL, "normal", last_settled_seq=self._last_settled_seq))

    # -- outbound ---------------------------------------------------------------

    def _advance(self, offset: int) -> None:
        if offset < self._last_offset:
            raise LiveProtocolError("offset_not_monotonic")
        self._last_offset = offset

    def _enqueue(self, item: str | bytes, *, audio: bool) -> None:
        if self._ended or self._closing:
            return
        self._outbound.append(item)
        if audio:
            self._outbound_audio_bytes += len(item)
            # Over budget: drop the OLDEST queued audio, never control frames
            # (a silence gap or a flush must still reach the hub in order).
            while self._outbound_audio_bytes > MAX_PENDING_AUDIO_BYTES:
                for index, queued in enumerate(self._outbound):
                    if isinstance(queued, bytes):
                        del self._outbound[index]
                        self._outbound_audio_bytes -= len(queued)
                        self.dropped_audio_bytes += len(queued)
                        break
                else:  # pragma: no cover - only control frames left
                    break
        self._outbound_ready.set()

    async def _writer(self) -> None:
        """Drain the queue onto whichever socket is ready, in order."""
        while True:
            await self._outbound_ready.wait()
            await self._socket_ready.wait()
            if not self._outbound:
                self._outbound_ready.clear()
                continue
            ws = self._ws
            if ws is None:
                # The socket ended between ``session.ready`` and this wake-up.
                self._socket_ready.clear()
                continue
            item = self._outbound[0]
            try:
                await ws.send(item)
            except Exception:  # noqa: BLE001 - the run loop classifies the close
                # Keep the frame for the next socket and wait for it: a send
                # failure means this socket is closing, and the reader sees why.
                self._socket_ready.clear()
                continue
            if self._outbound and self._outbound[0] is item:
                self._outbound.popleft()
                if isinstance(item, bytes):
                    self._outbound_audio_bytes -= len(item)

    # -- lifecycle --------------------------------------------------------------

    def _emit(self, event: LiveEvent) -> None:
        if not self._ended:
            self._events.put_nowait(event)

    def _finish(self, ended: LiveEnded) -> None:
        if self._ended:
            return
        self._emit(ended)
        self._ended = True
        self._socket_ready.clear()

    async def _run(self) -> None:
        try:
            await self._loop()
        except _Ended as stop:
            self._finish(stop.ended)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - any surprise is a fail-closed end
            # The type only: a credential-store or transport exception's text is
            # not ours to vouch for, and nothing secret may reach a log line.
            logger.warning("voice lock live: client loop failed (%s)", type(exc).__name__)
            self._finish(LiveEnded(CLOSE_UNAVAILABLE, "upstream_error"))
        finally:
            if self._writer_task is not None and not self._writer_task.done():
                self._writer_task.cancel()

    async def _loop(self) -> None:
        resume: str | None = None
        ticket_retry_used = False
        transport_attempts = 0
        while not self._closing:
            ticket = await self._mint(resume)
            try:
                ws = await self._open(ticket)
            except _TicketRefused:
                self._transport_only = False
                if ticket_retry_used:
                    raise _Ended(LiveEnded(CLOSE_TICKET_INVALID, "live_ticket_invalid")) from None
                ticket_retry_used = True
                self._emit(LiveReconnecting("live_ticket_invalid", CLOSE_TICKET_INVALID, 1))
                continue
            except _TransportLost as lost:
                transport_attempts = await self._backoff(
                    transport_attempts, lost.close_code, lost.reason
                )
                continue
            outcome = await self._serve(ws, ticket)
            if outcome.ready:
                # A socket that reached ``session.ready`` proved the ticket, the
                # heartbeat, and any prior 1012 rotation: clear stale ``resume``
                # so a later 4408/1006 does not re-send an old session id, and
                # re-arm the bounded reconnect budgets.
                resume = None
                ticket_retry_used = False
                transport_attempts = 0
            if self._closing:
                return
            code = outcome.close_code
            reason = outcome.reason
            if not outcome.transport_lost:
                self._transport_only = False
            if code == CLOSE_NORMAL:
                raise _Ended(
                    LiveEnded(
                        CLOSE_NORMAL, reason or "normal", last_settled_seq=self._last_settled_seq
                    )
                )
            if code == CLOSE_SERVICE_RESTART:
                if outcome.ready:
                    # Healthy ``session.draining`` -> 1012: rotate, honoring
                    # bounded ``reconnect_after_ms``, resuming this session.
                    resume = self._session_id
                    self._emit(LiveReconnecting(reason or "server_shutdown", code, 1))
                    if outcome.reconnect_after_s > 0:
                        await self._sleep(outcome.reconnect_after_s)
                    continue
                # Repeated 1012 before ``session.ready`` (e.g. a rollout loop):
                # back off and cap attempts so we never hammer ``POST /live-ticket``
                # into the 20/min account rate limit (429/4429).
                transport_attempts = await self._backoff(
                    transport_attempts,
                    code,
                    reason or "server_shutdown",
                    min_delay_s=outcome.reconnect_after_s,
                )
                continue
            if code == CLOSE_TICKET_INVALID:
                if ticket_retry_used:
                    raise _Ended(LiveEnded(CLOSE_TICKET_INVALID, "live_ticket_invalid"))
                ticket_retry_used = True
                self._emit(LiveReconnecting("live_ticket_invalid", code, 1))
                continue
            if code in _FAIL_CLOSED_CODES:
                raise _Ended(
                    LiveEnded(
                        code,
                        reason or _FAIL_CLOSED_CODES[code],
                        last_settled_seq=self._last_settled_seq,
                    )
                )
            if code == CLOSE_HEARTBEAT_TIMEOUT or code < 4000:
                # 4408 per the table; anything transport-level below 4000 (1006,
                # 1001, 1011, a local keepalive miss) takes the same bounded path.
                transport_attempts = await self._backoff(
                    transport_attempts, code, reason or "heartbeat_timeout"
                )
                continue
            # An application code the contract does not name: fail closed.
            logger.warning("voice lock live: unknown hub close code %s; failing closed", code)
            raise _Ended(LiveEnded(CLOSE_UNAVAILABLE, "upstream_error"))

    def _transport_end(self) -> LiveEnded:
        return LiveEnded(
            CLOSE_UNAVAILABLE,
            CODE_TRANSPORT_UNAVAILABLE if self._transport_only else "upstream_error",
            fallback=self._transport_only,
            last_settled_seq=self._last_settled_seq,
        )

    async def _backoff(
        self, attempts: int, code: int, reason: str, *, min_delay_s: float = 0.0
    ) -> int:
        attempts += 1
        if attempts > MAX_RECONNECT_ATTEMPTS:
            if code == CLOSE_HEARTBEAT_TIMEOUT:
                raise _Ended(
                    LiveEnded(code, "heartbeat_timeout", last_settled_seq=self._last_settled_seq)
                )
            raise _Ended(self._transport_end())
        self._emit(LiveReconnecting(reason, code, attempts))
        await self._sleep(max(min_delay_s, RECONNECT_BACKOFF_S[attempts - 1]))
        return attempts

    # -- mint -------------------------------------------------------------------

    async def _mint(self, resume_session_id: str | None) -> LiveTicket:
        import httpx

        bearer = await self._access_resolver()
        if not bearer:
            # No personal OAuth login (or an API-key login, which the resolver
            # refuses by kind): nothing is sent, and there is no fallback.
            raise _Ended(LiveEnded(CLOSE_FORBIDDEN, "personal_auth_required", status=403))
        from local_operator.clients.radient_attribution import radient_client_headers
        from local_operator.clients.radient_correlation import (
            _correlation_headers,
            new_correlation_id,
        )

        headers = {
            "Authorization": f"Bearer {bearer}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            **_correlation_headers(self._correlation_session_id, new_correlation_id()),
            **radient_client_headers(),
        }
        body = {
            "voice_profile_id": self._profile_id,
            "sensitivity": self._sensitivity,
            "language_code": self._language_code,
            "remove_disfluencies": self._remove_disfluencies,
            "include_audio_events": self._include_audio_events,
            "resume_session_id": resume_session_id,
        }
        try:
            async with httpx.AsyncClient(
                timeout=_HTTP_TIMEOUT_S,
                transport=self._http_transport,
                follow_redirects=False,
            ) as client:
                response = await client.post(
                    self._base_url + LIVE_TICKET_PATH, json=body, headers=headers
                )
        except httpx.ConnectTimeout:
            # No HTTP request was dispatched. A generic ConnectError can be
            # TLS verification, and a read timeout has an ambiguous outcome.
            raise _Ended(self._transport_end()) from None
        except httpx.HTTPError as exc:
            logger.warning(
                "voice lock live: ticket mint transport failure (%s)", type(exc).__name__
            )
            raise _Ended(LiveEnded(CLOSE_UNAVAILABLE, "upstream_error")) from None
        if response.status_code != 200:
            raise _Ended(self._refusal(response.status_code, response.text, stage="mint"))
        try:
            result = response.json()["result"]
            for key in ("ticket", "ws_url", "session_id"):
                if not isinstance(result[key], str) or not result[key].strip():
                    raise ValueError("invalid ticket field")
            ticket = LiveTicket(
                ticket=result["ticket"],
                ws_url=result["ws_url"],
                session_id=result["session_id"],
                ttl_secs=_int_or_none(result.get("ttl_secs")),
                billing=dict(result.get("billing") or {}),
            )
        except (ValueError, KeyError, TypeError):
            logger.warning("voice lock live: malformed ticket response; failing closed")
            raise _Ended(LiveEnded(CLOSE_UNAVAILABLE, "upstream_error")) from None
        if not ticket.ticket or not self._ws_url_allowed(ticket.ws_url):
            logger.warning("voice lock live: ticket names a WebSocket URL off the hub; refused")
            raise _Ended(LiveEnded(CLOSE_UNAVAILABLE, "upstream_error"))
        return ticket

    def _ws_url_allowed(self, ws_url: str) -> bool:
        """The ticket's ``ws_url`` must be the hub the bearer was sent to.

        The ticket is a bearer for the user's microphone: it is presented only to
        the host (and port) that minted it, over ``wss`` — or plain ``ws`` only
        when the configured hub itself is plain ``http`` (a loopback rig).
        """
        try:
            base = urlsplit(self._base_url)
            target = urlsplit(ws_url)
            base_port = base.port or (443 if base.scheme == "https" else 80)
            target_port = target.port or (443 if target.scheme == "wss" else 80)
        except ValueError:
            return False
        scheme_ok = target.scheme == "wss" or (target.scheme == "ws" and base.scheme == "http")
        return (
            scheme_ok
            and bool(target.hostname)
            and target.hostname == base.hostname
            and target_port == base_port
            and target.username is None
            and target.password is None
            and not target.query
            and "?" not in ws_url
            and not target.fragment
            and "#" not in ws_url
        )

    def _refusal(self, status: int, body: Any, *, stage: str) -> LiveEnded:
        """Classify a non-200 (mint) or a rejected upgrade into a terminal end."""
        text = body.decode("utf-8", "replace") if isinstance(body, (bytes, bytearray)) else body
        code = extract_radient_error_code(SimpleNamespace(body=text or ""))
        if status == 501 and code == CODE_LIVE_DISABLED:
            logger.info("voice lock live: hub reports live transcription disabled (%s)", stage)
            return LiveEnded(CLOSE_LIVE_DISABLED, CODE_LIVE_DISABLED, fallback=True, status=status)
        close_code, default_reason = _MINT_STATUS.get(status, (CLOSE_UNAVAILABLE, "upstream_error"))
        reason = code or default_reason
        logger.warning(
            "voice lock live: %s refused status=%s code=%s; failing closed", stage, status, reason
        )
        return LiveEnded(close_code, reason, status=status)

    # -- socket -----------------------------------------------------------------

    async def _open(self, ticket: LiveTicket) -> Any:
        from websockets.exceptions import InvalidHandshake, InvalidStatus

        try:
            return await self._ws_connect(
                ticket.ws_url,
                additional_headers={TICKET_HEADER: ticket.ticket},
                # PCM is incompressible enough that permessage-deflate only
                # costs CPU on both ends.
                compression=None,
                open_timeout=_OPEN_TIMEOUT_S,
                ping_interval=_PING_INTERVAL_S,
                ping_timeout=_PING_TIMEOUT_S,
                max_size=_MAX_SERVER_FRAME,
                logger=_WIRE_LOGGER,
            )
        except InvalidStatus as exc:
            status = exc.response.status_code
            if status == 401:
                raise _TicketRefused() from None
            raise _Ended(self._refusal(status, exc.response.body, stage="upgrade")) from None
        except (TimeoutError, ConnectionRefusedError, ConnectionResetError, ConnectionAbortedError):
            raise _TransportLost(1006, "upstream_unreachable") from None
        except (InvalidHandshake, OSError) as exc:
            # Includes malformed handshakes, TLS and local permissions.
            logger.warning("voice lock live: upgrade refused (%s)", type(exc).__name__)
            raise _Ended(LiveEnded(CLOSE_UNAVAILABLE, "upstream_error")) from None

    async def _serve(self, ws: Any, ticket: LiveTicket) -> _ServeOutcome:
        """Read one socket to its end; return close code, reason, readiness, and drain delay."""
        from websockets.exceptions import ConnectionClosed

        self._ws = ws
        resumed = self._ever_ready
        self._session_id = ticket.session_id
        self._conn_seq += 1
        self._conn_settled = False
        self._conn_forwarded_secs = None
        closed_reason = ""
        reconnect_after_s = 0.0
        ready = False
        transport_lost = False
        try:
            async for message in ws:
                if isinstance(message, (bytes, bytearray)):
                    self._transport_only = False
                    continue  # the hub sends JSON only; never text from bytes
                try:
                    frame = json.loads(message)
                except ValueError:
                    self._transport_only = False
                    logger.warning("voice lock live: undecodable hub frame dropped")
                    continue
                if not isinstance(frame, dict):
                    self._transport_only = False
                    continue
                kind = frame.get("type")
                if kind == "session.ready":
                    if frame.get("session_id") != ticket.session_id:
                        self._transport_only = False
                    ready = True
                    self._on_ready(frame, resumed)
                elif kind == "status":
                    state = frame.get("state")
                    if state in STATUS_STATES:
                        self._emit(LiveStatus(state, _int_or_none(frame.get("episode_id"))))
                    else:
                        self._transport_only = False
                elif kind == "transcript.verified":
                    verdict = self._on_verified(frame)
                    if verdict == VERDICT_MALFORMED:
                        # Not a transcript frame at all: never surfaced, the
                        # stream ends fail-closed.
                        await ws.close(CLOSE_NORMAL)
                        raise _Ended(
                            LiveEnded(
                                CLOSE_UNAVAILABLE,
                                "isolation_unacknowledged",
                                last_settled_seq=self._last_settled_seq,
                            )
                        )
                    # VERDICT_REFUSED (a positive mismatch) drops just this
                    # segment; the stream stays up (design §4.8).
                elif kind in ("session.draining", "session.closed"):
                    self._transport_only = False
                    seq = _int_or_none(frame.get("last_settled_seq"))
                    if seq is not None:
                        self._last_settled_seq = seq
                    reason = frame.get("reason")
                    if isinstance(reason, str):
                        closed_reason = reason
                    if kind == "session.draining":
                        raw_ms = _finite_or_none(frame.get("reconnect_after_ms"))
                        if raw_ms is not None:
                            reconnect_after_s = min(raw_ms, float(MAX_RECONNECT_AFTER_MS)) / 1000.0
                    self._settle(cost_from_payload(frame))
                elif kind != "pong":
                    # Unknown messages may be a newer hub's explicit refusal.
                    self._transport_only = False
        except ConnectionClosed as exc:
            # 1006 alone also covers locally rejected protocol violations.
            # Require actual network loss and no close handshake either way.
            transport_lost = (
                exc.rcvd is None
                and exc.sent is None
                and isinstance(
                    exc.__cause__, (ConnectionResetError, ConnectionAbortedError, EOFError)
                )
            )
        finally:
            self._socket_ready.clear()
            self._ws = None
            if not self._conn_settled and not self._closing:
                # Ended with no cost frame (abrupt drop): the hub's crash sweep
                # settles it; record the units we saw so the money is not silent.
                self._settle(None)
        code = ws.close_code if ws.close_code is not None else 1006
        if not closed_reason and isinstance(ws.close_reason, str):
            closed_reason = ws.close_reason
        return _ServeOutcome(
            code, closed_reason, ready, reconnect_after_s, transport_lost and code == 1006
        )

    def _on_ready(self, frame: dict[str, Any], resumed: bool) -> None:
        session_id = frame.get("session_id")
        if isinstance(session_id, str) and session_id:
            self._session_id = session_id
        self._ever_ready = True
        self._emit(
            LiveReady(
                session_id=self._session_id or "",
                profile_id=str(frame.get("profile_id") or ""),
                model_id=str(frame.get("model_id") or ""),
                sensitivity=str(frame.get("sensitivity") or self._sensitivity),
                heartbeat_interval_ms=_int_or_none(frame.get("heartbeat_interval_ms")),
                max_duration_secs=_int_or_none(frame.get("max_duration_secs")),
                resumed=resumed,
            )
        )
        # Audio flows only once the hub has its gate up; queued frames go now.
        self._socket_ready.set()

    def _on_verified(self, frame: dict[str, Any]) -> str:
        """Surface one transcript frame; Voice Lock verification is advisory.

        Design §4.8 (finding §2.3 #8: verification is a speaker filter, not an
        admission gate). A matching voiceprint rides the segment; degraded,
        non-voiceprint, missing or unparseable ``speaker_isolation`` metadata
        rides nothing and the segment is admitted UNVERIFIED (``None``); only a
        POSITIVE mismatch — applied, not degraded, and the enrolled voice was
        not heard (``no_target_speech``) — refuses the segment. No verdict ever
        closes the socket: ``VERDICT_MALFORMED`` is reserved for a frame that is
        not a transcript at all.
        """
        isolation = SpeakerIsolationResult.from_mapping(frame.get("speaker_isolation"))
        if (
            isolation is not None
            and isolation.mode == "voiceprint"
            and isolation.applied is True
            and isolation.degraded is False
            and isolation.outcome == MISMATCH_OUTCOME
        ):
            logger.warning("voice lock live: voiceprint mismatch; segment refused")
            return VERDICT_REFUSED
        if isolation is not None and not (
            isolation.mode == "voiceprint"
            and isolation.applied is True
            and isolation.degraded is False
            and isolation.outcome == "matched"
        ):
            # Anything short of a clean match is recorded as unverified.
            isolation = None
        dedupe_key = frame.get("dedupe_key")
        text = frame.get("text")
        seq = _int_or_none(frame.get("segment_seq"))
        if (
            not isinstance(dedupe_key, str)
            or not dedupe_key
            or len(dedupe_key) > 256
            or not isinstance(text, str)
            or seq is None
            or frame.get("session_id") != self._session_id
        ):
            logger.warning("voice lock live: malformed transcript.verified")
            return VERDICT_MALFORMED
        forwarded = _finite_or_none(frame.get("forwarded_secs_total"))
        if forwarded is not None:
            self._conn_forwarded_secs = forwarded
        if dedupe_key in self._seen:
            self._seen.move_to_end(dedupe_key)
            self.duplicates_dropped += 1
            logger.info("voice lock live: duplicate segment seq=%s dropped", seq)
            return VERDICT_ADMITTED
        self._seen[dedupe_key] = None
        if len(self._seen) > DEDUPE_LRU_SIZE:
            self._seen.popitem(last=False)
        if not text.strip():
            return VERDICT_ADMITTED
        self._emit(
            LiveTranscript(
                session_id=self._session_id or "",
                segment_seq=seq,
                episode_id=_int_or_none(frame.get("episode_id")) or 0,
                segment_index=_int_or_none(frame.get("segment_index")) or 0,
                dedupe_key=dedupe_key,
                text=text,
                speaker_isolation=isolation,
                forwarded_secs_total=forwarded,
            )
        )
        return VERDICT_ADMITTED

    def _settle(self, cost: RadientCost | None) -> None:
        session_id = self._session_id
        if not session_id or self._conn_settled:
            return
        forwarded = self._conn_forwarded_secs
        if cost is None and not forwarded:
            return  # nothing forwarded, nothing to record
        self._conn_settled = True
        self._emit(
            LiveSettled(
                session_id=session_id,
                cost=cost,
                forwarded_secs=forwarded,
                connection_seq=self._conn_seq,
            )
        )


class _TicketRefused(Exception):
    """The upgrade answered 401 ``live_ticket_invalid`` (same path as close 4401)."""


class _TransportLost(Exception):
    def __init__(self, close_code: int, reason: str) -> None:
        super().__init__(reason)
        self.close_code = close_code
        self.reason = reason
